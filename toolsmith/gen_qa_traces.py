"""Generate GOLD-VERIFIED QA traces from the teacher, single-hop first.

generate_traces seeds the teacher with synthetic queries: the traces teach tool
FORMAT but not retrieval STRATEGY, because nothing checks whether the teacher
actually reached a CORRECT answer. Here we seed the SAME agentic loop (GLM+Grok
round-robin, real Docker-sandboxed tools, GOLD-AWARE best-of-N) with real QA that
has GOLD answers, then KEEP ONLY traces whose final answer matches the gold.
A verified trace demonstrates a retrieval path that actually works, so distilling
it teaches strategy, not just syntax.

SINGLE-HOP IS THE PRIMARY BAND (docs/RESEARCH_METHODS.md, actionable item 5): the
0.8B is capacity-floored on multi-hop (HotpotQA F1~0), while every sub-3B search
recipe shows the claimable retrieval-lift lives on single-hop factual retrieval.
So the single-hop sources (--qa-source nq | popqa | triviaqa; alias-LIST golds)
are the diet, and the multi-hop sources (hotpot | musique | 2wiki; string golds)
stay as the hard tail. --mix "nq=0.5,triviaqa=0.3,hotpot=0.2" interleaves several
sources by ratio into ONE difficulty-bucket curriculum run (every prefix of the
interleave respects the ratios, so --limit keeps the mix).

Best-of-N here is GOLD-AWARE, not format-only: we sample each question N times,
gold-verify EVERY sample, and keep the best gold-PASSING one (ties broken by
score_trajectory). A plain format-best-of-N would pick the highest-FORMAT rollout
and only then gold-check it, silently dropping a question whose top-format sample
was wrong even though a lower-format sample got the gold answer right.

NO-OVERLAP INVARIANT: seeds come from the TRAIN split (--split, default train)
while agentic_qa evaluates on the VALIDATION split, so a verified trace can never
be a verbatim eval question. gen refuses --split validation for EVERY HF source
(and for --mix) for this reason. Per source: nq, triviaqa (rc.nocontext), hotpot,
musique and 2wiki all seed from train and eval on validation; popqa ships ONLY a
test split, which agentic_qa._load_questions shards deterministically (seed-0
shuffle) into a gen-half (logical train) and an eval-half (logical validation).

Reasoning models (GLM/Grok) return chain-of-thought in message.reasoning_content;
_one_trajectory already preserves it via model_dump(exclude_none=True), so the
teacher's reasoning is distilled alongside its tool calls.

Output is data/raw/qa_traces.jsonl in the same schema as generate_traces
(seed/messages/tools/teacher), plus gold_verified + gold (str, or alias list for
the single-hop sources) + qa_source (under --mix, the difficulty bucket).

Usage:
  python -m toolsmith.gen_qa_traces --mix "nq=0.5,triviaqa=0.3,hotpot=0.2" --limit 500 --workers 4
  python -m toolsmith.gen_qa_traces --qa-source nq --limit 500 --workers 4
  python -m toolsmith.gen_qa_traces --qa-source popqa --limit 500
  python -m toolsmith.gen_qa_traces --qa-source local --samples 3
  python -m toolsmith.gen_qa_traces --demo   # pure-logic self-check, no api/docker
"""
from __future__ import annotations

import argparse
import json
import math
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext

from tqdm import tqdm

from . import config
from .agentic_qa import _HF_QA, _best_over_golds, _load_questions, contains, f1
from .generate_traces import (
    _healthy_teachers, _one_trajectory, _write_lock, score_trajectory)
from .sandbox import NetPool
from .tools import TOOLS


def gold_ok(pred: str, gold: str | list[str]) -> bool:
    """Gold-verification predicate: keep a trace only if its final answer matches
    the gold by loose containment (contains==1) or token-F1 (f1>=0.5). gold may
    be a LIST of aliases (nq/popqa/triviaqa): matching ANY alias counts, via the
    same _best_over_golds the eval side scores with. Pure logic, no I/O; drives
    the whole rejection filter and the --demo check."""
    return (_best_over_golds(contains, pred, gold) == 1
            or _best_over_golds(f1, pred, gold) >= 0.5)


def parse_mix(spec: str) -> dict[str, float]:
    """Parse a difficulty-bucket curriculum spec like
    "nq=0.5,triviaqa=0.3,hotpot=0.2" into {source: ratio}. Pure function: sources
    must be known HF QA sources (agentic_qa._HF_QA) and unique; ratios must be
    positive and sum to 1 (the spec IS the curriculum, no silent renormalizing).
    Raises ValueError on anything malformed."""
    ratios: dict[str, float] = {}
    for part in spec.split(","):
        name, _, val = part.strip().partition("=")
        if not name or not val:
            raise ValueError(f"bad mix entry {part!r}: want source=ratio")
        if name not in _HF_QA:
            raise ValueError(f"unknown mix source {name!r}: choose from {sorted(_HF_QA)}")
        if name in ratios:
            raise ValueError(f"duplicate mix source {name!r}")
        try:
            ratio = float(val)
        except ValueError:
            raise ValueError(f"bad ratio {val!r} for mix source {name!r}") from None
        if ratio <= 0:
            raise ValueError(f"mix ratio for {name!r} must be positive, got {ratio}")
        ratios[name] = ratio
    total = sum(ratios.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"mix ratios must sum to 1, got {total}")
    return ratios


def interleave(sources: dict[str, list[dict]], ratios: dict[str, float],
               rng: random.Random) -> list[dict]:
    """Interleave questions from several sources by ratio (pure logic, no I/O):
    each step emits from the non-exhausted source whose emitted count lags its
    target share most (largest deficit; ties broken alphabetically), so EVERY
    PREFIX of the output respects the ratios. That prefix property is what lets
    --limit truncate without skewing the curriculum mix. Exhausted sources hand
    their share to the rest. rng shuffles each source's pool up front so a
    truncated run does not always replay the same head of a dataset. Every
    emitted question is tagged with its bucket (q["qa_source"])."""
    pools: dict[str, list[dict]] = {}
    for name, questions in sources.items():
        pool = [dict(q, qa_source=name) for q in questions]
        rng.shuffle(pool)
        pools[name] = pool
    out: list[dict] = []
    counts = {name: 0 for name in sources}
    while any(pools.values()):
        live = sorted(name for name, pool in pools.items() if pool)
        name = max(live, key=lambda n: ratios[n] * (len(out) + 1) - counts[n])
        out.append(pools[name].pop())
        counts[name] += 1
    return out


def _final_answer(rec: dict) -> str:
    """The teacher's final answer: last assistant message with content and no
    tool_calls. Empty string if the loop never produced one."""
    for m in reversed(rec.get("messages") or []):
        if m.get("role") == "assistant" and not m.get("tool_calls"):
            content = m.get("content") or ""
            if content.strip():
                return content
    return ""


def _select_gold(candidates: list[dict | None], gold: str | list[str]) -> dict | None:
    """Gold-aware best-of-N selection (pure logic, no I/O): from candidate
    trajectories keep the highest score_trajectory one whose FINAL answer matches
    the gold, dropping fluent-but-wrong rollouts. Returns None if none match.

    Gold is the GATE; score_trajectory only breaks ties among the gold-passing
    samples. That is why a wrong top-FORMAT rollout can never win over a correct
    lower-format one: the wrong rollout is filtered out before scoring matters."""
    best, best_score = None, float("-inf")
    for rec in candidates:
        if rec is None or rec.get("error"):
            continue
        if not gold_ok(_final_answer(rec), gold):
            continue
        s = score_trajectory(rec)
        if s > best_score:
            best, best_score = rec, s
    return best


def _process(q: dict, net: NetPool, tools: list, teacher: dict, mcp, samples: int) -> dict | None:
    """Run the teacher loop on one gold QA question with GOLD-AWARE best-of-N.
    Sample N trajectories, gold-verify each, and return the best gold-PASSING one
    tagged gold_verified/gold, else None (no sample reached the gold answer). N==1
    stays deterministic (temperature 0); N>1 samples at temperature>0 for diversity
    so the best-of-N has distinct candidates to choose from."""
    n = max(1, samples)
    temp = 0.0 if n == 1 else 0.8
    candidates = [_one_trajectory(q["question"], net, tools, teacher, mcp, temperature=temp)
                  for _ in range(n)]
    best = _select_gold(candidates, q["answer"])
    if best is None:
        return None
    best["gold_verified"] = True
    best["gold"] = q["answer"]  # str, or the full alias list for list-gold sources
    if "qa_source" in q:  # difficulty bucket tag from interleave (--mix runs)
        best["qa_source"] = q["qa_source"]
    if n > 1:
        best["n_samples"] = n
        best["score"] = score_trajectory(best)
    return best


def demo() -> None:
    """Pure-logic self-check for the gold-verification filter: keep a correct-answer
    trace, drop a wrong-answer one. No api/docker needed."""
    correct = {"messages": [
        {"role": "user", "content": "Who directed Titanic (1997)?"},
        {"role": "assistant", "tool_calls": [
            {"id": "1", "type": "function",
             "function": {"name": "web_search", "arguments": '{"query": "Titanic 1997 director"}'}}]},
        {"role": "tool", "tool_call_id": "1", "content": "Titanic was directed by James Cameron."},
        {"role": "assistant", "content": "The director was James Cameron."},
    ]}
    wrong = {"messages": [
        {"role": "user", "content": "Who directed Titanic (1997)?"},
        {"role": "assistant", "content": "It was directed by Steven Spielberg."},
    ]}
    gold = "James Cameron"
    assert gold_ok(_final_answer(correct), gold)
    assert not gold_ok(_final_answer(wrong), gold)
    # containment path (substring) and f1 path (partial token overlap) both accepted.
    assert gold_ok("The capital is Berlin.", "Berlin")
    assert gold_ok("Barack Hussein Obama", "Barack Obama")
    assert not gold_ok("Paris", "Berlin")
    # a trace with no final assistant answer yields "" and fails.
    assert not gold_ok(_final_answer({"messages": [{"role": "user", "content": "x"}]}), gold)

    # GOLD-AWARE best-of-N: the top-FORMAT sample is WRONG, a lower-format sample is
    # CORRECT. Format-only best-of-N would pick the wrong winner then drop it; the
    # gold gate keeps the correct sample instead.
    wrong_winner = {"messages": [
        {"role": "user", "content": "Who directed Titanic (1997)?"},
        {"role": "assistant", "tool_calls": [
            {"id": "1", "type": "function",
             "function": {"name": "web_search", "arguments": '{"query": "Titanic 1997 director"}'}}]},
        {"role": "tool", "tool_call_id": "1", "content": "A page about the 1997 film Titanic."},
        {"role": "assistant", "content": "It was directed by Steven Spielberg."},
    ]}
    right_lower = {"messages": [
        {"role": "user", "content": "Who directed Titanic (1997)?"},
        {"role": "assistant", "content": "The director was James Cameron."},
    ]}
    # wrong_winner scores HIGHER on format (tool call + result + answer) than the
    # bare correct answer, yet gold-aware selection returns the correct one.
    assert score_trajectory(wrong_winner) > score_trajectory(right_lower)
    assert _select_gold([wrong_winner, right_lower], gold) is right_lower
    # no gold-passing candidate -> None (dropped).
    assert _select_gold([wrong_winner], gold) is None
    # tie-break among gold-PASSING samples goes to the higher score_trajectory.
    right_higher = {"messages": [
        {"role": "user", "content": "Who directed Titanic (1997)?"},
        {"role": "assistant", "tool_calls": [
            {"id": "2", "type": "function",
             "function": {"name": "web_search", "arguments": '{"query": "Titanic 1997 director"}'}}]},
        {"role": "tool", "tool_call_id": "2", "content": "Titanic (1997) was directed by James Cameron."},
        {"role": "assistant", "content": "The director was James Cameron."},
    ]}
    assert score_trajectory(right_higher) > score_trajectory(right_lower)
    assert _select_gold([right_lower, right_higher], gold) is right_higher

    # LIST golds (nq/popqa/triviaqa aliases): matching ANY alias keeps the trace.
    assert gold_ok("The director was James Cameron.", ["J. Cameron", "James Cameron"])
    assert gold_ok("Sinclair Lewis", ["(Harry) Sinclair Lewis", "Sinclair Lewis"])
    assert not gold_ok("Steven Spielberg", ["James Cameron", "J. Cameron"])
    assert not gold_ok("anything", [])
    assert _select_gold([wrong_winner, right_lower], ["nope", "James Cameron"]) is right_lower

    # parse_mix: valid spec round-trips exactly; malformed specs raise ValueError.
    assert parse_mix("nq=0.5,triviaqa=0.3,hotpot=0.2") == {"nq": 0.5, "triviaqa": 0.3, "hotpot": 0.2}
    for bad in ("nq=0.5",              # does not sum to 1
                "nq=0.6,bogus=0.4",    # unknown source
                "nq=abc,hotpot=0.5",   # non-numeric ratio
                "nq=0.5,nq=0.5",       # duplicate source
                "nq=-1,hotpot=2",      # non-positive ratio
                "nq"):                 # no ratio at all
        try:
            parse_mix(bad)
            raise AssertionError(f"parse_mix accepted {bad!r}")
        except ValueError:
            pass

    # interleave: ratios hold exactly on a mock 100, on every period-10 prefix,
    # deterministically under a fixed seed.
    from collections import Counter
    mock = {s: [{"question": f"{s}-{i}", "answer": "x"} for i in range(60)]
            for s in ("nq", "triviaqa", "hotpot")}
    ratios = parse_mix("nq=0.5,triviaqa=0.3,hotpot=0.2")
    mixed = interleave(mock, ratios, random.Random(0))
    assert len(mixed) == 180  # nothing dropped
    assert Counter(q["qa_source"] for q in mixed[:100]) == {"nq": 50, "triviaqa": 30, "hotpot": 20}
    assert Counter(q["qa_source"] for q in mixed[:10]) == {"nq": 5, "triviaqa": 3, "hotpot": 2}
    assert interleave(mock, ratios, random.Random(0)) == mixed  # deterministic
    # an exhausted source hands its share to the rest instead of crashing.
    short = {"nq": mock["nq"][:1], "hotpot": mock["hotpot"][:4]}
    got = interleave(short, {"nq": 0.5, "hotpot": 0.5}, random.Random(0))
    assert len(got) == 5 and Counter(q["qa_source"] for q in got) == {"nq": 1, "hotpot": 4}
    print("gen_qa_traces gold-verify + gold-aware best-of-N + curriculum mix demo ok")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa-source", choices=[*sorted(_HF_QA), "local"], default="local",
                    help="single-hop band (PRIMARY): nq=nq_open, popqa=akariasai/PopQA "
                         "(gen-half of its seed-0 shard), triviaqa=trivia_qa rc.nocontext, "
                         "all with alias-list golds; multi-hop tail: hotpot, musique, 2wiki; "
                         "local: configs/qa_eval.jsonl")
    ap.add_argument("--mix", default=None,
                    help='difficulty-bucket curriculum: interleave sources by ratio, e.g. '
                         '"nq=0.5,triviaqa=0.3,hotpot=0.2" (single-hop primary, multi-hop '
                         'tail). Overrides --qa-source; --limit caps the TOTAL and every '
                         'prefix of the interleave respects the ratios.')
    ap.add_argument("--split", default="train",
                    help="HF split to seed traces FROM (all HF sources; popqa maps it onto "
                         "its seed-0 shard halves). MUST differ from the agentic_qa EVAL "
                         "split (validation), else eval questions leak into training "
                         "verbatim.")
    ap.add_argument("--limit", type=int, default=None, help="max questions to run")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--samples", type=int, default=1,
                    help="gold-aware best-of-N: sample each question N times, keep the "
                         "best gold-PASSING trace (ties broken by score_trajectory)")
    ap.add_argument("--mcp", action="store_true", help="add tools from configs/mcp_servers.json")
    ap.add_argument("--out", default=str(config.QA_TRACES))
    ap.add_argument("--demo", action="store_true", help="run pure-logic self-check and exit")
    args = ap.parse_args()

    if args.demo:
        demo()
        return

    # NO-OVERLAP INVARIANT (see module docstring): seeds must come from a split the
    # agentic_qa eval never scores on, or verified traces become verbatim eval
    # leakage in training. agentic_qa evaluates "validation" for every HF source
    # (popqa: the eval-half of its seed-0 shard); refuse it here, --mix included.
    if (args.mix or args.qa_source != "local") and args.split == "validation":
        raise SystemExit("--split validation is the agentic_qa EVAL split: seeding "
                         "traces from it leaks eval questions into training. Use a "
                         "different split (default: train).")

    teachers = config.teachers()
    if not teachers:
        raise SystemExit("no teacher configured: set GLM_API_KEY and/or GROK_API_KEY (see .env)")
    teachers = _healthy_teachers(teachers)
    if not teachers:
        raise SystemExit("no live teachers (check balance/keys)")

    if args.mcp:
        from .mcp import MCPHub
        hub_ctx = MCPHub(config.CONFIGS / "mcp_servers.json")
    else:
        hub_ctx = nullcontext(None)

    if args.mix:
        ratios = parse_mix(args.mix)
        # per-source load is capped at its share of --limit; the interleave's
        # prefix property makes the final truncation keep the curriculum mix.
        per_source = {s: _load_questions(s, math.ceil(args.limit * r) if args.limit else None,
                                         split=args.split)
                      for s, r in ratios.items()}
        questions = interleave(per_source, ratios, random.Random(0))
        if args.limit:
            questions = questions[:args.limit]
    else:
        questions = _load_questions(args.qa_source, args.limit, split=args.split)
    label = args.mix or args.qa_source
    kept = 0
    with hub_ctx as hub, NetPool() as net, open(args.out, "w", encoding="utf-8") as out:
        tools = TOOLS + (hub.openai_tools() if hub else [])
        names = ",".join(t["name"] for t in teachers)
        print(f"{len(questions)} QA ({label}), {args.workers} workers, {len(tools)} tools, "
              f"samples={args.samples}, teachers=[{names}] -> {args.out}")
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            # round-robin teachers across questions for a balanced multi-teacher mix
            futs = [ex.submit(_process, q, net, tools, teachers[i % len(teachers)], hub, args.samples)
                    for i, q in enumerate(questions)]
            for fut in tqdm(as_completed(futs), total=len(futs)):
                rec = fut.result()
                if rec is None:
                    continue
                with _write_lock:
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out.flush()
                kept += 1
    print(f"kept {kept}/{len(questions)} gold-verified traces -> {args.out}")


if __name__ == "__main__":
    main()
