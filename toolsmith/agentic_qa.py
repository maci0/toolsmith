"""Flagship benchmark: agentic info-gathering QA.

Directly measures the project thesis - "make up for missing knowledge by
retrieving." The student runs a full tool loop (web_search/web_fetch/rag) per
question; we score the final answer against gold with normalized EM + token-F1
(SQuAD-style), optionally a GLM semantic judge for phrasing-tolerant grading.

Datasets: a local jsonl of {"question","answer"} (configs/qa_eval.jsonl, provided
starter) or any --source from _HF_QA (--hf/--nq stay as shorthands for
hotpot/nq). The 0.8B is capacity-floored on multi-hop (HotpotQA F1~0), so the
SINGLE-HOP band (simpleqa, nq, popqa, triviaqa) is the primary eval where
retrieval-lift is claimable; multi-hop sets (hotpot, musique, 2wiki) stay as the
hard tail. simpleqa (google/simpleqa-verified, 1k long-tail factoids designed to
fail closed-book) is the HEADLINE lift set: peers publish the same
with-search number (Lucy-1.7B 78.3, Jan-nano-4B ~80). The nq/popqa/triviaqa
golds are LISTS of aliases, scored as the best metric value over any alias
(_best_over_golds); simpleqa golds are single strings.

Split discipline vs gen_qa_traces (which seeds training traces): gen reads TRAIN,
eval reads VALIDATION, per source: nq gen=train/eval=validation; triviaqa
(rc.nocontext) gen=train/eval=validation; hotpot/musique/2wiki
gen=train/eval=validation; popqa ships ONLY a test split, so _load_questions
shards it deterministically (seed-0 shuffle, gen-half vs eval-half; see the
POPQA SHARD INVARIANT comment). simpleqa is EVAL-ONLY: no train split exists and
there is nothing to shard, so _load_questions refuses every non-validation
split; trace generation must NEVER seed from it.

  python -m toolsmith.agentic_qa --model outputs/sft
  python -m toolsmith.agentic_qa --model outputs/sft --hf --limit 200 --judge
  python -m toolsmith.agentic_qa --model outputs/sft --nq --limit 200
  python -m toolsmith.agentic_qa --model outputs/sft --source simpleqa
  python -m toolsmith.agentic_qa --model outputs/sft --source popqa --limit 200
  python -m toolsmith.agentic_qa --model outputs/sft --source triviaqa --limit 200
  python -m toolsmith.agentic_qa --demo
"""
from __future__ import annotations

import argparse
import json
import re
import string

from . import config
from .sandbox import NetPool

_ARTICLES = {"a", "an", "the"}


def _norm(s: str) -> list[str]:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    return [w for w in s.split() if w not in _ARTICLES]


def em(pred: str, gold: str) -> int:
    return int(_norm(pred) == _norm(gold))


def f1(pred: str, gold: str) -> float:
    p, g = _norm(pred), _norm(gold)
    if not p or not g:
        return float(p == g)
    common = {}
    for w in p:
        if w in g:
            common[w] = min(p.count(w), g.count(w))
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    prec, rec = overlap / len(p), overlap / len(g)
    return 2 * prec * rec / (prec + rec)


def contains(pred: str, gold: str) -> int:
    """Loose hit: the gold answer's tokens appear as a contiguous run of WORDS in
    the prediction. Word-level, not substring: gold "no" must not match inside
    "known", else short/yes-no golds verify wrong answers."""
    g, p = _norm(gold), _norm(pred)
    if not g:
        return 0
    return int(any(p[i:i + len(g)] == g for i in range(len(p) - len(g) + 1)))


# HF QA sources: source -> (dataset path, config name). Single-hop band
# (simpleqa, nq, popqa, triviaqa): nq/popqa/triviaqa golds are LISTS of aliases,
# scored via _best_over_golds; simpleqa golds are strings. Multi-hop tail
# (hotpot, musique, 2wiki): golds are strings. Per-source gold location differs
# (_gold_of). "local" reads a jsonl instead. simpleqa is EVAL-ONLY (no train
# split exists; _load_questions refuses non-validation splits).
_HF_QA = {
    "hotpot": ("hotpotqa/hotpot_qa", "distractor"),
    "musique": ("dgslibisey/MuSiQue", None),
    "2wiki": ("xanhho/2WikiMultihopQA", None),
    "nq": ("google-research-datasets/nq_open", None),
    "popqa": ("akariasai/PopQA", None),
    "triviaqa": ("mandarjoshi/trivia_qa", "rc.nocontext"),
    "simpleqa": ("google/simpleqa-verified", None),
}


def _question_of(source: str, row: dict) -> str | None:
    """Defensive question extraction: simpleqa-verified names the column
    "problem" (some mirrors keep "question"); every other source uses
    "question". Non-string/empty -> None so the caller skips the drifted row."""
    if source == "simpleqa":
        q = row.get("problem") or row.get("question")
    else:
        q = row.get("question")
    return q if isinstance(q, str) and q else None


def _gold_of(source: str, row: dict) -> str | list[str] | None:
    """Per-source gold extraction with a defensive schema: a str or a non-empty
    list of non-empty alias strings, else None so the caller skips the drifted
    row. popqa encodes its aliases as a JSON string in possible_answers; triviaqa
    (rc.nocontext) nests them in answer.aliases; everything else exposes answer
    directly (nq_open: already a list)."""
    if source == "popqa":
        raw = row.get("possible_answers")
        try:
            gold = json.loads(raw) if isinstance(raw, str) else None
        except json.JSONDecodeError:
            return None
    elif source == "triviaqa":
        ans = row.get("answer")
        gold = ans.get("aliases") if isinstance(ans, dict) else None
    else:
        gold = row.get("answer")
    if isinstance(gold, str) and gold:
        return gold
    if isinstance(gold, list) and gold and all(isinstance(g, str) and g for g in gold):
        return gold
    return None


def _load_questions(source: str, limit: int | None, qa_file: str | None = None,
                    split: str = "validation") -> list[dict]:
    """Load {question, answer} rows from `source` ("local" or a _HF_QA key).
    HF sources are split-aware: EVAL keeps the default "validation" split; TRACE
    GENERATION (gen_qa_traces) MUST pass a different split (e.g. "train") so the
    questions it seeds traces from never overlap the questions eval scores on.
    Sharing a split leaks verbatim eval questions into training the moment those
    traces reach the dataset. Rows whose question/gold drifted from the expected
    schema are skipped (fewer rows, not a crash)."""
    if source != "local":
        from datasets import load_dataset

        path, name = _HF_QA[source]
        kwargs = {"trust_remote_code": True} if source == "hotpot" else {}
        if source == "simpleqa":
            # SIMPLEQA IS EVAL-ONLY: google/simpleqa-verified ships a single
            # ~1k-row eval split and NO train split, so there is nothing to
            # shard off for trace generation; seeding gen from it would replay
            # eval questions into training verbatim. Refuse every
            # non-validation split so gen_qa_traces can never use it.
            if split != "validation":
                raise ValueError("simpleqa is EVAL-ONLY (no train split exists); "
                                 "trace generation must never seed from it")
            dd = load_dataset(path, name)
            splits = list(dd)
            actual = splits[0] if len(splits) == 1 else next(
                (s for s in ("eval", "test", "validation") if s in dd), None)
            if actual is None:
                raise ValueError(f"simpleqa-verified split names drifted: {sorted(dd)}")
            ds = dd[actual]
        elif source == "popqa":
            # POPQA SHARD INVARIANT: akariasai/PopQA ships ONLY a "test" split,
            # so gen and eval would collide on the same questions. Shard it with
            # a FIXED seed-0 shuffle: logical "train" = first half (gen_qa_traces
            # seeds), logical "validation" = second half (eval). Both callers go
            # through this function, so the halves stay disjoint as long as the
            # seed and the halving rule stay fixed. Do not change either.
            if split not in ("train", "validation"):
                raise ValueError(f"popqa has logical splits train/validation only, got {split!r}")
            ds = load_dataset(path, name, split="test").shuffle(seed=0)
            half = len(ds) // 2
            ds = ds.select(range(half) if split == "train" else range(half, len(ds)))
        else:
            ds = load_dataset(path, name, split=split, **kwargs)
        rows = []
        for r in ds:
            q = _question_of(source, r)
            gold = _gold_of(source, r)
            if q is not None and gold is not None:
                row = {"question": q, "answer": gold}
                if source == "popqa" and isinstance(r.get("s_pop"), (int, float)):
                    # Subject popularity, preserved so a popularity-stratified
                    # lift curve can be computed later; run() ignores it.
                    row["pop"] = r["s_pop"]
                rows.append(row)
                if limit and len(rows) >= limit:
                    break
        return rows
    qs = []
    path = qa_file or (config.CONFIGS / "qa_eval.jsonl")
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                qs.append(json.loads(line))
    return qs[:limit] if limit else qs


def _best_over_golds(metric, pred: str, gold: str | list[str]) -> float:
    """Score pred with `metric` against a str gold or a LIST of gold aliases
    (nq_open): the max over aliases, so matching ANY alias counts. An empty
    alias list scores 0."""
    golds = gold if isinstance(gold, list) else [gold]
    return max((metric(pred, g) for g in golds), default=0.0)


def _judge(question: str, gold: str, pred: str) -> int:
    """Optional GLM semantic judge for phrasing-tolerant correctness."""
    from openai import OpenAI

    client = OpenAI(api_key=config.GLM_API_KEY, base_url=config.GLM_BASE_URL)
    r = client.chat.completions.create(
        model=config.GLM_MODEL,
        messages=[{"role": "user", "content":
                   f"Question: {question}\nGold: {gold}\nAnswer: {pred}\n"
                   "Is the answer correct? Reply only YES or NO."}],
        temperature=0,
    )
    return int("yes" in r.choices[0].message.content.strip().lower())


def run(model_dir: str, use_hf=False, limit=None, judge=False, closed_book=False,
        qa_file=None, curate_memory=False, nq=False, source=None,
        self_consistent: int = 0) -> dict:
    """Score info-gathering. closed_book=True answers with NO tools (baseline);
    the tool-augmented minus closed-book gap is the retrieval-lift north-star.

    curate_memory defaults to False so the benchmark reproduces the raw-append
    baseline pipeline: working-memory curation (dedupe + top-k drop + message
    rewrite) is a deliberate opt-in (--curate), not silently on, so A/B numbers
    isolate model changes from a retrieval-pipeline change.

    self_consistent>0 replaces the single tool-augmented rollout with N sampled
    rollouts majority-voted via AgentRunner.run_self_consistent (test-time
    compute, no training). Ignored under closed_book (baseline stays single, no
    tools). Default 0 keeps the single-rollout behavior byte-identical."""
    from .serve import AgentRunner  # local import: needs torch

    if sum(map(bool, (use_hf, nq, source))) > 1:
        raise SystemExit("--hf, --nq and --source are mutually exclusive QA sources")
    source = source or ("nq" if nq else "hotpot" if use_hf else "local")
    questions = _load_questions(source, limit, qa_file)
    runner = AgentRunner(model_dir)
    tot = dict(em=0.0, f1=0.0, contains=0.0, judge=0.0)
    with NetPool() as net:
        for q in questions:
            if closed_book:
                ans = runner.closed_book(q["question"])
            elif self_consistent > 0:
                ans = runner.run_self_consistent(
                    q["question"], net, n=self_consistent,
                    curate_memory=curate_memory)["answer"]
            else:
                ans = runner.run(q["question"], net, curate_memory=curate_memory)["answer"]
            gold = q["answer"]
            tot["em"] += _best_over_golds(em, ans, gold)
            tot["f1"] += _best_over_golds(f1, ans, gold)
            tot["contains"] += _best_over_golds(contains, ans, gold)
            if judge:
                gold_s = " | ".join(gold) if isinstance(gold, list) else gold
                tot["judge"] += _judge(q["question"], gold_s, ans)
    n = max(len(questions), 1)
    metrics = {k: round(v / n, 4) for k, v in tot.items()}
    metrics["n"] = len(questions)
    metrics["mode"] = "closed_book" if closed_book else "tool_augmented"
    print(f"[{model_dir}] {metrics}")
    return metrics


def demo() -> None:
    assert em("Paris", "paris") == 1
    assert em("Paris, France", "Paris") == 0
    assert f1("Barack Obama", "Obama") > 0
    assert contains("The answer is Berlin.", "Berlin") == 1
    assert f1("", "") == 1.0
    # _best_over_golds: max over aliases (nq_open list golds), str gold unchanged.
    assert _best_over_golds(em, "Paris", ["London", "paris"]) == 1
    assert _best_over_golds(em, "Paris", "paris") == 1
    assert _best_over_golds(contains, "It is Berlin.", ["Munich", "Berlin"]) == 1
    both = _best_over_golds(f1, "Barack Obama", ["Obama", "Barack Hussein Obama"])
    assert both == max(f1("Barack Obama", "Obama"), f1("Barack Obama", "Barack Hussein Obama"))
    assert _best_over_golds(em, "anything", []) == 0.0
    # eval loader map covers the single-hop band (primary) and multi-hop tail.
    for key in ("simpleqa", "nq", "popqa", "triviaqa", "hotpot", "musique", "2wiki"):
        assert key in _HF_QA, key
    # simpleqa-verified: question lives in "problem" ("question" as mirror
    # fallback), gold is a plain string via the default _gold_of branch.
    assert _question_of("simpleqa", {"problem": "Who won X?"}) == "Who won X?"
    assert _question_of("simpleqa", {"question": "Who won X?"}) == "Who won X?"
    assert _question_of("simpleqa", {"problem": ""}) is None
    assert _question_of("nq", {"problem": "wrong column for nq"}) is None
    assert _question_of("nq", {"question": "ok"}) == "ok"
    assert _gold_of("simpleqa", {"answer": "Marie Curie"}) == "Marie Curie"
    assert _gold_of("simpleqa", {}) is None
    # EVAL-ONLY guard: seeding traces from simpleqa must fail loudly (the
    # refusal fires before any dataset download).
    try:
        _load_questions("simpleqa", 1, split="train")
        raise AssertionError("simpleqa train split must be refused (EVAL-ONLY)")
    except ValueError:
        pass
    # _gold_of: popqa JSON-string aliases, triviaqa answer.aliases, drift -> None.
    assert _gold_of("popqa", {"possible_answers": '["politician", "pol"]'}) == ["politician", "pol"]
    assert _gold_of("popqa", {"possible_answers": "not json"}) is None
    assert _gold_of("popqa", {"possible_answers": "[]"}) is None
    assert _gold_of("triviaqa", {"answer": {"aliases": ["Sinclair Lewis"], "value": "Sinclair Lewis"}}) == ["Sinclair Lewis"]
    assert _gold_of("triviaqa", {"answer": "flat string, drifted schema"}) is None
    assert _gold_of("nq", {"answer": ["9 June 1873", "June 9, 1873"]}) == ["9 June 1873", "June 9, 1873"]
    assert _gold_of("hotpot", {"answer": "yes"}) == "yes"
    assert _gold_of("hotpot", {"answer": ["ok", ""]}) is None  # empty alias = drift
    assert _gold_of("hotpot", {}) is None
    print("agentic_qa demo ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(config.OUTPUTS / "sft"))
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--nq", action="store_true",
                    help="eval on nq_open validation (single-hop; gold is a list of "
                         "aliases, scored best-over-golds)")
    ap.add_argument("--source", choices=sorted(_HF_QA), default=None,
                    help="eval on any HF QA source (validation split; popqa: the "
                         "eval-half of its seed-0 shard; simpleqa: the EVAL-ONLY "
                         "google/simpleqa-verified 1k set, the headline "
                         "retrieval-lift benchmark). Single-hop band "
                         "(simpleqa/nq/popqa/triviaqa) is where retrieval-lift is "
                         "measured; alias-list golds score best-over-golds.")
    ap.add_argument("--qa-file", default=None, help="jsonl of {question,answer}; default configs/qa_eval.jsonl")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--curate", action="store_true",
                    help="enable working-memory curation during eval (default off: "
                         "reproduces the raw-append baseline pipeline)")
    ap.add_argument("--closed-book", action="store_true",
                    help="answer with NO tools (the baseline side of retrieval-lift)")
    ap.add_argument("--self-consistent", type=int, default=0, metavar="N",
                    help="sample N tool-loop rollouts per question and majority-vote "
                         "the answer (test-time compute, no training; 0 = single rollout)")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.demo:
        demo()
    else:
        run(a.model, a.hf, a.limit, a.judge, closed_book=a.closed_book,
            qa_file=a.qa_file, curate_memory=a.curate, nq=a.nq, source=a.source,
            self_consistent=a.self_consistent)
