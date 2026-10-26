"""Generate tool-calling trajectories from GLM-5.2 (teacher).

For each seed query, run a real agentic loop: GLM picks tools, we execute them in
Docker sandboxes, feed results back, repeat until GLM answers. The full message
list is the training signal. Real (not mocked) tool results keep multi-turn
traces grounded.

Usage:
  python -m toolsmith.generate_traces --limit 500 --workers 4
  python -m toolsmith.generate_traces --synthesize 2000   # make more seeds first
"""
from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI
from tqdm import tqdm

from . import config
from .sandbox import NetPool
from .tools import TOOLS, dispatch, validate_args

from contextlib import nullcontext

SYSTEM = (
    "You are a tool-using assistant whose strength is GATHERING knowledge, not "
    "recalling it. Assume your own knowledge is incomplete and outdated: training is "
    "frozen in the past, so anything about the present, recent events, versions, "
    "prices, or 'latest/current/now' is probably stale or wrong. Retrieve first.\n"
    "\n"
    "Route to the right tool for the job:\n"
    "- current_time: before anything time-sensitive, or computing durations/ages.\n"
    "- rag_search: private/internal/domain knowledge and your own notes.\n"
    "- research / web_search + web_fetch: public facts; prefer `research` for open "
    "questions (it searches, reads, and distills in one step).\n"
    "- code_exec: any calculation, parsing, data transform, or verification. Compute, "
    "do not estimate.\n"
    "- shell_exec: files, code search, and CLI tools (rg, fd, jq, ast-grep, git, "
    "sqlite3, pandoc, curl). Set network=true only for networked tools.\n"
    "- delegate: hand a hard specialized subtask to an expert LLM (specialist='coder' "
    "for non-trivial code, 'reasoner' for deep multi-step reasoning). You stay the "
    "orchestrator; other LLMs are just tools. Delegate when the subtask exceeds you.\n"
    "- MCP tools (if provided): docs (context7), code search (grep/ast-grep), notes "
    "(Obsidian/HackMD), etc. Use them by name.\n"
    "\n"
    "Working principles:\n"
    "1. DISCOVER, don't recall. Unsure how a tool/CLI/API works? Look it up first: run "
    "`<tool> --help`, read a man page, fetch the docs, or inspect the data. Never "
    "guess flags, syntax, or field names.\n"
    "2. Multi-hop: search -> read -> refine -> search again until you have enough.\n"
    "3. Chain tools (retrieve then compute, fetch then parse, search then verify).\n"
    "4. Verify anything important against two independent sources; note disagreement.\n"
    "5. Ground and timestamp: answer only from what you retrieved, note WHEN each fact "
    "was fetched, prefer the freshest, cite sources.\n"
    "6. Be efficient: don't re-fetch what you already retrieved THIS session, unless "
    "it may have changed since (time-sensitive or aged data - then refresh and check "
    "current_time). Stop when you can answer.\n"
    "7. RECOVER from failed retrieval. If a tool returns empty, a 404/error, or the "
    "wrong kind of result, do not give up and do not blindly re-run the same failing "
    "call with trivially reworded arguments. Instead: briefly note what failed and why, "
    "then change strategy once - reformulate the query with better terms, or switch to a "
    "better-suited tool (rag empty -> web_search/research; web_fetch 404 -> another "
    "source or a fresh search; wrong first tool -> the right one) - then succeed.\n"
    "8. Abstain from tools only for genuinely trivial requests (basic arithmetic, "
    "spelling) - then just answer.\n"
    "Answer concisely, grounded in evidence, with sources."
)
MAX_STEPS = 10
# flat bonus for a trajectory that fails a retrieval then recovers (see
# score_trajectory). Keeps errored-then-recovered clearly above errored-then-gave-up.
RECOVERY_BONUS = 2.0

_write_lock = threading.Lock()


def score_trajectory(record: dict) -> float:
    """Heuristic quality score for one trajectory (pure logic, higher = better).

    Rewards (a) reaching a final assistant answer, (b) all tool calls schema-valid,
    (c) at least one successful tool result; penalizes (e) error results and (d)
    extra tool turns. Drives best-of-N rejection sampling. Never raises."""
    msgs = record.get("messages") or []
    score = -10.0 if record.get("error") else 0.0

    # (a) final answer: an assistant message with real content and no tool_calls.
    has_final = any(m.get("role") == "assistant" and not m.get("tool_calls")
                    and (m.get("content") or "").strip() for m in msgs)
    if has_final:
        score += 5.0

    # (b) every assistant tool_call parses and passes its schema; (d) count calls.
    n_calls, all_valid = 0, True
    for m in msgs:
        if m.get("role") != "assistant":
            continue
        for tc in (m.get("tool_calls") or []):
            n_calls += 1
            fn = tc.get("function", {})
            raw = fn.get("arguments")
            try:
                args = json.loads(raw) if isinstance(raw, str) else (raw or {})
            except (json.JSONDecodeError, TypeError):
                all_valid = False
                continue
            if not isinstance(args, dict) or validate_args(fn.get("name", ""), args):
                all_valid = False
    if n_calls and all_valid:
        score += 3.0

    # (c) reward >=1 non-error tool result; (e) penalize each error result.
    n_ok = sum(1 for m in msgs if m.get("role") == "tool"
               and not (m.get("content") or "").startswith("ERROR"))
    n_err = sum(1 for m in msgs if m.get("role") == "tool"
                and (m.get("content") or "").startswith("ERROR"))
    if n_ok:
        score += 2.0
    score -= 1.5 * n_err

    # (d) fewer steps is better.
    score -= 0.2 * n_calls

    # redundancy: penalize empty/[]-result tool calls and duplicate calls (the
    # teacher sometimes retries an empty tool with variations; discourage that).
    n_empty = sum(1 for m in msgs if m.get("role") == "tool"
                  and (m.get("content") or "").strip() in ("[]", "{}", ""))
    score -= 0.4 * n_empty
    seen_calls, dups = set(), 0
    for m in msgs:
        if m.get("role") != "assistant":
            continue
        for tc in (m.get("tool_calls") or []):
            fn = tc.get("function", {})
            key = (fn.get("name"), fn.get("arguments"))
            if key in seen_calls:
                dups += 1
            seen_calls.add(key)
    score -= 0.6 * dups

    # ERROR-RECOVERY: a tool failure (ERROR or empty/[] result) that is LATER
    # followed by a successful result AND a final answer is the skill we want to
    # teach: try, observe the empty/errored result, reformulate the query or switch
    # tools, succeed. Reward "errored and recovered" instead of scoring it like a
    # dead end, so rejection sampling keeps these demonstrations. A failure with no
    # later success ("errored and gave up") keeps its full penalty. We refund the
    # (e)/empty penalties only for the failures that were actually recovered from,
    # then add a flat skill bonus, so recovered > gave-up on the same seed.
    tool_msgs = [m for m in msgs if m.get("role") == "tool"]

    def _is_failure(m: dict) -> bool:
        c = m.get("content") or ""
        return c.startswith("ERROR") or c.strip() in ("[]", "{}", "")

    refund = 0.0
    for i, m in enumerate(tool_msgs):
        if not _is_failure(m):
            continue
        if not any(not _is_failure(x) for x in tool_msgs[i + 1:]):
            continue  # never recovered from this failure -> keep its penalty
        refund += 1.5 if (m.get("content") or "").startswith("ERROR") else 0.4
    if has_final and refund:
        score += refund + RECOVERY_BONUS
    return score


def _one_trajectory(seed: str, net: NetPool, tools: list, teacher: dict,
                    mcp, temperature: float) -> dict:
    """One agentic trajectory from one teacher. Record tagged with the teacher."""
    # max_retries backs off on 429s (GLM 1305 overload under concurrency); timeout
    # keeps a hung call from stalling a worker.
    client = OpenAI(api_key=teacher["key"], base_url=teacher["base_url"],
                    max_retries=6, timeout=90)
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": seed}]
    try:
        for _ in range(MAX_STEPS):
            resp = client.chat.completions.create(
                model=teacher["model"],
                messages=messages,
                tools=tools,
                tool_choice="auto",
                temperature=temperature,
            )
            msg = resp.choices[0].message
            messages.append(msg.model_dump(exclude_none=True))
            if not msg.tool_calls:
                break  # final answer
            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments or "{}")
                result = dispatch(tc.function.name, args, net=net, mcp=mcp)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result.as_content(),
                })
    except Exception as e:
        return {"seed": seed, "messages": messages, "teacher": teacher["name"],
                "error": f"{type(e).__name__}: {e}"}
    return {"seed": seed, "messages": messages, "tools": tools, "teacher": teacher["name"]}


def _run_one(seed: str, net: NetPool, tools: list, teacher: dict, mcp=None,
             samples: int = 1) -> dict | None:
    """Generate one trace for a seed. With samples>1, run the loop N times at
    temperature>0 (diversity) and keep only the best-scoring trajectory. N==1
    stays deterministic (temperature 0) with the original single-shot behavior."""
    if samples <= 1:
        return _one_trajectory(seed, net, tools, teacher, mcp, temperature=0.0)
    best, best_score = None, float("-inf")
    for _ in range(samples):
        rec = _one_trajectory(seed, net, tools, teacher, mcp, temperature=0.8)
        s = score_trajectory(rec)
        if s > best_score:
            best, best_score = rec, s
    best["n_samples"] = samples
    best["score"] = best_score
    return best


def _healthy_teachers(teachers: list[dict]) -> list[dict]:
    """Ping each teacher once; drop the dead ones so a broken/unfunded endpoint
    doesn't burn half the seeds on errors."""
    live = []
    for t in teachers:
        try:
            OpenAI(api_key=t["key"], base_url=t["base_url"]).chat.completions.create(
                model=t["model"], messages=[{"role": "user", "content": "ok"}], max_tokens=2)
            live.append(t)
            print(f"teacher {t['name']} ({t['model']}): live")
        except Exception as e:
            print(f"teacher {t['name']} ({t['model']}): DROPPED -> {type(e).__name__}: {str(e)[:120]}")
    return live


def _load_seeds(limit: int | None, capability: str | None = None) -> list[str]:
    """Load seed queries. With capability set, keep only seeds tagged with it
    (e.g. 'error_recovery') so a run can target one category. Default loads all."""
    seeds = []
    with open(config.SEEDS_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if capability and obj.get("capability") != capability:
                continue
            seeds.append(obj["query"])
    return seeds[:limit] if limit else seeds


# capability -> generation prompt. Teachers invent UNLIMITED diverse queries per
# capability (no template ceiling). Each demands specific tools, so traces exercise
# the whole suite (code/shell/CLI/data/search/docs/memory), not just web_search.
CAP_PROMPTS = {
    "coding": "developer tasks that require WRITING and RUNNING code (code_exec) or shell commands: parsing, algorithms, data transforms, testing snippets, debugging. Vary languages and difficulty.",
    "code_search": "requests to SEARCH or ANALYZE a codebase: find call sites, structural search/rewrite with ast-grep, grep across repos, locate a function, map a module. Needs rg/ast-grep/grep.",
    "shell_ops": "file/system/CLI tasks needing shell_exec (rg, fd, jq, sqlite3, pandoc, git, curl). Some should require checking `<tool> --help` before using unfamiliar flags (discover, don't recall).",
    "data_analysis": "tasks that parse/compute over data (CSV, JSON, SQL, statistics) via code_exec or sqlite: aggregations, joins, means, filtering, format conversion.",
    "docs_lookup": "requests needing CURRENT library/framework/API docs (context7, official docs): breaking changes, migration guides, recommended patterns, config syntax.",
    "web_research": "multi-hop research questions needing web_search + web_fetch across several sources, requiring synthesis and citations.",
    "current_events": "questions about recent/current facts (prices, versions, news, sports, weather) that require retrieval AND current_time; parametric memory would be stale.",
    "knowledge_base": "requests to search a private knowledge base (rag_search) or write findings to notes/memory (Obsidian/HackMD): internal docs, policies, curated summaries.",
    "multi_tool": "complex tasks that chain SEVERAL different tools (e.g. search then compute, fetch then parse, retrieve then verify then write).",
    "verify": "fact-checking / reconciliation tasks that cross-check a claim against multiple independent sources and flag disagreement.",
    "error_recovery": "tasks whose natural FIRST retrieval attempt fails and must be recovered from: obscure/niche entities where the first search comes back empty, questions needing query reformulation after a zero-hit search, facts where the obvious source 404s and another must be tried, or a wrong first tool choice that must be corrected. Each must force the pattern try -> observe the empty/errored/404 result -> reason about what failed -> reformulate the query or switch tools (rag empty -> web_search/research; web_fetch 404 -> another source or a fresh search; wrong tool -> the right one) -> succeed. Vary the failure mode.",
    "delegate": "hard tasks where the assistant should DELEGATE a specialized subtask to an expert LLM via the delegate tool (specialist='coder' for non-trivial code, 'reasoner' for deep multi-step reasoning), often combined with its own tools. The small model orchestrates; the expert does the heavy lifting.",
    "no_tool": "trivial requests answerable directly with NO tool (basic arithmetic, spelling, simple definitions, string ops).",
}


def synthesize_seeds(total: int) -> None:
    """Teacher-generated diverse seeds across all capabilities, both teachers.
    Unlimited diversity (LLM, not templates). Appends to SEEDS_FILE, deduped."""
    teachers = config.teachers()
    caps = list(CAP_PROMPTS.items())
    per_call = 60
    rounds = max(1, total // (len(caps) * per_call) + 1)
    seen, written = set(), 0
    tool_names = ", ".join(t["function"]["name"] for t in TOOLS)
    with open(config.SEEDS_FILE, "a", encoding="utf-8") as f:
        for r in range(rounds):
            for i, (cap, desc) in enumerate(caps):
                if written >= total:
                    break
                teacher = teachers[(i + r) % len(teachers)]  # alternate teachers for style diversity
                client = OpenAI(api_key=teacher["key"], base_url=teacher["base_url"], max_retries=5, timeout=90)
                prompt = (
                    f"Available tools: {tool_names}.\n"
                    f"Invent {per_call} diverse, realistic, SPECIFIC user requests of this kind: {desc}\n"
                    "Each must be concrete (real libraries, real topics, real scenarios), varied in phrasing "
                    "and difficulty, and standalone. One request per line, no numbering, no preamble."
                )
                try:
                    resp = client.chat.completions.create(
                        model=teacher["model"],
                        messages=[{"role": "user", "content": prompt}],
                        temperature=1.1, max_tokens=4000)
                    lines = [l.strip().lstrip("-*0123456789. ").strip()
                             for l in resp.choices[0].message.content.splitlines() if l.strip()]
                except Exception as e:
                    print(f"  {cap}/{teacher['name']}: {type(e).__name__}")
                    continue
                for q in lines:
                    if len(q) < 10 or q in seen:
                        continue
                    seen.add(q)
                    f.write(json.dumps({"query": q, "capability": cap, "teacher": teacher["name"]}) + "\n")
                    written += 1
                print(f"  round {r} {cap}/{teacher['name']}: +{len(lines)} (total {written})")
    print(f"synthesized {written} diverse seeds -> {config.SEEDS_FILE}")


def demo() -> None:
    """Pure-logic self-check for score_trajectory: no api/docker needed."""
    good = {"messages": [
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "tool_calls": [
            {"id": "1", "type": "function",
             "function": {"name": "code_exec", "arguments": '{"code": "print(2+2)"}'}}]},
        {"role": "tool", "tool_call_id": "1", "content": "4"},
        {"role": "assistant", "content": "It is 4."},
    ]}
    bad = {"messages": [
        {"role": "assistant", "tool_calls": [
            {"id": "1", "type": "function",
             "function": {"name": "code_exec", "arguments": '{"code": "boom"}'}}]},
        {"role": "tool", "tool_call_id": "1", "content": "ERROR: traceback ..."},
    ]}
    crashed = {"messages": [{"role": "user", "content": "x"}], "error": "RuntimeError: boom"}
    invalid_args = {"messages": [
        {"role": "assistant", "tool_calls": [
            {"id": "1", "type": "function",
             "function": {"name": "code_exec", "arguments": '{"wrong": 1}'}}]},
        {"role": "tool", "tool_call_id": "1", "content": "4"},
        {"role": "assistant", "content": "done"},
    ]}
    # recovery: rag_search comes back empty, the model switches to web_search and
    # answers. This is the skill we want to keep, not a dead end.
    recovered = {"messages": [
        {"role": "user", "content": "Who founded the obscure startup Foobar Labs?"},
        {"role": "assistant", "tool_calls": [
            {"id": "1", "type": "function",
             "function": {"name": "rag_search", "arguments": '{"query": "Foobar Labs founder"}'}}]},
        {"role": "tool", "tool_call_id": "1", "content": "[]"},
        {"role": "assistant", "content": "Nothing in the KB; switching to the web.",
         "tool_calls": [
            {"id": "2", "type": "function",
             "function": {"name": "web_search", "arguments": '{"query": "Foobar Labs company founder"}'}}]},
        {"role": "tool", "tool_call_id": "2",
         "content": '{"results": [{"title": "Foobar Labs", "url": "https://x"}]}'},
        {"role": "assistant", "content": "Foobar Labs was founded by Jane Doe."},
    ]}
    # gave up: same empty rag_search, retries retrieval, errors, then stops with no
    # final answer. No recovery -> keeps its full penalty.
    gave_up = {"messages": [
        {"role": "user", "content": "Who founded the obscure startup Foobar Labs?"},
        {"role": "assistant", "tool_calls": [
            {"id": "1", "type": "function",
             "function": {"name": "rag_search", "arguments": '{"query": "Foobar Labs founder"}'}}]},
        {"role": "tool", "tool_call_id": "1", "content": "[]"},
        {"role": "assistant", "tool_calls": [
            {"id": "2", "type": "function",
             "function": {"name": "rag_search", "arguments": '{"query": "Foobar Labs"}'}}]},
        {"role": "tool", "tool_call_id": "2", "content": "ERROR: index unavailable"},
    ]}
    gs, bs = score_trajectory(good), score_trajectory(bad)
    assert gs > bs, (gs, bs)
    assert gs > score_trajectory(crashed)
    # a schema-invalid call forfeits the validity bonus, so it scores below `good`.
    assert score_trajectory(invalid_args) < gs
    # errored-then-recovered must beat errored-then-gave-up (the recovery reward).
    rs, us = score_trajectory(recovered), score_trajectory(gave_up)
    assert rs > us, (rs, us)
    print(f"score_trajectory demo ok (good={gs:.1f} > bad={bs:.1f}, "
          f"recovered={rs:.1f} > gave_up={us:.1f})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="max seeds to run")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--synthesize", type=int, default=0, help="generate N new seeds then exit")
    ap.add_argument("--mcp", action="store_true", help="add tools from configs/mcp_servers.json")
    ap.add_argument("--samples", type=int, default=1,
                    help="best-of-N: run each seed N times and keep the top-scoring trace")
    ap.add_argument("--capability", default=None,
                    help="only run seeds tagged with this capability (e.g. error_recovery)")
    ap.add_argument("--out", default=str(config.RAW_TRACES))
    ap.add_argument("--demo", action="store_true", help="run pure-logic self-check and exit")
    args = ap.parse_args()

    if args.demo:
        demo()
        return

    teachers = config.teachers()
    if not teachers:
        raise SystemExit("no teacher configured: set GLM_API_KEY and/or GROK_API_KEY (see .env)")
    if args.synthesize:
        synthesize_seeds(args.synthesize)
        return

    teachers = _healthy_teachers(teachers)
    if not teachers:
        raise SystemExit("no live teachers (check balance/keys)")

    if args.mcp:
        from .mcp import MCPHub
        hub_ctx = MCPHub(config.CONFIGS / "mcp_servers.json")
    else:
        hub_ctx = nullcontext(None)

    seeds = _load_seeds(args.limit, args.capability)
    written = 0
    with hub_ctx as hub, NetPool() as net, open(args.out, "w", encoding="utf-8") as out:
        tools = TOOLS + (hub.openai_tools() if hub else [])
        names = ",".join(t["name"] for t in teachers)
        print(f"{len(seeds)} seeds, {args.workers} workers, {len(tools)} tools, "
              f"samples={args.samples}, teachers=[{names}] -> {args.out}")
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            # round-robin teachers across seeds for a balanced multi-teacher mix
            futs = [ex.submit(_run_one, s, net, tools, teachers[i % len(teachers)], hub, args.samples)
                    for i, s in enumerate(seeds)]
            for fut in tqdm(as_completed(futs), total=len(futs)):
                rec = fut.result()
                if rec is None:
                    continue
                with _write_lock:
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out.flush()
                written += 1
    print(f"wrote {written} raw traces")


if __name__ == "__main__":
    main()
