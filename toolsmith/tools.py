"""Tool registry + dispatch.

TOOLS holds OpenAI-format specs (sent to both GLM-5.2 and the student, and used
to validate teacher tool calls). dispatch() routes a call to its sandboxed
executor. RAG runs host-side; web tools run in the net pool; code runs in a
fresh compute container.

The four tools cover the target profile: little in-model knowledge, strong
retrieval. Add more by appending a spec + an executor branch.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

from jsonschema import Draft202012Validator

from . import rag
from .compress import compress_observation
from .sandbox import NetPool, ToolResult, run_compute, run_shell

TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "current_time",
            "description": "Get the current date and time (UTC + local, ISO 8601). Call this before answering anything time-sensitive, computing durations, or reasoning about 'now', 'today', 'latest', or recency. Your training data is frozen in the past; the clock is not.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rag_search",
            "description": "Search the local knowledge base (ingested documents) for relevant passages. Use for private/domain knowledge before searching the web. Set hybrid=true (dense + BM25 keyword fusion), expand=true (multi-query), or rerank=true to raise recall on hard or keyword-heavy queries.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Natural-language search query."},
                    "k": {"type": "integer", "description": "How many passages to return.", "default": 5},
                    "hybrid": {"type": "boolean", "description": "Fuse dense + BM25 keyword ranking (better for exact terms/names).", "default": False},
                    "expand": {"type": "boolean", "description": "Multi-query expansion for broader recall.", "default": False},
                    "rerank": {"type": "boolean", "description": "Rerank merged candidates by token overlap + similarity.", "default": False},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the public web for up-to-date information. Returns titles, URLs, and snippets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer", "default": 5},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "research",
            "description": "One-shot web research: searches, reads the top pages, and returns distilled, timestamped evidence with sources. Prefer this over chaining web_search + web_fetch yourself for open questions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "k": {"type": "integer", "description": "How many top pages to read.", "default": 3},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_fetch",
            "description": "Fetch a URL and return its main text content, cleaned of boilerplate.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string", "description": "Absolute http(s) URL."}},
                "required": ["url"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "code_exec",
            "description": "Execute a short Python 3 snippet in an isolated sandbox (no network). Use for calculation, parsing, or data transforms. Print results to stdout.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delegate",
            "description": "Hand a hard, specialized subtask to an expert LLM and get its result back. Use when a subtask exceeds your own ability: specialist='coder' for writing/debugging non-trivial code, specialist='reasoner' for deep multi-step reasoning or planning. You stay the orchestrator; the expert does the heavy lifting. Give a self-contained task with all needed context.",
            "parameters": {
                "type": "object",
                "properties": {
                    "specialist": {"type": "string", "enum": ["coder", "reasoner"],
                                   "description": "Which expert model to call."},
                    "task": {"type": "string", "description": "Self-contained task + all context the expert needs."},
                },
                "required": ["specialist", "task"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "shell_exec",
            "description": (
                "Run a shell command in an isolated sandbox. Available CLIs include "
                "rg, fd, jq, yq, ast-grep(sg), git, sqlite3, pandoc, tree (local); "
                "and curl, gh, httpie, wget, git-clone (with network=true). "
                "IMPORTANT: do not guess flags from memory. If unsure how a tool "
                "works, first run `<tool> --help` (or `--usage`), read the output, "
                "THEN run the real command. Prefer discovering usage over recalling it. "
                "A sample git repo is mounted read-only at /work/repo for code-search tasks."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command. Chain with pipes."},
                    "network": {"type": "boolean", "description": "true for network tools (curl/gh/wget).", "default": False},
                },
                "required": ["command"],
                "additionalProperties": False,
            },
        },
    },
]

# name -> jsonschema validator for its arguments
_VALIDATORS = {
    t["function"]["name"]: Draft202012Validator(t["function"]["parameters"])
    for t in TOOLS
}
TOOL_NAMES = frozenset(_VALIDATORS)


def normalize_tool_args(messages: list) -> list:
    """Convert tool_call arguments from JSON strings (OpenAI wire format) to dicts,
    which the Qwen chat template requires. Returns a copy; safe to pass to
    apply_chat_template. Needed anywhere we render messages containing tool_calls."""
    import copy
    out = copy.deepcopy(messages)
    for m in out:
        for tc in (m.get("tool_calls") or []):
            fn = tc.get("function", {})
            if isinstance(fn.get("arguments"), str):
                try:
                    fn["arguments"] = json.loads(fn["arguments"] or "{}")
                except json.JSONDecodeError:
                    fn["arguments"] = {}
    return out


def validate_args(name: str, args: dict) -> list[str]:
    """Return a list of schema error messages ([] == valid)."""
    if name not in _VALIDATORS:
        return [f"unknown tool: {name}"]
    return [e.message for e in _VALIDATORS[name].iter_errors(args)]


def _research(args: dict, net: NetPool) -> ToolResult:
    """Composite: search -> read top-k pages -> compress -> timestamped evidence."""
    query = args["query"]
    k = args.get("k", 3)
    sr = net.call("web_search", {"query": query, "max_results": k})
    if not sr.ok:
        return sr
    try:
        results = json.loads(sr.output).get("results", [])
    except json.JSONDecodeError:
        return ToolResult(ok=False, output="", error="search returned non-JSON")
    evidence = []
    for r in results[:k]:
        url = r.get("url")
        if not url:
            continue
        fr = net.call("web_fetch", {"url": url})
        text = ""
        if fr.ok:
            try:
                text = json.loads(fr.output).get("text", "")
            except json.JSONDecodeError:
                text = fr.output
        evidence.append({
            "url": url,
            "title": r.get("title"),
            "snippet": compress_observation(text or r.get("snippet", ""), query, 1500),
        })
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return ToolResult(ok=True, output=json.dumps(
        {"query": query, "fetched_at": now, "evidence": evidence}, ensure_ascii=False))


def dispatch(name: str, args: dict, net: NetPool | None = None, mcp=None) -> ToolResult:
    """Execute a validated tool call.

    Built-in tools run in the sandbox / RAG. Any other name is routed to the MCP
    hub (server.tool), so MCP tools need no local executor branch.
    `net` required for web tools, `mcp` required for MCP-namespaced tools.
    """
    if name not in TOOL_NAMES:
        if mcp is not None and mcp.owns(name):
            return mcp.call(name, args)
        return ToolResult(ok=False, output="", error=f"unknown tool: {name}")

    errs = validate_args(name, args)
    if errs:
        return ToolResult(ok=False, output="", error="; ".join(errs))

    if name == "current_time":
        now_utc = datetime.now(timezone.utc)
        now_local = now_utc.astimezone()
        return ToolResult(ok=True, output=json.dumps({
            "utc": now_utc.isoformat(timespec="seconds"),
            "local": now_local.isoformat(timespec="seconds"),
            "unix": int(now_utc.timestamp()),
            "tz": str(now_local.tzinfo),
        }))

    if name == "rag_search":
        hits = rag.search(args["query"], args.get("k"),
                          expand=args.get("expand", False),
                          hybrid=args.get("hybrid", False),
                          rerank=args.get("rerank", False))
        return ToolResult(ok=True, output=json.dumps(hits, ensure_ascii=False))

    if name in ("web_search", "web_fetch"):
        if net is None:
            return ToolResult(ok=False, output="", error="net pool not available")
        return net.call(name, args)

    if name == "research":
        if net is None:
            return ToolResult(ok=False, output="", error="net pool not available")
        return _research(args, net)

    if name == "code_exec":
        return run_compute(args["code"])

    if name == "shell_exec":
        return run_shell(args["command"], args.get("network", False))

    if name == "delegate":
        return _delegate(args["specialist"], args["task"])

    return ToolResult(ok=False, output="", error=f"no executor for {name}")


def _delegate(specialist: str, task: str) -> ToolResult:
    """Call an expert LLM (other LLMs are tools too). Returns its answer."""
    from openai import OpenAI

    from . import config
    spec = config.specialists().get(specialist)
    if spec is None:
        return ToolResult(ok=False, output="",
                          error=f"no '{specialist}' specialist configured")
    sys = ("You are an expert %s. Solve the task precisely and return only the "
           "result (code in a fenced block if code)." % specialist)
    try:
        client = OpenAI(api_key=spec["key"], base_url=spec["base_url"], max_retries=3, timeout=120)
        r = client.chat.completions.create(
            model=spec["model"],
            messages=[{"role": "system", "content": sys}, {"role": "user", "content": task}],
            temperature=0.3)
        return ToolResult(ok=True, output=r.choices[0].message.content or "")
    except Exception as e:
        return ToolResult(ok=False, output="", error=f"{type(e).__name__}: {e}")
