"""Fast tool-call eval against an OpenAI-compatible endpoint (vLLM).

Same metrics as toolsmith.eval's tool-call runner (name_acc, arg_valid,
hallucination, false_call, ...) but instead of loading the student and running
per-call transformers generate (minutes), it hits a running vLLM server serving
the same tools. Grammar-constrained decoding is enforced SERVER-SIDE
(--tool-call-parser qwen3_coder --guided-decoding-backend xgrammar), so with
tool_choice="required" every emitted call is structurally valid; the whole test
set scores in seconds.

Reuses eval.to_eval_example / parse_tool_calls / score, so the two runners stay
in lockstep. Serve first (scripts/serve_vllm_docker.sh), then:

  python -m toolsmith.eval_endpoint --base-url http://localhost:8000/v1 --model toolsmith
  python -m toolsmith.eval_endpoint --demo   # pure-logic self-check, no server
"""
from __future__ import annotations

import argparse
import json
import os

from . import config
from .eval import parse_tool_calls, score, to_eval_example


def _get(obj, key):
    """Read a field from an OpenAI SDK object or a plain dict, uniformly."""
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def _extract_calls(message) -> list[dict]:
    """[{name, arguments}] from a chat message. The server's qwen3_coder parser
    populates the OpenAI `tool_calls` field, so that wins; fall back to parsing
    XML/Hermes out of `content` for models/turns that inline the call as text.
    Pure logic (works on the SDK object or a mock), so it is self-checked below."""
    calls = []
    for tc in (_get(message, "tool_calls") or []):
        fn = _get(tc, "function")
        raw = _get(fn, "arguments")
        try:
            args = json.loads(raw or "{}")
        except (json.JSONDecodeError, TypeError):
            args = {}  # server guarantees valid JSON under xgrammar; be defensive anyway
        calls.append({"name": _get(fn, "name"), "arguments": args})
    if calls:
        return calls
    return parse_tool_calls(_get(message, "content") or "")


def run(base_url: str, model: str, eval_file: str, tool_choice: str = "auto",
        max_tokens: int = 256, api_key: str = "EMPTY") -> dict:
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key)
    with open(eval_file, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]

    agg: dict[str, int] = {}
    calls = 0
    for rec in rows:
        ex = to_eval_example(rec)
        if ex is None:
            continue
        names = {t["function"]["name"] for t in ex["tools"]}
        # context is already OpenAI wire format (tool_call arguments as JSON
        # strings), which is what the server's chat template expects: send as-is.
        # tool_choice="auto" (default) keeps false_call / missed_call honest on
        # no-call examples; "required" forces a grammar-valid call every time.
        resp = client.chat.completions.create(
            model=model,
            messages=ex["context"],
            tools=ex["tools"],
            tool_choice=tool_choice,
            temperature=0,
            max_tokens=max_tokens,
        )
        s = score(_extract_calls(resp.choices[0].message), ex["gold"], names, ex["tools"])
        calls += s["is_call"]
        for k, v in s.items():
            agg[k] = agg.get(k, 0) + v

    n = len(rows)
    c = max(calls, 1)
    metrics = {
        "name_acc": round(agg.get("name_acc", 0) / c, 4),
        "arg_valid": round(agg.get("arg_valid", 0) / c, 4),
        "arg_exact": round(agg.get("arg_exact", 0) / c, 4),
        "hallucination": round(agg.get("hallucination", 0) / c, 4),
        "false_call": round(agg.get("false_call", 0) / max(n - calls, 1), 4),
        "missed_call": round(agg.get("missed_call", 0) / c, 4),
        "n": n, "expected_calls": calls,
    }
    print(f"[{model} @ {base_url}] {metrics}")
    return metrics


def demo() -> None:
    """Pure-logic self-check of response->toolcall extraction + scoring on mock
    OpenAI response objects. No live server."""
    from types import SimpleNamespace as NS

    tools = [{"type": "function", "function": {"name": "web_search",
              "parameters": {"type": "object", "properties": {"query": {"type": "string"}},
                             "required": ["query"], "additionalProperties": False}}}]
    names = {"web_search"}
    gold = [{"name": "web_search", "arguments": {"query": "x"}}]

    # server-parsed OpenAI tool_calls path (qwen3_coder parser populated it)
    msg = NS(tool_calls=[NS(function=NS(name="web_search", arguments='{"query": "x"}'))], content=None)
    pred = _extract_calls(msg)
    assert pred == gold, pred
    s = score(pred, gold, names, tools)
    assert s["name_acc"] and s["arg_valid"] and s["arg_exact"]

    # content-fallback path: qwen3_coder XML inlined as text, no tool_calls field
    xml = NS(tool_calls=None, content="<function=web_search><parameter=query>x</parameter></function>")
    assert _extract_calls(xml) == gold, _extract_calls(xml)

    # dict-shaped message (defensive: some clients hand back plain dicts)
    d = {"tool_calls": [{"function": {"name": "web_search", "arguments": '{"query": "x"}'}}], "content": None}
    assert _extract_calls(d) == gold

    # hallucinated tool name
    bad = NS(tool_calls=[NS(function=NS(name="nope", arguments="{}"))], content=None)
    assert score(_extract_calls(bad), gold, names, tools)["hallucination"]

    # malformed arguments -> empty dict, still handled without crashing
    mal = NS(tool_calls=[NS(function=NS(name="web_search", arguments="{bad json"))], content=None)
    assert _extract_calls(mal) == [{"name": "web_search", "arguments": {}}]

    # no-call example, plain text answer: tool_choice="auto" keeps false_call honest
    none_msg = NS(tool_calls=None, content="Sure, here is the answer.")
    assert score(_extract_calls(none_msg), None, names, tools)["false_call"] == 0
    # ...but an unwanted call on a no-call example is flagged
    assert score(_extract_calls(msg), None, names, tools)["false_call"] == 1

    print("eval_endpoint demo ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.environ.get("TS_ENDPOINT", "http://localhost:8000/v1"))
    ap.add_argument("--model", default="toolsmith", help="served model name (see serve_vllm_docker.sh)")
    ap.add_argument("--eval-file", default=str(config.TEST_FILE))
    ap.add_argument("--tool-choice", default="auto", choices=["auto", "required", "none"],
                    help="'auto' keeps false_call/missed_call honest; 'required' forces a grammar-valid call")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.demo:
        demo()
    else:
        run(a.base_url, a.model, a.eval_file, a.tool_choice, a.max_tokens, a.api_key)
