"""Reject bad teacher traces. A 0.8B student poisons fast on garbage, so this
filter is not optional.

Drop a trajectory if:
  * it errored during generation,
  * any tool call has schema-invalid args or an unknown tool name,
  * it never reached a final assistant answer (no success signal).
Then dedup by content hash.

Keeps 'no tool needed' trajectories (valuable negatives) as long as they end in
a clean assistant answer.

  python -m toolsmith.filter_traces
  python -m toolsmith.filter_traces --demo   # self-check, no files needed
"""
from __future__ import annotations

import argparse
import hashlib
import json

from . import config
from .tools import validate_args


def _tool_calls(msg: dict) -> list[dict]:
    return msg.get("tool_calls") or []


def is_valid(rec: dict) -> tuple[bool, str]:
    if "error" in rec:
        return False, "generation error"
    msgs = rec.get("messages", [])
    if not msgs:
        return False, "empty"

    for m in msgs:
        if m.get("role") != "assistant":
            continue
        for tc in _tool_calls(m):
            fn = tc.get("function", {})
            name = fn.get("name", "")
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                return False, f"unparseable args for {name}"
            errs = validate_args(name, args)
            if errs:
                return False, f"{name}: {errs[0]}"

    last = msgs[-1]
    if last.get("role") != "assistant" or _tool_calls(last):
        return False, "no final answer"
    return True, ""


def _fingerprint(rec: dict) -> str:
    payload = json.dumps(rec.get("messages", []), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def run(inp, outp) -> None:
    seen: set[str] = set()
    kept = dropped = 0
    reasons: dict[str, int] = {}
    with open(inp, encoding="utf-8") as f, open(outp, "w", encoding="utf-8") as out:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ok, why = is_valid(rec)
            if not ok:
                dropped += 1
                reasons[why.split(":")[0]] = reasons.get(why.split(":")[0], 0) + 1
                continue
            fp = _fingerprint(rec)
            if fp in seen:
                dropped += 1
                reasons["duplicate"] = reasons.get("duplicate", 0) + 1
                continue
            seen.add(fp)
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1
    print(f"kept {kept}, dropped {dropped}")
    for r, n in sorted(reasons.items(), key=lambda x: -x[1]):
        print(f"  {r}: {n}")


def demo() -> None:
    good = {"messages": [
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "tool_calls": [
            {"id": "1", "type": "function",
             "function": {"name": "code_exec", "arguments": '{"code": "print(2+2)"}'}}]},
        {"role": "tool", "tool_call_id": "1", "content": "4"},
        {"role": "assistant", "content": "4."},
    ]}
    bad_args = {"messages": [
        {"role": "assistant", "tool_calls": [
            {"id": "1", "type": "function",
             "function": {"name": "code_exec", "arguments": '{"wrong": 1}'}}]},
        {"role": "assistant", "content": "done"},
    ]}
    no_final = {"messages": [
        {"role": "assistant", "tool_calls": [
            {"id": "1", "type": "function",
             "function": {"name": "web_search", "arguments": '{"query": "x"}'}}]},
    ]}
    assert is_valid(good)[0]
    assert not is_valid(bad_args)[0]
    assert not is_valid(no_final)[0]
    assert is_valid({"error": "boom", "messages": [{}]})[0] is False
    print("filter demo ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--in", dest="inp", default=str(config.RAW_TRACES))
    ap.add_argument("--out", dest="outp", default=str(config.FILTERED_TRACES))
    a = ap.parse_args()
    if a.demo:
        demo()
    else:
        run(a.inp, a.outp)
