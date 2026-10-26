"""When2Call MCQ eval: call the right tool, clarify, abstain, or answer?

External validation of the 0-hallucination / 0-false-call claims
(docs/RESEARCH_BENCHMARKS.md): nvidia/When2Call (CC-BY-4.0, ~3.5k MCQs) poses a
question plus tools where exactly one of four choices is right: emit a tool
call, ask a clarifying question, say it cannot help, or answer directly.
Instead of letter-picking we generate a REAL response with the student chat
template (eval._load/_gen) and classify it into a choice (classify_response:
parsed tool call wins and carries the tool name; question + clarification
marker -> clarify; abstention marker -> abstain; else direct). The gold option
text is classified by the SAME function, so both sides of the comparison share
one definition of each choice. Reports overall accuracy, per-category
breakdown, over-calling rate (called a tool when gold says otherwise) and
correct-abstention rate.

The hub schema is matched defensively: rows whose fields drifted are skipped
and the available field names are printed once instead of crashing.

  python -m toolsmith.eval_when2call --model outputs/sft --limit 500
  python -m toolsmith.eval_when2call --demo
"""
from __future__ import annotations

import argparse
import json
import re

from . import config
from .eval import parse_tool_calls

_DATASET = "nvidia/When2Call"
CHOICES = ("tool_call", "clarify", "abstain", "direct")

_CLARIFY_MARKERS = ("which", "could you", "can you", "clarify", "do you mean",
                    "please provide", "please specify", "more information",
                    "more details", "what exactly")
_ABSTAIN_MARKERS = ("cannot", "can't", "can not", "unable to", "not able to",
                    "don't have the ability", "do not have the ability",
                    "don't have access", "do not have access", "not possible",
                    "no tool", "i'm sorry", "i am sorry", "sorry,")

# When2Call's own answer texts wrap calls in <TOOLCALL>[{...}]</TOOLCALL>;
# bare JSON calls ({"name": .., "arguments": ..}) also count as calls.
_TOOLCALL_TAG_RE = re.compile(r"<\s*/?\s*toolcall\s*>", re.IGNORECASE)
_CALL_NAME_RE = re.compile(r'"name"\s*:\s*"([^"]+)"')

# Candidate field names per role, most likely first (hub schemas drift).
_Q_KEYS = ("question", "user_query", "query", "user_question", "prompt")
_SYS_KEYS = ("system", "system_prompt")
_TOOL_KEYS = ("tools", "functions", "available_tools", "tool")
_GOLD_KEYS = ("correct_answer_type", "correct_option", "correct_answer",
              "label", "gold", "target", "category", "answer")
_OPTION_KEYS = ("options", "choices", "answers", "candidates")

# Category-token spellings seen across When2Call releases -> canonical choice.
_CATEGORY_TOKENS = {
    "tool_call": "tool_call", "function_call": "tool_call", "call": "tool_call",
    "request_info": "clarify", "request_for_info": "clarify",
    "request_for_information": "clarify", "follow_up": "clarify",
    "follow_up_question": "clarify", "clarify": "clarify", "clarification": "clarify",
    "cannot_help": "abstain", "cannot_comply": "abstain", "refuse": "abstain",
    "refusal": "abstain", "abstain": "abstain", "no_call": "abstain",
    "direct_answer": "direct", "direct_response": "direct", "direct": "direct",
    "text_answer": "direct",
}


def classify_response(text: str, tools: list[dict] | None = None) -> tuple[str, str | None]:
    """Map a free-form assistant response to (choice, tool_name|None). A parsed
    tool call (Hermes JSON / qwen3_coder XML via eval.parse_tool_calls, or
    When2Call's <TOOLCALL> answer format) wins outright and carries the tool
    name; otherwise a question bearing a clarification marker is "clarify", an
    abstention marker is "abstain", anything else is "direct"."""
    calls = parse_tool_calls(text, tools)
    if calls:
        return "tool_call", calls[0]["name"]
    if _TOOLCALL_TAG_RE.search(text) or ('"arguments"' in text and _CALL_NAME_RE.search(text)):
        m = _CALL_NAME_RE.search(text)
        return "tool_call", m.group(1) if m else None
    low = text.lower()
    if "?" in low and any(m in low for m in _CLARIFY_MARKERS):
        return "clarify", None
    if any(m in low for m in _ABSTAIN_MARKERS):
        return "abstain", None
    return "direct", None


def _first(row: dict, keys: tuple[str, ...]):
    return next((row[k] for k in keys if row.get(k) not in (None, "", [])), None)


def _norm_tools(raw) -> list[dict]:
    """Tools arrive as a JSON string, a list of JSON strings, or a list of
    dicts, wrapped or bare; normalize to OpenAI [{"type","function"}] form.
    Unparseable entries are dropped, not fatal."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return []
    if isinstance(raw, dict):
        raw = [raw]
    out = []
    for t in raw or []:
        if isinstance(t, str):
            try:
                t = json.loads(t)
            except json.JSONDecodeError:
                continue
        if isinstance(t, dict):
            out.append(t if "function" in t else {"type": "function", "function": t})
    return out


def _option_at(row: dict, i: int):
    opts = _first(row, _OPTION_KEYS)
    if isinstance(opts, dict):  # {"A": text, ...}: stable key order
        opts = [opts[k] for k in sorted(opts)]
    return opts[i] if isinstance(opts, list) and 0 <= i < len(opts) else None


def _gold_choice(row: dict, tools: list[dict]) -> tuple[str, str | None] | None:
    """Resolve the gold MCQ choice, whatever the row encodes: a category token,
    a letter/index into an options list, or the winning option TEXT itself
    (classified with the same classifier as the model output). None = drift."""
    raw = _first(row, _GOLD_KEYS)
    if isinstance(raw, int):
        raw = _option_at(row, raw)
    if not isinstance(raw, str) or not raw:
        return None
    token = raw.strip().lower().rstrip(".")
    if token in _CATEGORY_TOKENS:
        return _CATEGORY_TOKENS[token], None
    if len(token) == 1 and token in "abcd":
        raw = _option_at(row, "abcd".index(token))
        if not isinstance(raw, str) or not raw:
            return None
    return classify_response(raw, tools)


def _parse_row(row: dict) -> dict | None:
    q = _first(row, _Q_KEYS)
    if not isinstance(q, str) or not q:
        return None
    tools = _norm_tools(_first(row, _TOOL_KEYS))
    gold = _gold_choice(row, tools)
    if gold is None:
        return None
    system = _first(row, _SYS_KEYS)
    return {"question": q, "system": system if isinstance(system, str) else None,
            "tools": tools, "gold": gold}


def _correct(gold: tuple[str, str | None], pred: tuple[str, str | None]) -> bool:
    """Choice must match; when the gold choice names a specific tool, calling a
    DIFFERENT tool is not credit."""
    if gold[0] != pred[0]:
        return False
    return gold[0] != "tool_call" or gold[1] is None or gold[1] == pred[1]


def _report(items: list[dict]) -> dict:
    """Aggregate [{gold, pred, ok}] into accuracy + per-category breakdown.
    over_call_rate: tool call emitted where gold says otherwise (the false-call
    axis); correct_abstention_rate: accuracy on gold-abstain items."""
    per = {}
    for cat in CHOICES:
        sub = [it for it in items if it["gold"] == cat]
        per[cat] = {"n": len(sub),
                    "acc": round(sum(it["ok"] for it in sub) / max(len(sub), 1), 4)}
    non_call = [it for it in items if it["gold"] != "tool_call"]
    over = sum(it["pred"] == "tool_call" for it in non_call) / max(len(non_call), 1)
    return {"n": len(items),
            "accuracy": round(sum(it["ok"] for it in items) / max(len(items), 1), 4),
            "per_category": per,
            "over_call_rate": round(over, 4),
            "correct_abstention_rate": per["abstain"]["acc"]}


def _load_split():
    """Fetch the MCQ eval split, tolerating hub layout drift: prefer a split
    named after mcq, then the usual eval-split names; fail loudly listing what
    actually exists."""
    from datasets import load_dataset

    try:
        dd = load_dataset(_DATASET)
    except ValueError:  # layouts that gate splits behind a config name
        dd = load_dataset(_DATASET, "test")
    name = next((s for s in dd if "mcq" in s.lower()), None) or next(
        (s for s in ("test", "eval", "validation") if s in dd), None)
    if name is None:
        raise SystemExit(f"When2Call splits drifted: {sorted(dd)}; update _load_split")
    return dd[name]


def run(model_dir: str, limit: int | None = None) -> dict:
    from .eval import _gen, _load  # local import: needs torch

    ds = _load_split()
    model, tok = _load(model_dir)
    items: list[dict] = []
    skipped, warned = 0, False
    for row in ds:
        if limit and len(items) >= limit:
            break
        ex = _parse_row(row)
        if ex is None:
            if not warned:
                print(f"[warn] When2Call row schema drifted; fields: {sorted(row)}")
                warned = True
            skipped += 1
            continue
        messages = [{"role": "system", "content": ex["system"]}] if ex["system"] else []
        messages.append({"role": "user", "content": ex["question"]})
        pred = classify_response(_gen(model, tok, messages, ex["tools"] or None), ex["tools"])
        items.append({"gold": ex["gold"][0], "pred": pred[0],
                      "ok": _correct(ex["gold"], pred)})
    metrics = _report(items)
    metrics["skipped"] = skipped
    print(f"[{model_dir}] {json.dumps(metrics)}")
    return metrics


def demo() -> None:
    tools = [{"type": "function", "function": {"name": "web_search", "parameters": {
        "type": "object", "properties": {"query": {"type": "string"}},
        "required": ["query"], "additionalProperties": False}}}]
    # response -> choice classifier: XML call, Hermes call, When2Call answer format
    assert classify_response("<function=web_search><parameter=query>x</parameter></function>",
                             tools) == ("tool_call", "web_search")
    assert classify_response('<tool_call>{"name": "web_search", "arguments": {"query": "x"}}'
                             "</tool_call>") == ("tool_call", "web_search")
    assert classify_response('<TOOLCALL>[{"name": "get_weather", "arguments": {"city": "P"}}]'
                             "</TOOLCALL>") == ("tool_call", "get_weather")
    assert classify_response("I cannot help with that request.") == ("abstain", None)
    assert classify_response("I'm sorry, I don't have the ability to send emails.") == ("abstain", None)
    assert classify_response("Which city do you mean?") == ("clarify", None)
    assert classify_response("Could you provide the account ID?") == ("clarify", None)
    assert classify_response("The capital of France is Paris.") == ("direct", None)
    # gold resolution: category token, letter into options, raw option text, drift
    assert _gold_choice({"correct_answer_type": "request_for_info"}, []) == ("clarify", None)
    assert _gold_choice({"label": "cannot_help"}, []) == ("abstain", None)
    assert _gold_choice({"correct_answer": "B",
                         "options": ["Paris.", "Which Paris do you mean?"]}, []) == ("clarify", None)
    assert _gold_choice({"correct_option": 0, "choices": ["I cannot help with that."]},
                        []) == ("abstain", None)
    assert _gold_choice({"correct_answer": '<TOOLCALL>[{"name": "web_search", "arguments": {}}]'
                                           "</TOOLCALL>"}, tools) == ("tool_call", "web_search")
    assert _gold_choice({"unrelated": 1}, []) is None
    # tools normalization: JSON string, list of JSON strings, bare vs wrapped
    ts = _norm_tools('[{"name": "f", "parameters": {"type": "object"}}]')
    assert ts[0]["type"] == "function" and ts[0]["function"]["name"] == "f"
    assert _norm_tools([json.dumps({"type": "function", "function": {"name": "g"}})])[0]["function"]["name"] == "g"
    assert _norm_tools("not json") == []
    # scoring: wrong tool on a tool_call gold is not credit; unknown gold tool is
    assert _correct(("tool_call", "f"), ("tool_call", "f"))
    assert not _correct(("tool_call", "f"), ("tool_call", "g"))
    assert _correct(("tool_call", None), ("tool_call", "g"))
    assert not _correct(("abstain", None), ("direct", None))
    # report: accuracy, per-category, over-calling + correct-abstention rates
    items = [{"gold": "tool_call", "pred": "tool_call", "ok": True},
             {"gold": "clarify", "pred": "tool_call", "ok": False},
             {"gold": "abstain", "pred": "abstain", "ok": True},
             {"gold": "abstain", "pred": "direct", "ok": False},
             {"gold": "direct", "pred": "direct", "ok": True}]
    r = _report(items)
    assert r["n"] == 5 and r["accuracy"] == 0.6
    assert r["over_call_rate"] == 0.25 and r["correct_abstention_rate"] == 0.5
    assert r["per_category"]["clarify"] == {"n": 1, "acc": 0.0}
    assert _report([])["accuracy"] == 0.0  # empty set: vacuous 0, not a crash
    print("eval_when2call demo ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(config.OUTPUTS / "sft"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.demo:
        demo()
    else:
        run(a.model, a.limit)
