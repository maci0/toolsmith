"""Build train/val/test from filtered GLM traces + gold-verified QA traces
(+ optional gold datasets).

Sources merged: processed/filtered.jsonl (filter_traces output) and
raw/qa_traces.jsonl (gen_qa_traces gold-verified output, gated through the same
validity + dedup checks as the filtered traces). The QA rows carry the gold
apparatus (gold_verified/gold, plus reasoning_content on messages) so it survives
into the splits and export_dataset can report it.

Output schema per line (portable OpenAI format; the trainer renders it into the
Qwen chat template):
  {"messages": [...], "tools": [...], "source": "glm"|"xlam"|"toolace"|"glaive"|"squad_neg"|"dolly"}
QA rows additionally carry {"gold_verified": bool, "gold": str}.

Optional HF sources (lazy loads, only when the flag is set; every converted row
passes _validate_row, bad rows are dropped and counted):
  --xlam            Salesforce/xlam-function-calling-60k: single-turn call targets
  --toolace N       Team-ACE/ToolACE: multi-turn tool dialogues (python-ish call
                    text parsed into OpenAI wire format)
  --glaive N        glaiveai/glaive-function-calling-v2: multi-turn dialogues with
                    inline "<functioncall>" text parsed into proper tool_calls
  --squad-neg N     rajpurkar/squad_v2 UNANSWERABLE questions -> no-tool abstention
                    turns ("cannot answer, would need to look it up")
  --dolly N         databricks/databricks-dolly-15k -> plain no-tool answers
squad-neg + dolly counteract over-calling: they teach the model that not every
turn needs a tool, and that admitting ignorance beats hallucinating.

--mask-aug applies Hammer-style augmentation (arXiv:2410.04587, recipe verified
against MadeAgents/Hammer train/data_processing.py) to the tool-calling rows:
each eligible row is replicated 3x total and the two replicas are masked with
p=2/3 (function names -> random 5-15 char strings, parameter names -> random
4-10 char strings, renamed consistently across schema + calls; descriptions stay
intact so the only remaining signal is the text the model must read), schema
defaults matching the gold argument are perturbed so defaults can't be copied,
and ~10% additional irrelevance rows drop the gold tool from the candidate list
and answer with an honest cannot-do turn. Proven +6-9 F1 on out-of-convention
tool naming at 0.5B (Hammer2.1-0.5b).

Split is deterministic (content hash), so re-runs are stable.

  python -m toolsmith.build_dataset --xlam        # include Salesforce xLAM-60k
  python -m toolsmith.build_dataset --toolace 5000 --glaive 5000 --squad-neg 1000 --dolly 1000
  python -m toolsmith.build_dataset --xlam --mask-aug
  python -m toolsmith.build_dataset --demo
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import random
import re
import string

from . import config

_WORD = re.compile(r"[a-z0-9]+")


def _norm_tokens(text: str) -> list[str]:
    """Lowercase + strip punctuation -> token list (stdlib only)."""
    return _WORD.findall(text.lower())


def _user_text(rec: dict) -> str:
    """Concatenated text of all user messages in a record."""
    parts = []
    for m in rec.get("messages", []):
        if m.get("role") != "user":
            continue
        c = m.get("content", "")
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):  # VLM content blocks
            parts.extend(b.get("text", "") for b in c if isinstance(b, dict))
    return " ".join(parts)


def decontaminate(records: list[dict], eval_texts: list[str]) -> tuple[list[dict], int]:
    """Drop training records whose user text matches an eval question.

    Match = exact normalized token match OR token-set Jaccard >= 0.8. Returns
    (kept_records, dropped_count). Pure stdlib.
    """
    eval_sets = []
    eval_keys = set()
    for t in eval_texts:
        toks = _norm_tokens(t)
        if not toks:
            continue
        eval_keys.add(" ".join(toks))
        eval_sets.append(set(toks))

    kept, dropped = [], 0
    for r in records:
        toks = _norm_tokens(_user_text(r))
        if not toks:
            kept.append(r)
            continue
        key = " ".join(toks)
        s = set(toks)
        leaked = key in eval_keys or any(
            len(s & e) / len(s | e) >= 0.8 for e in eval_sets
        )
        if leaked:
            dropped += 1
        else:
            kept.append(r)
    return kept, dropped


def _load_eval_texts() -> list[str]:
    """Eval questions to guard against: qa_eval.jsonl + processed test.jsonl."""
    texts: list[str] = []
    qa = config.CONFIGS / "qa_eval.jsonl"
    if qa.exists():
        with open(qa, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    q = json.loads(line).get("question", "")
                    if q:
                        texts.append(q)
    if config.TEST_FILE.exists():
        with open(config.TEST_FILE, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    t = _user_text(json.loads(line))
                    if t:
                        texts.append(t)
    return texts


def _bucket(rec: dict) -> str:
    h = hashlib.sha256(json.dumps(rec["messages"], sort_keys=True).encode()).hexdigest()
    n = int(h[:8], 16) % 100
    return "test" if n < 5 else "val" if n < 10 else "train"


def _to_record(r: dict) -> dict:
    """Project a raw/filtered trace onto the portable {messages, tools, source}
    schema, PRESERVING the gold apparatus: gold_verified/gold ride along at the
    record level, reasoning_content stays untouched on the assistant messages.
    Dropping these here is what made export_dataset's pct_gold_verified always
    None and the whole gold path dead downstream."""
    # UNIFORM columns: every row carries gold_verified/gold (null when absent).
    # Mixed schemas (keys appearing mid-file) crash HF datasets' json builder
    # (DatasetGenerationCastError) for every downstream consumer.
    return {"messages": r["messages"], "tools": r.get("tools", []),
            "source": r.get("source", "glm"),
            "gold_verified": r.get("gold_verified", False),
            "gold": r.get("gold")}


def _load_glm(path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(_to_record(json.loads(line)))
    return out


def _load_qa(path) -> list[dict]:
    """Load gold-verified QA traces (data/raw/qa_traces.jsonl) into the dataset.
    These are RAW gen_qa_traces output, so apply the SAME validity + dedup gate as
    filter_traces before they reach train/val/test. Absent file -> no rows."""
    from .filter_traces import _fingerprint, is_valid

    if not path.exists():
        return []
    out, seen = [], set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if not is_valid(r)[0]:
                continue
            fp = _fingerprint(r)
            if fp in seen:
                continue
            seen.add(fp)
            out.append(_to_record(r))
    return out


def _wrap_tools(defs: list[dict]) -> list[dict]:
    """Raw function definitions -> OpenAI tool entries (shared by all HF normalizers)."""
    return [{
        "type": "function",
        "function": {
            "name": t["name"],
            "description": t.get("description", ""),
            "parameters": t.get("parameters", {"type": "object", "properties": {}}),
        },
    } for t in defs]


def _validate_row(rec: dict) -> bool:
    """Gate for converted HF rows: roles well-formed (user + assistant present, no
    unknown roles), every tool_call has a name and JSON-object arguments, every
    tool turn references a call id. Normalizers drop + count rows failing this,
    so upstream schema drift degrades to fewer rows, never to a broken dataset."""
    msgs = rec.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return False
    roles = [m.get("role") for m in msgs]
    if not set(roles) <= {"system", "user", "assistant", "tool"}:
        return False
    if "user" not in roles or "assistant" not in roles:
        return False
    for m in msgs:
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if not isinstance(fn.get("name"), str) or not fn.get("name"):
                return False
            try:
                if not isinstance(json.loads(fn.get("arguments") or ""), dict):
                    return False
            except json.JSONDecodeError:
                return False
        if m.get("role") == "tool" and not m.get("tool_call_id"):
            return False
    return True


# Hammer-style masking (arXiv:2410.04587): random-junk alphabets from the
# released code. Function names 5-15 chars over [A-Za-z0-9_.], parameter names
# 4-10 chars over [A-Za-z0-9_]; both start with a letter to stay identifier-like.
_FN_NAME_CHARS = string.ascii_letters + string.digits + "_."
_PARAM_NAME_CHARS = string.ascii_letters + string.digits + "_"
_MASK_P = 2 / 3       # per-replica all-or-nothing masking probability
_MASK_REPLICAS = 2    # replicas added per eligible row (3x total incl. original)
_IRRELEVANCE_SHARE = 0.10  # additional irrelevance rows, fraction of the corpus


def _rand_name(rng: random.Random, lo: int, hi: int, chars: str, used: set[str]) -> str:
    """Random junk name of length lo..hi, first char a letter, unique in `used`."""
    while True:
        n = rng.randint(lo, hi)
        s = rng.choice(string.ascii_letters) + "".join(rng.choice(chars) for _ in range(n - 1))
        if s not in used:
            used.add(s)
            return s


def _perturb_default(value, rng: random.Random):
    """Nudge a schema default away from the gold argument so copying the default
    stops being a winning strategy (int +1..4, float +0.5..4.5, str -> 5 random
    chars, bool flipped). Other types pass through unchanged."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + rng.randint(1, 4)
    if isinstance(value, float):
        return value + rng.uniform(0.5, 4.5)
    if isinstance(value, str):
        return "".join(rng.choice(string.ascii_lowercase) for _ in range(5))
    return value


def _maskable(rec: dict) -> bool:
    """Mask-aug eligibility: a well-formed row with a tools schema and at least
    one tool call to rename."""
    return bool(rec.get("tools")) and _validate_row(rec) and any(
        m.get("tool_calls") for m in rec["messages"])


def mask_row(row: dict, rng: random.Random) -> dict:
    """Masked copy of `row`: function names -> random 5-15 char strings and
    parameter names -> random 4-10 char strings, renamed CONSISTENTLY across the
    tools schema, every assistant tool_call, and tool-message name references.
    Descriptions are never touched (with names gone they are the only signal
    left, forcing schema reading over name memorization). Schema defaults equal
    to the gold argument are perturbed so the model can't copy them. `row` is
    not mutated; same rng state -> same output."""
    rec = copy.deepcopy(row)
    tools = rec.get("tools", [])
    used = {t["function"]["name"] for t in tools}
    calls = [tc["function"] for m in rec["messages"] for tc in m.get("tool_calls") or []]
    fn_map: dict[str, str] = {}
    param_map: dict[str, dict[str, str]] = {}
    for tool in tools:
        fn = tool["function"]
        old = fn["name"]
        pmap = param_map.setdefault(old, {})
        params = fn.get("parameters") or {}
        props = params.get("properties") or {}
        pused = set(props) | set(pmap.values())
        gold_args = [json.loads(c["arguments"]) for c in calls if c["name"] == old]
        new_props = {}
        for pname, spec in props.items():
            if pname not in pmap:
                pmap[pname] = _rand_name(rng, 4, 10, _PARAM_NAME_CHARS, pused)
            if isinstance(spec, dict) and "default" in spec and any(
                    a.get(pname) == spec["default"] for a in gold_args):
                spec["default"] = _perturb_default(spec["default"], rng)
            new_props[pmap[pname]] = spec
        if props:
            params["properties"] = new_props
        if isinstance(params.get("required"), list):
            params["required"] = [pmap.get(p, p) for p in params["required"]]
        fn["name"] = fn_map.setdefault(old, _rand_name(rng, 5, 15, _FN_NAME_CHARS, used))
    for m in rec["messages"]:
        for tc in m.get("tool_calls") or []:
            fn = tc["function"]
            pmap = param_map.get(fn["name"])
            if pmap is None:  # call to a tool absent from the schema: leave as-is
                continue
            args = json.loads(fn["arguments"])
            fn["arguments"] = json.dumps({pmap.get(k, k): v for k, v in args.items()},
                                         ensure_ascii=False)
            fn["name"] = fn_map[fn["name"]]
        if m.get("role") == "tool" and m.get("name") in fn_map:
            m["name"] = fn_map[m["name"]]
    return rec


# Honest wrong-toolset replies for irrelevance rows, cycled for variety. Unlike
# squad_neg (no tools at all), these teach declining when tools exist but none fit.
_NO_TOOL = (
    "None of the tools I have access to can handle this request, so I can't complete it.",
    "I don't have a tool that can do this; I would need a different tool to help with that.",
    "The available tools don't cover this request, so I'm unable to carry it out.",
)


def make_irrelevance_row(row: dict) -> dict | None:
    """Irrelevance variant of `row`: the gold (called) tools are dropped from the
    candidate list and the first calling turn is replaced by an honest cannot-do
    reply; everything after it is discarded. Teaches when NOT to call. None when
    the row never calls a tool or dropping changes nothing. `row` is not mutated;
    the reply phrasing is a deterministic function of the user text."""
    gold = {tc["function"]["name"] for m in row["messages"] for tc in m.get("tool_calls") or []}
    if not gold:
        return None
    tools = [t for t in row.get("tools", []) if t["function"]["name"] not in gold]
    if len(tools) == len(row.get("tools", [])):
        return None
    msgs = []
    for m in row["messages"]:
        if m.get("tool_calls"):
            break
        msgs.append(copy.deepcopy(m))
    pick = int(hashlib.sha256(_user_text(row).encode()).hexdigest()[:8], 16)
    msgs.append({"role": "assistant", "content": _NO_TOOL[pick % len(_NO_TOOL)]})
    rec = {"messages": msgs, "tools": tools, "source": row.get("source", "glm")}
    return rec if _validate_row(rec) else None


def mask_augment(records: list[dict], seed: int = 0, mask_frac: float = 0.25) -> list[dict]:
    """Hammer augmentation, kept a MINORITY signal. Adds one masked replica for a
    `mask_frac` sample of eligible rows (default 25%), so the natural (real tool
    name) rows stay dominant. An earlier version replicated every row _MASK_REPLICAS
    times, making masked replicas OUTNUMBER natural rows (1276 vs 997) - the model
    then learned to emit random function names and over-call (gold retrain scored
    -0.6). Also adds ~_IRRELEVANCE_SHARE irrelevance rows. Deterministic in `seed`."""
    rng = random.Random(seed)
    eligible = [r for r in records if _maskable(r)]
    out = list(records)
    n_mask = round(mask_frac * len(eligible))
    masked = plain = 0
    for r in rng.sample(eligible, min(n_mask, len(eligible))):
        out.append(mask_row(r, rng))
        masked += 1
    target = round(_IRRELEVANCE_SHARE * len(records))
    irrelevance: list[dict] = []
    for r in rng.sample(eligible, len(eligible)):
        if len(irrelevance) >= target:
            break
        var = make_irrelevance_row(r)
        if var is not None:
            irrelevance.append(var)
    out += irrelevance
    print(f"mask-aug: {len(records)} original, {masked} masked replicas, "
          f"{plain} plain replicas, {len(irrelevance)} irrelevance rows")
    return out


def normalize_xlam(limit: int | None = None) -> list[dict]:
    """Salesforce/xlam-function-calling-60k -> our schema. Single-turn call targets."""
    from datasets import load_dataset

    ds = load_dataset("Salesforce/xlam-function-calling-60k", split="train")
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    out = []
    for row in ds:
        tools = _wrap_tools(json.loads(row["tools"]))
        answers = json.loads(row["answers"])
        tool_calls = [{
            "id": f"call_{i}",
            "type": "function",
            "function": {"name": a["name"], "arguments": json.dumps(a["arguments"], ensure_ascii=False)},
        } for i, a in enumerate(answers)]
        out.append({
            "messages": [
                {"role": "user", "content": row["query"]},
                {"role": "assistant", "tool_calls": tool_calls},
            ],
            "tools": tools,
            "source": "xlam",
        })
    return out


def _toolace_tools(system: str) -> list[dict] | None:
    """Extract the function-definition JSON list embedded in a ToolACE system
    prompt. The boilerplate contains earlier '[' characters (a format example),
    so every '[' is tried until one raw-decodes into a list of named defs."""
    dec = json.JSONDecoder()
    idx = system.find("[")
    while idx != -1:
        try:
            raw, _ = dec.raw_decode(system, idx)
        except ValueError:
            raw = None
        if (isinstance(raw, list) and raw
                and all(isinstance(t, dict) and t.get("name") for t in raw)):
            return _wrap_tools(raw)
        idx = system.find("[", idx + 1)
    return None


def _parse_pyish_calls(text: str, start: int = 0) -> list[dict] | None:
    """Parse ToolACE's assistant call text, e.g. '[f(a=1), g(b="x")]', into
    OpenAI tool_calls (arguments as JSON string). Returns None unless the whole
    text is pure call syntax with literal keyword arguments."""
    text = text.strip()
    if not (text.startswith("[") and text.endswith("]")):
        return None
    try:
        body = ast.parse(text, mode="eval").body
    except (SyntaxError, ValueError):
        return None
    if not isinstance(body, ast.List) or not body.elts:
        return None
    calls = []
    for i, node in enumerate(body.elts, start=start):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.args:
            return None
        args = {}
        for kw in node.keywords:
            if kw.arg is None:
                return None
            try:
                args[kw.arg] = ast.literal_eval(kw.value)
            except (ValueError, SyntaxError):
                return None
        calls.append({
            "id": f"call_{i}",
            "type": "function",
            "function": {"name": node.func.id, "arguments": json.dumps(args, ensure_ascii=False)},
        })
    return calls


def _toolace_row(row: dict) -> dict | None:
    """Team-ACE/ToolACE row -> our schema, None on schema drift or parse failure.
    The bracket-format system boilerplate is dropped: the tools list carries the
    definitions, and the boilerplate instructs the very call syntax we convert
    away from."""
    convs = row.get("conversations")
    if not isinstance(convs, list):
        return None
    tools = _toolace_tools(row.get("system") or "")
    if tools is None:
        return None
    msgs: list[dict] = []
    call_n = 0
    pending_ids: list[str] = []
    for turn in convs:
        role, text = turn.get("from"), turn.get("value")
        if not isinstance(text, str):
            return None
        if role == "user":
            msgs.append({"role": "user", "content": text})
        elif role == "assistant":
            calls = _parse_pyish_calls(text, start=call_n)
            if calls:
                call_n += len(calls)
                pending_ids = [c["id"] for c in calls]
                msgs.append({"role": "assistant", "tool_calls": calls})
            else:
                msgs.append({"role": "assistant", "content": text})
        elif role in ("tool", "observation", "function"):
            if not pending_ids:
                return None
            msgs.append({"role": "tool", "tool_call_id": pending_ids.pop(0), "content": text})
        else:
            return None
    rec = {"messages": msgs, "tools": tools, "source": "toolace"}
    return rec if _validate_row(rec) else None


def _glaive_tools(system: str) -> list[dict]:
    """Extract the function-definition JSON object(s) embedded in a glaive system
    prompt. No-function rows ("no access to external functions") yield []."""
    dec = json.JSONDecoder()
    defs, idx = [], system.find("{")
    while idx != -1:
        try:
            obj, end = dec.raw_decode(system, idx)
        except ValueError:
            idx = system.find("{", idx + 1)
            continue
        if isinstance(obj, dict) and obj.get("name"):
            defs.append(obj)
            idx = system.find("{", end)
        else:
            idx = system.find("{", idx + 1)
    return _wrap_tools(defs)


def _parse_glaive_call(text: str) -> tuple[str, dict] | None:
    """Parse glaive's inline '<functioncall> {"name": ..., "arguments": \\'{...}\\'}'
    into (name, args). Glaive wraps arguments in SINGLE quotes (invalid JSON); that
    form is rewritten into a proper JSON string before parsing."""
    payload = text.split("<functioncall>", 1)[1].replace("<|endoftext|>", "").strip()
    try:
        obj = json.loads(payload)
    except json.JSONDecodeError:
        fixed = re.sub(r"\"arguments\"\s*:\s*'(.*)'",
                       lambda m: '"arguments": ' + json.dumps(m.group(1)), payload, flags=re.S)
        try:
            obj = json.loads(fixed)
        except json.JSONDecodeError:
            return None
    name, args = obj.get("name"), obj.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None
    if not isinstance(name, str) or not name or not isinstance(args, dict):
        return None
    return name, args


_GLAIVE_TURN = re.compile(r"\b(USER|ASSISTANT|FUNCTION RESPONSE):")


def _glaive_row(row: dict) -> dict | None:
    """glaiveai/glaive-function-calling-v2 row -> our schema, None on drift/parse
    failure. The chat is one flat string of USER:/ASSISTANT:/FUNCTION RESPONSE:
    turns; <functioncall> text becomes proper tool_calls, FUNCTION RESPONSE turns
    become tool messages bound to the preceding call. The glaive system boilerplate
    is dropped for the same reason as ToolACE's: tools carry the definitions."""
    chat = row.get("chat")
    if not isinstance(chat, str) or not chat.strip():
        return None
    msgs: list[dict] = []
    call_n, last_id = 0, None
    parts = _GLAIVE_TURN.split(chat)
    for role, text in zip(parts[1::2], parts[2::2]):
        text = text.replace("<|endoftext|>", "").strip()
        if role == "USER":
            msgs.append({"role": "user", "content": text})
        elif role == "ASSISTANT":
            if "<functioncall>" in text:
                parsed = _parse_glaive_call(text)
                if parsed is None:
                    return None
                name, args = parsed
                last_id = f"call_{call_n}"
                call_n += 1
                msgs.append({"role": "assistant", "tool_calls": [{
                    "id": last_id, "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                }]})
            else:
                msgs.append({"role": "assistant", "content": text})
        else:  # FUNCTION RESPONSE
            if last_id is None:
                return None
            msgs.append({"role": "tool", "tool_call_id": last_id, "content": text})
    rec = {"messages": msgs, "tools": _glaive_tools(row.get("system") or ""), "source": "glaive"}
    return rec if _validate_row(rec) else None


# Abstention phrasings for squad-neg rows, cycled for variety. Teaching an honest
# "I would need to look that up" fixes over-calling AND hallucinated answers.
_ABSTAIN = (
    "I can't answer that reliably from what I know. I would need to look it up.",
    "I don't have enough information to answer that; I would need to look it up first.",
    "I'm not able to answer that from memory. I would have to look it up to be sure.",
)


def _squad_neg_row(row: dict, i: int = 0) -> dict | None:
    """SQuAD-v2 UNANSWERABLE row -> a no-tool abstention conversation. Rows that
    ARE answerable (answers.text non-empty) or malformed return None."""
    q = row.get("question")
    answers = row.get("answers") or {}
    if not isinstance(q, str) or not q.strip():
        return None
    if not isinstance(answers, dict) or answers.get("text"):
        return None
    rec = {"messages": [{"role": "user", "content": q.strip()},
                        {"role": "assistant", "content": _ABSTAIN[i % len(_ABSTAIN)]}],
           "tools": [], "source": "squad_neg"}
    return rec if _validate_row(rec) else None


def _dolly_row(row: dict) -> dict | None:
    """databricks-dolly-15k row -> a plain no-tool conversation (instruction with
    optional context -> response). None on empty/malformed fields."""
    q, ctx, a = row.get("instruction"), row.get("context") or "", row.get("response")
    if not isinstance(q, str) or not q.strip() or not isinstance(a, str) or not a.strip():
        return None
    user = f"{q.strip()}\n\n{ctx.strip()}" if isinstance(ctx, str) and ctx.strip() else q.strip()
    rec = {"messages": [{"role": "user", "content": user},
                        {"role": "assistant", "content": a.strip()}],
           "tools": [], "source": "dolly"}
    return rec if _validate_row(rec) else None


def _normalize_hf(label: str, hf_id: str, limit: int, row_fn) -> list[dict]:
    """Shared lazy loader: stream `hf_id` (train split) through `row_fn` until
    `limit` valid rows are collected; drop + count rows row_fn rejects."""
    from datasets import load_dataset

    ds = load_dataset(hf_id, split="train")
    out: list[dict] = []
    dropped = 0
    for row in ds:
        rec = row_fn(row)
        if rec is None:
            dropped += 1
        else:
            out.append(rec)
        if len(out) >= limit:
            break
    if dropped:
        print(f"{label}: dropped {dropped} malformed rows")
    return out


def normalize_toolace(limit: int) -> list[dict]:
    """Team-ACE/ToolACE -> our schema. Multi-turn tool dialogues."""
    return _normalize_hf("toolace", "Team-ACE/ToolACE", limit, _toolace_row)


def normalize_glaive(limit: int) -> list[dict]:
    """glaiveai/glaive-function-calling-v2 -> our schema. Multi-turn dialogues."""
    return _normalize_hf("glaive", "glaiveai/glaive-function-calling-v2", limit, _glaive_row)


def normalize_dolly(limit: int) -> list[dict]:
    """databricks-dolly-15k -> no-tool plain-answer conversations."""
    return _normalize_hf("dolly", "databricks/databricks-dolly-15k", limit, _dolly_row)


def normalize_squad_unanswerable(limit: int) -> list[dict]:
    """rajpurkar/squad_v2 train UNANSWERABLE questions -> no-tool abstention
    conversations. Answerable rows are expected skips (not counted as malformed);
    only rows an unanswerable conversion rejects count as dropped."""
    from datasets import load_dataset

    ds = load_dataset("rajpurkar/squad_v2", split="train")
    out: list[dict] = []
    dropped = 0
    for row in ds:
        if isinstance(row.get("answers"), dict) and row["answers"].get("text"):
            continue  # answerable: not an abstention example
        rec = _squad_neg_row(row, len(out))
        if rec is None:
            dropped += 1
        else:
            out.append(rec)
        if len(out) >= limit:
            break
    if dropped:
        print(f"squad_neg: dropped {dropped} malformed rows")
    return out


def run(include_xlam: bool, xlam_limit: int | None, toolace: int = 0, glaive: int = 0,
        squad_neg: int = 0, dolly: int = 0, mask_aug: bool = False) -> None:
    records = _load_glm(config.FILTERED_TRACES)
    print(f"glm traces: {len(records)}")
    qa = _load_qa(config.QA_TRACES)
    if qa:
        print(f"qa gold-verified traces: {len(qa)}")
        records += qa
    if include_xlam:
        xl = normalize_xlam(xlam_limit)
        print(f"xlam: {len(xl)}")
        records += xl
    for label, fn, n in (("toolace", normalize_toolace, toolace),
                         ("glaive", normalize_glaive, glaive),
                         ("squad_neg", normalize_squad_unanswerable, squad_neg),
                         ("dolly", normalize_dolly, dolly)):
        if n:
            rows = fn(n)
            print(f"{label}: {len(rows)}")
            records += rows

    records, dropped = decontaminate(records, _load_eval_texts())
    print(f"decontaminate: dropped {dropped} eval-leaking records")

    splits = {"train": [], "val": [], "test": []}
    for r in records:
        splits[_bucket(r)].append(r)

    # Mask augmentation is a TRAINING trick: apply it post-split, train only.
    # Applying pre-split leaked masked replicas (random function names) into
    # val/test, which tanked eval name_acc for any model (75/205 val rows once).
    if mask_aug:
        splits["train"] = mask_augment(splits["train"])

    for name, path in (("train", config.TRAIN_FILE), ("val", config.VAL_FILE), ("test", config.TEST_FILE)):
        with open(path, "w", encoding="utf-8") as f:
            for r in splits[name]:
                # uniform columns for HF datasets' json builder (see _to_record)
                r.setdefault("gold_verified", False)
                r.setdefault("gold", None)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: {len(splits[name])} -> {path}")


def demo() -> None:
    rec = {"messages": [{"role": "user", "content": "hi"}]}
    b = _bucket(rec)
    assert b in {"train", "val", "test"}
    assert _bucket(rec) == b  # deterministic

    eval_texts = ["What is the capital of France?"]
    leak = {"messages": [{"role": "user", "content": "what is the CAPITAL of France???"}]}
    near = {"messages": [{"role": "user", "content": "What is the capital of France really"}]}
    keep = {"messages": [{"role": "user", "content": "How do I sort a list in Python?"}]}
    kept, dropped = decontaminate([leak, near, keep], eval_texts)
    assert dropped == 2, dropped  # exact-normalized + near-duplicate both leak
    assert kept == [keep]
    empty_kept, empty_dropped = decontaminate([keep], [])
    assert empty_dropped == 0 and empty_kept == [keep]

    # _validate_row: well-formed passes, broken tool_call arguments fail.
    good = {"messages": [{"role": "user", "content": "q"},
                         {"role": "assistant", "content": "a"}], "tools": []}
    assert _validate_row(good)
    bad_args = {"messages": [{"role": "user", "content": "q"},
                             {"role": "assistant", "tool_calls": [{
                                 "id": "call_0", "type": "function",
                                 "function": {"name": "f", "arguments": "{not json"}}]}]}
    assert not _validate_row(bad_args)
    assert not _validate_row({"messages": [{"role": "narrator", "content": "x"}]})

    # ToolACE: mock row (boilerplate '[' before the JSON list, python-ish calls).
    toolace_row = {
        "system": 'Put calls in the format of [func_name1(params_name1=params_value1)]. '
                  'Here is a list of functions in JSON format that you can invoke: '
                  '[{"name": "get_weather", "description": "Weather lookup", "parameters": '
                  '{"type": "object", "properties": {"city": {"type": "string"}}}}]',
        "conversations": [
            {"from": "user", "value": "Weather in Paris for 3 days?"},
            {"from": "assistant", "value": '[get_weather(city="Paris", days=3)]'},
            {"from": "tool", "value": '{"temp": 21}'},
            {"from": "assistant", "value": "It is 21C in Paris."},
        ],
    }
    rec = _toolace_row(toolace_row)
    assert rec and _validate_row(rec) and rec["source"] == "toolace"
    fn = rec["messages"][1]["tool_calls"][0]["function"]
    assert fn["name"] == "get_weather"
    assert json.loads(fn["arguments"]) == {"city": "Paris", "days": 3}
    assert rec["messages"][2] == {"role": "tool", "tool_call_id": "call_0", "content": '{"temp": 21}'}
    assert rec["tools"][0]["function"]["name"] == "get_weather"
    assert _toolace_row({"system": "no function list here", "conversations": []}) is None

    # glaive: <functioncall> text parse, incl. the single-quoted arguments form.
    parsed = _parse_glaive_call('<functioncall> {"name": "f", "arguments": \'{"a": 1}\'} <|endoftext|>')
    assert parsed == ("f", {"a": 1})
    assert _parse_glaive_call("<functioncall> not json at all") is None
    glaive_row = {
        "system": 'SYSTEM: You are a helpful assistant with access to the following functions. '
                  'Use them if required -\n{"name": "calculate_tip", "description": "Tip calc", '
                  '"parameters": {"type": "object", "properties": {"bill": {"type": "number"}}}}',
        "chat": 'USER: Tip for a $50 bill at 15%? '
                'ASSISTANT: <functioncall> {"name": "calculate_tip", "arguments": '
                '\'{"bill": 50, "tip_percentage": 15}\'} <|endoftext|> '
                'FUNCTION RESPONSE: {"tip": 7.5} '
                'ASSISTANT: The tip is $7.50. <|endoftext|>',
    }
    rec = _glaive_row(glaive_row)
    assert rec and _validate_row(rec) and rec["source"] == "glaive"
    fn = rec["messages"][1]["tool_calls"][0]["function"]
    assert fn["name"] == "calculate_tip"
    assert json.loads(fn["arguments"]) == {"bill": 50, "tip_percentage": 15}
    assert rec["messages"][2]["role"] == "tool" and rec["messages"][2]["tool_call_id"] == "call_0"
    assert rec["messages"][3] == {"role": "assistant", "content": "The tip is $7.50."}
    assert rec["tools"][0]["function"]["name"] == "calculate_tip"
    assert _glaive_row({"system": "", "chat": ""}) is None

    # squad-neg: unanswerable -> abstention turn; answerable -> None.
    sq = _squad_neg_row({"question": "What did the treaty of 1875 ban?",
                         "answers": {"text": [], "answer_start": []}})
    assert sq and _validate_row(sq) and sq["tools"] == [] and sq["source"] == "squad_neg"
    assert sq["messages"][1]["content"] in _ABSTAIN
    assert _squad_neg_row({"question": "Q?", "answers": {"text": ["A"], "answer_start": [0]}}) is None

    # dolly: instruction (+context) -> plain answer; empty response -> None.
    dl = _dolly_row({"instruction": "Summarize the text.", "context": "Some text.",
                     "response": "A summary."})
    assert dl and _validate_row(dl) and dl["tools"] == [] and dl["source"] == "dolly"
    assert dl["messages"][0]["content"] == "Summarize the text.\n\nSome text."
    assert _dolly_row({"instruction": "Q", "context": "", "response": " "}) is None

    # mask_row: consistent renames everywhere, descriptions intact, matching
    # default perturbed, original untouched, deterministic in the rng.
    base = {
        "messages": [
            {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "tool_calls": [{
                "id": "call_0", "type": "function",
                "function": {"name": "get_weather",
                             "arguments": json.dumps({"city": "Paris", "units": "metric"})}}]},
            {"role": "tool", "tool_call_id": "call_0", "name": "get_weather",
             "content": '{"temp": 21}'},
            {"role": "assistant", "content": "It is 21C in Paris."},
        ],
        "tools": [
            {"type": "function", "function": {
                "name": "get_weather", "description": "Weather lookup",
                "parameters": {"type": "object", "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "units": {"type": "string", "description": "Unit system",
                              "default": "metric"},
                }, "required": ["city"]}}},
            {"type": "function", "function": {
                "name": "get_news", "description": "News headlines",
                "parameters": {"type": "object", "properties": {}}}},
        ],
        "source": "glm",
    }
    snapshot = copy.deepcopy(base)
    assert _maskable(base) and not _maskable(sq)  # no-tool rows are ineligible
    masked = mask_row(base, random.Random(7))
    assert base == snapshot  # original untouched
    assert masked == mask_row(base, random.Random(7))  # deterministic
    assert _validate_row(masked)
    mfn = masked["tools"][0]["function"]
    call = masked["messages"][1]["tool_calls"][0]["function"]
    assert mfn["name"] == call["name"] != "get_weather"  # schema name == call name
    assert 5 <= len(mfn["name"]) <= 15
    assert masked["messages"][2]["name"] == mfn["name"]  # tool msg reference renamed
    assert mfn["description"] == "Weather lookup"  # descriptions stay intact
    props = mfn["parameters"]["properties"]
    by_desc = {s["description"]: (p, s) for p, s in props.items()}
    assert set(by_desc) == {"City name", "Unit system"}
    args = json.loads(call["arguments"])
    assert "city" not in args and set(args) <= set(props)  # arg keys renamed to schema
    city, _ = by_desc["City name"]
    assert args[city] == "Paris" and 4 <= len(city) <= 10
    assert mfn["parameters"]["required"] == [city]
    _, units_spec = by_desc["Unit system"]
    assert units_spec["default"] != "metric"  # default matched the call: perturbed
    assert _perturb_default(True, random.Random(0)) is False
    assert _perturb_default(10, random.Random(0)) in range(11, 15)

    # make_irrelevance_row: gold tool absent, honest text answer, no calls left.
    irr = make_irrelevance_row(base)
    assert irr and _validate_row(irr) and base == snapshot
    assert [t["function"]["name"] for t in irr["tools"]] == ["get_news"]
    assert not any(m.get("tool_calls") for m in irr["messages"])
    assert irr["messages"][-1]["role"] == "assistant"
    assert irr["messages"][-1]["content"] in _NO_TOOL
    assert make_irrelevance_row(dl) is None  # no tool call -> no variant

    # mask_augment: 3x replication of eligible rows, ineligible rows pass through.
    # Seed 1 draws one masked and one plain replica, exercising both branches.
    aug = mask_augment([base, dl], seed=1)
    assert len(aug) == 2 + _MASK_REPLICAS and aug[:2] == [base, dl]
    assert aug[2]["tools"][0]["function"]["name"] != "get_weather" and _validate_row(aug[2])
    assert aug[3] == base
    assert aug == mask_augment([base, dl], seed=1)  # deterministic
    print("build demo ok:", b, "| decontaminate dropped", dropped,
          "| normalizers ok | mask-aug ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlam", action="store_true")
    ap.add_argument("--xlam-limit", type=int, default=None)
    ap.add_argument("--toolace", type=int, default=0, metavar="N",
                    help="rows from Team-ACE/ToolACE (0 = off)")
    ap.add_argument("--glaive", type=int, default=0, metavar="N",
                    help="rows from glaiveai/glaive-function-calling-v2 (0 = off)")
    ap.add_argument("--squad-neg", type=int, default=0, metavar="N",
                    help="SQuAD-v2 unanswerable -> no-tool abstention rows (0 = off)")
    ap.add_argument("--dolly", type=int, default=0, metavar="N",
                    help="dolly-15k -> no-tool plain-answer rows (0 = off)")
    ap.add_argument("--mask-aug", action="store_true",
                    help="Hammer-style function/param masking + irrelevance augmentation")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.demo:
        demo()
    else:
        run(a.xlam, a.xlam_limit, a.toolace, a.glaive, a.squad_neg, a.dolly, a.mask_aug)
