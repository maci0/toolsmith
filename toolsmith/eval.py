"""Benchmark harness.

Two evals:
  1. Tool calling (default): over test.jsonl, feed context up to the first
     expected assistant tool call, generate, parse, score:
       name_acc, arg_valid, arg_exact, hallucination_rate,
       false_call_rate (called when none expected),
       missed_call_rate (no call when one expected).
  2. Long context (--needle): needle-in-haystack retrieval at target lengths
     (validate the 1M/2M claim).

Official BFCL is the external scoreboard; see README. This harness is the fast
local loop against your own tool distribution.

  python -m toolsmith.eval --model outputs/sft
  python -m toolsmith.eval --model outputs/sft --needle --lengths 131072 1000000
  python -m toolsmith.eval --demo
"""
from __future__ import annotations

import argparse
import ast
import json
import re

from jsonschema import Draft202012Validator

from . import config

_HERMES_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_QWEN_FN_RE = re.compile(r"<function=([^>\s]+)\s*>(.*?)</function>", re.DOTALL)
_QWEN_PARAM_RE = re.compile(r"<parameter=([^>\s]+)\s*>(.*?)</parameter>", re.DOTALL)
# Gemma emits a fenced ```tool_code block holding python-style call(s):
# `web_search(query="x", max_results=5)`. Match tool_code / tool_call / python /
# label-less fences; a ```json fence is left to the JSON fallback path below.
_GEMMA_FENCE_RE = re.compile(r"```(?:tool_code|tool_call|python)?[ \t]*\n?(.*?)```", re.DOTALL)
# gemma-4 fenceless form: `call:name{key:value, key:value}` (values unquoted).
_GEMMA_CALL_RE = re.compile(r"call:\s*([A-Za-z_]\w*)\s*\{(.*?)\}", re.DOTALL)


def _split_top(body: str) -> list[str]:
    """Split a `{k:v, k:v}` body on top-level commas, ignoring commas nested in
    quotes or brackets (gemma values are usually unquoted free text)."""
    out, buf, depth, quote = [], [], 0, ""
    for ch in body:
        if quote:
            if ch == quote:
                quote = ""
        elif ch in "'\"":
            quote = ch
        elif ch in "[{(":
            depth += 1
        elif ch in "]})":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            out.append("".join(buf))
            buf = []
            continue
        buf.append(ch)
    if buf:
        out.append("".join(buf))
    return [p for p in out if p.strip()]


def _coerce(v: str, schema_type=None):
    """Type one qwen3_coder parameter value (always raw text) against its JSON
    schema type. Only integer/number/boolean pull the value off its string; a
    string-typed param (or an unknown/absent/union type) keeps the raw text, so a
    numeric-looking string ("94103", "007", a phone number) stays a string. This
    matches how the vLLM server types args against the tool schema, keeping this
    runner in parity with eval_endpoint. Never raises: a value that does not fit
    the declared numeric/bool type falls back to the raw string, so one malformed
    model output can never abort the pass."""
    v = v.strip()
    try:
        if schema_type == "integer":
            return int(v)
        if schema_type == "number":
            return float(v)
        if schema_type == "boolean":
            low = v.lower()
            return low == "true" if low in ("true", "false") else v
    except (ValueError, TypeError):
        return v
    return v


def _param_types(tools, name) -> dict:
    """{param_name: json-schema type} for one tool, used for schema-aware typing.
    Missing tools / unknown name / typeless param -> empty or None, so _coerce
    keeps the raw string (parity with a string-typed or schema-less arg)."""
    for t in (tools or []):
        fn = t.get("function", {})
        if fn.get("name") == name:
            props = (fn.get("parameters") or {}).get("properties") or {}
            return {k: (v or {}).get("type") for k, v in props.items()}
    return {}


# --------------------------------------------------------------------------- #
# parsing + scoring (pure logic, self-checked)
# --------------------------------------------------------------------------- #
def parse_tool_calls(text: str, tools: list[dict] | None = None,
                     fmt: str = "qwen3_coder") -> list[dict]:
    """Extract [{name, arguments}] from a model's tool-call output.

    `fmt` selects the wire format (see tool_format_for), so the same agentic loop
    fairly drives models with different conventions:
      - "qwen3_coder" (default): Hermes JSON (<tool_call>{...}</tool_call>) OR
        qwen3_coder XML (<function=name><parameter=k>v</parameter></function>).
        Qwen3.5 emits the latter; both are parsed. This path is unchanged.
      - "gemma": a fenced ```tool_code block of python-style calls (see
        parse_gemma_calls), what Gemma-3/4 instruct models emit.

    When `tools` is given, parameter values (which arrive as untyped text) are
    typed against the matching tool's JSON schema: integer/number/boolean are
    coerced, everything else stays a raw string. This mirrors the vLLM server's
    schema-aware typing (eval_endpoint parity). Without `tools`, values stay raw
    strings. Malformed values never raise (see _coerce)."""
    if fmt == "gemma":
        return parse_gemma_calls(text, tools)
    calls = []
    for m in _HERMES_RE.finditer(text):
        try:
            obj = json.loads(m.group(1))
            calls.append({"name": obj.get("name"), "arguments": obj.get("arguments", {})})
        except json.JSONDecodeError:
            continue
    for m in _QWEN_FN_RE.finditer(text):
        name = m.group(1).strip()
        types = _param_types(tools, name)
        args = {k.strip(): _coerce(v, types.get(k.strip()))
                for k, v in _QWEN_PARAM_RE.findall(m.group(2))}
        calls.append({"name": name, "arguments": args})
    return calls


def _gemma_call_from_node(node, tools) -> dict | None:
    """One python-call AST node -> {name, arguments}, or None if it is not a
    keyword-style call. Argument values are real python literals (ast handles
    quoting/typing); a STRING literal is still run through schema-aware _coerce so
    a quoted-but-numeric arg (max_results="5") types like the qwen path, while a
    string-typed arg (zip="94103") stays a string. Non-literal values (rare) fall
    back to their source text."""
    if not isinstance(node, ast.Call):
        return None
    fn = node.func
    name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else None
    if name is None:
        return None
    types = _param_types(tools, name)
    args = {}
    for kw in node.keywords:
        if kw.arg is None:  # **kwargs unpack: nothing to name
            continue
        try:
            val = ast.literal_eval(kw.value)
        except (ValueError, SyntaxError, TypeError):
            val = ast.unparse(kw.value)
        if isinstance(val, str):
            val = _coerce(val, types.get(kw.arg))
        args[kw.arg] = val
    return {"name": name, "arguments": args}


def parse_gemma_calls(text: str, tools: list[dict] | None = None) -> list[dict]:
    """Extract [{name, arguments}] from Gemma's tool-call format: a fenced
    ```tool_code block containing python-style call(s), e.g.
    `convert(amount=200000.0, currency="USD")`. Multiple statements in one block
    yield multiple calls. If a block is not valid python it is retried as JSON
    ({"name":..,"arguments":..} or a list of those) to cover template variants
    that emit JSON inside the fence. Schema-aware typing via _coerce (see
    _gemma_call_from_node); never raises on malformed content."""
    calls = []
    # gemma-4 emits calls WITHOUT a fence: `call:name{key:value, key:value}` with
    # unquoted values (confirmed from real gemma-4-E2B-it output). Parse these first.
    for name, body in _GEMMA_CALL_RE.findall(text):
        args = {}
        for pair in _split_top(body):
            if ":" not in pair:
                continue
            k, v = pair.split(":", 1)
            k, v = k.strip(), v.strip().strip("'\"")
            args[k] = _coerce(v, _param_types(tools, name).get(k))
        if name in {t.get("function", {}).get("name") for t in (tools or [])} or not tools:
            calls.append({"name": name, "arguments": args})
    if calls:
        return calls
    for block in _GEMMA_FENCE_RE.findall(text):
        block = block.strip()
        parsed = []
        try:
            tree = ast.parse(block, mode="exec")
        except SyntaxError:
            tree = None
        if tree is not None:
            for stmt in tree.body:
                call = _gemma_call_from_node(stmt.value, tools) if isinstance(stmt, ast.Expr) else None
                if call is not None:
                    parsed.append(call)
        if not parsed:  # not python -> try a JSON tool call inside the fence
            try:
                obj = json.loads(block)
            except json.JSONDecodeError:
                obj = None
            for o in (obj if isinstance(obj, list) else [obj] if obj is not None else []):
                if isinstance(o, dict) and o.get("name"):
                    parsed.append({"name": o["name"], "arguments": o.get("arguments", {})})
        calls.extend(parsed)
    return calls


def tool_format_for(model_dir_or_id) -> str:
    """Pick a model's tool-call format from its id / path / tokenizer, so serve
    and eval run the SAME agentic loop for either model with no config:
    'gemma' for Gemma (tool_code fences), else 'qwen3_coder' (the default XML/
    Hermes path that Qwen3.5 emits). Accepts a string id/dir or any object with a
    `name_or_path` (a tokenizer/model), so callers can pass whatever they have."""
    ident = str(getattr(model_dir_or_id, "name_or_path", model_dir_or_id)).lower()
    return "gemma" if "gemma" in ident else "qwen3_coder"


def build_toolcall_prefix_allowed_tokens(tokenizer, tool_names, opener="<function="):
    """Build a `prefix_allowed_tokens_fn` for HF `model.generate` that greedily
    constrains the START of generation to a valid qwen3_coder tool-call header:
    the literal `<function=` opener followed by one of `tool_names`. Once a full
    `<function=NAME` header is emitted the constraint releases (all tokens
    allowed) so parameters generate freely.

    Minimal constrained-start, NOT a full grammar: it guarantees the small model
    commits to a real tool in the right syntax instead of chatting or
    hallucinating a name. For fully-validated calls prefer vLLM guided decoding
    (the primary route, see scripts/serve_vllm.sh). OPTIONAL: callers pass the
    returned fn only when a tool call is required; default generation is
    unchanged.

    Pure logic (no torch): builds a token trie over the allowed headers and
    tracks the prompt length per batch on first call, so the returned fn is
    self-contained and testable on a fake tokenizer.
    """
    names = sorted(set(tool_names))
    if not names:
        raise ValueError("tool_names must be non-empty")
    allowed = [tuple(tokenizer.encode(opener + n, add_special_tokens=False)) for n in names]
    vocab = getattr(tokenizer, "vocab_size", None) or len(tokenizer)
    all_ids = list(range(vocab))
    prompt_len: dict[int, int] = {}

    def fn(batch_id: int, input_ids) -> list[int]:
        ids = input_ids.tolist() if hasattr(input_ids, "tolist") else list(input_ids)
        start = prompt_len.setdefault(batch_id, len(ids))  # prompt len = first-call len
        suffix = tuple(ids[start:])
        k = len(suffix)
        nxt = {seq[k] for seq in allowed if len(seq) > k and seq[:k] == suffix}
        return sorted(nxt) if nxt else all_ids  # empty -> header done, release control

    return fn


def to_eval_example(rec: dict) -> dict | None:
    """Split a trace at its first assistant tool call -> (context, gold)."""
    msgs = rec["messages"]
    for i, m in enumerate(msgs):
        if m.get("role") == "assistant":
            tcs = m.get("tool_calls") or []
            if tcs:
                gold = [{"name": t["function"]["name"],
                         "arguments": json.loads(t["function"]["arguments"] or "{}")}
                        for t in tcs]
                return {"context": msgs[:i], "tools": rec["tools"], "gold": gold}
            return {"context": msgs[:i], "tools": rec["tools"], "gold": None}  # no-call
    return None


def _schema_for(tools: list[dict], name) -> dict | None:
    return next((t["function"]["parameters"] for t in tools
                 if t["function"]["name"] == name), None)


def score(pred: list[dict], gold: list[dict] | None, tool_names: set[str], tools: list[dict]) -> dict:
    r = dict(name_acc=0, arg_valid=0, arg_exact=0, hallucination=0,
             false_call=0, missed_call=0, is_call=int(gold is not None))
    if gold is None:
        r["false_call"] = int(len(pred) > 0)
        return r
    if not pred:
        r["missed_call"] = 1
        return r
    if len(gold) == 1:  # single-call: unchanged, positional on the first pred
        p, g = pred[0], gold[0]
        r["hallucination"] = int(p["name"] not in tool_names)
        r["name_acc"] = int(p["name"] == g["name"])
        if r["name_acc"]:
            schema = _schema_for(tools, p["name"])
            if schema is not None:
                r["arg_valid"] = int(not list(Draft202012Validator(schema).iter_errors(p["arguments"])))
            r["arg_exact"] = int(p["arguments"] == g["arguments"])
        return r
    # multi-call: order-free, set-style match with count enforced, mirroring
    # eval_bfcl.ast_match so a correct call set in any order scores full marks.
    r["hallucination"] = int(any(p["name"] not in tool_names for p in pred))
    if len(pred) != len(gold):  # count mismatch: names/args cannot all match
        return r
    used_name = [False] * len(pred)
    used_exact = [False] * len(pred)
    names_all = exact_all = valid_all = True
    for g in gold:
        ni = next((i for i, p in enumerate(pred)
                   if not used_name[i] and p["name"] == g["name"]), None)
        if ni is None:
            names_all = False
        else:
            used_name[ni] = True
            schema = _schema_for(tools, pred[ni]["name"])
            if schema is None or list(Draft202012Validator(schema).iter_errors(pred[ni]["arguments"])):
                valid_all = False
        ei = next((i for i, p in enumerate(pred) if not used_exact[i]
                   and p["name"] == g["name"] and p["arguments"] == g["arguments"]), None)
        if ei is None:
            exact_all = False
        else:
            used_exact[ei] = True
    r["name_acc"] = int(names_all)
    r["arg_exact"] = int(exact_all)
    r["arg_valid"] = int(names_all and valid_all)
    return r


# --------------------------------------------------------------------------- #
# runners (need the model)
# --------------------------------------------------------------------------- #
def _load(model_dir):
    import os

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    dev = "auto" if torch.cuda.is_available() else None
    # LoRA adapter dir? load base + adapter. Else a full model.
    if os.path.exists(os.path.join(model_dir, "adapter_config.json")):
        import json as _json

        from peft import PeftModel
        base_id = _json.load(open(os.path.join(model_dir, "adapter_config.json")))["base_model_name_or_path"]
        tok = AutoTokenizer.from_pretrained(model_dir)
        base = AutoModelForCausalLM.from_pretrained(base_id, dtype=dtype, device_map=dev)
        model = PeftModel.from_pretrained(base, model_dir)
    else:
        tok = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype, device_map=dev)
    # a saved VLM Processor breaks apply_chat_template on string content; use its
    # inner text tokenizer.
    tok = getattr(tok, "tokenizer", tok)
    model.eval()
    return model, tok


def _gen(model, tok, messages, tools, max_new=256, prefix_allowed_tokens_fn=None):
    from .tools import normalize_tool_args
    prompt = tok.apply_chat_template(normalize_tool_args(messages), tools=tools or None,
                                     add_generation_prompt=True, tokenize=False)
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    kw = dict(max_new_tokens=max_new, do_sample=False)
    if prefix_allowed_tokens_fn is not None:  # optional grammar-constrained start
        kw["prefix_allowed_tokens_fn"] = prefix_allowed_tokens_fn
    out = model.generate(**inputs, **kw)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def run_tool_eval(model_dir: str, constrain: bool = False) -> dict:
    model, tok = _load(model_dir)
    fmt = tool_format_for(model_dir)  # gemma vs qwen3_coder: same loop, right parser
    agg: dict[str, int] = {}
    calls = 0
    with open(config.TEST_FILE, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    for rec in rows:
        ex = to_eval_example(rec)
        if ex is None:
            continue
        names = {t["function"]["name"] for t in ex["tools"]}
        # constrain=True forces a valid `<function=NAME` header on EVERY example,
        # so it only makes sense on a must-call subset; leave off (default) to
        # keep false_call / missed_call metrics honest. The header grammar is
        # qwen3_coder-specific, so it only applies on that format.
        fn = (build_toolcall_prefix_allowed_tokens(tok, names)
              if constrain and names and fmt == "qwen3_coder" else None)
        text = _gen(model, tok, ex["context"], ex["tools"], prefix_allowed_tokens_fn=fn)
        s = score(parse_tool_calls(text, ex["tools"], fmt), ex["gold"], names, ex["tools"])
        calls += s["is_call"]
        for k, v in s.items():
            agg[k] = agg.get(k, 0) + v
    n = len(rows)
    c = max(calls, 1)
    # A zero denominator makes the affected metrics a vacuous 0.0, not a pass;
    # say so loudly instead of letting a clean 0.0 read as success.
    if n == 0:
        print(f"[warn] {config.TEST_FILE} produced no eval examples; all metrics are a vacuous 0.0, not a pass")
    elif calls == 0:
        print("[warn] no expected tool calls in the eval set; name_acc/arg_valid/arg_exact/"
              "hallucination/missed_call denominators are 0, so their 0.0 is vacuous")
    metrics = {
        "name_acc": round(agg.get("name_acc", 0) / c, 4),
        "arg_valid": round(agg.get("arg_valid", 0) / c, 4),
        "arg_exact": round(agg.get("arg_exact", 0) / c, 4),
        "hallucination": round(agg.get("hallucination", 0) / c, 4),
        "false_call": round(agg.get("false_call", 0) / max(n - calls, 1), 4),
        "missed_call": round(agg.get("missed_call", 0) / c, 4),
        "n": n, "expected_calls": calls,
    }
    print(f"[{model_dir}] {metrics}")
    return metrics


def run_needle(model_dir: str, lengths: list[int], depths: list[float]) -> None:
    model, tok = _load(model_dir)
    filler = "The sky was clear and the road stretched on. "
    for L in lengths:
        for d in depths:
            secret = 4242 + int(d * 100)
            needle = f" The magic access code is {secret}. "
            reps = max(1, L // len(tok(filler)["input_ids"]))
            body = filler * reps
            cut = int(len(body) * d)
            doc = body[:cut] + needle + body[cut:]
            q = "What is the magic access code? Answer with the number only."
            out = _gen(model, tok, [{"role": "user", "content": doc + "\n\n" + q}], None, max_new=16)
            hit = str(secret) in out
            print(f"len~{L:>9} depth {d:.2f}: {'HIT' if hit else 'miss'}  -> {out.strip()[:40]}")


def demo() -> None:
    tools = [{"type": "function", "function": {"name": "web_search",
              "parameters": {"type": "object", "properties": {
                  "query": {"type": "string"},
                  "max_results": {"type": "integer"},
                  "zip": {"type": "string"}},
                  "required": ["query"], "additionalProperties": False}}}]
    names = {"web_search"}
    txt = '<tool_call>{"name": "web_search", "arguments": {"query": "x"}}</tool_call>'
    pred = parse_tool_calls(txt)
    assert pred == [{"name": "web_search", "arguments": {"query": "x"}}]
    # qwen3_coder XML format (what Qwen3.5 actually emits). Typing is schema-aware:
    # max_results (integer) becomes an int.
    qwen = "<function=web_search><parameter=query>x</parameter><parameter=max_results>5</parameter></function>"
    qp = parse_tool_calls(qwen, tools)
    assert qp == [{"name": "web_search", "arguments": {"query": "x", "max_results": 5}}], qp
    # FIX 1: a STRING-typed param whose value looks numeric stays a string (zip
    # "94103"), matching the server; without a schema it also stays a raw string.
    zc = "<function=web_search><parameter=query>x</parameter><parameter=zip>94103</parameter></function>"
    want_zip = [{"name": "web_search", "arguments": {"query": "x", "zip": "94103"}}]
    assert parse_tool_calls(zc, tools) == want_zip, parse_tool_calls(zc, tools)
    assert parse_tool_calls(zc) == want_zip                    # no schema -> raw string
    # FIX 2: a malformed value for a numeric param never crashes; falls back to raw.
    bad = "<function=web_search><parameter=query>x</parameter><parameter=max_results>--5</parameter></function>"
    assert parse_tool_calls(bad, tools) == [{"name": "web_search",
        "arguments": {"query": "x", "max_results": "--5"}}], parse_tool_calls(bad, tools)
    sup = "<function=web_search><parameter=query>x</parameter><parameter=max_results>SUPER2</parameter></function>"
    assert parse_tool_calls(sup, tools)[0]["arguments"]["max_results"] == "SUPER2"

    # GEMMA: a fenced ```tool_code python-style call parses to the SAME shape.
    # Schema-aware typing via _coerce: max_results (integer) -> int; query stays a
    # string. Passing fmt="gemma" (or parse_gemma_calls) routes to the new parser.
    gemma = '```tool_code\nweb_search(query="x", max_results=5)\n```'
    gp = parse_tool_calls(gemma, tools, fmt="gemma")
    assert gp == [{"name": "web_search", "arguments": {"query": "x", "max_results": 5}}], gp
    assert parse_gemma_calls(gemma, tools) == gp
    # a quoted-but-numeric arg types like qwen; a string-typed zip stays a string.
    gz = '```tool_code\nweb_search(query="x", max_results="5", zip="94103")\n```'
    assert parse_gemma_calls(gz, tools) == [{"name": "web_search",
        "arguments": {"query": "x", "max_results": 5, "zip": "94103"}}], parse_gemma_calls(gz, tools)
    # multiple calls in one fence -> multiple parsed calls.
    gm = '```tool_code\nweb_search(query="a")\nweb_search(query="b")\n```'
    assert [c["arguments"]["query"] for c in parse_gemma_calls(gm)] == ["a", "b"]
    # JSON-in-fence template variant still parses.
    gj = '```tool_code\n{"name": "web_search", "arguments": {"query": "x"}}\n```'
    assert parse_gemma_calls(gj) == [{"name": "web_search", "arguments": {"query": "x"}}], parse_gemma_calls(gj)
    # non-tool prose never yields a call; the qwen parser is untouched by fmt.
    assert parse_gemma_calls("just some text, no fence") == []
    assert parse_tool_calls(qwen, tools) == qp  # default fmt path byte-identical

    # DETECTOR: gemma id -> gemma; qwen id / plain dir -> qwen3_coder.
    assert tool_format_for("google/gemma-4-E2B-it") == "gemma"
    assert tool_format_for("Qwen/Qwen3.5-0.8B") == "qwen3_coder"
    assert tool_format_for("outputs/sft") == "qwen3_coder"

    class _NP:  # object carrying name_or_path (a tokenizer/model stands in)
        name_or_path = "google/gemma-4-E2B-it"
    assert tool_format_for(_NP()) == "gemma"

    gold = [{"name": "web_search", "arguments": {"query": "x"}}]
    s = score(pred, gold, names, tools)
    assert s["name_acc"] and s["arg_valid"] and s["arg_exact"]
    # hallucinated tool
    assert score([{"name": "nope", "arguments": {}}], gold, names, tools)["hallucination"]
    # false call on a no-call example
    assert score(pred, None, names, tools)["false_call"]
    # missed call
    assert score([], gold, names, tools)["missed_call"]

    # FIX 3: multi-call scoring is order-free. Gold [f, g] answered [g, f] still
    # scores full name_acc / arg_exact / arg_valid (parity with eval_bfcl).
    tools2 = [{"type": "function", "function": {"name": "f", "parameters": {
                  "type": "object", "properties": {"x": {"type": "integer"}},
                  "required": ["x"], "additionalProperties": False}}},
              {"type": "function", "function": {"name": "g", "parameters": {
                  "type": "object", "properties": {"y": {"type": "integer"}},
                  "required": ["y"], "additionalProperties": False}}}]
    names2 = {"f", "g"}
    gold2 = [{"name": "f", "arguments": {"x": 1}}, {"name": "g", "arguments": {"y": 2}}]
    s2 = score([{"name": "g", "arguments": {"y": 2}}, {"name": "f", "arguments": {"x": 1}}],
               gold2, names2, tools2)
    assert s2["name_acc"] and s2["arg_exact"] and s2["arg_valid"] and not s2["hallucination"], s2
    # count mismatch (one call missing) fails name/exact, and is not a missed_call
    s3 = score([{"name": "f", "arguments": {"x": 1}}], gold2, names2, tools2)
    assert not s3["name_acc"] and not s3["arg_exact"] and not s3["missed_call"], s3
    # right names, one wrong value: order-free names match, exact does not
    s4 = score([{"name": "g", "arguments": {"y": 9}}, {"name": "f", "arguments": {"x": 1}}],
               gold2, names2, tools2)
    assert s4["name_acc"] and not s4["arg_exact"], s4

    # grammar-constrained tool-call header on a char-level fake tokenizer
    class _FakeTok:
        vocab_size = 256

        def encode(self, s, add_special_tokens=False):
            return [ord(c) for c in s]

    ftok = _FakeTok()
    cfn = build_toolcall_prefix_allowed_tokens(ftok, ["web_search", "code_exec"])
    prompt = ftok.encode("PROMPT")
    assert cfn(0, prompt) == [ord("<")]                       # forced opener start
    after = set(cfn(0, prompt + ftok.encode("<function=")))   # only valid tool starts
    assert after == {ord("w"), ord("c")} and ord("x") not in after
    assert len(cfn(0, prompt + ftok.encode("<function=web_search"))) == 256  # released
    print("eval demo ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(config.OUTPUTS / "sft"))
    ap.add_argument("--needle", action="store_true")
    ap.add_argument("--lengths", type=int, nargs="+", default=[131072, 1_000_000])
    ap.add_argument("--depths", type=float, nargs="+", default=[0.1, 0.5, 0.9])
    ap.add_argument("--constrain", action="store_true",
                    help="grammar-constrain the tool-call header (see build_toolcall_prefix_allowed_tokens)")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.demo:
        demo()
    elif a.needle:
        run_needle(a.model, a.lengths, a.depths)
    else:
        run_tool_eval(a.model, constrain=a.constrain)
