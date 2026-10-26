"""BFCL-style external tool-calling benchmark.

Our own eval.py measures the student against our own tool distribution. This adds
the Berkeley Function-Calling Leaderboard (BFCL) as a STANDARD, externally
comparable scoreboard for the AST (abstract-syntax) categories: simple, parallel,
multiple.

Pipeline per item: map the BFCL function schema -> the OpenAI/Qwen tools format
the student expects, generate with the same model-load + XML parsing as eval.py
(reuses eval._load / eval._gen / eval.parse_tool_calls), then AST-match the parsed
call against ground truth (function name + required args present + arg values
match where checkable). Reports per-category accuracy plus overall.

Data: tries HuggingFace first (defensive: a couple of ids / load strategies, and
a clear error listing what to pass on failure). Falls back to a local --data
jsonl in the {question|query, functions|tools, ground_truth} shape.

  python -m toolsmith.eval_bfcl --model outputs/sft --category all --limit 50
  python -m toolsmith.eval_bfcl --model outputs/sft --data bfcl_simple.jsonl
  python -m toolsmith.eval_bfcl --demo
"""
from __future__ import annotations

import argparse
import json

from . import config

DEFAULT_CATEGORIES = ["simple", "parallel", "multiple"]
DEFAULT_HF_IDS = ["gorilla-llm/Berkeley-Function-Calling-Leaderboard"]

# BFCL uses a slightly different type vocabulary than JSON Schema; normalize it so
# the student's chat template (which expects OpenAI/Qwen tools) accepts the specs.
_TYPE_MAP = {"dict": "object", "float": "number", "tuple": "array", "any": None}


# --------------------------------------------------------------------------- #
# BFCL function schema -> OpenAI/Qwen tools format (pure logic, self-checked)
# --------------------------------------------------------------------------- #
def _convert_schema(node):
    """Recursively rewrite BFCL type names to JSON Schema, keeping everything else."""
    if not isinstance(node, dict):
        return node
    out: dict = {}
    for k, v in node.items():
        if k == "type":
            t = _TYPE_MAP.get(v, v)
            if t is not None:  # "any" -> drop the constraint entirely
                out["type"] = t
        elif k == "properties" and isinstance(v, dict):
            out["properties"] = {pk: _convert_schema(pv) for pk, pv in v.items()}
        elif k == "items":
            out["items"] = _convert_schema(v)
        else:
            out[k] = v
    return out


def bfcl_function_to_tool(fn: dict) -> dict:
    """One BFCL function schema -> one OpenAI/Qwen tool spec."""
    params = fn.get("parameters") or {"type": "object", "properties": {}}
    schema = _convert_schema(params)
    schema.setdefault("type", "object")
    schema.setdefault("properties", {})
    return {"type": "function", "function": {
        "name": fn["name"],
        "description": fn.get("description", ""),
        "parameters": schema,
    }}


# --------------------------------------------------------------------------- #
# AST matching against BFCL ground truth (pure logic, self-checked)
# --------------------------------------------------------------------------- #
def _normalize_gold(gt) -> list[tuple[str, dict]]:
    """Normalize BFCL ground truth into [(name, {arg: [acceptable_values]})].

    Handles both shapes seen in the wild:
      A) possible-answer:  [{"fn": {"arg": [v1, v2]}}]  (arg -> list of options)
      B) actual call:      [{"name": "fn", "arguments": {"arg": v}}]
    """
    out: list[tuple[str, dict]] = []
    for e in (gt if isinstance(gt, list) else [gt]):
        if not isinstance(e, dict):
            continue
        if "name" in e and ("arguments" in e or "args" in e):  # shape B
            args = e.get("arguments") or e.get("args") or {}
            out.append((e["name"], {k: [v] for k, v in args.items()}))
            continue
        for fname, argmap in e.items():  # shape A
            spec = {}
            if isinstance(argmap, dict):
                for arg, vals in argmap.items():
                    spec[arg] = vals if isinstance(vals, list) else [vals]
            out.append((fname, spec))
    return out


def _eq(a, b) -> bool:
    """Loose equality: exact, then numeric, then case/whitespace-folded string."""
    if a == b:
        return True
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return str(a).strip().lower() == str(b).strip().lower()


def _value_ok(pred_val, acceptable: list) -> bool:
    if not acceptable:  # no checkable ground-truth value -> accept
        return True
    return any(_eq(pred_val, a) for a in acceptable)


def _call_matches(pred: dict, name: str, arg_spec: dict) -> bool:
    if pred.get("name") != name:
        return False
    pargs = pred.get("arguments") or {}
    for arg, acceptable in arg_spec.items():
        optional = isinstance(acceptable, list) and "" in acceptable
        if arg not in pargs:
            if optional:  # BFCL marks optional args with "" among the options
                continue
            return False
        if not _value_ok(pargs[arg], acceptable):
            return False
    for arg in pargs:  # no hallucinated arguments
        if arg not in arg_spec:
            return False
    return True


def ast_match(preds: list[dict], gold: list[tuple[str, dict]]) -> bool:
    """True iff each gold call is satisfied by a distinct predicted call and the
    call counts match (so a parallel item needs exactly its calls, no more)."""
    if not gold:
        return len(preds) == 0
    if len(preds) != len(gold):
        return False
    used = [False] * len(preds)
    for name, arg_spec in gold:
        hit = False
        for i, p in enumerate(preds):
            if not used[i] and _call_matches(p, name, arg_spec):
                used[i] = hit = True
                break
        if not hit:
            return False
    return True


# --------------------------------------------------------------------------- #
# item field extraction
# --------------------------------------------------------------------------- #
def _as_list(x) -> list:
    return x if isinstance(x, list) else [x]


def _row_fields(row: dict):
    """Pull (question, functions, ground_truth) tolerating BFCL key variants."""
    q = row.get("question", row.get("query"))
    fns = row.get("function", row.get("functions", row.get("tools")))
    gt = row.get("ground_truth", row.get("possible_answer", row.get("answer")))
    return q, fns, gt


def _build_messages(question) -> list[dict]:
    """BFCL 'question' is a string, a message list, or a list of conversations."""
    if isinstance(question, str):
        return [{"role": "user", "content": question}]
    if isinstance(question, list):
        if question and isinstance(question[0], list):  # [[...conversation...]]
            question = question[0]
        return [m for m in question if isinstance(m, dict) and "role" in m]
    return []


# --------------------------------------------------------------------------- #
# data loading (HF first, local jsonl fallback)
# --------------------------------------------------------------------------- #
def _to_rows(ds) -> list[dict]:
    from datasets import DatasetDict
    if isinstance(ds, DatasetDict):
        ds = ds[next(iter(ds.keys()))]
    return list(ds)


def _load_bfcl_hf(category: str, hf_ids: list[str]) -> list[dict]:
    from datasets import load_dataset
    file_tmpls = [f"BFCL_v3_{category}.json", f"BFCL_v2_{category}.json",
                  f"gorilla_openfunctions_v1_test_{category}.json"]
    tried: list[str] = []
    for hid in hf_ids:
        for kw in ({"name": category}, {"split": category}):
            try:
                return _to_rows(load_dataset(hid, **kw))
            except Exception as e:  # id/config/split combos vary across releases
                tried.append(f"{hid} {kw}: {type(e).__name__}: {e}")
        for tmpl in file_tmpls:
            try:
                return list(load_dataset(hid, data_files=tmpl, split="train"))
            except Exception as e:
                tried.append(f"{hid} data_files={tmpl}: {type(e).__name__}: {e}")
    raise RuntimeError(
        "Could not load BFCL from HuggingFace. Attempts:\n  " + "\n  ".join(tried) +
        "\n\nFix: pass --hf-id <correct dataset id>, or --data PATH.jsonl with rows "
        "in the {question|query, functions|tools, ground_truth} shape.")


def _load_bfcl(category: str, limit: int | None, data_path: str | None,
               hf_ids: list[str]) -> list[dict]:
    if data_path:
        with open(data_path, encoding="utf-8") as f:
            rows = [json.loads(l) for l in f if l.strip()]
        if category not in (None, "all", "local"):  # filter if the file tags category
            rows = [r for r in rows if r.get("category", category) == category]
    else:
        rows = _load_bfcl_hf(category, hf_ids)
    if limit:
        rows = rows[:limit]
    return rows


# --------------------------------------------------------------------------- #
# runner (needs the model)
# --------------------------------------------------------------------------- #
def evaluate(model_dir: str, categories: list[str], limit: int | None,
             data_path: str | None, hf_ids: list[str]) -> dict:
    from .eval import _gen, _load, parse_tool_calls

    model, tok = _load(model_dir)
    per_cat: dict[str, dict] = {}
    for cat in categories:
        rows = _load_bfcl(cat, limit, data_path, hf_ids)
        correct = total = skipped = 0
        for row in rows:
            q, fns, gt = _row_fields(row)
            gold = _normalize_gold(gt)
            if not fns or not gold:  # unscoreable (e.g. HF prompts without answers)
                skipped += 1
                continue
            tools = [bfcl_function_to_tool(f) for f in _as_list(fns)]
            text = _gen(model, tok, _build_messages(q), tools, max_new=256)
            preds = parse_tool_calls(text)
            total += 1
            correct += int(ast_match(preds, gold))
        per_cat[cat] = {"correct": correct, "total": total, "skipped": skipped,
                        "accuracy": round(correct / max(total, 1), 4)}
    return per_cat


def _report(model_dir: str, per_cat: dict) -> None:
    print(f"\n=== BFCL (AST) [{model_dir}] ===")
    tot = cor = 0
    for cat, r in per_cat.items():
        tot += r["total"]
        cor += r["correct"]
        print(f"  {r['accuracy']:.3f}  ({r['correct']}/{r['total']})"
              f"  {cat}" + (f"  [skipped {r['skipped']}]" if r["skipped"] else ""))
    print(f"  {cor / max(tot, 1):.3f}  ({cor}/{tot})  OVERALL")


# --------------------------------------------------------------------------- #
# demo: pure-logic self-check (no network, no GPU)
# --------------------------------------------------------------------------- #
def demo() -> None:
    # BFCL function schema -> OpenAI/Qwen tool: types remapped, nesting preserved.
    fn = {"name": "calc_area", "description": "area of a triangle",
          "parameters": {"type": "dict", "properties": {
              "base": {"type": "integer"},
              "height": {"type": "float"},
              "unit": {"type": "string"},
              "opts": {"type": "dict", "properties": {"round": {"type": "boolean"}}}},
              "required": ["base", "height"]}}
    tool = bfcl_function_to_tool(fn)
    params = tool["function"]["parameters"]
    assert tool["function"]["name"] == "calc_area"
    assert params["type"] == "object"                       # dict -> object
    assert params["properties"]["height"]["type"] == "number"   # float -> number
    assert params["properties"]["opts"]["type"] == "object"     # nested dict -> object
    assert params["properties"]["opts"]["properties"]["round"]["type"] == "boolean"

    # ground truth (possible-answer shape): unit optional (""), height any of two.
    gold = _normalize_gold([{"calc_area": {"base": [3], "height": [4, 4.0], "unit": ["cm", ""]}}])
    assert gold == [("calc_area", {"base": [3], "height": [4, 4.0], "unit": ["cm", ""]})]

    # correct call scores 1 (optional unit omitted; height coerced-numeric match)
    assert ast_match([{"name": "calc_area", "arguments": {"base": 3, "height": 4}}], gold)
    # wrong name scores 0
    assert not ast_match([{"name": "nope", "arguments": {"base": 3, "height": 4}}], gold)
    # missing required arg scores 0
    assert not ast_match([{"name": "calc_area", "arguments": {"base": 3}}], gold)
    # wrong arg value scores 0
    assert not ast_match([{"name": "calc_area", "arguments": {"base": 9, "height": 4}}], gold)
    # hallucinated extra arg scores 0
    assert not ast_match([{"name": "calc_area", "arguments": {"base": 3, "height": 4, "z": 1}}], gold)

    # parallel: two distinct calls required, counts must match, order-free.
    par = _normalize_gold([{"f": {"x": [1]}}, {"g": {"y": [2]}}])
    assert ast_match([{"name": "g", "arguments": {"y": 2}},
                      {"name": "f", "arguments": {"x": 1}}], par)
    assert not ast_match([{"name": "f", "arguments": {"x": 1}}], par)  # too few

    # ground-truth actual-call shape B also normalizes.
    assert _normalize_gold([{"name": "f", "arguments": {"x": 1}}]) == [("f", {"x": [1]})]

    # question shapes -> messages
    assert _build_messages("hi") == [{"role": "user", "content": "hi"}]
    assert _build_messages([[{"role": "user", "content": "hi"}]]) == [{"role": "user", "content": "hi"}]
    print("eval_bfcl demo ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(config.OUTPUTS / "sft"))
    ap.add_argument("--category", default="all",
                    help="simple|parallel|multiple|all (default all)")
    ap.add_argument("--limit", type=int, default=None, help="cap items per category")
    ap.add_argument("--data", default=None,
                    help="local jsonl fallback in {question, functions, ground_truth} shape")
    ap.add_argument("--hf-id", dest="hf_ids", action="append", default=None,
                    help="override HuggingFace dataset id (repeatable)")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.demo:
        demo()
    else:
        cats = DEFAULT_CATEGORIES if a.category == "all" else [a.category]
        if a.data and a.category == "all":  # flat file: one pass, avoid double counting
            cats = ["local"]
        _report(a.model, evaluate(a.model, cats, a.limit, a.data, a.hf_ids or DEFAULT_HF_IDS))
