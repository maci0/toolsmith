"""Export the processed splits as a HIGH-QUALITY, HF-uploadable DatasetDict.

Turns data/processed/{train,val,test}.jsonl into a `datasets.DatasetDict` plus a
datasheet-style dataset card (README.md), applying export-time quality gates and
emitting a quality report. Decontamination against eval sets is already applied
upstream (see filter_traces.py + build_dataset.decontaminate); this stage does
schema validation, empty-turn / tool-arg checks, and content-hash dedup.

Default writes to disk only (save_to_disk + README.md). Pushing to the Hub is
opt-in and reads HF_TOKEN from the environment (never hardcoded).

  python -m toolsmith.export_dataset                       # write to disk + card
  python -m toolsmith.export_dataset --out-dir data/hf_export
  python -m toolsmith.export_dataset --push --repo-id you/toolsmith-traces
  python -m toolsmith.export_dataset --demo                # pure-logic self-check
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json

from . import config

# Records carry the OpenAI-portable schema {messages, tools, source} (see
# build_dataset.py). QA traces may additionally carry gold_verified / gold.
VALID_ROLES = {"system", "user", "assistant", "tool"}

# --- Free-form column: tool parameter schemas have conflicting types across rows
# (a `default` is 5 in one tool, false in another), which Arrow cannot unify into
# one struct. So `tools` is exported as a JSON-encoded string; decode with
# json.loads. Messages ARE uniformly typed and stay native. ---


# ----------------------------- quality gates -------------------------------- #

def check_row(rec: dict) -> tuple[bool, str]:
    """Predicate for a single export row. Returns (ok, reason).

    Rejects: missing/empty messages, missing tools field, malformed roles, empty
    assistant turns (no text AND no tool_calls), and tool-call arguments that are
    not valid JSON. Pure stdlib so it is testable in demo().
    """
    msgs = rec.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return False, "no messages"
    if not isinstance(rec.get("tools"), list):
        return False, "no tools field"

    for m in msgs:
        if not isinstance(m, dict):
            return False, "malformed message"
        role = m.get("role")
        if role not in VALID_ROLES:
            return False, "bad role"
        calls = m.get("tool_calls") or []
        if role == "assistant":
            content = m.get("content")
            has_text = isinstance(content, str) and content.strip()
            if not has_text and not calls:
                return False, "empty assistant turn"
        for tc in calls:
            raw = tc.get("function", {}).get("arguments")
            if isinstance(raw, dict):
                continue  # already-structured args are fine
            try:
                json.loads(raw or "{}")
            except (json.JSONDecodeError, TypeError):
                return False, "unparseable tool args"
    return True, ""


def content_hash(rec: dict) -> str:
    """Stable hash over messages, for dedup (matches filter_traces fingerprint)."""
    payload = json.dumps(rec.get("messages", []), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def gate(records: list[dict]) -> tuple[list[dict], collections.Counter]:
    """Apply check_row + dedup. Returns (kept, dropped_reasons)."""
    kept: list[dict] = []
    seen: set[str] = set()
    dropped: collections.Counter = collections.Counter()
    for rec in records:
        ok, why = check_row(rec)
        if not ok:
            dropped[why] += 1
            continue
        h = content_hash(rec)
        if h in seen:
            dropped["duplicate"] += 1
            continue
        seen.add(h)
        kept.append(rec)
    return kept, dropped


# ------------------------------- metrics ------------------------------------ #

def _has_reasoning(rec: dict) -> bool:
    return any(m.get("reasoning_content") for m in rec.get("messages", []))


def compute_metrics(kept: list[dict]) -> dict:
    """Aggregate stats over kept rows for the quality report + card."""
    tool_calls: collections.Counter = collections.Counter()
    sources: collections.Counter = collections.Counter()
    turns = 0
    reasoning = 0
    gold_present = 0
    gold_verified = 0
    for rec in kept:
        msgs = rec.get("messages", [])
        turns += len(msgs)
        if _has_reasoning(rec):
            reasoning += 1
        for m in msgs:
            for tc in m.get("tool_calls") or []:
                tool_calls[tc.get("function", {}).get("name", "?")] += 1
        sources[rec.get("source", "glm")] += 1
        if "gold_verified" in rec:
            gold_present += 1
            if rec["gold_verified"]:
                gold_verified += 1
    n = len(kept) or 1
    return {
        "n": len(kept),
        "avg_turns": round(turns / n, 2),
        "pct_reasoning": round(100 * reasoning / n, 1),
        "gold_present": gold_present,
        "pct_gold_verified": round(100 * gold_verified / gold_present, 1) if gold_present else None,
        "tool_calls": dict(tool_calls.most_common()),
        "sources": dict(sources),
    }


def format_report(per_split: dict[str, dict]) -> str:
    """Render the human-readable QUALITY REPORT for stdout."""
    lines = ["", "=== QUALITY REPORT ==="]
    for split, s in per_split.items():
        m = s["metrics"]
        lines.append(f"\n[{split}] kept {m['n']}, dropped {sum(s['dropped'].values())}")
        for reason, cnt in sorted(s["dropped"].items(), key=lambda x: -x[1]):
            lines.append(f"    drop {reason}: {cnt}")
        lines.append(f"    avg turns/record: {m['avg_turns']}")
        lines.append(f"    with reasoning_content: {m['pct_reasoning']}%")
        if m["pct_gold_verified"] is not None:
            lines.append(f"    gold_verified: {m['pct_gold_verified']}% of {m['gold_present']} gold rows")
        lines.append(f"    sources: {m['sources']}")
        if m["tool_calls"]:
            top = list(m["tool_calls"].items())[:8]
            lines.append("    tool-call distribution: " + ", ".join(f"{k}={v}" for k, v in top))
    return "\n".join(lines)


# ------------------------------- dataset card ------------------------------- #

def size_category(n: int) -> str:
    """HF size_categories bucket label for n rows."""
    for lim, label in (
        (1_000, "n<1K"),
        (10_000, "1K<n<10K"),
        (100_000, "10K<n<100K"),
        (1_000_000, "100K<n<1M"),
        (10_000_000, "1M<n<10M"),
    ):
        if n < lim:
            return label
    return "n>10M"


def _yaml_list(key: str, items: list[str]) -> str:
    body = "\n".join(f"  - {v}" for v in items)
    return f"{key}:\n{body}"


def render_frontmatter(meta: dict) -> str:
    """Render Hub YAML frontmatter from a plain dict (no yaml dep)."""
    blocks = [
        f"license: {meta['license']}",
        f"pretty_name: {meta['pretty_name']}",
        _yaml_list("task_categories", meta["task_categories"]),
        _yaml_list("language", meta["language"]),
        _yaml_list("size_categories", meta["size_categories"]),
        _yaml_list("tags", meta["tags"]),
    ]
    return "---\n" + "\n".join(blocks) + "\n---\n"


def _frontmatter_meta(total: int) -> dict:
    return {
        "license": "cc-by-4.0",
        "pretty_name": "Toolsmith Agentic Tool-Calling Traces",
        "task_categories": ["text-generation", "question-answering"],
        "language": ["en"],
        "size_categories": [size_category(total)],
        "tags": [
            "tool-use",
            "function-calling",
            "agentic",
            "retrieval-augmented",
            "distillation",
            "synthetic",
            "multi-turn",
        ],
    }


def build_card(per_split: dict[str, dict]) -> str:
    """Full datasheet-style README.md, including Hub YAML frontmatter."""
    total = sum(s["metrics"]["n"] for s in per_split.values())
    fm = render_frontmatter(_frontmatter_meta(total))

    split_rows = "\n".join(
        f"| {name} | {s['metrics']['n']} | {s['metrics']['avg_turns']} | "
        f"{s['metrics']['pct_reasoning']}% |"
        for name, s in per_split.items()
    )
    # Aggregate tool-call distribution across splits.
    agg: collections.Counter = collections.Counter()
    for s in per_split.values():
        agg.update(s["metrics"]["tool_calls"])
    tool_rows = "\n".join(f"| `{k}` | {v} |" for k, v in agg.most_common()) or "| (none) | 0 |"

    body = f"""# Toolsmith Agentic Tool-Calling Traces

Multi-teacher, tool-augmented agent trajectories for distilling a small
**retrieval-first** student model. Each example is a full conversation in the
portable OpenAI `messages` format, paired with the tool schemas the assistant
had available.

## The retrieval-first thesis

The target student is tiny (~0.8B). A model that small cannot reliably *recall*
facts, versions, prices, or "latest/current" state: its parametric knowledge is
thin and frozen. So instead of teaching it to answer from memory, these traces
teach it to **gather**: route to the right tool, discover unknown APIs/flags
before using them, chain retrieve-then-compute and search-then-verify steps, and
ground every claim in freshly retrieved, timestamped evidence. Tool use and
multi-hop retrieval are the capability; recall is deliberately not.

## Sources

- **Teachers (multi-teacher distillation):** GLM-5.2 (`z.ai`) and Grok
  (`x.ai`), round-robined so no single teacher's bias dominates. Traces are
  tagged by `source`.
- **Capability domains:** seeds span the project's capability prompts (code
  search, multi-hop QA, data wrangling, retrieval, verification, abstain / "no
  tool needed" negatives, and more), so the tool distribution matches the
  student's real deployment surface rather than a generic benchmark.
- **Optional supplements (not included here by default):** curated HF sets such
  as `Salesforce/xlam-function-calling-60k` can be blended in via
  `build_dataset.py --xlam` for scale and format diversity.

## How the traces were generated

- **Agentic rollouts:** teachers drive a real tool loop (search -> read ->
  refine -> compute -> answer), not single-shot function-call labels.
- **Docker-sandboxed tools:** code, shell, and networked tools execute for real
  in isolated, resource-capped sibling containers; RAG runs host-side. The
  assistant sees genuine tool observations, so the traces reflect real tool
  behavior and error recovery.
- **Best-of-N rejection sampling:** N trajectories are sampled per seed and the
  top-scoring one is kept (`generate_traces.score_trajectory`).
- **Gold verification (QA traces):** QA trajectories are kept only when the
  final answer matches the gold reference (loose containment or token-F1), and
  are tagged `gold_verified` / `gold` when present.

## Quality pipeline

Two stages, both reproducible:

1. **Upstream (`filter_traces.py`):** drop generation errors, schema-invalid or
   unknown-tool calls, and trajectories with no final assistant answer; dedup by
   content hash. **Decontamination** against the eval sets (`qa_eval.jsonl` and
   the held-out test split) is applied in `build_dataset.decontaminate` via
   exact normalized-token match plus Jaccard >= 0.8 near-duplicate detection.
2. **Export gates (this file):** valid schema (messages + tools present, roles
   well-formed), no empty assistant turns, tool-call arguments parse as JSON,
   and a second content-hash dedup. Dropped rows are counted by reason in the
   quality report below.

## Splits

Deterministic content-hash bucketing (~90/5/5) keeps re-runs stable and splits
disjoint.

| split | rows | avg turns/record | % with reasoning_content |
|---|---|---|---|
{split_rows}

## Tool-call distribution

| tool | calls |
|---|---|
{tool_rows}

## Schema

Each row:

| field | type | description |
|---|---|---|
| `messages` | list of message objects | OpenAI-format conversation. |
| `tools` | JSON string | The OpenAI `tools` array available to the assistant, JSON-encoded (tool parameter schemas are free-form, so this column is a string). Decode with `json.loads`. |
| `source` | string | Teacher that produced the trace (`glm`, `grok`, or a supplement id like `xlam`). |
| `gold_verified` | bool or null | For QA traces: final answer matched the gold reference. Null when not a gold-verified trace. |
| `gold` | string or null | The gold reference answer, when applicable. |

Message object fields: `role` (`system`/`user`/`assistant`/`tool`), `content`
(string), `reasoning_content` (teacher chain-of-thought, when present),
`tool_call_id` (on `tool` messages), and `tool_calls` (list of
`{{id, type, function: {{name, arguments}}}}` on assistant messages, where
`arguments` is a JSON string).

```python
from datasets import load_from_disk
ds = load_from_disk("<export_dir>")
row = ds["train"][0]
import json
tools = json.loads(row["tools"])   # tools is a JSON string
```

## Intended use

- SFT / knowledge distillation of small agentic tool-callers.
- Studying retrieval-first, multi-hop, tool-augmented reasoning.
- Sourcing multi-turn tool-use, verification, and abstain behaviors.

## Limitations and biases

- **Teacher-derived:** trajectories inherit the teachers' biases, errors, and
  stylistic tics. "Gold-verified" bounds final-answer correctness but not every
  intermediate step.
- **Synthetic tool distribution:** tools reflect this project's registry, not a
  universal API set. Off-distribution tools may not transfer.
- **English-centric.** Coverage of low-resource languages is minimal.
- **Not an eval set:** decontaminated against the project's own eval sets only;
  re-check against your benchmarks before using.

## License

Suggested: **CC-BY-4.0** for the dataset structure and curation. **Caveat:**
outputs were generated by third-party teacher models (GLM-5.2, Grok); their
terms of service may constrain redistribution or downstream training. Verify the
teachers' ToS and any upstream dataset licenses before commercial use. This is a
placeholder pending confirmation.
"""
    return fm + body


# --------------------------- datasets integration --------------------------- #

def load_splits() -> dict[str, list[dict]]:
    """Load the processed jsonl splits into lists of dicts."""
    out: dict[str, list[dict]] = {}
    for name, path in (
        ("train", config.TRAIN_FILE),
        ("validation", config.VAL_FILE),
        ("test", config.TEST_FILE),
    ):
        rows: list[dict] = []
        if path.exists():
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
        out[name] = rows
    return out


def _features():
    """Explicit Arrow schema so the cast is deterministic across rows."""
    from datasets import Features, Value

    function = {"name": Value("string"), "arguments": Value("string")}
    tool_call = {"id": Value("string"), "type": Value("string"), "function": function}
    message = {
        "role": Value("string"),
        "content": Value("string"),
        "reasoning_content": Value("string"),
        "tool_call_id": Value("string"),
        "tool_calls": [tool_call],
    }
    return Features({
        "messages": [message],
        "tools": Value("string"),
        "source": Value("string"),
        "gold_verified": Value("bool"),
        "gold": Value("string"),
    })


def _norm_message(m: dict) -> dict:
    content = m.get("content")
    if content is not None and not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False)  # e.g. VLM content blocks
    calls = []
    for tc in m.get("tool_calls") or []:
        fn = tc.get("function", {})
        args = fn.get("arguments")
        if not isinstance(args, str):
            args = json.dumps(args or {}, ensure_ascii=False)
        calls.append({
            "id": tc.get("id"),
            "type": tc.get("type", "function"),
            "function": {"name": fn.get("name"), "arguments": args},
        })
    return {
        "role": m.get("role"),
        "content": content,
        "reasoning_content": m.get("reasoning_content"),
        "tool_call_id": m.get("tool_call_id"),
        "tool_calls": calls,
    }


def _to_row(rec: dict) -> dict:
    return {
        "messages": [_norm_message(m) for m in rec.get("messages", [])],
        "tools": json.dumps(rec.get("tools", []), ensure_ascii=False),
        "source": rec.get("source", "glm"),
        "gold_verified": bool(rec["gold_verified"]) if "gold_verified" in rec else None,
        "gold": rec.get("gold"),
    }


def to_dataset_dict(gated: dict[str, list[dict]]):
    """Build a typed DatasetDict from gated split records."""
    from datasets import Dataset, DatasetDict

    feats = _features()
    return DatasetDict({
        name: Dataset.from_list([_to_row(r) for r in rows], features=feats)
        for name, rows in gated.items()
    })


# --------------------------------- export ----------------------------------- #

def export(out_dir: str, push: bool, repo_id: str | None, private: bool) -> None:
    import os
    from pathlib import Path

    raw = load_splits()
    per_split: dict[str, dict] = {}
    gated: dict[str, list[dict]] = {}
    for name, rows in raw.items():
        kept, dropped = gate(rows)
        gated[name] = kept
        per_split[name] = {"dropped": dropped, "metrics": compute_metrics(kept)}
        print(f"{name}: loaded {len(rows)}, kept {len(kept)}, dropped {sum(dropped.values())}")

    print(format_report(per_split))

    total = sum(s["metrics"]["n"] for s in per_split.values())
    if total == 0:
        raise SystemExit(
            "No rows survived the quality gates. Run build_dataset.py first "
            "(data/processed/{train,val,test}.jsonl are empty or missing)."
        )

    ds = to_dataset_dict(gated)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(out))
    card = build_card(per_split)
    (out / "README.md").write_text(card, encoding="utf-8")
    print(f"\nwrote DatasetDict + README.md to {out}")

    if push:
        if not repo_id:
            raise SystemExit("--push requires --repo-id")
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise SystemExit("--push needs HF_TOKEN in the environment")
        from huggingface_hub import HfApi

        ds.push_to_hub(repo_id, private=private, token=token)
        HfApi().upload_file(
            path_or_fileobj=str(out / "README.md"),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="dataset",
            token=token,
        )
        print(f"pushed to https://huggingface.co/datasets/{repo_id} (private={private})")


# --------------------------------- demo ------------------------------------- #

def demo() -> None:
    """Pure-logic self-check: gate predicates + frontmatter/metrics rendering.
    No network, no real dataset load."""
    good = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "2+2?"},
            {"role": "assistant", "reasoning_content": "add", "tool_calls": [
                {"id": "1", "type": "function",
                 "function": {"name": "code_exec", "arguments": '{"code": "print(2+2)"}'}}]},
            {"role": "tool", "tool_call_id": "1", "content": "4"},
            {"role": "assistant", "content": "4."},
        ],
        "tools": [{"type": "function", "function": {"name": "code_exec"}}],
        "source": "glm",
    }
    empty_turn = {"messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "  "},  # no text, no calls
    ], "tools": []}
    bad_args = {"messages": [
        {"role": "user", "content": "x"},
        {"role": "assistant", "tool_calls": [
            {"id": "1", "type": "function",
             "function": {"name": "web_search", "arguments": "{not json}"}}]},
        {"role": "assistant", "content": "done"},
    ], "tools": []}
    bad_role = {"messages": [{"role": "wizard", "content": "poof"}], "tools": []}
    no_msgs = {"messages": [], "tools": []}
    no_tools = {"messages": [{"role": "user", "content": "hi"}]}

    assert check_row(good) == (True, ""), check_row(good)
    assert check_row(empty_turn)[0] is False
    assert check_row(bad_args)[1] == "unparseable tool args"
    assert check_row(bad_role)[1] == "bad role"
    assert check_row(no_msgs)[1] == "no messages"
    assert check_row(no_tools)[1] == "no tools field"

    # gate() drops the bad rows and the exact duplicate.
    kept, dropped = gate([good, dict(good), empty_turn, bad_args, bad_role, no_msgs])
    assert len(kept) == 1, len(kept)
    assert dropped["duplicate"] == 1, dict(dropped)
    assert dropped["empty assistant turn"] == 1

    m = compute_metrics(kept)
    assert m["n"] == 1
    assert m["tool_calls"] == {"code_exec": 1}, m["tool_calls"]
    assert m["pct_reasoning"] == 100.0
    assert m["avg_turns"] == 5.0

    fm = render_frontmatter(_frontmatter_meta(m["n"]))
    assert fm.startswith("---\n") and fm.rstrip().endswith("---")
    assert "task_categories:\n  - text-generation" in fm
    assert "license: cc-by-4.0" in fm
    assert "n<1K" in fm

    assert size_category(0) == "n<1K"
    assert size_category(5_000) == "1K<n<10K"
    assert size_category(2_000_000) == "1M<n<10M"

    card = build_card({"train": {"dropped": dropped, "metrics": m}})
    assert card.startswith("---\n")
    assert "retrieval-first" in card and "CC-BY-4.0" in card
    print("export demo ok: gates + metrics + frontmatter + card render")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(config.DATA / "hf_export"))
    ap.add_argument("--push", action="store_true", help="push DatasetDict + card to the HF Hub")
    ap.add_argument("--repo-id", default=None, help="HF repo id, e.g. you/toolsmith-traces")
    ap.add_argument("--private", action="store_true", default=True,
                    help="create the Hub repo as private (default: private)")
    ap.add_argument("--public", dest="private", action="store_false",
                    help="make the Hub repo public instead")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.demo:
        demo()
    else:
        export(a.out_dir, a.push, a.repo_id, a.private)
