"""THE FIXED HARNESS. Do NOT let the agent modify this file.

Trains whatever experiment.py currently defines, scores it on a FIXED held-out
set with a FIXED metric, appends the result to a ledger, and keeps the best model
+ config. This is what makes experiments comparable across agent edits.

  python -m autoresearch.runner              # run current experiment.py, log result
  python -m autoresearch.runner --eval-only DIR
  python -m autoresearch.runner --metric lift
  python -m autoresearch.runner --selfcheck  # pure blend/fallback logic, no training

FIXED METRIC (higher = better):
  score = tool_score + humaneval_pass@1 + LIFT_WEIGHT * retrieval_lift   (blend)
where
  tool_score     = name_acc + arg_valid - hallucination_rate - false_call_rate (val split)
  humaneval      = pass@1 on a fixed HumanEval subset (guards against tool-tuning
                   wrecking base coding, and rewards overall capability)
  retrieval_lift = tool_augmented minus closed_book on the QA retrieval set
                   (configs/qa_retrieval.jsonl) - the REAL north star. tool_score
                   alone plateaued (~1.31) and did NOT track retrieval quality, so
                   the ranked metric now blends in retrieval-lift so lift actually
                   moves the needle.
The retrieval-lift eval is slow and needs Docker web sandboxes, so it runs on a
SMALL subset (AR_QA_LIMIT, default 6). If it cannot run (no Docker/sandbox), the
score falls back to tool_score + humaneval with a logged warning, so a
training-only box still works. --metric picks {tool, lift, blend} (default blend).
Keeping the metric fixed is the whole point of a research loop.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

from toolsmith import config

LEDGER = Path(__file__).resolve().parent / "results.jsonl"
BEST_DIR = Path(__file__).resolve().parent / "best"
BEST_CFG = Path(__file__).resolve().parent / "best_config.json"
HE_LIMIT = 25  # HumanEval subset size for the fast loop (0 disables coding guard)

# Retrieval-lift knobs. The QA eval is slow + needs Docker web sandboxes, so keep
# the subset small; a driver can override via env without editing this file.
QA_FILE = config.CONFIGS / "qa_retrieval.jsonl"
QA_LIMIT = int(os.environ.get("AR_QA_LIMIT", "6"))       # subset size for the lift eval
LIFT_WEIGHT = float(os.environ.get("AR_LIFT_WEIGHT", "3.0"))  # weight so lift matters


def blend_score(m: dict, metric: str = "blend", lift_weight: float = LIFT_WEIGHT) -> float:
    """Pure ranking function over a metrics dict. No side effects.

    tool component = tool_score + humaneval_pass@1 (base capability).
    retrieval_lift may be None when the agentic eval could not run; in that case
    we always fall back to the tool component (the guard for a no-Docker box)."""
    tool = m.get("tool_score", 0.0) + m.get("humaneval_pass@1", 0.0)
    lift = m.get("retrieval_lift")
    if lift is None or metric == "tool":
        return round(tool, 4)
    if metric == "lift":
        return round(lift, 4)
    return round(tool + lift_weight * lift, 4)  # blend


def _retrieval_lift(model_dir: str, limit: int) -> float | None:
    """tool_augmented minus closed_book `contains` on the QA retrieval set.

    Returns None (with a logged warning) if the agentic eval cannot run, e.g. no
    Docker/web-sandbox on a training-only box. The caller then falls back to the
    tool component only."""
    if not limit:
        return None
    try:
        from toolsmith import agentic_qa
        tool_aug = agentic_qa.run(model_dir, qa_file=str(QA_FILE), limit=limit)
        closed = agentic_qa.run(model_dir, qa_file=str(QA_FILE), limit=limit, closed_book=True)
        return round(tool_aug["contains"] - closed["contains"], 4)
    except Exception as e:
        print(f"retrieval-lift skipped (fallback to tool_score): {type(e).__name__}: {e}")
        return None


def evaluate(model_dir: str, eval_file: Path, metric: str = "blend",
             qa_limit: int = QA_LIMIT, lift_weight: float = LIFT_WEIGHT) -> tuple[float, dict]:
    """FIXED metric on a FIXED eval set. Returns (score, metrics)."""
    from toolsmith.eval import _gen, _load, parse_tool_calls, score, to_eval_example

    rows = [json.loads(l) for l in open(eval_file, encoding="utf-8") if l.strip()]
    model, tok = _load(model_dir)
    agg: dict[str, int] = {}
    calls = n_nocall = 0
    for rec in rows:
        ex = to_eval_example(rec)
        if ex is None:
            continue
        names = {t["function"]["name"] for t in ex["tools"]}
        text = _gen(model, tok, ex["context"], ex["tools"])
        s = score(parse_tool_calls(text), ex["gold"], names, ex["tools"])
        calls += s["is_call"]
        n_nocall += (1 - s["is_call"])
        for k, v in s.items():
            agg[k] = agg.get(k, 0) + v
    c = max(calls, 1)
    m = {
        "name_acc": agg.get("name_acc", 0) / c,
        "arg_valid": agg.get("arg_valid", 0) / c,
        "arg_exact": agg.get("arg_exact", 0) / c,
        "hallucination": agg.get("hallucination", 0) / c,
        "false_call": agg.get("false_call", 0) / max(n_nocall, 1),
        "n": len(rows), "expected_calls": calls,
    }
    tool_score = m["name_acc"] + m["arg_valid"] - m["hallucination"] - m["false_call"]

    # HumanEval subset: guard against tool-tuning wrecking coding + reward capability.
    he = 0.0
    if HE_LIMIT:
        try:
            from toolsmith.eval_humaneval import evaluate as he_eval
            he = he_eval(model_dir, limit=HE_LIMIT)["pass@1"]
        except Exception as e:
            print(f"humaneval skipped: {type(e).__name__}: {e}")
    m["humaneval_pass@1"] = round(he, 4)
    m["tool_score"] = round(tool_score, 4)

    # Retrieval-lift (the real north star) on a small, fast subset. None when the
    # metric ignores it or the agentic eval cannot run (guarded fallback).
    lift = _retrieval_lift(model_dir, qa_limit) if metric != "tool" else None
    m["retrieval_lift"] = lift

    score_val = blend_score(m, metric, lift_weight)
    return score_val, {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}


def _best_score() -> float:
    if not LEDGER.exists():
        return float("-inf")
    best = float("-inf")
    for line in open(LEDGER, encoding="utf-8"):
        line = line.strip()
        if line:
            best = max(best, json.loads(line).get("score", float("-inf")))
    return best


def run_once(eval_file: Path | None = None, metric: str = "blend") -> dict:
    from autoresearch import experiment  # re-import to pick up agent edits

    eval_file = eval_file or config.VAL_FILE
    out = str(config.OUTPUTS / "autoresearch_run")
    if Path(out).exists():
        shutil.rmtree(out, ignore_errors=True)

    t0 = time.time()
    model_dir = experiment.build_and_train(str(config.TRAIN_FILE), out)
    train_s = round(time.time() - t0, 1)
    score_val, metrics = evaluate(model_dir, eval_file, metric)

    prev_best = _best_score()
    rec = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "score": score_val,
        "metric": metric,
        "lift_weight": LIFT_WEIGHT,
        "metrics": metrics,
        "config": experiment.CONFIG,
        "train_seconds": train_s,
        "improved": score_val > prev_best,
    }
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if score_val > prev_best:
        shutil.rmtree(BEST_DIR, ignore_errors=True)
        shutil.copytree(model_dir, BEST_DIR)
        BEST_CFG.write_text(json.dumps(experiment.CONFIG, indent=2))

    tag = "IMPROVED" if score_val > prev_best else "kept-best"
    print(f"[{tag}] score={score_val} (prev best {prev_best}) | {metrics} | {train_s}s")
    print(f"note: {experiment.CONFIG.get('note')}")
    return rec


def _selfcheck() -> None:
    """Pure blend/fallback logic on mock metric dicts. No training/eval needed."""
    m = {"tool_score": 1.0, "humaneval_pass@1": 0.2, "retrieval_lift": 0.1}
    assert blend_score(m, "tool") == 1.2, "tool = tool_score + humaneval"
    assert blend_score(m, "lift") == 0.1, "lift = retrieval_lift only"
    assert blend_score(m, "blend", 3.0) == round(1.2 + 3.0 * 0.1, 4), "blend adds weighted lift"
    assert blend_score(m, "blend", 0.0) == 1.2, "zero weight collapses to tool"
    # Guard: lift unavailable (agentic eval failed) -> always fall back to tool.
    m0 = {"tool_score": 1.0, "humaneval_pass@1": 0.2, "retrieval_lift": None}
    assert blend_score(m0, "blend", 3.0) == 1.2, "None lift falls back to tool"
    assert blend_score(m0, "lift", 3.0) == 1.2, "None lift falls back even in lift mode"
    # Negative lift (tools hurt) must lower the blended score below tool.
    mneg = {"tool_score": 1.0, "humaneval_pass@1": 0.2, "retrieval_lift": -0.1}
    assert blend_score(mneg, "blend", 3.0) < 1.2, "negative lift penalizes"
    print("runner selfcheck ok")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only", default=None, help="just score an existing model dir")
    ap.add_argument("--eval-file", default=None)
    ap.add_argument("--metric", choices=("tool", "lift", "blend"), default="blend",
                    help="ranked metric: tool_score, retrieval-lift, or their blend")
    ap.add_argument("--selfcheck", action="store_true", help="run pure blend logic checks and exit")
    a = ap.parse_args()
    if a.selfcheck:
        _selfcheck()
        return
    ef = Path(a.eval_file) if a.eval_file else None
    if a.eval_only:
        s, m = evaluate(a.eval_only, ef or config.VAL_FILE, a.metric)
        print(f"score={s} | {m}")
    else:
        run_once(ef, a.metric)


if __name__ == "__main__":
    main()
