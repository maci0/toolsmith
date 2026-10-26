"""Before/after: run the full suite on base vs tuned, print a delta table.

  python -m toolsmith.bench_ab --base Qwen/Qwen3.5-0.8B --tuned outputs/sft
  python -m toolsmith.bench_ab --tuned outputs/sft --qa-hf --qa-limit 200
  python -m toolsmith.bench_ab --tuned outputs/sft --nq --qa-limit 200
  python -m toolsmith.bench_ab --tuned outputs/sft --source simpleqa --qa-limit 1000

Suite:
  * tool_eval   - static tool-call correctness (eval.py) on test.jsonl
  * agentic_qa  - end-to-end info-gathering (agentic_qa.py), tool-augmented AND
                  closed-book; their gap is the retrieval lift. The HEADLINE lift
                  run is --source simpleqa (google/simpleqa-verified, the number
                  Lucy-1.7B/Jan-nano publish with search).
Higher is better for every metric except hallucination/false_call/missed_call.
For SWE-bench + BFCL (served endpoint) and When2Call (eval_when2call.py), see
benchmarks/README.md.
"""
from __future__ import annotations

import argparse
import json

from . import agentic_qa, config, eval as tooleval

LOWER_BETTER = {"hallucination", "false_call", "missed_call"}


def _suite(model_dir: str, qa_hf: bool, qa_limit: int | None, judge: bool,
           qa_file: str | None = None, nq: bool = False,
           source: str | None = None, self_consistent: int = 0) -> dict:
    tool = tooleval.run_tool_eval(model_dir)
    # self_consistent applies only to the tool-augmented side; the closed-book
    # baseline stays a single no-tool rollout (nothing to vote over).
    qa = agentic_qa.run(model_dir, use_hf=qa_hf, limit=qa_limit, judge=judge,
                        qa_file=qa_file, nq=nq, source=source,
                        self_consistent=self_consistent)
    closed = agentic_qa.run(model_dir, use_hf=qa_hf, limit=qa_limit, judge=judge,
                            closed_book=True, qa_file=qa_file, nq=nq, source=source)
    # retrieval lift: how much tools beat parametric memory. The north-star.
    lift = {k: round(qa[k] - closed[k], 4) for k in ("em", "f1", "contains", "judge")}
    return {"tool": tool, "qa": qa, "closed": closed, "lift": lift}


def _table(base: dict, tuned: dict) -> None:
    print(f"\n{'metric':<22}{'base':>10}{'tuned':>10}{'delta':>10}")
    print("-" * 52)
    for group in ("tool", "qa", "closed", "lift"):
        for k in base[group]:
            if k in ("n", "expected_calls", "mode"):
                continue
            b, t = base[group][k], tuned[group][k]
            d = t - b
            arrow = ""
            if isinstance(d, (int, float)):
                good = (d < 0) if k in LOWER_BETTER else (d > 0)
                arrow = " up" if d > 0 else " down" if d < 0 else ""
                arrow = (" +" if good and d else " -" if d else "") + arrow
            print(f"{group+'.'+k:<22}{b:>10}{t:>10}{d:>+10.4f}{arrow}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=config.STUDENT_MODEL)
    ap.add_argument("--tuned", default=str(config.OUTPUTS / "sft"))
    ap.add_argument("--qa-hf", action="store_true")
    ap.add_argument("--nq", action="store_true",
                    help="QA on nq_open validation (single-hop, list golds scored "
                         "best-over-golds) instead of local/HotpotQA")
    ap.add_argument("--source", choices=sorted(agentic_qa._HF_QA), default=None,
                    help="QA on any HF source from agentic_qa (mutually exclusive "
                         "with --qa-hf/--nq). --source simpleqa is the headline "
                         "retrieval-lift run (google/simpleqa-verified, EVAL-ONLY)")
    ap.add_argument("--qa-file", default=None, help="jsonl {question,answer}; e.g. configs/qa_retrieval.jsonl")
    ap.add_argument("--qa-limit", type=int, default=50)
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--self-consistent", type=int, default=0, metavar="N",
                    help="sample N tool-loop rollouts per question and majority-vote "
                         "the tool-augmented answer (test-time compute, no training)")
    ap.add_argument("--out", default=str(config.OUTPUTS / "bench_ab.json"))
    a = ap.parse_args()

    print("=== BASE ===")
    base = _suite(a.base, a.qa_hf, a.qa_limit, a.judge, a.qa_file, a.nq, a.source,
                  a.self_consistent)
    print("=== TUNED ===")
    tuned = _suite(a.tuned, a.qa_hf, a.qa_limit, a.judge, a.qa_file, a.nq, a.source,
                   a.self_consistent)
    _table(base, tuned)

    with open(a.out, "w") as f:
        json.dump({"base": base, "tuned": tuned}, f, indent=2)
    print(f"\nsaved -> {a.out}")


if __name__ == "__main__":
    main()
