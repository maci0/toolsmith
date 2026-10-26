"""Retrieval-lift demo driver: base Qwen3.5-0.8B, closed-book vs tool-augmented.

Loads the shipped asset (base model + the 8-tool Docker harness) ONCE and answers
each demo question two ways:

  closed_book      - no tools, parametric memory only (AgentRunner.closed_book)
  tool_augmented   - the full agentic loop, tools executed in Docker (AgentRunner.run)

The two answers are printed side by side with the gold answer, so the
retrieval-lift (tool-augmented gets it, closed-book does not) is visible per
question. This is the same AgentRunner + scoring that toolsmith.agentic_qa uses,
kept to 1-2 questions for a fast local check. Called by scripts/demo.sh.

  python -m scripts.demo_qa --limit 2
  python scripts/demo_qa.py --model Qwen/Qwen3.5-0.8B --limit 1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# allow `python scripts/demo_qa.py` (not just -m) by putting the repo root on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from toolsmith import config
from toolsmith.agentic_qa import contains
from toolsmith.sandbox import NetPool


def _load(qa_file: str, limit: int) -> list[dict]:
    rows = []
    with open(qa_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
            if len(rows) >= limit:
                break
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=config.STUDENT_MODEL,
                    help="model dir or HF id (default: the shipped base Qwen3.5-0.8B)")
    ap.add_argument("--qa-file", default=str(config.CONFIGS / "qa_retrieval.jsonl"),
                    help="jsonl of {question, answer}; default configs/qa_retrieval.jsonl "
                         "(compute + long-tail facts a 0.8B cannot answer closed-book)")
    ap.add_argument("--limit", type=int, default=2, help="how many questions (keep it small)")
    a = ap.parse_args()

    questions = _load(a.qa_file, a.limit)
    print(f"model: {a.model}")
    print(f"questions: {len(questions)} from {a.qa_file}\n")

    # local import: pulls in torch, so only when actually running the demo
    from toolsmith.serve import AgentRunner
    runner = AgentRunner(a.model)

    lift = 0
    with NetPool() as net:
        for i, q in enumerate(questions, 1):
            question, gold = q["question"], q["answer"]
            closed = runner.closed_book(question)
            tool = runner.run(question, net)["answer"]
            hit_closed = contains(closed, gold)
            hit_tool = contains(tool, gold)
            lift += hit_tool - hit_closed
            print(f"[{i}] Q: {question}")
            print(f"    gold:           {gold}")
            print(f"    closed-book:    {closed[:200]!r}  {'HIT' if hit_closed else 'miss'}")
            print(f"    tool-augmented: {tool[:200]!r}  {'HIT' if hit_tool else 'miss'}\n")

    n = max(len(questions), 1)
    print(f"retrieval-lift on this demo set: {lift}/{n} "
          f"(tool-augmented hits minus closed-book hits)")
    print("The base model knows almost nothing closed-book but recovers the answer "
          "by retrieving. That gap is the whole thesis (RESULTS.md).")


if __name__ == "__main__":
    main()
