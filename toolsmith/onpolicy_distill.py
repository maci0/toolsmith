"""On-policy distillation with an API teacher (ReST / RFT).

True logit-GKD needs a LOCAL teacher (TRL GKDTrainer wants teacher logits);
GLM-5.2-744B via API gives none. The effective equivalent for an API teacher:

  1. the current student rolls out K trajectories per prompt (sampled),
  2. the GLM teacher judges each final answer correct/incorrect,
  3. keep the passing trajectories,
  4. SFT the student on them (rerun train_sft on the merged set), repeat.

This is on-policy (data comes from the current student), which fixes the
exposure-bias / multi-step brittleness that offline trace-SFT leaves behind.

  python -m toolsmith.onpolicy_distill --model outputs/sft --k 4 --limit 500
  # then: merge outputs into train.jsonl and rerun train_sft (iterate 2-3 rounds)
"""
from __future__ import annotations

import argparse
import json

from . import config
from .agentic_qa import _judge, _load_questions
from .sandbox import NetPool


def run(model_dir: str, k: int, limit: int | None, out: str, temperature: float) -> None:
    if not config.GLM_API_KEY:
        raise SystemExit("GLM_API_KEY unset (teacher judge needs it)")
    from .serve import AgentRunner  # torch

    questions = _load_questions(use_hf=False, limit=limit)
    runner = AgentRunner(model_dir)
    kept = 0
    with NetPool() as net, open(out, "w", encoding="utf-8") as f:
        for q in questions:
            best = None
            for _ in range(k):
                traj = runner.run(q["question"], net, temperature=temperature)
                if _judge(q["question"], q["answer"], traj["answer"]):
                    best = traj
                    break  # first passing rollout is enough
            if best is None:
                continue
            f.write(json.dumps(to_record(best["messages"], runner_tools())) + "\n")
            kept += 1
    print(f"kept {kept}/{len(questions)} passing trajectories -> {out}")


def runner_tools() -> list:
    from .tools import TOOLS
    return TOOLS


def to_record(messages: list[dict], tools: list) -> dict:
    """A kept rollout in the build_dataset/train SFT schema. Drops the system
    turn (train_sft re-renders context) and tags source so the on-policy mix is
    auditable. Keys must stay {messages, tools, source} to match build_dataset."""
    msgs = [m for m in messages if m.get("role") != "system"]
    return {"messages": msgs, "tools": tools, "source": "onpolicy"}


def demo() -> None:
    rec = to_record(
        [{"role": "system", "content": "ctx"},
         {"role": "user", "content": "q"},
         {"role": "assistant", "content": "a"}],
        tools=[{"type": "function", "function": {"name": "web_search"}}],
    )
    assert set(rec) == {"messages", "tools", "source"}  # build_dataset schema
    assert rec["source"] == "onpolicy"
    assert all(m["role"] != "system" for m in rec["messages"])  # system dropped
    assert [m["role"] for m in rec["messages"]] == ["user", "assistant"]
    print("onpolicy_distill demo ok")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(config.OUTPUTS / "sft"))
    ap.add_argument("--k", type=int, default=4, help="rollouts per prompt")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--out", default=str(config.PROCESSED / "onpolicy.jsonl"))
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.demo:
        demo()
        return
    run(a.model, a.k, a.limit, a.out, a.temperature)


if __name__ == "__main__":
    main()
