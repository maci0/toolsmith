"""Phase 2b: multi-turn agentic GRPO with the verifiers env.

The student runs full tool-use rollouts (sandboxed execution mid-rollout) and is
rewarded on final-answer correctness + tool hygiene (env.py). Trains multi-hop
retrieval, refinement, and recovery - not just single-call accuracy.

Runs on the SFT (or single-step GRPO) checkpoint. Needs a vLLM-served policy;
verifiers handles the rollout/generation loop.

OBSERVATION-MASKING AUDIT (2026-07, against verifiers 0.1.14 source):
tool-observation tokens must be excluded from the policy loss (Search-R1
ablation: 0.431 vs 0.343 avg EM, and the difference between learning and
collapse below 1B). The verifiers stack handles this in two layers:
  1. Structurally: each assistant generation is a separate trajectory step;
     only the sampled completion tokens carry mask 1 + logprobs
     (`clients/openai_chat_completions_client.py`: `prompt_mask=[0]*...`,
     `completion_mask=[1]*...`). Env/tool responses are appended to the NEXT
     step's prompt, so they only ever appear with prompt_mask=0, and
     `RLTrainer.compute_loss` (verifiers_rl `rl/trainer/trainer.py`) keeps
     loss only where the loss mask is 1.
  2. Config: `mask_env_responses` in the trainer config
     (verifiers_rl `rl/trainer/config.py`, default True in current releases,
     but it defaulted to FALSE in early vendored GRPOTrainer versions).
We therefore pass `mask_env_responses=True` EXPLICITLY instead of trusting the
installed default; `--no-mask-env` exists only for running the ablation
yourself. If the installed verifiers rejects the kwarg, the run fails at
startup - by design, rather than silently training on retrieved text.

  uv pip install -e ".[rl]"
  python -m toolsmith.train_grpo_multiturn --model outputs/grpo --qa-hf --limit 500
"""
from __future__ import annotations

import argparse

from . import config
from .sandbox import NetPool
from .serve import SYSTEM


def _dataset(use_hf: bool, limit):
    from datasets import Dataset

    from .agentic_qa import _load_questions
    # train split, NOT validation: eval scores on validation, and sharing the
    # split would leak eval questions into training (_load_questions docstring)
    rows = (_load_questions("hotpot", limit, split="train") if use_hf
            else _load_questions("local", limit))
    return Dataset.from_list(rows)  # columns: question, answer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(config.OUTPUTS / "grpo"))
    ap.add_argument("--qa-hf", action="store_true")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--mcp", action="store_true")
    ap.add_argument("--out", default=str(config.OUTPUTS / "grpo_multiturn"))
    ap.add_argument("--no-mask-env", dest="mask_env", action="store_false",
                    help="UNSAFE ablation: train on tool-observation tokens too "
                         "(Search-R1 measured ~25%% relative EM loss)")
    args = ap.parse_args()

    import verifiers as vf

    from .env import load_environment

    dataset = _dataset(args.qa_hf, args.limit)

    mcp = None
    if args.mcp:
        from .mcp import MCPHub
        mcp = MCPHub(config.CONFIGS / "mcp_servers.json").__enter__()

    with NetPool() as net:
        env = load_environment(dataset, SYSTEM, net, mcp)
        # verifiers GRPO: policy generates rollouts against the env, rubric scores.
        trainer = vf.GRPOTrainer(
            model=args.model,
            env=env,
            args=vf.GRPOConfig(
                output_dir=args.out,
                num_generations=8,
                per_device_train_batch_size=8,
                gradient_accumulation_steps=4,
                learning_rate=1e-6,
                max_steps=500,
                bf16=True,
                # explicit, never the library default: see the audit note in the
                # module docstring (a TypeError here means the installed verifiers
                # cannot guarantee masking - do not train without it)
                mask_env_responses=args.mask_env,
            ),
        )
        trainer.train()
        trainer.save_model(args.out)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
