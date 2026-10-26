"""GRPO without unsloth: trl GRPOTrainer + PEFT LoRA. Runs on CPU/AMD (unsloth is
CUDA-only). Same verifiable reward + single-step dataset as train_grpo.py.

GRPO does generation rollouts per step (num_generations completions each), so it
is slow on CPU - fine on GPU. Reuses train_grpo's dataset builder + reward.

  python -m toolsmith.train_grpo_hf --model outputs/sft --steps 50
"""
from __future__ import annotations

import argparse

from . import config
from .train_grpo import _build_dataset, _reward_fn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(config.OUTPUTS / "sft"))
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--num-gen", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--out", default=str(config.OUTPUTS / "grpo"))
    args = ap.parse_args()

    import torch
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    if not hasattr(model.config, "text_config"):
        model.config.text_config = model.config  # trl VLM-detect patch (Qwen3.5)

    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    dataset = _build_dataset(tok, config.TRAIN_FILE)
    print(f"grpo prompts: {len(dataset)}")

    on_cpu = not torch.cuda.is_available()
    trainer = GRPOTrainer(
        model=model,
        processing_class=tok,
        reward_funcs=[_reward_fn],
        train_dataset=dataset,
        peft_config=lora,
        args=GRPOConfig(
            output_dir=args.out,
            per_device_train_batch_size=args.num_gen,
            num_generations=args.num_gen,
            gradient_accumulation_steps=2,
            max_steps=args.steps,
            learning_rate=args.lr,
            max_prompt_length=2048,
            max_completion_length=200,
            temperature=1.0,
            logging_steps=1,
            save_strategy="no",
            report_to=[],
            use_cpu=on_cpu,
            bf16=not on_cpu,
        ),
    )
    trainer.train()
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
