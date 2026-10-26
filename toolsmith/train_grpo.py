"""GRPO: reinforce the tool-calling + retrieval reflex with a verifiable reward.

Single-step formulation: prompt = conversation up to where a tool call is due,
completion = the model's tool call, reward = rewards.score_completion (schema +
reference + retrieval-reflex). No teacher, no reward model - the signal is
programmatic and cannot be gamed by fluent prose.

Runs on the SFT checkpoint (start from outputs/sft, not the base). Uses both
'call' and 'no-call' examples so the model learns WHEN to abstain.

Multi-turn agentic RL (execute tools mid-rollout, reward the final answer) needs
a rollout environment (verifiers / SkyRL / veRL) - heavier, see README. This
single-step pass fixes tool selection + arg quality + the reflex first.

  python -m toolsmith.train_grpo --model outputs/sft --epochs 1
"""
from __future__ import annotations

import argparse
import json

from datasets import Dataset

from . import config
from .eval import to_eval_example
from .rewards import score_completion


def _build_dataset(tokenizer, path) -> Dataset:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ex = to_eval_example(json.loads(line))
            if ex is None:
                continue
            prompt = tokenizer.apply_chat_template(
                ex["context"], tools=ex["tools"] or None,
                add_generation_prompt=True, tokenize=False)
            gold = ex["gold"]
            rows.append({
                "prompt": prompt,
                "tools": json.dumps(ex["tools"]),
                "needs_retrieval": gold is not None,
                "gold_name": gold[0]["name"] if gold else "",
                "gold_args": json.dumps(gold[0]["arguments"]) if gold else "",
            })
    return Dataset.from_list(rows)


def _reward_fn(completions, tools, needs_retrieval, gold_name, gold_args, **_):
    out = []
    for c, t, nr, gn, ga in zip(completions, tools, needs_retrieval, gold_name, gold_args):
        out.append(score_completion(
            c, json.loads(t), nr,
            gn or None, json.loads(ga) if ga else None))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(config.OUTPUTS / "sft"))
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--num-gen", type=int, default=8, help="GRPO group size")
    ap.add_argument("--out", default=str(config.OUTPUTS / "grpo"))
    args = ap.parse_args()

    # GRPO generates variable-length rollouts -> torch.compile recompiles per shape
    # and unsloth's fullgraph=True hard-fails at the recompile limit
    # (FailOnRecompileLimitHit on Qwen3_5RMSNorm). Raising the limit did not help,
    # so disable dynamo entirely BEFORE importing unsloth. Unsloth's Triton kernels
    # are independent of dynamo, so speed is retained; only the crash-prone graph
    # compile of the variable-shape rollout path is turned off.
    import os
    os.environ["TORCHDYNAMO_DISABLE"] = "1"
    os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"

    from unsloth import FastLanguageModel
    from trl import GRPOConfig, GRPOTrainer

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model, max_seq_length=8192,
        load_in_4bit=False, load_in_16bit=True, full_finetuning=False)
    # LoRA, not full finetuning: full-finetuning the Qwen3.5 VLM head hits a
    # tied-embedding shape mismatch (mat1/mat2 vocab matmul) under unsloth GRPO.
    # LoRA leaves the head intact and matches the SFT/KD setup.
    model = FastLanguageModel.get_peft_model(
        model, r=16, lora_alpha=16, lora_dropout=0.0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"])
    # Qwen3.5 VLM: use the inner text tokenizer (Processor breaks templating).
    tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    # trl flags Qwen3.5 as a VLM and wants config.text_config; the text CausalLM
    # config IS the text config here. Point it at itself (same fix as train_kd).
    if not hasattr(model.config, "text_config"):
        model.config.text_config = model.config

    dataset = _build_dataset(tokenizer, config.TRAIN_FILE)
    print(f"grpo prompts: {len(dataset)}")

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[_reward_fn],
        train_dataset=dataset,
        args=GRPOConfig(
            output_dir=args.out,
            per_device_train_batch_size=args.num_gen,
            num_generations=args.num_gen,
            gradient_accumulation_steps=4,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            max_prompt_length=4096,
            max_completion_length=256,
            temperature=1.0,
            logging_steps=10,
            # No intermediate checkpoints: pickling the config at save time
            # crashes (PicklingError). The final model is saved manually below.
            save_strategy="no",
            bf16=True,
        ),
    )
    trainer.train()
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
