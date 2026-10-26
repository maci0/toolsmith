"""LoRA fine-tune Qwen3.5-0.8B on tool-calling traces (Unsloth).

16-bit LoRA (not full FT): at 0.8B an adapter specializes behavior cheaply and
fits one 24-48GB GPU. Loss is masked to assistant turns only, so the model
learns to PRODUCE tool calls + answers, not to parrot user text or tool outputs.

Training seq length is short (traces are small); long-context (1M/2M) is a
separate extension step, see longctx.py.

  python -m toolsmith.train_sft --epochs 3
"""
from __future__ import annotations

import argparse

from datasets import Dataset

from . import config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--max-seq", type=int, default=8192)
    ap.add_argument("--tool-weight", type=float, default=2.0,
                    help="loss multiplier on tool-call tokens (1.0 disables)")
    ap.add_argument("--out", default=str(config.OUTPUTS / "sft"))
    args = ap.parse_args()

    from unsloth import FastLanguageModel  # heavy import, keep local
    from unsloth.chat_templates import train_on_responses_only
    from trl import SFTConfig, SFTTrainer

    from .train_sft_hf import ToolWeightMixin  # shared tool-token loss weighting

    # unsloth's Qwen3.5 recipe: 16-bit LoRA (NOT full FT: 4x VRAM; NOT QLoRA/4-bit).
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=config.STUDENT_MODEL,
        max_seq_length=args.max_seq,
        load_in_4bit=False,
        load_in_16bit=True,
        full_finetuning=False,
    )
    # Qwen3.5 is a VLM: unsloth may hand back the Processor (breaks string-content
    # apply_chat_template) and trl expects config.text_config. Same fixes as train_kd.
    tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    if not hasattr(model.config, "text_config"):
        model.config.text_config = model.config
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
        max_seq_length=args.max_seq,
    )

    from .tools import normalize_tool_args
    from .train_sft_hf import load_jsonl_rows

    # Render to text before touching datasets: see load_jsonl_rows for why the
    # json builder cannot ingest these traces directly.
    def render_file(path) -> Dataset:
        texts = [tokenizer.apply_chat_template(
            normalize_tool_args(r["messages"]), tools=r.get("tools") or None,
            tokenize=False, add_generation_prompt=False)
            for r in load_jsonl_rows(path)]
        return Dataset.from_dict({"text": texts})

    train = render_file(config.TRAIN_FILE)
    val = render_file(config.VAL_FILE)

    class _Trainer(ToolWeightMixin, SFTTrainer):
        pass

    trainer = _Trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train,
        eval_dataset=val,
        args=SFTConfig(
            output_dir=args.out,
            per_device_train_batch_size=args.batch,
            gradient_accumulation_steps=args.accum,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            warmup_ratio=0.03,
            lr_scheduler_type="cosine",
            logging_steps=5,
            # No intermediate checkpoints: pickling the SFTConfig at save time
            # crashes (PicklingError). The final model is saved manually below.
            save_strategy="no",
            bf16=True,
            packing=False,             # labels are per-example masks; do not pack
            optim="adamw_8bit",
            dataset_text_field="text",
            max_length=args.max_seq,   # trl renamed max_seq_length -> max_length
        ),
    )
    trainer._tool_weight = args.tool_weight
    trainer._tool_tokenizer = tokenizer

    # Qwen chat markers: train only on assistant spans.
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )

    trainer.train()
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
