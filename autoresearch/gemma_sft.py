"""gemma-4-E2B-it SFT on the toolsmith traces, mirroring experiment.build_and_train.

Same data + same render path as the Qwen SFT (tok.apply_chat_template with
tools=..., ToolWeightMixin loss, teacher-reasoning fold), but with the three
gemma-4 specifics handled:

  1. Chat template. gemma renders our traces in ITS OWN native tool format
     (`<|tool_call>call:name{k:<|"|>v<|"|>}<tool_call|>`), which is exactly what
     toolsmith.eval.parse_gemma_calls already parses. No think markers, so the
     teacher reasoning folds in under a plain "Reasoning:" prefix (_think_markers
     returns (None, None) -> guarded no-op, same code path as Qwen).
  2. LoRA targets. gemma-4-E2B is multimodal: its language model uses plain
     nn.Linear projections (same q_proj/.../down_proj names as Qwen), but the
     vision_tower and audio_tower use Gemma4ClippableLinear wrappers that PEFT
     cannot wrap. We keep the standard target names and EXCLUDE both towers, so
     LoRA lands only on the text decoder.
  3. text_config. gemma's config already carries text_config, so the Qwen VLM
     patch in build_and_train is a no-op here (we skip it for the same reason).

tool_weight is carried for parity with the Qwen CONFIG but is effectively inert:
ToolWeightMixin keys on the qwen `<function=` marker, which gemma's format does
not emit, so the per-token weights fall back to uniform (documented fallback in
train_sft_hf.token_weight_mask). Training is therefore plain response SFT.

  # verify render + LoRA attach, no training (safe while a GPU job runs):
  python -m autoresearch.gemma_sft --dry

  # train (one GPU job at a time; see PYTORCH/HIP env in the repo docs):
  python -m autoresearch.gemma_sft --out outputs/gemma_sft
"""
from __future__ import annotations

import argparse
import json

from toolsmith import config

CONFIG = {
    "note": "gemma-4-E2B-it SFT vs base gemma (+0.367) and Qwen; does SFT help or hurt gemma?",
    "base_model": "google/gemma-4-E2B-it",
    "lora_r": 16,
    "lora_alpha": 16,
    "lora_dropout": 0.0,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj",
                       "gate_proj", "up_proj", "down_proj"],
    # gemma-4 is multimodal; skip the vision/audio Gemma4ClippableLinear towers
    # (PEFT cannot wrap them) so LoRA attaches only to the text decoder.
    "exclude_modules": r".*(vision_tower|audio_tower).*",
    "lr": 1e-4,
    "epochs": 2.0,
    "batch": 1,
    "accum": 8,
    "max_seq": 4096,
    "tool_weight": 2.0,        # inert for gemma (its format lacks the <function= marker)
    "reasoning_weight": 1.0,   # off (gemma has no think markers)
    "warmup_ratio": 0.05,
    "lr_scheduler": "cosine",
    "gradient_checkpointing": True,  # fit the ~2B base in LoRA-bf16 on a 24GB card
}

import os as _os
_ov = _os.environ.get("AR_GEMMA_CONFIG")
if _ov:
    CONFIG.update(json.loads(_ov))


def _render_texts(tok, train_file: str) -> list[str]:
    """Render every trace to text with gemma's chat template. Same manual loop as
    build_and_train (the HF json builder can't ingest the varying nested structs)."""
    from toolsmith.train_sft_hf import prepare_messages
    texts = []
    with open(train_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            texts.append(tok.apply_chat_template(
                prepare_messages(r["messages"], tok), tools=r.get("tools") or None,
                tokenize=False, add_generation_prompt=False))
    return texts


def _build_model(tok):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    c = CONFIG
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(c["base_model"], dtype=dtype)
    # gemma already has config.text_config; the Qwen VLM patch would be a no-op.
    if not hasattr(model.config, "text_config"):
        model.config.text_config = model.config
    model = get_peft_model(model, LoraConfig(
        r=c["lora_r"], lora_alpha=c["lora_alpha"], lora_dropout=c["lora_dropout"],
        bias="none", task_type="CAUSAL_LM", target_modules=c["target_modules"],
        exclude_modules=c.get("exclude_modules")))
    return model


def build_and_train(train_file: str, out_dir: str) -> str:
    """Train the gemma student per CONFIG. Returns the output adapter dir."""
    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    from toolsmith.train_sft_hf import ToolWeightMixin, _think_markers

    c = CONFIG
    tok = AutoTokenizer.from_pretrained(c["base_model"])
    tok = getattr(tok, "tokenizer", tok)  # a VLM processor exposes its text tokenizer here
    model = _build_model(tok)

    ds = Dataset.from_dict({"text": _render_texts(tok, train_file)})
    on_cpu = not torch.cuda.is_available()

    class _Trainer(ToolWeightMixin, SFTTrainer):
        pass

    trainer = _Trainer(model=model, train_dataset=ds, processing_class=tok, args=SFTConfig(
        output_dir=out_dir, per_device_train_batch_size=c["batch"],
        gradient_accumulation_steps=c["accum"], num_train_epochs=c["epochs"],
        learning_rate=c["lr"], warmup_ratio=c["warmup_ratio"],
        lr_scheduler_type=c["lr_scheduler"], logging_steps=5, save_strategy="no",
        max_length=c["max_seq"], dataset_text_field="text", report_to=[],
        gradient_checkpointing=c.get("gradient_checkpointing", False),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=not on_cpu, use_cpu=on_cpu))
    trainer._tool_weight = c["tool_weight"]
    trainer._reasoning_weight = c["reasoning_weight"]
    trainer._tool_tokenizer = tok
    trainer._think_markers = _think_markers(tok)

    trainer.train()
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    return out_dir


def dry(train_file: str, n: int = 2) -> None:
    """Render check + LoRA-attach check, NO training. Safe to run while a GPU job
    holds the card (loads the base on CPU only to confirm the adapter attaches)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(CONFIG["base_model"])
    tok = getattr(tok, "tokenizer", tok)
    texts = _render_texts(tok, train_file)
    print(f"rendered {len(texts)} traces with gemma chat template")
    sample = texts[0]
    print("emits gemma call: format:", "call:" in sample)
    print("emits qwen <function= format:", "<function=" in sample)
    # show a tool-call region from the first trace that has one
    for t in texts:
        i = t.find("call:")
        if i != -1:
            print("--- tool-call region ---")
            print(t[i - 20:i + 120])
            break

    import os
    os.environ.setdefault("HIP_VISIBLE_DEVICES", "")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # force CPU attach, do not touch the GPU
    model = _build_model(tok)
    la = [n for n, _ in model.named_modules() if n.endswith("lora_A.default")]
    print(f"LoRA adapters attached: {len(la)} | all on language_model:",
          all("language_model" in n for n in la),
          "| any tower:", any(("vision" in n or "audio" in n) for n in la))
    model.print_trainable_parameters()
    print("gemma_sft dry check ok")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-file", default=str(config.TRAIN_FILE))
    ap.add_argument("--out", default=str(config.OUTPUTS / "gemma_sft"))
    ap.add_argument("--dry", action="store_true",
                    help="render + LoRA-attach check on CPU, no training")
    a = ap.parse_args()
    if a.dry:
        dry(a.train_file)
        return
    out = build_and_train(a.train_file, a.out)
    print(f"saved gemma LoRA adapter -> {out}")


if __name__ == "__main__":
    main()
