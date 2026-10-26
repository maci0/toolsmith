"""THE EDITABLE FILE. An autonomous research agent mutates ONLY this file.

Karpathy-autoresearch style: everything here is fair game - CONFIG values, the
LoRA setup, the loss, the curriculum, even the training loop. `runner.py` is the
FIXED harness that trains this, scores it on a held-out set with a FIXED metric,
logs the result, and keeps the best. Change one thing at a time, log why in
CONFIG["note"], and try to raise the score.

FIXED METRIC (higher is better, defined in runner.py): a blend of tool-call
quality on the val set (tool_score = name_acc + arg_valid - hallucination -
false_call, plus a HumanEval guard) AND retrieval-lift (tool_augmented minus
closed_book on configs/qa_retrieval.jsonl). Retrieval-lift is the REAL north
star: tool_score alone plateaued (~1.31) and did not track retrieval quality, so
the ranked metric now weights lift in. Do not redefine the metric here; raise it.

Contract: `build_and_train(train_file, out_dir) -> out_dir` must produce a model
(LoRA adapter dir or full model) that runner.py can load + evaluate.
"""
from __future__ import annotations

# ------------------------------------------------------------------ #
# CONFIG - the agent tunes these (and may edit the code below).
# ------------------------------------------------------------------ #
CONFIG = {
    "note": "gold-merged v3: mask-aug MINORITY 24pct (314 masked vs 1307 natural), 1752 train, seq8192 rw1.5 2ep",
    "base_model": "Qwen/Qwen3.5-0.8B",
    "lora_r": 16,
    "lora_alpha": 16,
    "lora_dropout": 0.0,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj",
                       "gate_proj", "up_proj", "down_proj"],
    "lr": 1e-4,
    "epochs": 2.0,
    "batch": 1,
    "accum": 8,
    "max_seq": 8192,
    "tool_weight": 2.0,       # loss multiplier on <function=...> tokens
    "reasoning_weight": 1.5,  # loss multiplier on teacher reasoning tokens (1.0 = off)
    "warmup_ratio": 0.05,
    "lr_scheduler": "cosine",
    # KD knobs (used only if kd_teacher is set; needs same-tokenizer teacher)
    "kd_teacher": None,       # e.g. "Qwen/Qwen3.6-27B"
    "kd_alpha": 0.5,
    "kd_temp": 2.0,
    "kd_topk": 64,
}

# Sweep hook: merge a JSON override from env AR_CONFIG so a driver can search the
# space without editing this file each round (e.g. AR_CONFIG='{"lr":3e-4,"lora_r":32}').
import json as _json, os as _os
_ov = _os.environ.get("AR_CONFIG")
if _ov:
    CONFIG.update(_json.loads(_ov))


def build_and_train(train_file: str, out_dir: str) -> str:
    """Train the student per CONFIG. Returns the output model dir.

    Reuses the shared, tested training code so an experiment is a CONFIG change,
    not a reimplementation. The agent may inline + edit this to try new ideas
    (different loss, staged curriculum, KD blend, etc)."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    from toolsmith.train_sft_hf import (
        ToolWeightMixin, _think_markers, prepare_messages)

    c = CONFIG
    tok = AutoTokenizer.from_pretrained(c["base_model"])
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(c["base_model"], dtype=dtype)
    if not hasattr(model.config, "text_config"):
        model.config.text_config = model.config  # trl VLM patch (Qwen3.5)
    model = get_peft_model(model, LoraConfig(
        r=c["lora_r"], lora_alpha=c["lora_alpha"], lora_dropout=c["lora_dropout"],
        bias="none", task_type="CAUSAL_LM", target_modules=c["target_modules"]))

    import json as _j

    from datasets import Dataset

    # Load + render manually: HF datasets' json builder infers a pyarrow schema
    # from the first batch and hard-fails when nested message structs vary across
    # rows (gold/masked/irrelevance mixes). Plain-text rows sidestep arrow.
    texts = []
    with open(train_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = _j.loads(line)
            texts.append(tok.apply_chat_template(
                prepare_messages(r["messages"], tok), tools=r.get("tools") or None,
                tokenize=False, add_generation_prompt=False))
    ds = Dataset.from_dict({"text": texts})

    on_cpu = not torch.cuda.is_available()

    class _Trainer(ToolWeightMixin, SFTTrainer):
        pass

    # pass the tokenizer explicitly: trl otherwise auto-loads the VLM Processor
    # (Qwen3VLProcessor), which lacks eos_token and crashes SFTTrainer.
    trainer = _Trainer(model=model, train_dataset=ds, processing_class=tok, args=SFTConfig(
        output_dir=out_dir, per_device_train_batch_size=c["batch"],
        gradient_accumulation_steps=c["accum"], num_train_epochs=c["epochs"],
        learning_rate=c["lr"], warmup_ratio=c["warmup_ratio"],
        lr_scheduler_type=c["lr_scheduler"], logging_steps=5, save_strategy="no",
        max_length=c["max_seq"], dataset_text_field="text", report_to=[],
        bf16=not on_cpu, use_cpu=on_cpu))
    trainer._tool_weight = c["tool_weight"]
    trainer._reasoning_weight = c["reasoning_weight"]
    trainer._tool_tokenizer = tok
    trainer._think_markers = _think_markers(tok)

    # Optional logit KD blend (same-tokenizer teacher). Off unless kd_teacher set.
    if c["kd_teacher"]:
        from toolsmith.train_kd import attach_kd  # agent may implement richer KD
        attach_kd(trainer, c["kd_teacher"], c["kd_alpha"], c["kd_temp"], c["kd_topk"])

    trainer.train()
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    return out_dir
