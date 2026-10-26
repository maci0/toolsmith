"""Merge a PEFT LoRA adapter into its base -> a standalone HF model dir.

Step 1 of the GGUF export path (scripts/export_gguf.sh). llama.cpp's converter
reads a full model, not an adapter, so the LoRA must be baked into the base
weights first. Runs inside the toolsmith-gb10 container (torch + peft already
baked), so nothing is installed on the host.

  python scripts/merge_lora.py --adapter outputs/sft --out /work/.gguf_tmp/merged
"""
from __future__ import annotations

import argparse

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="LoRA adapter dir (has adapter_config.json)")
    ap.add_argument("--base", default="", help="base model id/path (default: read from adapter_config)")
    ap.add_argument("--out", required=True, help="destination dir for the merged full model")
    args = ap.parse_args()

    # Adapter records its own base; honor an explicit override for a moved/renamed base.
    base = args.base or PeftConfig.from_pretrained(args.adapter).base_model_name_or_path
    print(f"[merge] base={base} adapter={args.adapter} -> {args.out}", flush=True)

    # fp16 keeps the merge cheap; the GGUF converter re-reads and re-quantizes anyway.
    model = AutoModelForCausalLM.from_pretrained(
        base, torch_dtype=torch.float16, trust_remote_code=True
    )
    model = PeftModel.from_pretrained(model, args.adapter)
    model = model.merge_and_unload()
    model.save_pretrained(args.out, safe_serialization=True)

    # The converter needs the tokenizer next to the weights; prefer the adapter's
    # (it may carry added tool-call tokens), fall back to the base's.
    try:
        tok = AutoTokenizer.from_pretrained(args.adapter, trust_remote_code=True)
    except Exception:
        tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    tok.save_pretrained(args.out)
    print(f"[merge] wrote merged model + tokenizer to {args.out}", flush=True)


if __name__ == "__main__":
    main()
