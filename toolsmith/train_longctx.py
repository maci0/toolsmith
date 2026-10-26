"""Context extension to 2M via progressive long-context continued-pretrain.

YaRN alone gets you to the ~1M native ceiling (longctx.py, config-only). Past
that, positions the model never trained on degrade, so you do a SHORT continued-
pretrain at length on long documents, extending in stages so RoPE adapts
gradually: 256K -> 512K -> 1M -> 2M.

This is a LoRA pass (consistent with train_sft): the RoPE-extended attention is
adapted cheaply instead of full-tuning the base. Progressive stages reload the
previous adapter and refine it at the next length.

MEMORY REALITY: even at 0.8B, 2M-token activations do NOT fit one 24GB GPU. The
1-in-4 softmax layers still hold a 2M KV cache and full-length activations.
Gated DeltaNet's linear layers keep O(1) state, so this is ~4x cheaper than a
dense softmax model, but length is still the cost driver. Two paths:
  * GB10 (Grace-Blackwell, 128GB unified memory): the target box. 128GB holds the
    student + a 2M-ish activation/KV working set on ONE device, so mid-range
    stages (up to ~1M) train single-node; the very top (2M) still wants CP.
  * 24GB AMD (or any 24GB card): only the short stages fit. For > ~256K you MUST
    add sequence/context parallelism (ring attention) across GPUs:
      - transformers context-parallel, or
      - ring-flash-attn / a CP-enabled launcher (accelerate config with
        context_parallel_size).
This script sets up the training; launch it under a CP-enabled accelerate/torchrun
config for target > ~256K on 24GB, or single-node on the GB10 up to ~1M.

Data: PG19 (books) are naturally long; packed to the target length. Swap in your
own long docs (repos, manuals) for domain fit.

  # single stage:
  accelerate launch -m toolsmith.train_longctx --target 262144 --steps 200
  # progressive (run each stage on the previous output):
  accelerate launch -m toolsmith.train_longctx --schedule 262144 524288 1048576 2097152
"""
from __future__ import annotations

import argparse
import itertools

from . import config


# --------------------------------------------------------------------------- #
# chunked cross-entropy: the long-context memory unlock
# --------------------------------------------------------------------------- #
# The standard CausalLM forward materializes logits of shape [batch, seq, vocab].
# At seq=262144, vocab=152064 that is 79GB in bf16 - it alone OOMs a 128GB GB10
# before step 1. We never call the LM head over the whole sequence: run the
# transformer to get hidden states, then compute CE in sequence-chunks, each
# chunk checkpointed so its [chunk, vocab] logits are freed after the forward and
# recomputed in backward. Peak logit memory drops to chunk*vocab (~2.5GB at
# chunk=8192), independent of sequence length. This is the same idea as
# Liger/cut-cross-entropy, done in-repo because qwen3_5 is too new to be in their
# patch registries.
def _chunk_ce(hidden_chunk, weight, bias, label_chunk, ignore_index):
    import torch.nn.functional as F
    logits = F.linear(hidden_chunk, weight, bias).float()
    return F.cross_entropy(logits, label_chunk, ignore_index=ignore_index,
                           reduction="sum")


def chunked_ce_loss(hidden, weight, bias, labels, chunk=8192, ignore_index=-100):
    """Mean token CE over a causal-shifted sequence without ever holding the full
    [seq, vocab] logit tensor. Numerically equal to F.cross_entropy on full
    logits (see _selftest)."""
    import torch
    from torch.utils.checkpoint import checkpoint

    h = hidden[:, :-1, :].reshape(-1, hidden.size(-1))
    lab = labels[:, 1:].reshape(-1).to(h.device)
    total = h.new_zeros((), dtype=torch.float32)
    ntok = (lab != ignore_index).sum().clamp(min=1)
    for i in range(0, h.size(0), chunk):
        hc, lc = h[i:i + chunk], lab[i:i + chunk]
        if hc.requires_grad:
            loss = checkpoint(_chunk_ce, hc, weight, bias, lc, ignore_index,
                              use_reentrant=False)
        else:
            loss = _chunk_ce(hc, weight, bias, lc, ignore_index)
        total = total + loss
    return total / ntok


def _find_transformer_and_head(model):
    """Locate the text decoder stack and the LM head under the PEFT/unsloth
    wrappers, so we can run the transformer WITHOUT the head. Qwen3.5 is a VLM
    (Qwen3_5ForConditionalGeneration): the decoder is `...model.language_model`
    (a text model with embed_tokens + layers), and `lm_head` is a top-level
    Linear. They live at different depths, so we find each separately."""
    import torch.nn as nn

    text, head = None, None
    for name, mod in model.named_modules():
        if name.endswith("lm_head") and isinstance(mod, nn.Linear):
            head = mod
        if (isinstance(getattr(mod, "layers", None), nn.ModuleList)
                and hasattr(mod, "embed_tokens")):
            text = mod
    if text is None or head is None:
        raise RuntimeError(
            f"chunked CE could not locate transformer/head "
            f"(text={text is not None}, head={head is not None})")
    return text, head


def _find_clm(model):
    """The submodule that owns lm_head (Qwen3_5ForConditionalGeneration), under the
    PEFT/unsloth wrappers."""
    import torch.nn as nn
    for m in model.modules():
        h = getattr(m, "lm_head", None)
        if isinstance(h, nn.Linear):
            return m
    raise RuntimeError("chunked CE could not locate the module owning lm_head")


def _make_chunked_trainer_cls(base_cls, ce_chunk: int):
    import torch.nn as nn

    class ChunkedCETrainer(base_cls):
        _clm = None

        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            labels = inputs.get("labels")
            if labels is None:
                labels = inputs["input_ids"]
            if self._clm is None:
                self._clm = _find_clm(model)
            clm = self._clm
            # Run the model's OWN forward (so unsloth's gradient checkpointing stays
            # active - calling a submodule directly bypassed it and a 512K forward
            # then kept every layer's activations, ~114GB). To avoid the 79GB full
            # logit tensor, swap lm_head -> Identity so `out.logits` is the (normed)
            # hidden state; then apply the real head in chunks. attention_mask=None +
            # flash_attention_2 give the is_causal O(n) path (no dense [seq,seq] mask).
            real_head = clm.lm_head
            clm.lm_head = nn.Identity()
            try:
                out = model(input_ids=inputs["input_ids"], attention_mask=None,
                            use_cache=False)
            finally:
                clm.lm_head = real_head
            hidden = out.logits
            loss = chunked_ce_loss(hidden, real_head.weight,
                                   getattr(real_head, "bias", None), labels, ce_chunk)
            return (loss, out) if return_outputs else loss
    return ChunkedCETrainer


def _selftest():
    """chunked_ce_loss must equal full-logit cross_entropy. Runs on CPU, no model."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(0)
    B, T, H, V = 2, 40, 16, 97
    hidden = torch.randn(B, T, H, requires_grad=True)   # float32, as in training
    weight = torch.randn(V, H, requires_grad=True)
    labels = torch.randint(0, V, (B, T))
    labels[0, 5] = -100  # exercise ignore_index

    # reference: full logits (upcast to fp32, matching _chunk_ce), causal shift,
    # mean over non-ignored tokens
    logits = F.linear(hidden[:, :-1], weight).reshape(-1, V).float()
    ref = F.cross_entropy(logits, labels[:, 1:].reshape(-1), ignore_index=-100)
    got = chunked_ce_loss(hidden, weight, None, labels, chunk=7)
    assert torch.allclose(ref, got, atol=1e-5), (ref.item(), got.item())

    gr, = torch.autograd.grad(ref, hidden, retain_graph=True)
    gg, = torch.autograd.grad(got, hidden)
    assert torch.allclose(gr, gg, atol=1e-5), "grad mismatch"
    print(f"selftest OK: loss ref={ref.item():.6f} chunked={got.item():.6f}; grads match")


def _packed_stream(tokenizer, seq_len: int, dataset: str, text_column: str):
    """Stream a long-document corpus, tokenize, emit fixed-length packed blocks.

    Default emozilla/pg19: books, script-free parquet (the bare `pg19` uses a
    loading script, unsupported by current `datasets`). Any streamable text
    dataset works; long *coherent* docs (books, papers) are best so the model
    adapts to real long-range dependencies, not packed-snippet noise."""
    import os

    from datasets import load_dataset

    # Local dir of parquet -> stream from disk (robust). A bare HF id streams over
    # HTTP, which drops the shared httpx client on long runs ("client has been
    # closed"); pre-download shards (see run_longctx_gb10.sh) and pass the dir.
    if os.path.isdir(dataset):
        ds = load_dataset("parquet", data_files=f"{dataset}/**/*.parquet",
                          split="train", streaming=True)
    else:
        ds = load_dataset(dataset, split="train", streaming=True)
    buf: list[int] = []
    eos = tokenizer.eos_token_id
    for row in ds:
        buf.extend(tokenizer(row[text_column]).input_ids + [eos])
        while len(buf) >= seq_len:
            block, buf = buf[:seq_len], buf[seq_len:]
            yield {"input_ids": block, "labels": list(block)}


def _train_one(model_dir: str, target: int, steps: int, lr: float, out: str,
               dataset: str, text_column: str, ce_chunk: int = 8192,
               grad_accum: int = 8) -> str:
    from datasets import Dataset
    from unsloth import FastLanguageModel
    from trl import SFTConfig, SFTTrainer

    # flex_attention uses a BlockMask (O(n) memory) instead of a dense [seq,seq]
    # causal mask. Without it the stack materializes a 256GB mask at 512K (dense
    # mask is 16GB@128K, 64GB@256K, 256GB@512K) and OOMs - the real >262K wall,
    # since flash_attn is absent on this aarch64/Blackwell box.
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_dir, max_seq_length=target,
        load_in_4bit=False, load_in_16bit=True, full_finetuning=False,
        attn_implementation="flash_attention_2")
    # Qwen3.5 is a VLM: unsloth may hand back the Processor (breaks _packed_stream's
    # tokenizer(row["text"]) / eos_token_id) and trl expects config.text_config.
    # Same fixes as train_kd.
    tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    if not hasattr(model.config, "text_config"):
        model.config.text_config = model.config

    # LoRA pass (mirrors train_sft): adapt the RoPE-extended attention, not the base.
    # from_pretrained on a prior adapter dir reloads it, so stages compose.
    model = FastLanguageModel.get_peft_model(
        model, r=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_alpha=16, lora_dropout=0, bias="none",
        use_gradient_checkpointing="unsloth", random_state=3407,
        max_seq_length=target)

    # RoPE extension is handled by unsloth's from_pretrained(max_seq_length=target)
    # above. Do NOT overwrite config.rope_scaling here: Qwen3.5 uses mRoPE
    # (mrope_interleaved, mrope_section, rope_theta 1e7, partial_rotary_factor
    # 0.25), and clobbering that dict with a generic YaRN block destroys the
    # native rope and sends the loss to ~15 (verified). Just raise the declared
    # max_position_embeddings so nothing rejects the longer sequence.
    _cfgs = [model.config]
    _tc = getattr(model.config, "text_config", None)
    if _tc is not None and _tc is not model.config:
        _cfgs.append(_tc)
    for c in _cfgs:
        if getattr(c, "max_position_embeddings", 0) < target:
            c.max_position_embeddings = target

    # materialize `steps * small` packed blocks (streaming -> take)
    blocks = list(itertools.islice(
        _packed_stream(tokenizer, target, dataset, text_column), steps * 4))
    dataset = Dataset.from_list(blocks)

    # Chunked-CE trainer: never materializes the full [seq, vocab] logits, which
    # otherwise OOM the box at seq>=~200K (79GB at 262K). ce_chunk<=0 disables it
    # (falls back to stock SFTTrainer, fine for short stages).
    trainer_cls = (_make_chunked_trainer_cls(SFTTrainer, ce_chunk)
                   if ce_chunk and ce_chunk > 0 else SFTTrainer)
    trainer = trainer_cls(
        model=model, tokenizer=tokenizer, train_dataset=dataset,
        args=SFTConfig(
            output_dir=out,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=grad_accum,
            max_steps=steps,
            learning_rate=lr,
            warmup_ratio=0.05,
            lr_scheduler_type="cosine",
            logging_steps=5,
            # No intermediate checkpoints: pickling the SFTConfig at save time
            # crashes (PicklingError). The final model is saved manually below.
            save_strategy="no",
            bf16=True,
            gradient_checkpointing=True,
            max_length=target,   # trl SFTConfig renamed max_seq_length -> max_length
            dataset_kwargs={"skip_prepare_dataset": True},  # already tokenized+packed
        ),
    )
    trainer.train()
    # Peak-memory profile: where does a `target`-length step actually spend GPU
    # memory? Locates the O(seq) hog (activations vs KV vs logits) so we know
    # whether a longer stage is fixable on one device or needs multi-device.
    import torch
    if torch.cuda.is_available():
        peak = torch.cuda.max_memory_allocated() / 1e9
        resv = torch.cuda.max_memory_reserved() / 1e9
        print(f"PEAK_GPU seq={target} allocated={peak:.1f}GB reserved={resv:.1f}GB",
              flush=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    print(f"stage {target:,} -> {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(config.OUTPUTS / "sft"))
    ap.add_argument("--target", type=int, default=262_144)
    ap.add_argument("--schedule", type=int, nargs="*", default=None,
                    help="progressive lengths; overrides --target")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--dataset", default="emozilla/pg19",
                    help="streamable long-doc corpus (script-free); packed to length")
    ap.add_argument("--text-column", default="text")
    ap.add_argument("--ce-chunk", type=int, default=8192,
                    help="chunked cross-entropy chunk size; <=0 disables (stock CE)")
    ap.add_argument("--grad-accum", type=int, default=8,
                    help="gradient accumulation; lower = faster wall-clock, smaller batch")
    ap.add_argument("--selftest", action="store_true",
                    help="verify chunked_ce_loss == full cross_entropy, then exit")
    args = ap.parse_args()

    if args.selftest:
        _selftest()
        return

    stages = args.schedule or [args.target]
    src = args.model
    for L in stages:
        out = str(config.OUTPUTS / f"longctx_{L}")
        src = _train_one(src, L, args.steps, args.lr, out,
                         args.dataset, args.text_column, args.ce_chunk,
                         args.grad_accum)
    print(f"final long-context model: {src}\n"
          f"validate (retrieval + synthesis): "
          f"python -m toolsmith.eval_longctx --model {src} --multihop --lengths {stages[-1]}")


if __name__ == "__main__":
    main()
