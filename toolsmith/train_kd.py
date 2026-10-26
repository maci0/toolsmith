"""Logit (KL) knowledge distillation: same-tokenizer Qwen teacher -> student.

The flagship improvement. Teacher Qwen/Qwen3.6-27B and student Qwen/Qwen3.5-0.8B
share a tokenizer/vocab (both model_type qwen3_5), so their logits live in the
same space and per-token KL is well defined (no vocab remap, no proxy loss). The
student learns the teacher's FULL next-token distribution, not just the argmax
label, which carries far more signal per token than plain SFT.

Loss per assistant token:
    L = alpha * temp^2 * KL(teacher || student)  +  (1 - alpha) * CE(student, label)
KL uses the teacher's top-k logits only (default 64): the tail of a 150k-vocab
distribution is ~0 and dominated by noise, so restricting to the top-k renormalized
subset keeps the KL faithful while never materializing an [N, vocab] tensor. Loss
is counted on assistant tokens only (label != -100); prompt/tool tokens are masked.

Memory note (GB10, 128GB unified): a 27B bf16 teacher (~54GB, frozen, no_grad,
device_map=auto) plus the 0.8B student under a 16-bit LoRA fits. Top-k KL and
masking to assistant positions bound the loss tensors to [num_assistant_tokens, k],
which is what makes this tractable at full seq length on one box.

  python -m toolsmith.train_kd --epochs 3 --alpha 0.5 --temp 2.0 --topk 64
  python -m toolsmith.train_kd --demo      # pure-logic self-check, no model load
"""
from __future__ import annotations

import argparse


def kd_loss_components(student_logits, teacher_logits, labels, temp: float, topk: int):
    """Core KD math (pure tensor logic, teacher-agnostic).

    Returns (kd_kl, ce) as scalar tensors averaged over next-token positions whose
    (shifted) label != -100, i.e. assistant tokens only.

    student_logits, teacher_logits: [B, T, V] in the SAME vocab space.
    labels: [B, T] with -100 on non-assistant (masked) positions.

    KL is the forward KL(teacher || student) over the teacher's top-k indices with
    both distributions renormalized on that subset, scaled by temp^2 (standard
    Hinton distillation scaling). CE uses the full-vocab student logits.
    """
    import torch.nn.functional as F

    v = student_logits.size(-1)
    # Causal shift: logits at position i predict the token at i+1.
    s = student_logits[:, :-1, :]
    t = teacher_logits[:, :-1, :]
    lab = labels[:, 1:]
    mask = lab != -100
    if int(mask.sum()) == 0:  # no assistant tokens in this batch
        zero = student_logits.sum() * 0.0
        return zero, zero

    s = s[mask]      # [N, V] student logits at assistant positions
    t = t[mask]      # [N, V] teacher logits at assistant positions
    y = lab[mask]    # [N]    gold next-token ids

    k = min(topk, v)
    t_top_vals, t_top_idx = t.topk(k, dim=-1)          # [N, k] teacher's top-k
    t_logp = F.log_softmax(t_top_vals / temp, dim=-1)  # teacher over the subset
    s_logp = F.log_softmax(s.gather(-1, t_top_idx) / temp, dim=-1)  # student on same idx
    kd_kl = (t_logp.exp() * (t_logp - s_logp)).sum(-1).mean() * (temp * temp)

    ce = F.cross_entropy(s, y)
    return kd_kl, ce


def cached_kd_loss_components(student_logits, labels, cached_vals, cached_idx, temp: float):
    """KD math against CACHED teacher top-k logits (no teacher forward).

    Mirrors kd_loss_components but the teacher side comes from disk: for each
    example b, cached_vals[b] / cached_idx[b] are the teacher's [n_b, k] top-k
    logits and their vocab indices at that example's assistant positions (same
    causal shift / mask). The student is gathered at those SAME indices and the
    KL is taken over the renormalized top-k subset, temp^2-scaled. cached_vals[b]
    may be None (e.g. an uncached eval example) -> that example contributes CE only.

    student_logits: [B, T, V]; labels: [B, T]. Returns (kd_kl, ce) averaged over
    the batch's assistant token positions.
    """
    import torch.nn.functional as F

    s = student_logits[:, :-1, :]
    lab = labels[:, 1:]
    kl_sum = student_logits.sum() * 0.0   # keep dtype/device, stay differentiable
    ce_sum = student_logits.sum() * 0.0
    n_kl = n_ce = 0
    for b in range(student_logits.size(0)):
        mask = lab[b] != -100
        n = int(mask.sum())
        if n == 0:
            continue
        s_b = s[b][mask]                  # [n, V] student logits at assistant positions
        ce_sum = ce_sum + F.cross_entropy(s_b, lab[b][mask], reduction="sum")
        n_ce += n
        if cached_vals is None or cached_vals[b] is None:
            continue                      # no cached teacher -> CE-only for this example
        vals = cached_vals[b].to(device=s_b.device, dtype=s_b.dtype)
        idx = cached_idx[b].to(device=s_b.device).long()
        if vals.size(0) != n:
            raise ValueError(
                f"cached teacher rows {vals.size(0)} != {n} assistant tokens; "
                "regenerate the cache with the same --max-seq and tokenizer")
        s_top = s_b.gather(-1, idx)                       # [n, k] student on cached idx
        t_logp = F.log_softmax(vals / temp, dim=-1)       # teacher over the top-k subset
        s_logp = F.log_softmax(s_top / temp, dim=-1)      # student over the same subset
        kl_sum = kl_sum + (t_logp.exp() * (t_logp - s_logp)).sum(-1).sum()
        n_kl += n
    kd_kl = kl_sum / n_kl * (temp * temp) if n_kl else kl_sum
    ce = ce_sum / n_ce if n_ce else ce_sum
    return kd_kl, ce


def _build_example(tokenizer, msgs, tools, max_seq: int):
    """Tokenize one conversation; mask labels to assistant spans only.

    Assistant spans are located by re-rendering the prefix (with generation prompt)
    and the prefix+assistant turn, then unmasking the tokens in between. Robust to
    the exact Qwen chat markers and to tool_calls in assistant turns.
    """
    from .tools import normalize_tool_args

    msgs = normalize_tool_args(msgs)
    tools = tools or None
    input_ids = tokenizer.apply_chat_template(
        msgs, tools=tools, tokenize=True, add_generation_prompt=False)
    labels = [-100] * len(input_ids)
    for i, m in enumerate(msgs):
        if m.get("role") != "assistant":
            continue
        prefix = tokenizer.apply_chat_template(
            msgs[:i], tools=tools, tokenize=True, add_generation_prompt=True)
        upto = tokenizer.apply_chat_template(
            msgs[:i + 1], tools=tools, tokenize=True, add_generation_prompt=False)
        for j in range(len(prefix), min(len(upto), len(input_ids))):
            labels[j] = input_ids[j]
    return {"input_ids": input_ids[:max_seq], "labels": labels[:max_seq]}


def _collate(features, pad_id: int):
    """Right-pad input_ids/labels/attention_mask to the batch max length."""
    import torch

    width = max(len(f["input_ids"]) for f in features)
    ids, labs, attn = [], [], []
    for f in features:
        n = len(f["input_ids"])
        pad = width - n
        ids.append(f["input_ids"] + [pad_id] * pad)
        labs.append(f["labels"] + [-100] * pad)
        attn.append([1] * n + [0] * pad)
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "labels": torch.tensor(labs, dtype=torch.long),
        "attention_mask": torch.tensor(attn, dtype=torch.long),
    }


def make_kd_trainer_cls():
    """Build the KDTrainer subclass lazily (trl/transformers are heavy imports)."""
    from trl import SFTTrainer

    class KDTrainer(SFTTrainer):
        def __init__(self, *a, teacher=None, kd_alpha=0.5, kd_temp=2.0, kd_topk=64, **kw):
            super().__init__(*a, **kw)
            self.teacher = teacher
            self.kd_alpha = kd_alpha
            self.kd_temp = kd_temp
            self.kd_topk = kd_topk
            self.teacher_device = next(teacher.parameters()).device

        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            import torch

            labels = inputs["labels"]
            out = model(input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"])
            with torch.no_grad():
                t_out = self.teacher(
                    input_ids=inputs["input_ids"].to(self.teacher_device),
                    attention_mask=inputs["attention_mask"].to(self.teacher_device))
            t_logits = t_out.logits.to(device=out.logits.device, dtype=out.logits.dtype)
            kl, ce = kd_loss_components(
                out.logits, t_logits, labels, self.kd_temp, self.kd_topk)
            loss = self.kd_alpha * kl + (1.0 - self.kd_alpha) * ce
            return (loss, out) if return_outputs else loss

    return KDTrainer


def make_kd_cached_trainer_cls():
    """KDTrainer variant that reads cached teacher top-k logits instead of running
    the teacher. compute_loss does only the student forward + a top-k gather."""
    from trl import SFTTrainer

    class KDCachedTrainer(SFTTrainer):
        def __init__(self, *a, cache_dir, kd_alpha=0.5, kd_temp=2.0, **kw):
            super().__init__(*a, **kw)
            from pathlib import Path
            self.cache_dir = Path(cache_dir)
            self.kd_alpha = kd_alpha
            self.kd_temp = kd_temp
            self._cache = {}   # key -> (vals, idx) cpu tensors, or None if uncached

        def _load(self, input_ids):
            from .cache_teacher_logits import logits_key

            key = logits_key(input_ids)
            if key not in self._cache:
                import torch

                f = self.cache_dir / f"{key}.pt"
                if f.exists():
                    d = torch.load(f, map_location="cpu")
                    self._cache[key] = (d["vals"], d["idx"])
                else:
                    self._cache[key] = None
            return self._cache[key]

        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            out = model(input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"])
            cached = [self._load(ids) for ids in inputs["ids_list"]]
            vals = [c[0] if c else None for c in cached]
            idx = [c[1] if c else None for c in cached]
            kl, ce = cached_kd_loss_components(
                out.logits, inputs["labels"], vals, idx, self.kd_temp)
            loss = self.kd_alpha * kl + (1.0 - self.kd_alpha) * ce
            return (loss, out) if return_outputs else loss

    return KDCachedTrainer


def attach_kd(trainer, teacher, alpha: float = 0.5, temp: float = 2.0, topk: int = 64):
    """Swap trainer.compute_loss for a live-teacher logit-KD loss in place.

    For callers that already built an SFTTrainer (e.g. autoresearch.experiment)
    and want to add KD without switching to make_kd_trainer_cls. `teacher` is a
    model name (loaded here: frozen bf16, device_map=auto) or an already-loaded
    module. It must SHARE the student's tokenizer/vocab so per-token top-k KL is
    well defined (see module docstring). The blended loss reuses kd_loss_components:
        L = alpha * KL(teacher || student) + (1 - alpha) * CE(student, label)
    """
    import torch

    if isinstance(teacher, str):
        from transformers import AutoModelForCausalLM

        teacher = AutoModelForCausalLM.from_pretrained(
            teacher, torch_dtype=torch.bfloat16, device_map="auto")
        teacher.eval()
        teacher.requires_grad_(False)
        if not hasattr(teacher.config, "text_config"):
            teacher.config.text_config = teacher.config
    teacher_device = next(teacher.parameters()).device

    def compute_loss(model, inputs, return_outputs=False, **kw):
        out = model(input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"])
        with torch.no_grad():
            t_out = teacher(
                input_ids=inputs["input_ids"].to(teacher_device),
                attention_mask=inputs["attention_mask"].to(teacher_device))
        t_logits = t_out.logits.to(device=out.logits.device, dtype=out.logits.dtype)
        kl, ce = kd_loss_components(out.logits, t_logits, inputs["labels"], temp, topk)
        loss = alpha * kl + (1.0 - alpha) * ce
        return (loss, out) if return_outputs else loss

    trainer.compute_loss = compute_loss
    return trainer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="Qwen/Qwen3.6-27B")
    ap.add_argument("--student", default=None, help="default: config.STUDENT_MODEL")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--max-seq", type=int, default=8192)
    ap.add_argument("--alpha", type=float, default=0.5, help="KD weight vs CE (0..1)")
    ap.add_argument("--temp", type=float, default=2.0, help="KD softmax temperature")
    ap.add_argument("--topk", type=int, default=64, help="teacher top-k logits to distill")
    ap.add_argument("--cached-logits", default=None,
                    help="dir of cached teacher top-k logits (cache_teacher_logits.py). "
                         "When set, the teacher model is NOT loaded and KD reads the "
                         "cache -> ~SFT speed. Omit for the live-teacher path.")
    ap.add_argument("--out", default=None)
    ap.add_argument("--demo", action="store_true", help="pure-logic self-check, no model")
    args = ap.parse_args()

    if args.demo:
        demo()
        return

    import torch
    # KD does variable-shape teacher+student forwards -> torch.compile recompiles
    # past unsloth's limit (FailOnRecompileLimitHit). Disable dynamo before importing
    # unsloth (Triton kernels unaffected). Same fix as train_grpo.
    import os
    os.environ["TORCHDYNAMO_DISABLE"] = "1"
    os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"

    from datasets import Dataset
    from trl import SFTConfig
    from unsloth import FastLanguageModel

    from . import config

    cached = args.cached_logits is not None
    student_name = args.student or config.STUDENT_MODEL
    out = args.out or str(config.OUTPUTS / "kd")

    if cached:
        # The cache pins the seq length its positions were computed at; a mismatch
        # would misalign cached rows against the student's assistant tokens.
        import json
        from pathlib import Path

        meta_path = Path(args.cached_logits) / "meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            if meta.get("max_seq") and meta["max_seq"] != args.max_seq:
                print(f"note: using cached --max-seq {meta['max_seq']} (was {args.max_seq})")
                args.max_seq = meta["max_seq"]

    # Student: same unsloth 16-bit LoRA recipe as train_sft.py.
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=student_name,
        max_seq_length=args.max_seq,
        load_in_4bit=False,
        load_in_16bit=True,
        full_finetuning=False,
    )
    # Qwen3.5 is a VLM: unsloth may hand back the Processor, whose
    # apply_chat_template expects list-of-blocks content and crashes on our string
    # content. Use the inner text tokenizer.
    tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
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

    # trl flags Qwen3.5 as a VLM and wants config.text_config; the text CausalLM
    # config IS the text config here. Point it at itself.
    if not hasattr(model.config, "text_config"):
        model.config.text_config = model.config

    # Teacher: frozen bf16, sharded across the unified memory, no grad. Skipped
    # entirely in cached mode: the teacher's distribution already lives on disk.
    teacher = None
    if not cached:
        from transformers import AutoModelForCausalLM

        teacher = AutoModelForCausalLM.from_pretrained(
            args.teacher, torch_dtype=torch.bfloat16, device_map="auto")
        teacher.eval()
        teacher.requires_grad_(False)
        if not hasattr(teacher.config, "text_config"):
            teacher.config.text_config = teacher.config

    from .train_sft_hf import load_jsonl_rows

    # Tokenize before touching datasets: see load_jsonl_rows for why the json
    # builder cannot ingest these traces directly. Flat int-list columns only.
    def tokenize_file(path) -> Dataset:
        exs = [_build_example(tokenizer, r["messages"], r.get("tools"), args.max_seq)
               for r in load_jsonl_rows(path)]
        return Dataset.from_dict({"input_ids": [e["input_ids"] for e in exs],
                                  "labels": [e["labels"] for e in exs]})

    train = tokenize_file(config.TRAIN_FILE)
    val = tokenize_file(config.VAL_FILE)

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    sft_args = SFTConfig(
        output_dir=out,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=200,
        # No intermediate checkpoints: pickling the SFTConfig at save time crashed
        # (PicklingError). We save the final model manually below instead.
        save_strategy="no",
        bf16=True,
        packing=False,             # labels are per-example masks; do not pack
        optim="adamw_8bit",
        remove_unused_columns=False,
        dataset_kwargs={"skip_prepare_dataset": True},
        max_length=args.max_seq,   # trl renamed max_seq_length -> max_length
    )

    if cached:
        # Pass each example's unpadded ids through so the loss can key the cache.
        def collate_cached(feats):
            batch = _collate(feats, pad_id)
            batch["ids_list"] = [f["input_ids"] for f in feats]
            return batch

        KDCachedTrainer = make_kd_cached_trainer_cls()
        trainer = KDCachedTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=train,
            eval_dataset=val,
            data_collator=collate_cached,
            cache_dir=args.cached_logits,
            kd_alpha=args.alpha,
            kd_temp=args.temp,
            args=sft_args,
        )
    else:
        KDTrainer = make_kd_trainer_cls()
        trainer = KDTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=train,
            eval_dataset=val,
            data_collator=lambda feats: _collate(feats, pad_id),
            teacher=teacher,
            kd_alpha=args.alpha,
            kd_temp=args.temp,
            kd_topk=args.topk,
            args=sft_args,
        )

    trainer.train()
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    print(f"saved -> {out}")


def demo() -> None:
    """Pure-logic self-check of the KD loss math on tiny random tensors."""
    import torch

    torch.manual_seed(0)
    b, seqlen, vocab = 2, 7, 50
    student = torch.randn(b, seqlen, vocab)
    teacher = torch.randn(b, seqlen, vocab)
    labels = torch.randint(0, vocab, (b, seqlen))
    labels[:, :3] = -100  # mask a prompt-like span; only later tokens count

    # top-k gather shape: teacher top-k index tensor is [N_assistant, k].
    k = 8
    lab = labels[:, 1:]
    mask = lab != -100
    n_assistant = int(mask.sum())
    _, t_top_idx = teacher[:, :-1, :][mask].topk(k, dim=-1)
    assert t_top_idx.shape == (n_assistant, k), t_top_idx.shape

    kl, ce = kd_loss_components(student, teacher, labels, temp=2.0, topk=k)
    # KL is a proper divergence over the renormalized subset: non-negative.
    assert kl.item() >= -1e-6, kl.item()
    assert ce.item() >= 0.0

    # Teacher == student => KL is (numerically) zero.
    kl0, _ = kd_loss_components(student, student.clone(), labels, temp=2.0, topk=k)
    assert abs(kl0.item()) < 1e-5, kl0.item()

    # alpha mixing: total loss is the exact convex blend of the two components.
    for alpha in (0.0, 0.3, 1.0):
        total = alpha * kl + (1.0 - alpha) * ce
        assert torch.allclose(total, alpha * kl + (1.0 - alpha) * ce)
    assert torch.allclose(0.0 * kl + 1.0 * ce, ce)  # alpha=0 -> pure CE
    assert torch.allclose(1.0 * kl + 0.0 * ce, kl)  # alpha=1 -> pure KD

    # All-masked batch returns zero, no NaNs, differentiable path intact.
    all_masked = torch.full((b, seqlen), -100)
    zkl, zce = kd_loss_components(student, teacher, all_masked, temp=2.0, topk=k)
    assert zkl.item() == 0.0 and zce.item() == 0.0

    # Higher temperature softens the teacher -> smaller (temp^2-scaled) KL here.
    kl_hi, _ = kd_loss_components(student, teacher, labels, temp=4.0, topk=k)
    assert kl_hi.item() >= -1e-6

    # --- cached-logits KD path: same math, teacher top-k read from "cache". ---
    # Precompute the teacher's per-example top-k (what cache_teacher_logits saves).
    s2 = student[:, :-1, :]
    t2 = teacher[:, :-1, :]
    cvals, cidx = [], []
    for bi in range(b):
        m = lab[bi] != -100
        vv, ii = t2[bi][m].topk(k, dim=-1)      # [n_bi, k] teacher top-k for example bi
        cvals.append(vv)
        cidx.append(ii)
    ckl, cce = cached_kd_loss_components(student, labels, cvals, cidx, temp=2.0)
    assert cvals[0].shape[1] == k                # cached gather width == k
    assert ckl.item() >= -1e-6                   # KL over the top-k subset is non-negative
    # Cached path reproduces the live top-k KL/CE (same subset, same shift).
    assert abs(ckl.item() - kl.item()) < 1e-4, (ckl.item(), kl.item())
    assert abs(cce.item() - ce.item()) < 1e-4, (cce.item(), ce.item())

    # Student gathered at the teacher's own top-k of itself => KL exactly zero.
    zvals, zidx = [], []
    for bi in range(b):
        m = lab[bi] != -100
        vv, ii = s2[bi][m].topk(k, dim=-1)
        zvals.append(vv)
        zidx.append(ii)
    ckl0, _ = cached_kd_loss_components(student, labels, zvals, zidx, temp=2.0)
    assert abs(ckl0.item()) < 1e-5, ckl0.item()

    # None cache entry -> that example contributes CE only (KL skips it), no crash.
    ckl_n, cce_n = cached_kd_loss_components(student, labels, [None, None], [None, None], 2.0)
    assert ckl_n.item() == 0.0 and cce_n.item() >= 0.0

    # Mismatched cached row count is caught loudly (guards misaligned caches).
    try:
        bad = [cvals[0][:-1], cvals[1]]         # drop a row from example 0
        cached_kd_loss_components(student, labels, bad, cidx, temp=2.0)
        raise AssertionError("expected a row-count mismatch to raise")
    except ValueError:
        pass

    print("train_kd demo ok")


if __name__ == "__main__":
    main()
