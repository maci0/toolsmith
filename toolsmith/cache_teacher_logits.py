"""Offline teacher top-k logit cache for logit-KD (train_kd.py).

train_kd runs the 27B teacher forward EVERY step (~61s/step) just to read a
distribution that never changes: the teacher is frozen. So run it ONCE here,
save each assistant token's top-k teacher logits to disk, and let train_kd read
them back. KD then costs a student forward plus a top-k gather, i.e. ~SFT speed.

For every training example we tokenize with train_kd._build_example (so labels /
assistant spans align exactly with training), forward the teacher under no_grad,
and for each ASSISTANT next-token position save the teacher's top-k (default 64)
logits and their vocab indices. Only the top-k is kept: the tail of a ~150k-vocab
distribution is ~0 noise, and top-k renormalized KL matches the training loss.

Alignment mirrors the causal shift in kd_loss_components: position p (0..T-2) is
kept when labels[p+1] != -100. The same shift/mask is recomputed at train time,
so cached rows line up one-to-one with the student's assistant positions.

Files are keyed by a hash of the token ids (logits_key), so train and val never
collide and a rerun resumes (already-cached examples are skipped). A meta.json
records teacher / topk / max_seq for train_kd to verify against.

  python -m toolsmith.cache_teacher_logits --topk 64 --max-seq 8192
  python -m toolsmith.cache_teacher_logits --demo   # pure-logic self-check, no model
"""
from __future__ import annotations

import argparse
import hashlib
import json


def logits_key(input_ids) -> str:
    """Stable short key for one example, derived from its token ids. Same ids ->
    same file, so train/val never collide and reruns resume."""
    raw = ",".join(map(str, input_ids)).encode()
    return hashlib.sha1(raw).hexdigest()[:16]


def teacher_topk_at_assistant(logits, labels, topk: int):
    """Teacher top-k (vals, idx) at every assistant next-token position, in order.

    logits: [T, V] teacher logits for ONE example; labels: [T] with -100 on
    non-assistant tokens. Mirrors kd_loss_components' causal shift: position p in
    [0, T-2] is kept when labels[p+1] != -100. Returns ([n, k] logits, [n, k]
    vocab indices); n == number of assistant tokens.
    """
    mask = labels[1:] != -100
    kept = logits[:-1][mask]                    # [n, V]
    k = min(topk, kept.size(-1))
    vals, idx = kept.topk(k, dim=-1)            # [n, k]
    return vals, idx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="Qwen/Qwen3.6-27B")
    ap.add_argument("--tokenizer", default=None,
                    help="tokenizer to build examples with (default: --teacher). "
                         "Must match the KD student's shared vocab/tokenizer.")
    ap.add_argument("--topk", type=int, default=64, help="teacher top-k logits to cache")
    ap.add_argument("--max-seq", type=int, default=8192)
    ap.add_argument("--limit", type=int, default=None, help="cap number of examples")
    ap.add_argument("--train-file", default=None, help="default: config.TRAIN_FILE")
    ap.add_argument("--out-dir", default=None,
                    help="default: <PROCESSED>/teacher_logits")
    ap.add_argument("--demo", action="store_true", help="pure-logic self-check, no model")
    args = ap.parse_args()

    if args.demo:
        demo()
        return

    from pathlib import Path

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from . import config
    from .train_kd import _build_example

    train_file = args.train_file or str(config.TRAIN_FILE)
    out_dir = config.PROCESSED / "teacher_logits" if args.out_dir is None else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.tokenizer or args.teacher)
    # Qwen3.5/VLM hands back a Processor whose apply_chat_template wants block
    # content and crashes on our string content; use the inner text tokenizer.
    tokenizer = getattr(tok, "tokenizer", tok)

    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher, torch_dtype=torch.bfloat16, device_map="auto")
    teacher.eval()
    teacher.requires_grad_(False)
    if not hasattr(teacher.config, "text_config"):
        teacher.config.text_config = teacher.config
    device = next(teacher.parameters()).device

    written = skipped = empty = 0
    with open(train_file, encoding="utf-8") as fh:
        for n, line in enumerate(fh):
            if args.limit is not None and n >= args.limit:
                break
            row = json.loads(line)
            ex = _build_example(tokenizer, row["messages"], row.get("tools"), args.max_seq)
            input_ids, labels = ex["input_ids"], ex["labels"]
            if all(l == -100 for l in labels):   # no assistant tokens to distill
                empty += 1
                continue
            key = logits_key(input_ids)
            path = out_dir / f"{key}.pt"
            if path.exists():                     # resume: already cached
                skipped += 1
                continue

            with torch.no_grad():
                ids = torch.tensor([input_ids], dtype=torch.long, device=device)
                logits = teacher(input_ids=ids).logits[0]   # [T, V]
                vals, idx = teacher_topk_at_assistant(
                    logits, torch.tensor(labels, device=device), args.topk)
            torch.save({"vals": vals.to("cpu", torch.bfloat16),
                        "idx": idx.to("cpu", torch.int32)}, path)
            written += 1
            if written % 25 == 0:
                print(f"  cached {written} (skip {skipped}, empty {empty}) ...", flush=True)

    meta = {"teacher": args.teacher, "tokenizer": args.tokenizer or args.teacher,
            "topk": args.topk, "max_seq": args.max_seq, "train_file": train_file,
            "written": written, "skipped": skipped, "empty": empty}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"done: wrote {written}, skipped {skipped}, empty {empty} -> {out_dir}")


def demo() -> None:
    """Pure-logic self-check of the cache key + top-k extraction. No model/GPU."""
    import torch

    torch.manual_seed(0)
    seqlen, vocab, k = 9, 40, 8
    logits = torch.randn(seqlen, vocab)
    labels = torch.full((seqlen,), -100)
    labels[4:] = torch.randint(0, vocab, (seqlen - 4,))  # assistant span at the tail

    vals, idx = teacher_topk_at_assistant(logits, labels, topk=k)
    n_assistant = int((labels[1:] != -100).sum())
    # gather shape: one [k] row per assistant next-token position.
    assert vals.shape == (n_assistant, k), vals.shape
    assert idx.shape == (n_assistant, k), idx.shape
    # topk values are the actual gathered logits (sanity of index/value pairing).
    kept = logits[:-1][labels[1:] != -100]
    assert torch.allclose(kept.gather(-1, idx), vals)
    # values are sorted descending (top-k invariant), indices in range.
    assert (vals[:, :-1] >= vals[:, 1:]).all()
    assert int(idx.min()) >= 0 and int(idx.max()) < vocab

    # logits_key is deterministic and order-sensitive.
    ids = [1, 2, 3, 4, 5]
    assert logits_key(ids) == logits_key(list(ids))
    assert logits_key(ids) != logits_key(ids[::-1])
    assert len(logits_key(ids)) == 16

    # k is clamped to vocab when topk exceeds it.
    vals2, _ = teacher_topk_at_assistant(logits, labels, topk=vocab + 100)
    assert vals2.shape[-1] == vocab

    print("cache_teacher_logits demo ok")


if __name__ == "__main__":
    main()
