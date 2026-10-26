"""SFT backend without unsloth: plain transformers + PEFT (LoRA).

Unsloth is CUDA/Triton-only; this path runs on CPU or AMD/ROCm. Same data schema
as train_sft.py (messages + tools rendered with the Qwen chat template). Use for
non-NVIDIA boxes or quick runs; use train_sft.py (unsloth) on NVIDIA for speed.

  python -m toolsmith.train_sft_hf --steps 30 --out outputs/sft
"""
from __future__ import annotations

import argparse
import copy
import json

from . import config


def load_jsonl_rows(path) -> list:
    """Read a jsonl trace file manually. The HF datasets json builder infers a
    pyarrow schema from the first batch and hard-fails when nested message
    structs vary across rows (gold/masked/irrelevance mixes); plain json.loads
    sidesteps arrow entirely. Callers transform rows to flat columns first and
    only then build a datasets.Dataset."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _dict_args(messages: list) -> list:
    """Qwen's chat template expects tool_call arguments as a dict; our traces
    store them as JSON strings (OpenAI wire format). Convert for rendering."""
    out = copy.deepcopy(messages)
    for m in out:
        for tc in (m.get("tool_calls") or []):
            fn = tc.get("function", {})
            if isinstance(fn.get("arguments"), str):
                try:
                    fn["arguments"] = json.loads(fn["arguments"] or "{}")
                except json.JSONDecodeError:
                    fn["arguments"] = {}
    return out


_FN_OPEN, _FN_CLOSE = "<function=", "</function>"
_THINK_OPEN, _THINK_CLOSE = "<think>", "</think>"


def _think_markers(tok) -> tuple:
    """The model's reasoning open/close markers if its chat template uses them
    (Qwen3.5: <think>/</think>), else (None, None) so callers fall back to a
    plain "Reasoning:" prefix that has no span to weight."""
    tmpl = getattr(tok, "chat_template", "") or ""
    if _THINK_OPEN in tmpl:
        return _THINK_OPEN, _THINK_CLOSE
    return None, None


def _template_renders_reasoning(tok) -> bool:
    """True if tok's chat template already emits assistant reasoning_content, so
    folding it in ourselves would double-render it. Cached on the tokenizer."""
    cached = getattr(tok, "_renders_reasoning", None)
    if cached is not None:
        return cached
    sentinel = "⁣REASONING_PROBE⁣"
    probe = [{"role": "user", "content": "x"},
             {"role": "assistant", "content": "y", "reasoning_content": sentinel}]
    try:
        out = tok.apply_chat_template(probe, tokenize=False, add_generation_prompt=False)
        result = sentinel in out
    except Exception:
        result = False
    try:
        tok._renders_reasoning = result
    except (AttributeError, TypeError):
        pass
    return result


def _fold_reasoning(messages: list, tok) -> list:
    """Fold each assistant message's reasoning_content into its content so the
    student trains on the teacher's chain-of-thought. No-op when the chat
    template already renders reasoning (Qwen3.5) or none is present. Wraps in the
    model's think markers if it has them, else a plain "Reasoning:" prefix.
    Guarded per message: only assistant turns with non-empty reasoning."""
    if _template_renders_reasoning(tok):
        return messages
    open_m, close_m = _think_markers(tok)
    out = []
    for m in messages:
        r = (m.get("reasoning_content") or "").strip()
        if m.get("role") == "assistant" and r:
            m = {k: v for k, v in m.items() if k != "reasoning_content"}
            body = m.get("content") or ""
            if open_m:
                m["content"] = f"{open_m}\n{r}\n{close_m}\n\n{body}"
            else:
                m["content"] = f"Reasoning: {r}\n\n{body}"
        out.append(m)
    return out


def prepare_messages(messages: list, tok) -> list:
    """Render-ready messages: fold in teacher reasoning, then dict-ify tool args."""
    return _dict_args(_fold_reasoning(messages, tok))


def _find_spans(text: str, open_marker: str, close_marker: str) -> list:
    """Character spans of open_marker...close_marker regions in text."""
    spans, i = [], 0
    while True:
        s = text.find(open_marker, i)
        if s == -1:
            break
        e = text.find(close_marker, s + len(open_marker))
        if e == -1:
            break
        end = e + len(close_marker)
        spans.append((s, end))
        i = end
    return spans


def token_weight_mask(token_ids: list, tokenizer, weight: float,
                      reasoning_weight: float = 1.0,
                      think_open: str = _THINK_OPEN,
                      think_close: str = _THINK_CLOSE) -> list:
    """Per-token loss weights: `weight` for tokens inside a
    <function=...></function> span, `reasoning_weight` for tokens inside a
    think-marker span, 1.0 elsewhere. Tool spans take precedence over reasoning
    spans. Pure logic.

    Spans are located by decoding each token to its text piece, concatenating,
    and mapping the character spans back to the tokens they overlap (ASCII
    markers survive byte-level tokenizers). If no complete span is found we fall
    back to uniform 1.0 weights so the caller never crashes. With both weights
    1.0 (reasoning off, tool off) it returns uniform weights, matching the
    original tool-only behavior."""
    weights = [1.0] * len(token_ids)
    if (weight == 1.0 and reasoning_weight == 1.0) or not token_ids:
        return weights
    pieces = [tokenizer.decode([t]) for t in token_ids]
    starts, pos = [], 0
    for p in pieces:
        starts.append(pos)
        pos += len(p)
    text = "".join(pieces)
    tool_spans = _find_spans(text, _FN_OPEN, _FN_CLOSE) if weight != 1.0 else []
    reason_spans = (_find_spans(text, think_open, think_close)
                    if reasoning_weight != 1.0 and think_open else [])
    if not tool_spans and not reason_spans:  # markers absent: uniform, no crash
        return weights
    for idx, st in enumerate(starts):
        en = st + len(pieces[idx])
        if any(st < b and en > a for a, b in tool_spans):
            weights[idx] = weight
        elif any(st < b and en > a for a, b in reason_spans):
            weights[idx] = reasoning_weight
    return weights


class ToolWeightMixin:
    """Trainer mixin: multiplies the per-token CE loss by ``self._tool_weight``
    on tokens inside <function=...></function> spans, by ``self._reasoning_weight``
    on tokens inside reasoning (think-marker) spans, and by 1.0 elsewhere, then
    takes the weight-normalised mean. Tool spans take precedence over reasoning
    spans. Only positions with an active label (!= -100) contribute, so existing
    response-only masking is respected. With both weights 1.0 (or no tokenizer)
    it defers to the base Trainer for identical behavior."""

    _tool_weight: float = 1.0
    _reasoning_weight: float = 1.0
    _tool_tokenizer = None
    _think_markers: tuple = (_THINK_OPEN, _THINK_CLOSE)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.get("labels")
        if ((self._tool_weight == 1.0 and self._reasoning_weight == 1.0)
                or self._tool_tokenizer is None or labels is None):
            return super().compute_loss(
                model, inputs, return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch)

        import torch

        model_inputs = {k: v for k, v in inputs.items()
                        if k not in ("labels", "num_items_in_batch")}
        outputs = model(**model_inputs)
        logits = outputs.logits
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss_fct = torch.nn.CrossEntropyLoss(reduction="none", ignore_index=-100)
        flat = loss_fct(shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1))

        input_ids = inputs["input_ids"]
        think_open, think_close = self._think_markers
        w = torch.ones_like(labels, dtype=flat.dtype)
        for r in range(input_ids.size(0)):
            m = token_weight_mask(input_ids[r].tolist(), self._tool_tokenizer,
                                  self._tool_weight, self._reasoning_weight,
                                  think_open, think_close)
            w[r] = torch.tensor(m, dtype=flat.dtype, device=w.device)
        shift_w = w[..., 1:].contiguous().view(-1)
        active = (shift_labels.view(-1) != -100).to(flat.dtype)
        ww = shift_w * active
        loss = (flat * ww).sum() / ww.sum().clamp(min=1.0)
        return (loss, outputs) if return_outputs else loss


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=config.STUDENT_MODEL)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--epochs", type=float, default=0.0, help=">0 overrides --steps")
    ap.add_argument("--lr", type=float, default=2e-4)   # LoRA likes a higher lr
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--tool-weight", type=float, default=2.0,
                    help="loss multiplier on tool-call tokens (1.0 disables)")
    ap.add_argument("--reasoning-weight", type=float, default=1.0,
                    help="loss multiplier on teacher reasoning tokens (1.0 disables)")
    ap.add_argument("--out", default=str(config.OUTPUTS / "sft"))
    ap.add_argument("--demo", action="store_true", help="run self-check and exit")
    args = ap.parse_args()

    if args.demo:
        demo()
        return

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)

    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    # Render to text before touching datasets: see load_jsonl_rows for why the
    # json builder cannot ingest these traces directly.
    texts = [tok.apply_chat_template(
        prepare_messages(r["messages"], tok), tools=r.get("tools") or None,
        tokenize=False, add_generation_prompt=False)
        for r in load_jsonl_rows(config.TRAIN_FILE)]
    train = Dataset.from_dict({"text": texts})

    on_cpu = not torch.cuda.is_available()
    cfg = SFTConfig(
        output_dir=args.out,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.accum,
        learning_rate=args.lr,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        logging_steps=1,
        save_strategy="no",
        max_length=args.max_seq,
        dataset_text_field="text",
        report_to=[],
        use_cpu=on_cpu,
        bf16=not on_cpu,
    )
    if args.epochs > 0:
        cfg.num_train_epochs = args.epochs
    else:
        cfg.max_steps = args.steps

    # trl flags Qwen3.5 as a VLM and expects config.text_config; when we load the
    # text CausalLM its own config IS the text config. Point it at itself.
    base_cfg = model.config
    if not hasattr(base_cfg, "text_config"):
        base_cfg.text_config = base_cfg

    class _Trainer(ToolWeightMixin, SFTTrainer):
        pass

    # pass tokenizer explicitly: trl else auto-loads the VLM Processor (no eos_token)
    trainer = _Trainer(model=model, train_dataset=train, processing_class=tok, args=cfg)
    trainer._tool_weight = args.tool_weight
    trainer._reasoning_weight = args.reasoning_weight
    trainer._tool_tokenizer = tok
    trainer._think_markers = _think_markers(tok)
    trainer.train()
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"saved LoRA adapter -> {args.out}")


def demo() -> None:
    """Pure-logic self-check for token_weight_mask; no gpu/model needed."""
    class FakeTok:
        pieces = ["hi ", _FN_OPEN, "foo", "</fun", "ction>", " bye"]

        def decode(self, ids):
            return "".join(self.pieces[i] for i in ids)

    tok = FakeTok()

    # <function=foo</function> spans tokens 1..4 (marker split across 3/4).
    ids = [0, 1, 2, 3, 4, 5]
    w = token_weight_mask(ids, tok, 3.0)
    assert w == [1.0, 3.0, 3.0, 3.0, 3.0, 1.0], w
    assert all(x == 1.0 for i, x in enumerate(w) if i in (0, 5))

    # weight 1.0 disables weighting entirely.
    assert token_weight_mask(ids, tok, 1.0) == [1.0] * 6

    # No closing marker: uniform fallback, no crash.
    assert token_weight_mask([0, 1, 2, 5], tok, 3.0) == [1.0] * 4
    # Empty input.
    assert token_weight_mask([], tok, 3.0) == []

    # Reasoning-span mask: think tokens weighted, tool tokens weighted, plain 1.0.
    class ReasonTok:
        pieces = ["hi ", _THINK_OPEN, "why", _THINK_CLOSE, " ",
                  _FN_OPEN, "foo", "</fun", "ction>", " bye"]

        def decode(self, ids):
            return "".join(self.pieces[i] for i in ids)

    rtok = ReasonTok()
    rids = list(range(10))
    rw = token_weight_mask(rids, rtok, 3.0, reasoning_weight=2.0)
    #        hi   <think> why  </think>  ' '  <function= foo </fun ction>  ' bye'
    assert rw == [1.0, 2.0, 2.0, 2.0, 1.0, 3.0, 3.0, 3.0, 3.0, 1.0], rw

    # Reasoning only (tool off): tool tokens stay 1.0, reasoning weighted.
    ro = token_weight_mask(rids, rtok, 1.0, reasoning_weight=2.0)
    assert ro == [1.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], ro

    # Both weights 1.0: uniform (backward compatible).
    assert token_weight_mask(rids, rtok, 1.0, reasoning_weight=1.0) == [1.0] * 10
    # Think markers disabled (None): reasoning span not weighted.
    assert token_weight_mask(rids, rtok, 3.0, reasoning_weight=2.0,
                             think_open=None) == \
        [1.0, 1.0, 1.0, 1.0, 1.0, 3.0, 3.0, 3.0, 3.0, 1.0]

    # _fold_reasoning: template that drops reasoning gets it folded into content.
    class DropTok:
        chat_template = "{{ messages }}"  # no <think>, no reasoning_content

        def apply_chat_template(self, msgs, **kw):
            return "".join(m.get("content", "") for m in msgs)  # drops reasoning

    dtok = DropTok()
    folded = _fold_reasoning(
        [{"role": "assistant", "content": "ans", "reasoning_content": "because"}], dtok)
    assert folded[0]["content"] == "Reasoning: because\n\nans", folded
    assert "reasoning_content" not in folded[0]
    # No reasoning present: untouched.
    assert _fold_reasoning([{"role": "assistant", "content": "x"}], dtok) == \
        [{"role": "assistant", "content": "x"}]

    # Template that keeps reasoning: fold is a no-op (avoids double-render).
    class KeepTok:
        chat_template = "<think>{{ reasoning_content }}</think>"

        def apply_chat_template(self, msgs, **kw):
            return "".join(m.get("reasoning_content", "") for m in msgs)

    ktok = KeepTok()
    kept = [{"role": "assistant", "content": "ans", "reasoning_content": "because"}]
    assert _fold_reasoning(kept, ktok) is kept
    assert _think_markers(ktok) == (_THINK_OPEN, _THINK_CLOSE)
    assert _think_markers(dtok) == (None, None)

    print("train_sft_hf demo ok")


if __name__ == "__main__":
    main()
