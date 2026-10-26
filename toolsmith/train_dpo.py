"""When2Call preference (DPO) stage: teach WHEN NOT to call, after SFT.

NVIDIA's When2Call showed that preference training (RPO/DPO) teaches abstention
(clarify / decline instead of hallucinating a call) with roughly HALF the
tool-calling regression of mixing the same data into SFT (29.7 -> 51.0 F1 at
4B). So this runs as a SEPARATE stage on TOP of the SFT adapter, never mixed
into SFT data. See docs/RESEARCH_METHODS.md, actionable item 4.

Pairs come from two sources:
  1. nvidia/When2Call `train_pref` (CC-BY-4.0): chosen = the correct behavior
     (call / clarify / abstain), rejected = the wrong one. Rows are re-rendered
     through the STUDENT chat template so the prompt matches inference exactly.
  2. Our own corrupted-call pairs (--own-pairs): chosen = the gold tool call
     from config.TRAIN_FILE, rejected = a corruption of it (wrong tool name,
     dropped required arg, mangled value, hallucinated tool), mirroring
     NVIDIA's rejected-response construction. Built here if the file is missing.

  python -m toolsmith.train_dpo --epochs 1                      # When2Call only
  python -m toolsmith.train_dpo --own-pairs data/processed/pairs.jsonl
  python -m toolsmith.train_dpo --demo      # pure-logic self-check, no model
"""
from __future__ import annotations

import argparse
import json
import random

from . import config


# --------------------------------------------------------------------------- #
# own preference pairs: gold call vs corrupted call (pure logic)
# --------------------------------------------------------------------------- #
def _tool_names(tools: list[dict] | None) -> list[str]:
    return [t.get("function", {}).get("name") for t in tools or []
            if t.get("function", {}).get("name")]


def _required_params(tools: list[dict] | None, name: str) -> list[str]:
    for t in tools or []:
        fn = t.get("function", {})
        if fn.get("name") == name:
            return list((fn.get("parameters") or {}).get("required") or [])
    return []


def _mangle(v):
    """A plausibly-wrong, type-preserving version of an argument value."""
    if isinstance(v, bool):
        return not v
    if isinstance(v, (int, float)):
        return v + 1
    if isinstance(v, str):
        return v[::-1] if len(v) > 1 else v + "x"
    if isinstance(v, list):
        return v[:-1] if v else ["bogus"]
    return "bogus"


def corrupt_call(gold: dict, tools: list[dict] | None, rng: random.Random,
                 kind: str | None = None) -> tuple[str, dict] | None:
    """One corrupted variant of a gold call: (kind, call).

    Kinds mirror When2Call's rejected-response construction:
      wrong-name     swap the function name for ANOTHER tool in the list
      drop-required  remove one required argument
      mangle-value   perturb one argument value
      hallucinated   call a tool that is NOT in the list
    kind=None picks randomly among the applicable ones; an explicit kind that
    does not apply to this call returns None.
    """
    name, args = gold["name"], dict(gold["arguments"] or {})
    others = [n for n in _tool_names(tools) if n != name]
    present_required = [k for k in _required_params(tools, name) if k in args]
    applicable = (["wrong-name"] if others else []) \
        + (["drop-required"] if present_required else []) \
        + (["mangle-value"] if args else []) \
        + ["hallucinated"]
    if kind is None:
        kind = rng.choice(applicable)
    elif kind not in applicable:
        return None
    if kind == "wrong-name":
        return kind, {"name": rng.choice(others), "arguments": args}
    if kind == "drop-required":
        args.pop(rng.choice(present_required))
        return kind, {"name": name, "arguments": args}
    if kind == "mangle-value":
        k = rng.choice(sorted(args))
        args[k] = _mangle(args[k])
        return kind, {"name": name, "arguments": args}
    fake = name + "_v2"
    while fake in _tool_names(tools):  # never collide with a real tool
        fake += "2"
    return kind, {"name": fake, "arguments": args}


def build_own_pairs(rows: list[dict], seed: int = 0) -> list[dict]:
    """Corrupted-call preference pairs from gold traces (pure logic, no model).

    Each qualifying trace (first assistant turn IS a tool call) yields
    {"messages": context, "tools": tools, "chosen_call": gold,
     "rejected_call": corrupted, "kind": corruption-kind}.
    No-call traces are skipped: the abstention side is covered by When2Call.
    """
    from .eval import to_eval_example

    rng = random.Random(seed)
    pairs = []
    for rec in rows:
        ex = to_eval_example(rec)
        if ex is None or ex["gold"] is None:
            continue
        gold = ex["gold"][0]
        got = corrupt_call(gold, ex["tools"], rng)
        if got is None:
            continue
        kind, rejected = got
        pairs.append({"messages": ex["context"], "tools": ex["tools"],
                      "chosen_call": gold, "rejected_call": rejected,
                      "kind": kind})
    return pairs


def render_call(call: dict) -> str:
    """A tool call as the qwen3_coder XML the student emits (the shape the chat
    template renders and eval.parse_tool_calls parses back)."""
    lines = ["<tool_call>", f"<function={call['name']}>"]
    for k, v in (call["arguments"] or {}).items():
        lines += [f"<parameter={k}>", v if isinstance(v, str) else json.dumps(v),
                  "</parameter>"]
    lines += ["</function>", "</tool_call>"]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# When2Call train_pref -> (prompt, chosen, rejected) (defensive on schema)
# --------------------------------------------------------------------------- #
def _as_text(x) -> str | None:
    """A response field -> plain string. Handles str, {"content"/"text"/"value"},
    and lists thereof (take the last), since the hub schema has shifted."""
    if isinstance(x, str):
        return x
    if isinstance(x, dict):
        return _as_text(x.get("content") or x.get("text") or x.get("value"))
    if isinstance(x, list) and x:
        return _as_text(x[-1])
    return None


def _w2c_tools(row: dict) -> list[dict]:
    """Normalize the tools field: JSON string, list of JSON strings, or list of
    dicts; bare specs get the OpenAI {"type": "function"} wrapper."""
    raw = row.get("tools") or row.get("tool") or []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return []
    if isinstance(raw, dict):
        raw = [raw]
    out = []
    for t in raw:
        if isinstance(t, str):
            try:
                t = json.loads(t)
            except json.JSONDecodeError:
                continue
        if isinstance(t, dict) and t:
            out.append(t if "function" in t else {"type": "function", "function": t})
    return out


def _w2c_messages(row: dict) -> list[dict]:
    """Conversation context for the prompt. Prefers a messages/conversations
    list (role/from + content/value); falls back to system + question fields.
    A trailing assistant turn is dropped: the response lives in chosen/rejected."""
    msgs = []
    for m in row.get("messages") or row.get("conversations") or []:
        if not isinstance(m, dict):
            continue
        role = {"human": "user", "gpt": "assistant"}.get(
            m.get("role") or m.get("from") or "", m.get("role") or m.get("from"))
        content = _as_text(m.get("content") or m.get("value"))
        if role in ("system", "user", "assistant", "tool") and content:
            msgs.append({"role": role, "content": content})
    if not msgs:
        user = _as_text(row.get("prompt") or row.get("question") or row.get("user_query"))
        sys_p = _as_text(row.get("system") or row.get("system_prompt"))
        if user:
            msgs = ([{"role": "system", "content": sys_p}] if sys_p else []) \
                + [{"role": "user", "content": user}]
    while msgs and msgs[-1]["role"] == "assistant":
        msgs.pop()
    return msgs


def w2c_to_pair(row: dict, tokenizer) -> dict | None:
    """One When2Call train_pref row -> {"prompt", "chosen", "rejected"} rendered
    through the student chat template, or None if the row is unusable."""
    chosen = _as_text(row.get("chosen") or row.get("chosen_response"))
    rejected = _as_text(row.get("rejected") or row.get("rejected_response"))
    msgs = _w2c_messages(row)
    if not (chosen and rejected and msgs) or chosen == rejected:
        return None
    return {"prompt": _render_prompt(tokenizer, msgs, _w2c_tools(row)),
            "chosen": chosen, "rejected": rejected}


def _render_prompt(tokenizer, messages: list[dict], tools: list[dict] | None) -> str:
    # Inline copy of tools.normalize_tool_args (importing .tools pulls the
    # docker/chromadb sandbox stack): the Qwen template wants dict arguments.
    import copy
    msgs = copy.deepcopy(messages)
    for m in msgs:
        for tc in (m.get("tool_calls") or []):
            fn = tc.get("function", {})
            if isinstance(fn.get("arguments"), str):
                try:
                    fn["arguments"] = json.loads(fn["arguments"] or "{}")
                except json.JSONDecodeError:
                    fn["arguments"] = {}
    return tokenizer.apply_chat_template(
        msgs, tools=tools or None, tokenize=False, add_generation_prompt=True)


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
def _read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _load_when2call():
    from datasets import load_dataset

    try:
        return load_dataset("nvidia/When2Call", "train_pref", split="train")
    except ValueError:  # config/split layout differs across hub revisions
        return load_dataset("nvidia/When2Call", split="train_pref")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(config.OUTPUTS / "sft"),
                    help="checkpoint to start from (run on TOP of SFT, not the base)")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--beta", type=float, default=0.1, help="DPO KL strength")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--own-pairs", default=None,
                    help="corrupted-call pairs jsonl (e.g. data/processed/pairs.jsonl); "
                         "built from TRAIN_FILE and saved there if missing")
    ap.add_argument("--no-w2c", action="store_true",
                    help="skip nvidia/When2Call; train on --own-pairs only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(config.OUTPUTS / "dpo"))
    ap.add_argument("--demo", action="store_true", help="pure-logic self-check, no model")
    args = ap.parse_args()

    if args.demo:
        demo()
        return
    if args.no_w2c and not args.own_pairs:
        ap.error("--no-w2c requires --own-pairs")

    # DPO runs two variable-shape forwards (policy + adapter-disabled reference)
    # -> torch.compile recompiles past unsloth's limit (FailOnRecompileLimitHit).
    # Disable dynamo BEFORE importing unsloth; Triton kernels are unaffected.
    # Same fix as train_grpo / train_kd.
    import os
    os.environ["TORCHDYNAMO_DISABLE"] = "1"
    os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"

    from unsloth import FastLanguageModel

    try:  # older unsloth wants its DPO patch applied before trainer construction
        from unsloth import PatchDPOTrainer
        PatchDPOTrainer()
    except ImportError:
        pass

    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer

    # Same unsloth 16-bit LoRA recipe as train_sft.py.
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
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

    rows: list[dict] = []
    if not args.no_w2c:
        w2c = _load_when2call()
        kept = [p for p in (w2c_to_pair(r, tokenizer) for r in w2c) if p]
        print(f"When2Call train_pref: {len(kept)}/{len(w2c)} usable pairs")
        rows += kept
    if args.own_pairs:
        from pathlib import Path

        path = Path(args.own_pairs)
        if path.exists():
            pairs = _read_jsonl(path)
        else:
            pairs = build_own_pairs(_read_jsonl(config.TRAIN_FILE), seed=args.seed)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8") as f:
                for p in pairs:
                    f.write(json.dumps(p, ensure_ascii=False) + "\n")
            print(f"built {len(pairs)} corrupted-call pairs -> {path}")
        rows += [{"prompt": _render_prompt(tokenizer, p["messages"], p["tools"]),
                  "chosen": render_call(p["chosen_call"]),
                  "rejected": render_call(p["rejected_call"])} for p in pairs]
    if not rows:
        raise SystemExit("no preference pairs to train on")

    trainer = DPOTrainer(
        model=model,
        ref_model=None,  # PEFT: reference = adapters disabled, no second model
        train_dataset=Dataset.from_list(rows).shuffle(seed=args.seed),
        processing_class=tokenizer,
        args=DPOConfig(
            output_dir=args.out,
            per_device_train_batch_size=args.batch,
            gradient_accumulation_steps=args.accum,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            beta=args.beta,
            warmup_ratio=0.03,
            lr_scheduler_type="cosine",
            logging_steps=5,
            # No intermediate checkpoints: pickling the config at save time
            # crashes (PicklingError). The final model is saved manually below.
            save_strategy="no",
            bf16=True,
            optim="adamw_8bit",
            max_length=args.max_seq,
        ),
    )
    trainer.train()
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"saved -> {args.out}")


# --------------------------------------------------------------------------- #
# demo: pure-logic self-check (no downloads, no GPU)
# --------------------------------------------------------------------------- #
def demo() -> None:
    from .eval import parse_tool_calls

    rng = random.Random(0)
    tools = [
        {"type": "function", "function": {
            "name": "get_weather",
            "parameters": {"type": "object",
                           "properties": {"city": {"type": "string"},
                                          "days": {"type": "integer"}},
                           "required": ["city"]}}},
        {"type": "function", "function": {
            "name": "send_mail",
            "parameters": {"type": "object",
                           "properties": {"to": {"type": "string"}},
                           "required": ["to"]}}},
    ]
    names = set(_tool_names(tools))
    gold = {"name": "get_weather", "arguments": {"city": "Oslo", "days": 3}}

    # Every corruption kind yields chosen != rejected with the promised shape.
    kind, bad = corrupt_call(gold, tools, rng, "wrong-name")
    assert bad["name"] in names - {"get_weather"}  # swap stays WITHIN the tool list
    kind, bad = corrupt_call(gold, tools, rng, "drop-required")
    assert "city" not in bad["arguments"] and bad["name"] == "get_weather"
    kind, bad = corrupt_call(gold, tools, rng, "mangle-value")
    assert bad["name"] == "get_weather" and set(bad["arguments"]) == {"city", "days"}
    assert bad["arguments"] != gold["arguments"]
    kind, bad = corrupt_call(gold, tools, rng, "hallucinated")
    assert bad["name"] not in names
    for _ in range(20):  # random kind: always a real corruption
        kind, bad = corrupt_call(gold, tools, rng)
        assert render_call(bad) != render_call(gold), kind
    # Inapplicable explicit kinds are refused, not faked.
    noargs = {"name": "get_weather", "arguments": {}}
    assert corrupt_call(noargs, tools, rng, "drop-required") is None
    assert corrupt_call(noargs, tools, rng, "mangle-value") is None
    assert corrupt_call(gold, tools[:1], rng, "wrong-name") is None  # single tool

    # render_call round-trips through the student's tool-call parser.
    back = parse_tool_calls(render_call(gold), tools)
    assert back == [gold], back

    # build_own_pairs: call traces become pairs, no-call traces are skipped.
    call_row = {"tools": tools, "messages": [
        {"role": "user", "content": "Weather in Oslo for 3 days?"},
        {"role": "assistant", "content": "", "tool_calls": [{
            "type": "function",
            "function": {"name": "get_weather",
                         "arguments": json.dumps(gold["arguments"])}}]},
    ]}
    nocall_row = {"tools": tools, "messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hello!"},
    ]}
    pairs = build_own_pairs([call_row, nocall_row, call_row], seed=1)
    assert len(pairs) == 2
    for p in pairs:
        assert p["chosen_call"] == gold
        assert p["chosen_call"] != p["rejected_call"]
        assert p["messages"][-1]["role"] == "user"  # context stops before the call

    # When2Call row -> prompt/chosen/rejected via the student chat template.
    class StubTok:
        def apply_chat_template(self, messages, tools=None, tokenize=False,
                                add_generation_prompt=False):
            parts = [f"[tools]{json.dumps(tools)}"] if tools else []
            parts += [f"[{m['role']}]{m['content']}" for m in messages]
            if add_generation_prompt:
                parts.append("[assistant]")
            return "\n".join(parts)

    row = {
        "tools": [json.dumps({"name": "get_weather",
                              "parameters": {"type": "object", "properties": {}}})],
        "messages": [{"role": "user", "content": "Weather in Oslo?"},
                     {"role": "assistant", "content": "leaked answer"}],
        "chosen_response": "Which day do you mean?",
        "rejected_response": render_call(gold),
    }
    pair = w2c_to_pair(row, StubTok())
    assert pair and pair["chosen"] != pair["rejected"]
    assert "Weather in Oslo?" in pair["prompt"]
    assert "get_weather" in pair["prompt"]          # tools reached the template
    assert pair["prompt"].endswith("[assistant]")   # generation prompt on
    assert "leaked answer" not in pair["prompt"]    # trailing assistant dropped

    # Alternate hub schema: conversations(from/value) + dict-valued responses.
    row2 = {"conversations": [{"from": "human", "value": "hi"}],
            "chosen": {"content": "a"}, "rejected": [{"content": "b"}]}
    pair2 = w2c_to_pair(row2, StubTok())
    assert pair2 == {"prompt": "[user]hi\n[assistant]", "chosen": "a", "rejected": "b"}

    # Degenerate rows are dropped, never trained on.
    assert w2c_to_pair({}, StubTok()) is None
    assert w2c_to_pair({"messages": [{"role": "user", "content": "q"}],
                        "chosen": "same", "rejected": "same"}, StubTok()) is None

    print("train_dpo demo ok")


if __name__ == "__main__":
    main()
