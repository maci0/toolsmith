"""Minimal multi-turn REINFORCE loop over ToolEnv - a STARTING POINT, not a trainer.

The point of this file is to show, in the fewest honest lines, how the pieces in
env.py compose into a full-trajectory policy-gradient update:

    rollout a group  ->  score each trajectory (outcome + shaping)  ->
    group-relative advantage  ->  -advantage * logprob(assistant tokens)  ->  step

It reuses the deployed loop (`ToolEnv` wraps `AgentRunner.run` + Docker sandboxes),
so tools execute for real mid-rollout and the reward is final-answer correctness
vs gold (`trajectory_reward`). No verifiers, no vLLM.

This is DELIBERATELY minimal and has real limitations - use it to understand the
shape, then graduate to a proper trainer:
  * full finetuning here; production should wrap the policy in LoRA + gradient
    checkpointing (as train_grpo.py / train_sft.py do) and use adamw_8bit.
  * no KL-to-reference regularizer (REINFORCE, not PPO/GRPO clipping), no
    importance sampling, no reward normalization beyond group mean/std.
  * per-turn assistant-token masking is reconstructed by incremental re-rendering
    of the chat template; robust per-token logprobs come free from a real rollout
    framework (verifiers / SkyRL / veRL - see env.py + train_grpo_multiturn.py).

Small-model RL survival kit hooks (docs/RESEARCH_METHODS.md, actionable #1):
  * observation masking: `_assistant_mask` restricts the policy gradient to
    assistant-authored tokens; tool observations never enter the loss
    (Search-R1 ablation: 0.431 vs 0.343 avg EM). `--demo` asserts it.
  * teacher injection: `--teacher-inject` adds one gold-verified teacher
    trajectory (gen_qa_traces output) to every GRPO group, David-GRPO style,
    so the group advantage has a positive exemplar even when every student
    rollout scores zero (the sub-1B collapse mode).
  * format annealing: the valid-call shaping weight decays with step fraction
    (rewards.anneal_weight), so late training is outcome-dominated.

  python -m toolsmith.train_multiturn --demo                 # pure-logic self-check
  python -m toolsmith.train_multiturn --model outputs/grpo --limit 4 --num-gen 6
"""
from __future__ import annotations

import argparse

from . import config
from .env import ToolEnv, group_advantages


def _render_ids(tok, messages):
    """Token ids of the chat-template render of `messages` (no generation prompt)."""
    from .tools import TOOLS, normalize_tool_args
    text = tok.apply_chat_template(normalize_tool_args(messages), tools=TOOLS, tokenize=False)
    return tok(text, return_tensors="pt").input_ids[0]


def _assistant_mask(tok, messages, total_len: int) -> list[bool]:
    """Loss mask over the rendered trajectory: True only on tokens from
    assistant turns. User/system text and TOOL OBSERVATIONS stay False - the
    policy is never trained to produce text it did not choose (the observation
    masking every Search-R1-family recipe calls non-negotiable). The span for
    message i is located by diffing the render of messages[:i] against
    messages[:i+1] - approximate at template boundaries; a rollout framework
    captures this exactly."""
    mask = [False] * total_len
    for i, m in enumerate(messages):
        if m.get("role") != "assistant":
            continue
        lo = len(_render_ids(tok, messages[:i]))
        hi = min(len(_render_ids(tok, messages[:i + 1])), total_len)
        for j in range(lo, hi):
            mask[j] = True
    return mask


def _assistant_logprob(model, tok, messages):
    """Sum of log p(token) over the assistant-authored tokens in one trajectory.

    Teacher-forces the sampled trajectory through the policy and masks to the
    tokens the policy itself produced (assistant turns, `_assistant_mask`), so
    the gradient credits the actions, not the user/tool observations."""
    import torch
    full = _render_ids(tok, messages).to(model.device)
    mask = torch.tensor(_assistant_mask(tok, messages, len(full)),
                        dtype=torch.bool, device=model.device)
    logits = model(full.unsqueeze(0)).logits[0]           # [T, V]
    logp = torch.log_softmax(logits[:-1], dim=-1)         # predict token t+1 from t
    tok_logp = logp.gather(1, full[1:].unsqueeze(1)).squeeze(1)
    return tok_logp[mask[1:]].sum()


def train(model_dir: str, out_dir: str, limit: int, num_gen: int, lr: float, steps: int,
          teacher_inject: bool | None = None, save_every: int = 0) -> None:
    """teacher_inject: True = require the teacher pool, False = off, None = auto
    (on when data/raw/qa_traces.jsonl has gold-verified traces)."""
    import torch

    from .agentic_qa import _load_questions
    from .env import load_teacher_pool

    questions = _load_questions("local", limit)  # configs/qa_eval.jsonl
    pool = [] if teacher_inject is False else load_teacher_pool()
    if teacher_inject and not pool:
        raise SystemExit("--teacher-inject: no gold-verified traces at "
                         f"{config.QA_TRACES} (run gen_qa_traces first)")
    print(f"multiturn REINFORCE: {len(questions)} questions x {num_gen} rollouts"
          + (f" + 1 teacher/group ({len(pool)} traces)" if pool else ""))

    with ToolEnv(model_dir) as env:
        model, tok = env.runner.model, env.runner.tok
        # LoRA-wrap the policy: full-parameter AdamW on a 0.8B needs ~10GB of
        # optimizer state alone and OOMs a 24GB card alongside the rollout KV.
        # Training only the adapter fits, and rollouts run through the same wrapped
        # model. Skip if the loaded model is already a PEFT adapter dir.
        from peft import LoraConfig, PeftModel, get_peft_model
        if not isinstance(model, PeftModel):
            model = get_peft_model(model, LoraConfig(
                r=16, lora_alpha=16, lora_dropout=0.0, bias="none",
                task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                "gate_proj", "up_proj", "down_proj"]))
            env.runner.model = model   # rollouts use the wrapped policy
        model.train()
        model.config.use_cache = False
        # Backprop runs through the whole rollout (question + tool observations +
        # answer), which for web QA is long; checkpoint activations so a 24GB card
        # survives. use_cache=False above is required for this.
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()  # needed for grad-ckpt + frozen base
        except (AttributeError, TypeError):
            pass
        opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr)

        total = max(1, steps * len(questions))   # for the format-annealing fraction
        done = 0
        for step in range(steps):
            for q in questions:
                # teacher_pool: David-GRPO expert injection (positive exemplar per
                # group); progress: anneals the format shaping toward pure outcome
                trajs = env.rollout(q["question"], q["answer"], n=num_gen,
                                    teacher_pool=pool or None, progress=done / total)
                done += 1
                adv = group_advantages(trajs)
                std = (sum(a * a for a in adv) / len(adv)) ** 0.5 if adv else 0.0
                adv = [a / (std + 1e-6) for a in adv]        # unit-variance advantages
                # Backward each trajectory individually and accumulate grads, then
                # step once. Multi-turn rollouts are long (question + several
                # multi-thousand-token web observations); stacking all num_gen graphs
                # for one .backward() peaks at O(num_gen x seq) activation memory and
                # exhausted the GB10's 128GB UNIFIED pool (GPU mem == system RAM ->
                # swap -> thrash). Per-trajectory backward frees each graph first, so
                # peak memory is O(one trajectory) regardless of num_gen.
                contrib = [(t, a) for t, a in zip(trajs, adv) if abs(a) >= 1e-8]
                if not contrib:
                    continue
                opt.zero_grad()
                loss_val = 0.0
                for t, a in contrib:
                    lp = _assistant_logprob(model, tok, t["messages"])
                    loss = (-a * lp) / len(contrib)           # REINFORCE, group-mean
                    loss.backward()
                    loss_val += loss.item()
                    del lp, loss
                opt.step()
                mean_r = sum(t["reward"] for t in trajs) / len(trajs)
                print(f"step {step} q={q['question'][:40]!r} loss={loss_val:.4f} mean_r={mean_r:.3f}",
                      flush=True)
            # Periodic checkpoint: a long run (hundreds of steps) must be
            # eval-able mid-flight and survive interruption. Overwrites out_dir so
            # the latest is always loadable; also drops a per-step tag.
            if save_every and (step + 1) % save_every == 0:
                model.save_pretrained(out_dir)
                tok.save_pretrained(out_dir)
                ck = f"{out_dir}-step{step + 1}"
                model.save_pretrained(ck)
                tok.save_pretrained(ck)
                print(f"checkpoint -> {out_dir} (+ {ck})", flush=True)

        model.save_pretrained(out_dir)
        tok.save_pretrained(out_dir)
        print(f"saved -> {out_dir}")


def demo() -> None:
    """Pure-logic self-check: the env reward suite, then the OBSERVATION-MASKING
    AUDIT - assert on a mock trajectory that `_assistant_mask` trains only on
    assistant-authored tokens and never on tool observations."""
    from .env import demo as env_demo
    env_demo()

    class _CharTok:
        """Char-level tokenizer stand-in: one token per char, and the render of
        messages[:i] is a strict prefix of messages[:i+1], like a chat template.
        Lets the mask be checked exactly, with no model or real tokenizer."""

        def apply_chat_template(self, messages, tools=None, tokenize=False):
            return "".join(f"<{m['role']}>{m.get('content') or ''}" for m in messages)

        def __call__(self, text, return_tensors=None):
            class _Enc:
                input_ids = [[ord(c) for c in text]]
            return _Enc()

    obs = "OBSERVATION: the 2024 Booker Prize was won by Samantha Harvey."
    call = 'CALL web_search {"query": "booker 2024"}'
    ans = "FINAL: Samantha Harvey"
    messages = [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "who won the 2024 booker prize?"},
        {"role": "assistant", "content": call},
        {"role": "tool", "content": obs},
        {"role": "assistant", "content": ans},
    ]
    tok = _CharTok()
    text = tok.apply_chat_template(messages)
    mask = _assistant_mask(tok, messages, len(text))

    # tool observations NEVER enter the loss (Search-R1 ablation: 0.431 vs 0.343)
    lo = text.index(obs)
    assert not any(mask[lo:lo + len(obs)]), "tool observation leaked into the loss mask"
    # ...while the policy's own actions (tool call + final answer) all do
    for span in (call, ans):
        lo = text.index(span)
        assert all(mask[lo:lo + len(span)]), f"assistant span not fully masked in: {span!r}"
    # and NOTHING outside assistant turns is trained on: masked count == the
    # rendered length of the assistant turns (role tag + content), exactly
    a_len = sum(len(f"<assistant>{m['content']}") for m in messages if m["role"] == "assistant")
    assert sum(mask) == a_len, (sum(mask), a_len)
    print("observation-masking audit ok (assistant-only loss mask)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(config.OUTPUTS / "grpo"))
    ap.add_argument("--out", default=str(config.OUTPUTS / "multiturn"))
    ap.add_argument("--limit", type=int, default=4, help="questions from qa_eval.jsonl (keep tiny)")
    ap.add_argument("--num-gen", type=int, default=6, help="rollouts per question (group size)")
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--steps", type=int, default=1, help="passes over the question subset")
    ap.add_argument("--save-every", type=int, default=0,
                    help="checkpoint every N steps (0 = only at end); for long runs")
    ap.add_argument("--teacher-inject", action=argparse.BooleanOptionalAction, default=None,
                    help="add 1 gold-verified teacher trajectory per group (David-GRPO); "
                         "default: on when data/raw/qa_traces.jsonl exists")
    ap.add_argument("--demo", action="store_true",
                    help="pure-logic self-check: rewards + observation-masking audit (no model/Docker)")
    a = ap.parse_args()
    if a.demo:
        demo()
        return
    train(a.model, a.out, a.limit, a.num_gen, a.lr, a.steps, a.teacher_inject, a.save_every)


if __name__ == "__main__":
    main()
