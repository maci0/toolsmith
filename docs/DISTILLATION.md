# Distillation methods

TL;DR: six methods (trace SFT, logit KD, best-of-N, on-policy, GRPO, supporting
tricks) stack into one curriculum; each fixes what the previous leaves. New here?
Start with the one-page map in [`ARCHITECTURE.md`](ARCHITECTURE.md).

How we turn big teachers (GLM-5.2, Grok, Qwen3.6-27B) into a tiny Qwen3.5-0.8B
student that is retrieval-first and excellent at tool calling. Read top to bottom:
the methods stack into a curriculum, each fixing what the previous leaves.

Two distinct "distillation" ideas run here, and they are NOT the same thing:

- **Behavior distillation** (text-level): copy the teacher's *outputs* (tool-call
  trajectories) as training text. Works across different tokenizers.
- **Logit distillation** (KL-level): copy the teacher's *probability distribution*
  over the next token. Much richer, but requires the SAME tokenizer.

---

## 1. Trace SFT (behavior cloning) - the bootstrap

**What.** Teachers solve seed queries by calling real tools (executed in Docker
sandboxes); we record the full trajectory (system, user, assistant tool_calls,
tool results, final answer) and fine-tune the student to reproduce the assistant
turns. Loss is masked to assistant tokens only.

**Why.** Cheap, stable, works with GLM/Grok (different tokenizers) because it is
just text. Gets the student ~80% of the way: the tool-call format, the
discover-then-act reflex, multi-hop shape.

**Limit.** The student only ever sees the *chosen* token, never *how confident*
the teacher was or what the runner-up tokens were. It memorizes surface form. At
a ~1000x capacity gap this leaves a lot on the table -> that is what logit KD fixes.

Files: `train_sft.py` (unsloth), `train_sft_hf.py` (portable transformers+PEFT).

---

## 2. Logit KD (knowledge distillation) - the flagship

**The core idea.** Instead of training the student on the teacher's single chosen
token (a "hard label", a one-hot vector), train it on the teacher's full
probability distribution over the vocabulary (a "soft label"). That distribution
is dense information: for the prompt "the capital of France is", a good teacher
puts 0.9 on "Paris", 0.03 on "Lyon", 0.02 on "a"... The student learns not just
the answer but the teacher's entire sense of what is plausible - the "dark
knowledge" that hard labels throw away. One soft label ~= hundreds of hard labels
worth of signal.

**The loss.** For each token position, minimize the KL divergence between the
student's and teacher's next-token distributions, softened by a temperature T:

```
p_T(x)  = softmax(teacher_logits / T)     # teacher soft target
p_S(x)  = softmax(student_logits / T)     # student
L_KD    = T^2 * KL(p_T || p_S)            # T^2 keeps gradient scale sane
L       = alpha * L_KD + (1 - alpha) * L_CE(student, gold_labels)
```

- **Temperature T** (>1) softens both distributions so the small probabilities
  (the dark knowledge) actually contribute to the gradient. T^2 rescales because
  softening shrinks gradients.
- **alpha** blends KD against ordinary cross-entropy on the gold token, so the
  student still nails the exact answer, not just the shape.
- We only apply it on **assistant-token positions** (label != -100) - we distill
  how to *act*, not how to echo the user or tool output.

**Why it is stronger than SFT.** SFT says "output token 4242 here." KD says
"here is the whole shape of what a 27B model believes should come next, and how
sure it is." For a 0.8B student the extra signal is the difference between
memorizing and generalizing - especially for tool selection (which tool, given
several plausible ones) and argument formatting.

**The hard requirement: same tokenizer.** KL is computed position-by-position
over the same vocabulary. Teacher and student MUST share the tokenizer and vocab,
or the distributions are not comparable. This is why:
- GLM-5.2 and Grok can only do **behavior** distillation (different tokenizers).
- We add **Qwen3.6-27B** as the KD teacher: it is `model_type: qwen3_5`, the same
  family and tokenizer as the student Qwen3.5-0.8B, so its logits align token-for-
  token. (Cross-tokenizer KD exists - ULD, MinED - but it is lossy; same-family is
  clean and free.)

**Memory (top-k trick).** A full teacher distribution is `[seq_len, vocab≈248k]`
per example - huge. We distill only the teacher's **top-k logits** (default k=64):
gather the teacher's k most likely tokens per position, compute KL over that
subset. The tail is ~0 probability anyway, so this is near-lossless and bounds
memory. The GB10's 128GB unified memory holds a bf16 27B teacher (frozen, no_grad)
+ the LoRA student comfortably.

**How to run.** `train_kd.py`: loads the frozen Qwen3.6-27B teacher + LoRA student,
forwards both on the same batch, computes the blended KD+CE loss. Typically run
AFTER trace-SFT (KD refines a student that already has the format), or blended in.

File: `train_kd.py`. Args: `--teacher`, `--alpha`, `--temp`, `--topk`.

**Offline logit caching (the speed fix).** The naive loop forwards the 27B teacher
EVERY step (~61s/step, ~3.7h/run, and it hit a pickle-save crash) just to read a
distribution that never changes: the teacher is frozen. So run it ONCE.
`cache_teacher_logits.py` tokenizes each training example with the SAME
`train_kd._build_example` (so labels / assistant spans align exactly), forwards the
teacher under `no_grad`, and saves each assistant next-token position's top-k logits
+ vocab indices to disk (keyed by a hash of the token ids, so train/val never collide
and a rerun resumes). Then `train_kd --cached-logits <dir>` reads them back and the
KD step costs a student forward plus a top-k gather, i.e. **~SFT speed**. The
alignment mirrors the causal shift in `kd_loss_components` (position `p` kept when
`labels[p+1] != -100`), recomputed identically at train time, so cached rows line up
one-to-one with the student's assistant positions. A `meta.json` records
teacher/topk/max_seq for `train_kd` to verify against.

```bash
python -m toolsmith.cache_teacher_logits --topk 64 --max-seq 8192
python -m toolsmith.train_kd --cached-logits data/processed/teacher_logits
```

---

## 3. Rejection sampling / best-of-N - data quality

**What.** For each seed, have the teacher generate N trajectories; keep only the
best one by a programmatic score (reached a final answer, all tool calls schema-
valid, tool results succeeded, fewer steps, no errors).

**Why.** A 0.8B student poisons fast on mediocre traces. Curating best-of-N raises
the floor of the training data. Quality beats quantity at this size.

File: `generate_traces.py` (`--samples N`, `score_trajectory`).

**Gold-verified multi-hop traces (strategy, not just format).** `generate_traces`
seeds the teacher with *synthetic* queries: nothing checks whether the teacher
reached a CORRECT answer, so those traces teach tool FORMAT but not retrieval
STRATEGY. `gen_qa_traces.py` seeds the SAME agentic loop (GLM+Grok round-robin, real
Docker-sandboxed tools, gold-aware best-of-N) with real QA that has GOLD answers:
`--qa-source hotpot` (HotpotQA distractor), `musique` (dgslibisey/MuSiQue), `2wiki`
(xanhho/2WikiMultihopQA), or `local` (`configs/qa_eval.jsonl`). HF sources seed from
`--split train`; passing `validation` is refused, because that is the split
`agentic_qa` evaluates on and seeding from it would leak eval questions into
training verbatim. It then KEEPS ONLY traces whose final answer matches the gold
(loose containment or token-F1 >= 0.5). A verified trace demonstrates a retrieval
path that actually works, so distilling it teaches strategy. The teacher's
chain-of-thought (`message.reasoning_content`) is preserved on the trace, so its
reasoning is distilled alongside its tool calls (see reasoning-span weighting
below). This is the data lever for the retrieval-lift gap that plain SFT did not
close (STATUS.md).

```bash
python -m toolsmith.gen_qa_traces --qa-source hotpot --split train --limit 500 --workers 4 --samples 3
```

---

## 4. On-policy distillation (ReST / RFT / GKD) - fixes exposure bias

**The problem SFT leaves.** SFT trains on the *teacher's* trajectories. At
inference the student follows its *own* (slightly wrong) trajectory into states
the teacher never visited, and compounds errors. This is exposure bias.

**The fix.** Train on the *student's own* rollouts, corrected by the teacher:
1. the current student generates trajectories,
2. the teacher judges / fixes them,
3. passing ones become new SFT data,
4. retrain; repeat (a flywheel).

Because the data now comes from the student's own distribution, it learns to
recover from its own mistakes. On-policy matters MORE than offline SFT as the
capacity gap grows.

Files: `onpolicy_distill.py`, `scripts/flywheel.sh` (the round loop).

---

## 5. GRPO - reinforce with a verifiable reward

**What.** RL where the reward is programmatic (not a learned reward model), so it
cannot be gamed by fluent text: valid tool + schema-correct args + the retrieval
reflex (penalize answering from memory when a tool was available) + efficiency.

**Why.** SFT/KD imitate; GRPO *optimizes* the behavior we actually want. This is
where "distrust my own knowledge, reach for the tool" gets trained directly.

**Faithfulness + abstention rewards** (`rewards.py`, pure functions, opt-in behind
weights). Two retrieval-first extras beyond tool/schema/arg matching:
- `faithfulness_reward`: reward answer content that is grounded in the retrieved
  observations; penalize specifics that appear in NO retrieval (i.e. hallucination).
- `abstention_reward`: when the model has no grounding, reward saying it must look it
  up / declining to guess, and punish a confident specific answer.
These target the retrieval-lift gap directly: the failure isn't tool mechanics, it's
answering from memory instead of from evidence.

**Two rollout paths for the multi-turn reward** (`env.py`, same reward philosophy):
- verifiers path (`train_grpo_multiturn.py`): the heavy, production route; verifiers
  drives rollouts (usually over vLLM), veRL/SkyRL are heavier swaps.
- self-contained path (`train_multiturn.py`): reuses the deployed loop
  (`AgentRunner.run` + Docker sandboxes) to roll out and scores with a pure
  `trajectory_reward`; a minimal REINFORCE loop, no vLLM/verifiers. Use it to
  understand the shape, then graduate to a real trainer.

Files: `train_grpo.py` / `train_grpo_hf.py` (single-step), `rewards.py`, `env.py` +
`train_grpo_multiturn.py` / `train_multiturn.py` (full agentic rollouts, reward =
final-answer correctness + tool hygiene + step efficiency).

---

## 6. Supporting techniques

- **Tool-token loss weighting** (`--tool-weight`): up-weight CE on the
  `<function=...><parameter=...>` tokens. Those tokens ARE the product; a wrong
  word in prose is cheap, a wrong tool name is not.
- **Reasoning-span distillation** (`train_sft_hf --reasoning-weight`): up-weight the
  loss on tokens inside the teacher's reasoning span (`<think>...</think>`), folded in
  from `reasoning_content` (from GLM/Grok / gold-verified traces). This distills the
  teacher's *reasoning*, not just its final tool call. Guarded so it never
  double-renders when the chat template already emits reasoning; tool spans take
  precedence over reasoning spans where they overlap.
- **Grammar-constrained decoding**: constrain generation to the valid qwen3_coder
  tool-call grammar (vLLM guided decoding / xgrammar). A 0.8B emits malformed JSON
  far more than a 27B; constraining makes invalid calls structurally impossible.
- **Decontamination** (`build_dataset.decontaminate`): drop training traces whose
  user text overlaps eval questions (normalized match / Jaccard >= 0.8). An
  un-decontaminated before/after number is noise.
- **Observation compression** (`compress.py`): distill big tool outputs to query-
  relevant spans before feeding them back, so the small model reasons over signal.

---

## How they compose (the curriculum)

```
diverse seeds (teacher-synthesized, all capabilities)
 + gold-verified multi-hop QA traces (gen_qa_traces, keep-correct-only)
   -> trace SFT            (behavior clone, format + reflex)       [GLM+Grok]
        + tool-token + reasoning-span weighting
   -> logit KD             (soft-label refinement, cached teacher)  [Qwen3.6-27B]
   -> single-step GRPO     (tool + args + reflex + faithfulness/abstention)
   -> on-policy flywheel   (student rollouts, teacher-graded, iterate)
   -> multi-turn GRPO      (full agentic rollouts, outcome reward)
   -> 2M long-context      (train_longctx, DeltaNet fla kernels)
   with: decontamination, grammar-constrained decoding, best-of-N filtering
```

Rule of thumb for weighting effort: **on-policy + KD + RL > offline SFT** as the
teacher/student gap grows. SFT is the bootstrap; the later stages are where the
tiny student actually closes the gap on the big teachers. This is not a hunch here:
the SFT baseline improved tool FORMAT (+0.143 name_acc/arg_valid) but did NOT move
retrieval-lift (both base and tuned near-zero on multi-hop, capacity-floored). So the
retrieval-STRATEGY gain, if it comes, comes from KD + RL + gold-verified data, not
more SFT. The ordering matters too, and is now measured: GRPO round 1 started from
the RAW base (skipping the SFT bootstrap) scored tool_score 1.04 vs SFT's 1.2 -
RL alone does not replace SFT; run GRPO on top of the gold-SFT checkpoint. See
STATUS.md for the numbers; do not overclaim.

North-star metric throughout: **retrieval_lift = acc(tool-augmented) -
acc(closed-book)** on decontaminated, post-cutoff questions. A knowledge-light
model that retrieves well should have a large lift - that gap IS the thesis.
