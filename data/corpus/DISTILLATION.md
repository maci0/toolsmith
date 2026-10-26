# Distillation methods

How we turn big teachers (GLM-5.2, Grok, Qwen3.6-27B) into a tiny Qwen3.5-0.8B
student that is retrieval-first and excellent at tool calling. Read top to bottom:
the methods stack into a curriculum, each fixing what the previous leaves.

Two distinct "distillation" ideas run here, and they are NOT the same thing:

- **Behavior distillation** (text-level): copy the teacher's *outputs* (tool-call
  trajectories) as training text. Works across different tokenizers.
- **Logit distillation** (KL-level): copy the teacher's *probability distribution*
  over the next token. Much richer, but requires the SAME tokenizer.

---

## 1. Trace SFT (behavior cloning) — the bootstrap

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

## 2. Logit KD (knowledge distillation) — the flagship

**The core idea.** Instead of training the student on the teacher's single chosen
token (a "hard label", a one-hot vector), train it on the teacher's full
probability distribution over the vocabulary (a "soft label"). That distribution
is dense information: for the prompt "the capital of France is", a good teacher
puts 0.9 on "Paris", 0.03 on "Lyon", 0.02 on "a"... The student learns not just
the answer but the teacher's entire sense of what is plausible — the "dark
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
- We only apply it on **assistant-token positions** (label != -100) — we distill
  how to *act*, not how to echo the user or tool output.

**Why it is stronger than SFT.** SFT says "output token 4242 here." KD says
"here is the whole shape of what a 27B model believes should come next, and how
sure it is." For a 0.8B student the extra signal is the difference between
memorizing and generalizing — especially for tool selection (which tool, given
several plausible ones) and argument formatting.

**The hard requirement: same tokenizer.** KL is computed position-by-position
over the same vocabulary. Teacher and student MUST share the tokenizer and vocab,
or the distributions are not comparable. This is why:
- GLM-5.2 and Grok can only do **behavior** distillation (different tokenizers).
- We add **Qwen3.6-27B** as the KD teacher: it is `model_type: qwen3_5`, the same
  family and tokenizer as the student Qwen3.5-0.8B, so its logits align token-for-
  token. (Cross-tokenizer KD exists — ULD, MinED — but it is lossy; same-family is
  clean and free.)

**Memory (top-k trick).** A full teacher distribution is `[seq_len, vocab≈248k]`
per example — huge. We distill only the teacher's **top-k logits** (default k=64):
gather the teacher's k most likely tokens per position, compute KL over that
subset. The tail is ~0 probability anyway, so this is near-lossless and bounds
memory. The GB10's 128GB unified memory holds a bf16 27B teacher (frozen, no_grad)
+ the LoRA student comfortably.

**How to run.** `train_kd.py`: loads the frozen Qwen3.6-27B teacher + LoRA student,
forwards both on the same batch, computes the blended KD+CE loss. Typically run
AFTER trace-SFT (KD refines a student that already has the format), or blended in.

File: `train_kd.py`. Args: `--teacher`, `--alpha`, `--temp`, `--topk`.

---

## 3. Rejection sampling / best-of-N — data quality

**What.** For each seed, have the teacher generate N trajectories; keep only the
best one by a programmatic score (reached a final answer, all tool calls schema-
valid, tool results succeeded, fewer steps, no errors).

**Why.** A 0.8B student poisons fast on mediocre traces. Curating best-of-N raises
the floor of the training data. Quality beats quantity at this size.

File: `generate_traces.py` (`--samples N`, `score_trajectory`).

---

## 4. On-policy distillation (ReST / RFT / GKD) — fixes exposure bias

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

## 5. GRPO — reinforce with a verifiable reward

**What.** RL where the reward is programmatic (not a learned reward model), so it
cannot be gamed by fluent text: valid tool + schema-correct args + the retrieval
reflex (penalize answering from memory when a tool was available) + efficiency.

**Why.** SFT/KD imitate; GRPO *optimizes* the behavior we actually want. This is
where "distrust my own knowledge, reach for the tool" gets trained directly.

Files: `train_grpo.py` / `train_grpo_hf.py` (single-step), `env.py` +
`train_grpo_multiturn.py` (full agentic rollouts, reward = final-answer correctness
+ tool hygiene + step efficiency).

---

## 6. Supporting techniques

- **Tool-token loss weighting** (`--tool-weight`): up-weight CE on the
  `<function=...><parameter=...>` tokens. Those tokens ARE the product; a wrong
  word in prose is cheap, a wrong tool name is not.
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
   -> trace SFT            (behavior clone, format + reflex)       [GLM+Grok]
   -> logit KD             (soft-label refinement)                 [Qwen3.6-27B]
   -> tool-token weighting (during SFT/KD)
   -> single-step GRPO     (verifiable reward: tool + args + reflex)
   -> on-policy flywheel   (student rollouts, teacher-graded, iterate)
   -> multi-turn GRPO      (full agentic rollouts, outcome reward)
   -> 2M long-context      (train_longctx, DeltaNet fla kernels)
   with: decontamination, grammar-constrained decoding, best-of-N filtering
```

Rule of thumb for weighting effort: **on-policy + KD + RL > offline SFT** as the
teacher/student gap grows. SFT is the bootstrap; the later stages are where the
tiny student actually closes the gap on the big teachers.

North-star metric throughout: **retrieval_lift = acc(tool-augmented) -
acc(closed-book)** on decontaminated, post-cutoff questions. A knowledge-light
model that retrieves well should have a large lift — that gap IS the thesis.
