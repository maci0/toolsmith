# toolsmith: results

A sub-1B model that knows almost nothing but retrieves well. One-page summary of
what was built and what it measured. Details in `STATUS.md`, `docs/BENCHMARKS.md`,
`MODEL_CARD.md`.

## The thesis, proven

Do not store knowledge in weights. Store the skill of retrieving it. North-star
metric: **retrieval-lift** = tool-augmented accuracy minus closed-book accuracy.

On **SimpleQA-Verified** (n=30, curated, real web tools in Docker):

- base **Qwen3.5-0.8B**: closed-book **0.000** -> tool-augmented **0.533**
- **retrieval-lift = +0.533**

The base 0.8B knows none of these facts from memory (0.000 closed-book) yet answers
53% of them with tools. No published sub-1B SimpleQA-with-search number exists; the
closest peers are Lucy-1.7B (78.3) and Jan-nano-4B (~80), at 2-5x the parameters.

## No training approach beats the base

Every method was measured on the same SimpleQA-Verified retrieval-lift:

| Approach | lift |
|---|---|
| **base Qwen3.5-0.8B** | **+0.533** |
| gemma-4-E2B-it (2B-class base) | +0.367 |
| SFT (939 gold-verified traces) | +0.367 |
| multi-turn RL, 6 steps (local) | +0.367 |
| multi-turn RL, 15 steps (GB10, teacher-injection) | +0.300 |
| multi-turn RL, 100 steps (GB10) | +0.133 |
| gemma-4-E2B SFT (see caveat) | +0.000 |

Supervised fine-tuning improves static tool-call *format* (name_acc 0.536 -> 0.679,
+0.143 on the tool-eval) but narrows the agentic retrieval the base already does
well. Logit-KD, a bigger base, and reinforcement learning all land below the base
too. RL is fragile at 0.8B and degrades *monotonically* with more steps: 6 steps
+0.367, 15 steps +0.300, 100 steps +0.133. More RL is strictly worse, so the
200-step run was killed. Beating the base would need a different order of compute
(hundreds of RL steps with a large rollout batch = days of live-web rollouts) or a
from-scratch pretrain with deliberately minimal baked knowledge.

*Caveat on the gemma-4-E2B SFT row:* that run is a weak data point, not a clean
refutation. Its training loss stayed near 18 (a healthy SFT sits under 2) because
the gemma trace rendering and tool-token weighting did not line up with the gemma-4
chat format. Tool and closed-book both scored 0.067 (lift +0.000): the SFT model
ignores tools. This was re-verified after fixing a loader bug (the eval first
loaded the adapter through `AutoModelForCausalLM`, which silently dropped the LoRA
on gemma's `Gemma4ForConditionalGeneration` arch); with the adapter *correctly
attached* (410 LoRA modules, explicit `PeftModel`) the numbers are identical, so
the loss-18 adapter is effectively inert rather than harmful. The *solid* gemma
comparison is the base model: base gemma-4-E2B +0.367 still trails base
Qwen3.5-0.8B. SFT did not rescue gemma, consistent with the Qwen direction, but the
defective training run means this row is directional only.

## Context

Needle-in-a-haystack recall, base model, on the GB10:

| length | recall |
|---|---|
| 32K / 128K / 262K | 1.00 (native, no degradation) |
| 524K (YaRN, no continued-pretrain) | 0.33 |
| 1M (YaRN, no continued-pretrain) | 0.00 |

262K is real out of the box (needle 1.00, zero training). Extending past it via
continued-pretrain was attempted on the GB10 and hit two memory walls, one solved
and one not:
1. **LM-head logits** [1, seq, 152064] = 79GB@262K (155/310/620GB at 512K/1M/2M).
   SOLVED: we implemented chunked cross-entropy in-repo (never materializes the
   full logit tensor; ~2.5GB peak), validated numerically and on-GPU, trains
   cleanly at 128K (loss 1.86 == stock 1.94). A reusable long-context primitive.
2. **Dense causal mask** [seq, seq] = 256GB@512K. SOLVED: built flash-attn 2.8.3
   for this box (Blackwell aarch64 sm_121, image `toolsmith-gb10-fa`) and used
   `flash_attention_2` - the is_causal path allocates no mask tensor.
3. **Activation memory** O(seq). NOT solved on one device: gradient checkpointing
   keeps O(seq x layers) boundary activations, so 128K trains at ~47GB but 384K and
   512K both OOM at ~121GB. Even the checkpointed forward (running the full model
   with `lm_head` swapped to Identity to avoid the 79GB logits while keeping
   unsloth's checkpointing) cannot bring 512K under 128GB.

So the *trainable* ceiling on a single GB10 is ~300K, essentially the 262K native
window. flash-attn removed the mask wall (real), but the O(seq) activation wall is
the binding limit and needs multi-device activation sharding (FSDP / tensor or
context parallel) - one spark is one GPU. See `STATUS.md` for the full diagnosis.
We do not claim any trained length beyond the 262K native; no >262K adapter exists.

## The deliverable

The shippable asset is **base Qwen3.5-0.8B + the tool/retrieval harness**:

- 8 tools, all sandboxed in Docker: `current_time`, `rag_search`, `research`,
  `web_search`, `web_fetch`, `code_exec`, `shell_exec`, `delegate`.
- Retrieval stack: multi-query + hybrid BM25/dense (RRF) + rerank, bge/e5 embeddings.
- Working-memory curation + self-consistency at inference time.
- 262K context, emits qwen3_coder XML tool calls; a gemma tool-call parser is also
  wired (multi-model).
- Full eval suite: SimpleQA-Verified / PopQA / NQ (retrieval-lift), BFCL (tool
  calling), When2Call (abstention), HumanEval, long-context needle.

## Reproduce

```bash
# retrieval-lift, base vs any adapter, on SimpleQA-Verified
python -m toolsmith.bench_ab --base Qwen/Qwen3.5-0.8B --source simpleqa --qa-limit 30
# or one model, one mode
python -m toolsmith.agentic_qa --model Qwen/Qwen3.5-0.8B --source simpleqa --limit 30 --curate
python -m toolsmith.agentic_qa --model Qwen/Qwen3.5-0.8B --source simpleqa --limit 30 --curate --closed-book
```

## Honest limits

- Eval samples are small (n=30) and directional; the *direction* (base is the
  strong retriever, training does not beat it) is consistent across many runs.
- SimpleQA-Verified answers are checked with normalized `contains` + token-F1, not
  exact match; a semantic judge is available (`--judge`).
- No overclaiming: the base is the asset. Distillation and RL at feasible scale did
  not improve it. That is the finding.

## Multi-benchmark retrieval-lift (statistically firm, n=100)

The SimpleQA number is not a one-benchmark fluke, and it holds up under proper
statistics. Base Qwen3.5-0.8B, DuckDuckGo, **n=100 per benchmark**, tool-augmented
minus closed-book (`contains`), with a **paired bootstrap 95% CI** (2000 iters) on
each lift:

| Benchmark | closed-book | tool-augmented | lift | 95% CI |
|---|---|---|---|---|
| SimpleQA-Verified | 0.020 | 0.620 | **+0.600** | [0.50, 0.70] |
| TriviaQA | 0.150 | 0.740 | **+0.590** | [0.48, 0.69] |
| PopQA | 0.160 | 0.510 | **+0.350** | [0.25, 0.45] |
| NQ-open | 0.120 | 0.320 | **+0.200** | [0.10, 0.30] |
| **mean** | | | **+0.435** | all CIs > 0 |

Every lift is positive and **every CI lower bound is above zero** - the
retrieval-lift is statistically significant on all four single-hop QA benchmarks,
not merely directional. The n=100 mean (+0.435) matches the earlier n=15
directional estimate (+0.417). Reproduce: `TS_SEARCH_BACKEND=duckduckgo
python scripts/multibench.py --limit 100` (writes outputs/multibench_n100.json).

Metric note: exact-match (EM) lift is ~0 across the board - not because retrieval
fails, but because the 0.8B answers in free-form ("Paris is the capital") while the
gold is a short span ("Paris"), so strict string-equality never fires. `contains`
(and token-F1) is the honest metric here; a proper EM would need a normalized or
semantic-judge match (`--judge` is available for that).

Semantic-judge cross-check (GLM-5.2, n=100, same run for both metrics): mean
judge-lift **+0.507** vs contains **+0.453** - the lift survives a meaning-aware
grader and reads *higher*, so `contains` is a conservative floor, not a substring
artifact. Per benchmark: SimpleQA +0.730[0.64,0.81], TriviaQA +0.510[0.41,0.61],
PopQA +0.490[0.39,0.59], NQ +0.300[0.20,0.40]; all judge CIs > 0. (TriviaQA judge
< contains because judge-API 500s in its tool pass fall back to 0, biasing it
down.) Data: `outputs/multibench_judge.json`.

Multi-hop tail (2-4 hop, n=100, contains): the lift persists, does not collapse.
HotpotQA (2-hop) closed 0.190 -> tool 0.420 = **+0.230** [0.12,0.34]; MuSiQue (2-4
hop) closed 0.010 -> tool 0.200 = **+0.190** [0.11,0.28]; mean **+0.210**, both
CIs > 0. The lift shrinks with hop depth (single-hop +0.453 -> multi-hop +0.210)
and the absolute multi-hop tool score is low (MuSiQue 0.200 = the 0.8B is
capacity-limited on composition), but retrieval still moves it firmly off a
near-zero closed-book floor. Data: `outputs/multibench_multihop.json`.

*Earlier n=15 run (directional, superseded by the n=100+CI above):* SimpleQA +0.600,
TriviaQA +0.533, PopQA +0.267, NQ +0.267, mean +0.417.
