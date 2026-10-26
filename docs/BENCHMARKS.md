# Benchmarks: final honest results (2026-07-08)

Every number below is measured. The unit of comparison is **model x benchmark**;
the models are the raw base (`Qwen/Qwen3.5-0.8B`), the tuned adapter
(`outputs/sft`, 939-trace SFT, r16, lr2e-4, 3 epochs), and a reference base
(`google/gemma-4-E2B-it`). No number here is projected or rounded up. The bottom
line first: the retrieval-first thesis is proven **by the base model**, and the
tuned adapter is not yet a net win end to end.

---

## Eval flow

```mermaid
flowchart LR
    M["model<br/>base 0.8B / tuned SFT"] --> TE["tool-eval<br/>bench_ab, eval_endpoint"]
    M --> RL["retrieval-lift<br/>tool-aug vs closed-book"]
    M --> BF["BFCL<br/>eval_bfcl (AST)"]
    M --> HE["HumanEval<br/>eval_humaneval pass@1"]
    M --> LC["long-context<br/>eval_longctx needle + multihop"]
    TE --> R["base vs tuned<br/>delta report"]
    RL --> R
    BF --> R
    HE --> R
    LC --> R
```

---

## Results table (all measured, 2026-07-08)

| Benchmark (setup) | base Qwen3.5-0.8B | 939-data SFT (`outputs/sft`) | gemma-4-E2B-it |
|---|---|---|---|
| SimpleQA-Verified closed-book, contains (n=30, curated) | 0.000 | 0.000 | 0.033 |
| SimpleQA-Verified tool-augmented, contains (n=30, real web tools) | **0.533** | 0.367 | 0.400 |
| **SimpleQA-Verified retrieval-lift** | **+0.533** | +0.367 (SFT) | +0.367 (gemma); RL +0.367 |
| When2Call accuracy (n=100) | 0.24 | 0.24 | not run |
| When2Call over_call_rate (n=100) | 0.41 | 0.41 | not run |
| Static tool-eval name_acc (28-ex OLD test) | 0.536 | 0.679 | not run |
| Static tool-eval arg_valid (28-ex OLD test) | 0.536 | 0.679 | not run |
| Static tool-eval hallucination / false_call | 0.000 / 0.000 | 0.000 / 0.000 | not run |

Notes, each traceable to a measured run:

- **SimpleQA-Verified lift is the headline.** The base scores 0.000 closed-book
  (it knows none of these long-tail facts) and 0.533 with real web tools in
  Docker: a **+0.533** retrieval-lift on the RAW base. No published sub-1B
  SimpleQA-with-search number exists, so this is a novel sub-1B result. The
  reported metric is `contains` (answers are verbose; `contains` is the honest
  metric, f1 was 0.06 tool-augmented).
- **SFT regressed end-to-end retrieval.** The 939-data SFT scores 0.367
  tool-augmented (lift +0.367), **below** the base's 0.533. Imitating trace
  format narrows the base's open-loop gathering. This is the key honest finding:
  the tuned model wins static tool-format but loses agentic retrieval.
- **When2Call is unchanged by SFT.** Base and 939-SFT both score accuracy 0.24
  and over_call_rate 0.41. SFT moved nothing on the abstention axis.
- **The static tool-eval +0.143 is real but split-local.** name_acc / arg_valid
  went 0.536 -> 0.679 on the ORIGINAL 28-example test, with 0 hallucination and
  0 false calls. But the gold-merge SHIFTED the test distribution: base name_acc
  drops to 0.107 on the new merged test, so this +0.143 is valid ONLY on the
  original split and is not comparable across the gold-merge boundary.
  (`arg_exact` 0.107 -> 0 is a metric artifact from exact-string matching diverse
  args; ignore it.)
- **gemma-4-E2B-it: Qwen-0.8B wins the base-capacity test.** With the gemma call:name{...} parser fixed, gemma SimpleQA lift is +0.367 (closed 0.033 to tool 0.400), below base Qwen 0.8B +0.533. A 2B-class base does NOT beat Qwen3.5-0.8B here. Its closed-book 0.033
  confirms low baked-in knowledge (thesis-compatible), but tool-augmented 0.000
  is a harness artifact: our loop parses only `qwen3_coder` XML tool calls, and
  gemma emits a different tool-call format, so zero calls are parsed. A fair
  gemma number needs a gemma tool-call parser wired into eval/serve.

---

## Multi-benchmark retrieval-lift (base Qwen3.5-0.8B, n=100 + CI95, 2026-07-13)

The SimpleQA lift is not a one-benchmark fluke, and it is statistically firm. Base
model, DuckDuckGo backend, **n=100 per set**, tool-augmented minus closed-book
(contains), with a **paired bootstrap 95% CI** (2000 iters) on each lift.

| Benchmark | closed-book | tool-augmented | lift | 95% CI |
|---|---|---|---|---|
| SimpleQA-Verified | 0.020 | 0.620 | **+0.600** | [0.50, 0.70] |
| TriviaQA | 0.150 | 0.740 | **+0.590** | [0.48, 0.69] |
| PopQA | 0.160 | 0.510 | **+0.350** | [0.25, 0.45] |
| NQ-open | 0.120 | 0.320 | **+0.200** | [0.10, 0.30] |
| **mean** | | | **+0.435** | all CIs > 0 |

Every lift positive, every CI lower bound above 0 -> significant on all four
single-hop QA sets. The n=100 mean (+0.435) confirms the earlier n=15 directional
+0.417. EM-lift is ~0 (exact-match too strict for free-form answers; contains/F1 is
the honest metric). Reproduce: `TS_SEARCH_BACKEND=duckduckgo python scripts/multibench.py --limit 100`

**Semantic-judge cross-check (GLM-5.2, `--judge`, n=100, same run):** mean
judge-lift **+0.507** > contains **+0.453** -> the lift is not a substring
artifact, it survives a meaning-aware grader. Per set: SimpleQA +0.730[0.64,0.81],
TriviaQA +0.510[0.41,0.61], PopQA +0.490[0.39,0.59], NQ +0.300[0.20,0.40]; all
judge CIs > 0. Judge > contains on 3/4 (TriviaQA judge biased down by judge-API
500s in its tool pass -> fallback-to-0). `outputs/multibench_judge.json`.

**Multi-hop tail (2-4 hop, n=100, contains):** lift persists, no collapse.
HotpotQA (2-hop) 0.190->0.420 = **+0.230**[0.12,0.34]; MuSiQue (2-4 hop)
0.010->0.200 = **+0.190**[0.11,0.28]; mean **+0.210**, both CIs > 0. Shrinks with
hop depth (single-hop +0.453 -> multi-hop +0.210); absolute multi-hop tool score
low (MuSiQue 0.200 = 0.8B capacity-limited on composition) but retrieval moves it
off a ~0 closed-book floor. `outputs/multibench_multihop.json`.

## No training approach beats the base (retrieval-lift, SimpleQA)

| Approach | lift | note |
|---|---|---|
| **base Qwen3.5-0.8B** | **+0.533** | the deliverable |
| SFT (939 gold traces) | +0.367 | improves static format, narrows agentic retrieval |
| RL 6 / 15 / 100 steps | +0.367 / +0.300 / +0.133 | monotonic collapse; 200-step killed |
| gemma-4-E2B base | +0.367 | 2B-class base still loses |
| gemma-4-E2B SFT | +0.000 | defective training (loss ~18); adapter re-verified attached (410 modules), inert; directional only |

RL is fragile at 0.8B and degrades with more steps. The gemma SFT row is a weak
data point (training loss stayed near 18); the adapter was re-verified correctly
attached with the fixed loader and the result is unchanged, so the loss-18 adapter
is inert. The solid gemma comparison is the base, which still trails Qwen. See
`RESULTS.md` for the full caveat.

---

## Long-context needle recall (base Qwen3.5-0.8B, GB10)

Single-needle-in-haystack, depths 0.1 / 0.5 / 0.9:

| Context length | Recall | Method |
|---|---|---|
| 32K | 1.00 | native |
| 128K | 1.00 | native |
| 262K | 1.00 | native (at max_position_embeddings) |
| 524K | 0.33 | YaRN factor-4, NO continued-pretrain |
| 1M | 0.00 | YaRN factor-4, NO continued-pretrain |

262K native is perfect out of the box. YaRN RoPE extension alone does NOT hold
past native (524K half-breaks, 1M fails). Real 1M/2M needs the `train_longctx.py`
continued-pretrain stage (built, unrun, multi-hour). **262K is the honest shipped
context today**; 2M is a training run, not a config flag.

---

## GRPO round 1 (from the raw base)

Single-step GRPO started from the RAW base (not from the SFT checkpoint) reached
tool_score **1.04** vs SFT **~1.2**. RL-from-base underperforms SFT, as expected
at sub-1B (the trainer itself is meant to start from the SFT checkpoint). This is
a sequencing result, not a headline.

---

## What is shippable

The **base `Qwen/Qwen3.5-0.8B` plus the tool / retrieval / 262K-context harness**
is the asset. On SimpleQA-Verified the base goes from 0.000 closed-book to 0.533
with real web tools (+0.533 lift), a novel sub-1B retrieval-lift number, and it
recalls a needle perfectly out to 262K native context. That harness (agentic
loop, sandboxed Docker tools, `qwen3_coder` XML parsing, retrieval stack, 262K
context) is what ships.

The **tuned adapter (`outputs/sft`) is not a net win end to end and must not be
overclaimed.** It wins static tool-format on the original test split
(+0.143 name_acc / arg_valid, 0 hallucination, 0 false calls) but **regresses**
agentic retrieval (SimpleQA lift 0.367 < base 0.533) and changes nothing on
When2Call. The distillation value on the end-to-end metric is not yet
demonstrated.

---

## What did not work / open

- **SFT is a dead end on this data.** Gold-merged SFT retrains scored tool_score
  -0.56 / -0.63 / -0.68 (v1 / v2 / v3), all with false_call 1.0 (over-calling
  every no-tool example). Minority-masking (v3) did not fix it, so the
  over-calling traces to the gold QA traces themselves (which always call a tool
  to answer), not to Hammer mask-augmentation. Combined with the SimpleQA
  regression, imitation SFT on this data is confirmed dead. SFT variants are
  STOPPED.
- **Outcome-RL with live tools is the untested lever.** Multi-turn GRPO with an
  F1/cover reward and teacher-injection (built in `env.py` / `train_multiturn.py`)
  optimizes the OUTCOME rather than the trace format. It needs agentic rollouts
  with live Docker tools on the training box, an infra step not yet done. This is
  the real remaining lever.
- **gemma (or any stronger base) needs harness adaptation.** A gemma tool-call
  parser and its chat/tool format must be wired into eval/serve before any base
  can be compared fairly. Its low closed-book (0.033) says it would also be a
  retrieval-first candidate, but the number cannot be trusted until the harness
  speaks its format.
- **1M / 2M context needs continued-pretrain.** YaRN alone degrades past 262K
  (524K 0.33, 1M 0.00). The `train_longctx.py` continued-pretrain stage is built
  but unrun.

---

## Peer reference (from `RESEARCH_BENCHMARKS.md`)

| Model | Benchmark | Score | Params vs ours |
|---|---|---|---|
| Hammer2.1-0.5b | BFCL v3 | 45.02 | ~0.6x |
| xLAM-2-1b | BFCL v3-overall | 54.0 | ~1.2x |
| Lucy-1.7B | SimpleQA-with-search | 78.3 | ~2x |
| Jan-nano-4B | SimpleQA-with-search | ~80 | ~5x |

Our base's 0.533 SimpleQA-with-search `contains` at 0.8B sits below the 1.7B-4B
peers, which is expected: those models are 2-5x our parameter count and the
result is the first sub-1B point on this benchmark-with-search methodology.

---

## Pipeline and curriculum

The end-to-end data pipeline and the training ladder these benchmarks measure are
diagrammed in [`ARCHITECTURE.md`](ARCHITECTURE.md#mermaid-views). Live status and
the dated result log: [`../STATUS.md`](../STATUS.md).
