# Architecture: the whole system on one page

TL;DR: distill three big teachers into a **Qwen3.5-0.8B** student that knows almost
nothing but is excellent at *gathering* knowledge (web, RAG, code, shell) in Docker
sandboxes with a 1M+ context. This page is the map; the deep-dive docs are the
territory. Read this first, then jump to the linked doc for any box you care about.

- Why-and-how of every distillation stage -> [`DISTILLATION.md`](DISTILLATION.md)
- The sharpened objective, assumptions, failure modes, metrics -> [`METHODOLOGY.md`](METHODOLOGY.md)
- What skills/tools to train and how to weight them -> [`CAPABILITIES.md`](CAPABILITIES.md)
- Concrete HF datasets to blend in -> [`DATASETS.md`](DATASETS.md)
- The 2026 benchmark/dataset survey behind the eval plan -> [`RESEARCH_BENCHMARKS.md`](RESEARCH_BENCHMARKS.md)
- Live compute, real data counts, results -> [`../STATUS.md`](../STATUS.md)

---

## 1. The thesis (one sentence)

Don't store knowledge in weights; store the *skill of retrieving it*. A 0.8B model
cannot hold the world, so make it the best possible tool-caller and let RAG + web +
a huge context be its memory. The single number that proves it:

```
retrieval_lift = acc(tool-augmented) - acc(closed-book)
```

Weak closed-book plus strong with-tools is the design *working*, not failing.

---

## 2. Data-flow diagram (seeds to student)

```
                          TEACHERS
        GLM-5.2 + Grok (behavior)      Qwen3.6-27B (logits, same tokenizer)
              │                                     │
   ┌──────────┴───────────┐                         │
   ▼                      ▼                          │
 seedgen            generate_traces / gen_qa_traces  │  cache_teacher_logits
 (templated,        (agentic loop, real sandboxed    │  (top-k, ONCE, offline)
  controlled        tools, best-of-N --samples,      │          │
  coverage)         --synthesize open variety)       │          ▼
   │                      │                           │   data/processed/
   └──────────┬───────────┘                           │   teacher_logits/
              ▼                                        │          │
        filter_traces  ─── reject invalid /            │          │
              │            unsuccessful / dup          │          │
              ▼                                        │          │
        gen_qa_traces  ─── keep ONLY gold-verified     │          │
              │            multi-hop (retrieval        │          │
              │            STRATEGY, not just format)  │          │
              ▼                                        │          │
        build_dataset  ─── + xLAM-60k gold,            │          │
              │            decontaminate vs eval,      │          │
              │            split train/val/test        │          │
              ▼                                        │          │
        export_dataset ─── HF DatasetDict +            │          │
              │            datasheet card + gates      │          │
              │            (--push to Hub)             │          │
              ▼                                        │          │
   ┌─────────────────────  TRAINING CURRICULUM  ───────┴──────────┘
   │  train_sft (tool-weighted + --reasoning-weight)          [GLM+Grok text]
   │      -> train_kd --cached-logits (soft labels, ~SFT speed) [Qwen3.6-27B]
   │      -> train_grpo + rewards (tool/args/reflex/faithful/abstain)
   │      -> onpolicy_distill + flywheel.sh (fix exposure bias)
   │      -> train_grpo_multiturn / train_multiturn (whole-trajectory reward)
   │      -> train_longctx (progressive 256K->2M, DeltaNet kernels)
   └──────────────────────────┬───────────────────────────────────────────
                              ▼
                        outputs/sft, outputs/grpo, ...
                              │
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
   EVAL SUITE            SERVE / DEPLOY         RETRIEVAL STACK (rag.py)
   bench_ab (tool +      serve.py (agent loop)  multi-query expansion
     retrieval-lift)     serve_vllm_docker.sh   hybrid BM25+dense RRF
   eval_endpoint (vLLM)    (OpenAI endpoint,    rerank
   eval_bfcl             guided decoding)       bge-small / e5 embeddings
   eval_humaneval        export_gguf.sh         (host-side, local chroma)
   eval_longctx (needle)   (llama.cpp / Ollama)
```

Tool calls execute in Docker at **both** trace-generation time (grounded teacher
data) and inference time (`serve.py`): same `tools.dispatch`, same isolation, so
training and serving see identical observations.

---

## 3. The seven layers, each in one paragraph

### Data pipeline
Seeds come from two sources: `seedgen` (templated, per-capability, controlled
coverage) and `generate_traces --synthesize` (teachers invent open-ended queries).
Teachers solve them by calling real sandboxed tools; `--samples N` keeps the
best-of-N trajectory. `filter_traces` rejects invalid / unsuccessful / duplicate
traces (a 0.8B poisons fast on bad calls, so this gate is mandatory).
`gen_qa_traces` adds gold-verified traces (seeded from QA train splits,
`--qa-source hotpot|musique|2wiki|local --split train`, validation refused; keep
only correct-answer paths) that teach retrieval STRATEGY, not just format.
`build_dataset` merges in gold mixes (xLAM-60k via `--xlam`, plus opt-in
`--toolace N`, `--glaive N`, `--squad-neg N` abstention rows, `--dolly N`
plain-answer rows), decontaminates against the eval sets, and splits.
`export_dataset` is the quality gate to a reusable HF DatasetDict.
Deep dive: [`DATASETS.md`](DATASETS.md), [`DISTILLATION.md`](DISTILLATION.md) sec 1 and 3.

### Training curriculum
Each stage fixes what the previous leaves; effort weight rises with the teacher/
student gap. Trace SFT (tool-weighted loss + reasoning-span weighting) bootstraps
the format; cached logit KD refines it with the 27B's full next-token distribution;
GRPO optimizes the behavior we actually want (grounding + faithfulness + abstention);
the on-policy flywheel fixes exposure bias; multi-turn GRPO rewards the whole
trajectory; long-context continued-pretrain reaches the 2M working memory.
Deep dive: [`DISTILLATION.md`](DISTILLATION.md), [`METHODOLOGY.md`](METHODOLOGY.md) sec 4.

### Eval suite
`bench_ab` runs every metric on base vs tuned and prints the delta: tool-call
correctness (name/arg accuracy, hallucination, false/missed call) plus
retrieval-lift, closed-book vs tool-augmented (`--qa-file
configs/qa_retrieval.jsonl` for the discriminative set, `--nq` for NQ-open with
best-over-golds alias scoring, `--qa-hf` for the HotpotQA diagnostic).
The **planned headline** (from [`RESEARCH_BENCHMARKS.md`](RESEARCH_BENCHMARKS.md))
is retrieval-lift at the difficulty band a 0.8B can actually climb:
SimpleQA-Verified (peer-comparable to Lucy-1.7B / Jan-nano) + PopQA
popularity-stratified lift, plus BFCL V4 (incl. the `web_search` category, an
external retrieval-lift measurement) and When2Call abstention MCQs; HotpotQA is
demoted to a diagnostic (capacity-floored at 0.8B). `eval_endpoint` scores the
tool set in seconds against a vLLM endpoint, `eval_bfcl` runs the BFCL AST
categories today, `eval_humaneval` checks coding did not regress, `eval_longctx`
is the needle + multi-hop synthesis test at 1M/2M.
Deep dive: [`METHODOLOGY.md`](METHODOLOGY.md) sec 5, [`BENCHMARKS.md`](BENCHMARKS.md).

### Retrieval stack (`rag.py`)
`rag_search` runs host-side over a local chroma store. Three model-independent
upgrades are opt-in behind flags (default path stays byte-identical for existing
traces): multi-query expansion (`expand=true`), hybrid dense + BM25 RRF
(`hybrid=true`), and rerank (`rerank=true`). The embedder moved from MiniLM to
`BAAI/bge-small-en-v1.5` (e5 also supported); the index is embedder-specific, so
changing `TS_EMBED_MODEL` requires `ingest --reset`.

### Serving / deploy
`serve.py` is the student agent loop (interactive or benchmark reuse).
`serve_vllm_docker.sh outputs/sft 8000` serves an OpenAI-compatible endpoint with
server-side grammar/guided decoding. `export_gguf.sh --adapter outputs/sft --quant
Q4_K_M` merges the LoRA and quantizes for llama.cpp / Ollama (with a caveat: the
`qwen3_5` Gated-DeltaNet arch needs a llama.cpp GGUF writer that may not exist yet;
the script detects and reports rather than emitting an unloadable file).

### Retrieval-first doctrine (baked into every trace)
Assume own knowledge is stale -> retrieve. Discover, don't recall (`<tool> --help`
before guessing flags). Timestamp everything (`current_time`, `ingested_at`,
`fetched_at`). Ground and cite: answer only from retrieved evidence. Deep dive:
[`CAPABILITIES.md`](CAPABILITIES.md) sec A.

### Hardware split
Two machines with distinct jobs.

| Box | Hardware | Role |
|---|---|---|
| Local (this box) | AMD RX 7900 XTX 24GB, ROCm 7.2 | dev, trace-gen, Docker eval, portable HF/PEFT fallback |
| Remote `spark1` | NVIDIA GB10 (Grace-Blackwell, aarch64, sm_121, ~128GB unified) | all training (unsloth cu130 + DeltaNet kernels) |

The 128GB unified memory is the KD enabler: it holds the frozen bf16 Qwen3.6-27B
teacher (~54GB) plus the 16-bit LoRA student on one box. The reusable
`toolsmith-gb10:latest` image bakes torch cu130 + unsloth + fla + causal_conv1d so
runs start instantly. Deep dive: [`METHODOLOGY.md`](METHODOLOGY.md) sec 4c.

---

## 4. Results so far (honest, 2026-07-08)

Baseline SFT adapter (1.31-baseline, 657-data, r16, lr2e-4, 3 epochs), measured base
vs tuned. Two findings, kept strictly separate.

**1. Tuned is a better TOOL-CALLER (real, holds on the 28-example test).**

| metric | base | tuned | delta |
|---|---|---|---|
| name_acc | 0.536 | 0.679 | **+0.143** |
| arg_valid | 0.536 | 0.679 | **+0.143** |
| missed_call | 0.071 | 0.000 | -0.071 |
| hallucination / false_call | 0.000 | 0.000 | 0 |

SFT taught the tool FORMAT cleanly: right tool, schema-valid args, never invents a
tool, never calls when none is needed.

**2. SFT did NOT move end-to-end RETRIEVAL-LIFT (the north-star).** On HotpotQA
multi-hop both base and tuned are near-zero (f1 ~0.01, em 0); the 0.8B is
capacity-floored on multi-hop, so the lift deltas are noise. HotpotQA is now a
diagnostic; the planned headline lift measurement is SimpleQA-Verified + PopQA
(single-hop long-tail, the band where sub-2B models show real lift).

**3. GRPO round 1 (from the RAW base): RL alone underperforms SFT.** tool_score
1.04 vs SFT 1.2. Expected; the correct sequence is SFT-on-gold then GRPO on top
(queued). Cached-KD run in progress (`outputs/kd2`), numbers pending.

**Conclusion: SFT taught tool FORMAT, not retrieval STRATEGY.** Active sequence:
gold-verified dataset (in generation, HotpotQA-train seeds) -> merged retrain with
reasoning-weight -> GRPO on top -> the SimpleQA-Verified / PopQA / BFCL-V4 /
When2Call eval table; then the Toucan-1.5M mix; backlog is the gemma-4-E2B A/B
(does ~2B clear the capacity floor?) and delegation emphasis. We do not
overclaim: tuned much better than base on tool mechanics; retrieval-lift is
still an open problem. Full breakdown in [`../STATUS.md`](../STATUS.md).

---

## 5. What is settled vs what is open

| Settled | Open (the current push) |
|---|---|
| 0.8B nails tool selection + arg filling | Can gold-SFT + GRPO-on-top move retrieval-lift at 0.8B? |
| SFT bootstraps the format cleanly | Or does it need a bigger base (gemma-4-E2B A/B)? |
| RL alone does not replace SFT (GRPO round 1: 1.04 vs 1.2) | Faithfulness/abstention rewards: measured payoff TBD |
| Cached KD makes 27B logit distillation ~SFT speed | Cached-KD payoff (`outputs/kd2` in progress) |
| HotpotQA is the wrong headline at 0.8B (diagnostic now) | SimpleQA-Verified / PopQA / BFCL-V4 / When2Call numbers |
| The pipeline runs end-to-end (data -> train -> eval) | 2M long-context synthesis quality at this size |

The bottleneck here is data + harness + RL, not architecture. Do not do surgery on
the 0.8B weights. See the roadmap in [`../README.md`](../README.md) and
[`../STATUS.md`](../STATUS.md).

---

## Mermaid views

The same pipeline and curriculum as GitHub/HF-rendered Mermaid (the section 2 ASCII
diagram is the canonical, offline-readable version).

**Data pipeline: teachers to student.**

```mermaid
flowchart LR
    T["teachers<br/>GLM-5.2 + Grok + Qwen3.6-27B"] --> TR["traces<br/>seedgen, generate_traces"]
    TR --> GV["gold-verify<br/>filter_traces + gen_qa_traces<br/>(keep correct-answer paths)"]
    GV --> DS["dataset<br/>build_dataset + export_dataset<br/>(+ xLAM, decontaminate, split)"]
    DS --> CU["curriculum<br/>SFT to long-context"]
    CU --> EV["eval<br/>bench_ab, BFCL, HumanEval, longctx"]
```

**Curriculum ladder: each stage fixes what the last leaves.**

```mermaid
flowchart LR
    SFT["SFT<br/>tool-weighted + reasoning-span"] --> KD["logit KD<br/>cached 27B top-k"]
    KD --> GRPO["GRPO<br/>grounding + faithfulness + abstention"]
    GRPO --> MT["multi-turn GRPO<br/>whole-trajectory reward"]
    MT --> LC["long-context<br/>progressive 256K to 2M"]
```

Benchmark charts and the base-vs-tuned deltas live in
[`BENCHMARKS.md`](BENCHMARKS.md).
