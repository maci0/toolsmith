# Methodology (critical pass)

This is the reasoning behind the build: sharpened objective, the assumptions we
are betting on (and their failure modes), the training curriculum, the metrics
that actually measure the goal, and the architecture stance. Read this before
trusting any number the harness prints.

---

## 1. Objective, stated precisely

Wrong framing: "a model with no knowledge that calls tools."
Right framing: **maximize the retrieval-to-parametric ratio.** Build the model
that gains the *most* accuracy from tools relative to what it knows unaided.

The single north-star metric:

```
retrieval_lift = acc(tool-augmented) - acc(closed-book)
```

A knowledge-light model should be *weak* closed-book and *strong* with tools.
A large lift is success even if absolute closed-book accuracy is low - that is
the design working, not failing. `bench_ab` computes this (`lift` row).

Corollary: we are NOT trying to erase knowledge. A model needs enough world-model
to understand a question and formulate a good query. There is a floor. We pick a
small base (0.8B) so the ceiling is low by construction, then make it
retrieval-*reliant*, not knowledge-*empty*.

---

## 2. Assumptions we are betting on (and how each fails)

**A1. A 0.8B can be excellent at tool calling.**
True for *format* (single/parallel calls, arg filling) - xLAM-1B / Hammer-0.5B
prove it. FALSE for long-horizon autonomous planning. Mitigation: the model is a
**step-policy, not an agent brain**. The orchestration loop (serve.py) is a fixed
harness; the model only decides the next call given state. Do not ask it to plan
5 hops in its head.

**A2. Teacher traces transfer across a ~1000x capability gap.**
Partly. GLM/Grok trajectories can use reasoning the 0.8B can't reproduce, so it
copies surface form -> brittle. Mitigations:
- prompt teachers to be terse + mechanical in tool use (distill decisions, not prose);
- difficulty-filter traces (short reasoning chains, clear tool patterns);
- weight **on-policy** (RFT/GRPO) higher than offline SFT - on-policy matters more
  as the gap grows. Offline SFT is only the bootstrap.

**A3. Multi-teacher > single-teacher.**
GLM + Grok reduce single-teacher stylistic bias and cover different tool-choice
habits. Risk: inconsistent formats confuse a small student. Mitigation: normalize
all traces to the student's native Qwen tool template; tag by teacher for ablation.

**A4. 2M context is central (north-star), not optional.**
The design is NOT top-k-read-small RAG. It is: retrieve *massively* and KEEP the
gathered knowledge in a 2M working memory, then reason/synthesize over all of it.
The 2M window IS the model's memory - it accumulates retrieved facts across a long
session. Implications:
- 2M continued-pretrain (train_longctx) is required work, not a stretch.
- Compression is per-observation noise-removal (drop boilerplate), NOT
  drop-most-of-what-we-found. Keep the signal from many sources IN the window.
- Eval must test long-context synthesis: retrieve N facts -> keep in 2M -> answer
  questions needing many of them (multi-doc synthesis, not single-needle).
- Working-memory hygiene matters: dedup, timestamp, and rank accumulated items so
  2M of context stays useful rather than noisy.
Tension to manage: a 0.8B attends over 2M cheaply (linear-attn hybrid) but
REASONS over it weakly. So the harness must keep the window high-signal
(compressed, deduped, timestamped) - length without curation drowns a small model.

**A5. "The model executes tools" is enough.**
No - raw tool output (web pages, search dumps) drowns a small model even within a
huge window. **Observation compression is mandatory** (compress.py), applied in
both training data and serving so they match.

**A6. Our QA eval measures retrieval skill.**
Only if the answers are NOT in parametric memory. Gold answers to famous facts
leak. Mitigations: (a) the closed-book baseline exposes leakage directly; (b) build
a **post-cutoff / private-facts** eval set where closed-book is guaranteed wrong,
so any accuracy must come from retrieval. This is the cleanest proof of the thesis.

---

## 3. Tool-granularity principle

A weak model orchestrates poorly. Prefer **fewer, higher-level tools** over many
primitives it must chain. Hence `research` (search -> read -> compress in one call)
alongside the primitives. Ablation to run: primitive-only vs composite-tool set;
expect the composite set to win at 0.8B and lose at larger sizes. Tool granularity
is a capability-dependent design choice, not a constant.

---

## 4. Training curriculum (in order)

0. **Diverse teacher-synthesized seeds** (seedgen + generate_traces) - templated
   per-capability seeds plus GLM open-ended `--synthesize`, so the data mix is
   auditable and balanced across capabilities. Teachers solve them with real tools
   in Docker sandboxes; best-of-N filtering keeps the cleanest trajectory.
1. **Trace SFT** (train_sft, tool-weighted loss) - bootstrap the tool format +
   discover-first reflex from filtered multi-teacher (GLM+Grok) traces. Loss masked
   to assistant turns, and up-weighted (`--tool-weight`, default 2.0) on the
   `<function=...></function>` tokens: a wrong tool name costs more than a wrong word
   of prose.
2. **Logit KD** (train_kd) - soft-label refinement from the same-tokenizer
   Qwen3.6-27B teacher (see 4b and docs/DISTILLATION.md for the math). Distill the
   teacher's full next-token distribution, not just the argmax label.
3. **Single-step GRPO** (train_grpo + rewards) - verifiable reward on tool
   selection + args + retrieval reflex. Gaming-proof (programmatic).
4. **On-policy flywheel** (onpolicy_distill + scripts/flywheel.sh, ReST/RFT) -
   student rolls out K/prompt, GLM teacher judges, passing trajectories merge into
   the train set, retrain, repeat. Each round rolls out from a stronger checkpoint;
   fixes exposure bias.
5. **Multi-turn GRPO** (train_grpo_multiturn + env) - reward the whole trajectory:
   final-answer correctness + hygiene + efficiency (step penalty).
6. **2M long-context** (train_longctx) - continued pretrain to the 2M working-memory
   window on the DeltaNet fla kernels (A4 north-star, not a stretch).

Rationale: each stage fixes what the previous leaves. On-policy + KD + RL dominate
at this capacity gap, so 2-6 carry more weight than the SFT bootstrap.

### 4b. Logit KD, precisely

Trace SFT teaches the *chosen* token; logit KD teaches the whole distribution.
For each assistant-token position we minimize `alpha * T^2 * KL(teacher || student)
+ (1 - alpha) * CE(student, gold)`, KL taken over the teacher's top-k logits
(default k=64) renormalized on that subset (the 150k-vocab tail is ~0, so top-k is
near-lossless and never materializes an `[N, vocab]` tensor). Assistant-only masking
(`label != -100`) distills how to *act*, not how to echo the prompt.

The hard requirement is a **shared tokenizer**: KL is position-by-position over the
same vocab. GLM-5.2 and Grok can only do behavior (text) distillation; **Qwen3.6-27B**
is `model_type qwen3_5`, the student's own family and vocab, so its logits align
token-for-token and KD is clean and free. Files/args: `train_kd.py`
(`--teacher`, `--alpha`, `--temp`, `--topk`). Full derivation: docs/DISTILLATION.md.

### 4c. Compute reality (where this actually runs)

Training runs on a single **NVIDIA GB10** (Grace-Blackwell, aarch64, `sm_121`,
128GB unified memory), not a generic x86 CUDA box. That shapes the stack:

- **Reusable image** `toolsmith-gb10` (`docker/Dockerfile.gb10`) bakes the working
  stack once so runs start instantly (no per-run reinstall or kernel recompile):
  torch **cu130** (Blackwell), unsloth + unsloth_zoo, trl/peft/datasets, and the
  DeltaNet fast-path kernels **fla (flash-linear-attention) + causal_conv1d**,
  compiled from source for all arches.
- **The cu130 gotcha:** `uv pip install unsloth` clobbers the cu130 torch with a CPU
  wheel, so the image reinstalls torch/torchvision from the cu130 index *after*
  unsloth. The `spark_run*.sh` scripts do the same on a clean CUDA-13 base for
  from-scratch runs.
- **Unified memory is the KD enabler:** 128GB holds the frozen bf16 Qwen3.6-27B
  teacher (~54GB, `device_map=auto`, no_grad) plus the 16-bit LoRA student on one
  box, which is what makes same-tokenizer logit KD tractable at full seq length.
- DeltaNet kernels are a **speed** path; a broken build segfaults unsloth import, so
  the baseline falls back to torch DeltaNet (~3.8 s/it) and still trains.

---

## 5. Metrics (what to actually report)

| Metric | Tool | Measures | Notes |
|---|---|---|---|
| **retrieval_lift** | bench_ab | tools vs closed-book | **north-star** |
| post-cutoff accuracy | (build set) | retrieval on facts memory can't know | cleanest thesis proof |
| BFCL | benchmarks/ | tool-call mechanics | external scoreboard |
| MCPMark | (adopt) | MCP tool use | matches our MCP-native design |
| tool_eval | bench_ab | name/arg/hallucination/false-call | fast local loop |
| needle @1M | eval --needle | long-context retrieval | validate context claim |
| retrieval efficiency | env logs | accuracy per step / per token | small models loop |
| calibration | (build) | abstain-when-uncertain vs hallucinate | trust boundary |

Decontamination: `build_dataset.decontaminate` runs at dataset-build time and drops
any training record whose user text matches an eval question (exact normalized token
match OR token-set Jaccard >= 0.8), guarding against both `configs/qa_eval.jsonl` and
the processed `test.jsonl`. An un-decontaminated lift number is noise.

---

## 6. Architecture stance

**Do not do surgery on the 0.8B weights** - modifying attention/layers on a
pretrained checkpoint destroys it and forces a retrain. The levers that help are
elsewhere:

- **Base upgrade** (highest ROI): the 3.5->3.6 tool-use jump (SWE-bench 70->78.8,
  Terminal-Bench 40.5->51.5, MCPMark 27->37) came from *training* (agentic data +
  RL flywheel), not new architecture. So (a) our Phase-2 flywheel is exactly the
  right investment, and (b) if a Qwen3.6/3.7 sub-1B ships, warm-start from it - free
  agentic gains, same favorable Gated-DeltaNet hybrid.
- **Grammar-constrained decoding** (cheap, big win, already wired): a 0.8B emits
  malformed `<function=...>` XML far more than a 27B; constraining makes invalid
  tool calls structurally impossible. Two routes exist in-tree: the primary vLLM
  guided decoding (`serve_vllm.sh`, `--guided-decoding-backend xgrammar` +
  `tool_choice="required"`) which guarantees a fully-valid call, and a lighter
  transformers-side constrained *start* (`eval.build_toolcall_prefix_allowed_tokens`,
  exposed as `eval --constrain` / `serve --constrain-tools`) that forces a real
  `<function=NAME` header for offline use. This is a decoding change, not architecture.
- **Serving-side long context**: FP8 KV cache + oracle-guided sparse prefill for
  the softmax layers keeps 1M practical. The Gated-DeltaNet linear layers already
  give O(1) state per token; exploit it, don't re-architect it.
- **Warm-start from an agentic small model** (xLAM-2, AgenticQwen, a tool-tuned
  Qwen) instead of the base to save SFT.

What NOT to borrow: new attention variants, PLE, etc. require pretraining - out of
scope for a distillation project. The bottleneck here is data + harness + RL, not
architecture.

---

## 7. Known harness gaps / upgrade path

- NetPool is round-robin, not a work queue (fine until throughput matters).
- Compression is extractive (term overlap); upgrade to a summarizer model if
  recall suffers.
- shell_exec with network=true + gh/git: keep credentials OUT of the sandbox
  (scoped tokens only) or a leaked command exfiltrates them.
- No tool-result caching across RL rollouts (expensive; add a keyed cache).
- Multi-turn RL needs vLLM + verifiers; single-step GRPO runs without them.
