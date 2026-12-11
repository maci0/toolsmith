<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.svg">
    <img src="docs/logo-light.svg" alt="toolsmith" width="370">
  </picture>
</h1>

Distill three teachers into a tiny **Qwen3.5-0.8B** student that knows almost
nothing but is excellent at *gathering* knowledge: web lookup, RAG, code
execution, all sandboxed in Docker, with a 1M+ context window.

| Teacher | Signal | Method |
|---|---|---|
| **GLM-5.2** + **Grok** | tool-call trajectories | behavior cloning (works across tokenizers) |
| **Qwen3.6-27B** | full next-token distribution | logit KD (shares the student's tokenizer) |

Training runs on an NVIDIA **GB10** (Grace-Blackwell, aarch64, sm_121) via a
reusable image (`toolsmith-gb10:latest`); a portable transformers+PEFT path runs
anywhere.

> **New here? Read [`FINDINGS.md`](FINDINGS.md)** - the single authoritative
> retrospective (thesis, firm n=100+CI results, every experiment + outcome, the
> long-context infra walls and fixes, code map, honest limits). Then
> [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the system on one page, this
> README for the runnable pipeline, and `STATUS.md` for the live log.

> **Just want to run it?** `scripts/demo.sh` is the one-command demo (base model,
> closed-book vs tool-augmented, side by side). [`DEPLOY.md`](DEPLOY.md) is how to
> serve the shipped asset (local transformers + production vLLM endpoint).
> [`RESULTS.md`](RESULTS.md) is the one-page measured result.

> Thesis: don't store knowledge in weights. Store the *skill of retrieving it*.
> A 0.8B model can't hold the world, so make it the best possible tool-caller and
> let RAG + web + a huge context be its memory.

### Operating doctrine (trained into every trace)
- **Assume own knowledge is stale.** Training is frozen in the past; anything
  about now/latest/versions/prices is probably wrong -> retrieve.
- **Discover, don't recall.** Unsure how a CLI/API works? `<tool> --help`, man
  page, or docs first, then act. Never guess flags/syntax/field names.
- **Timestamp everything.** `current_time` before time-sensitive answers; every
  retrieved item (RAG, web) carries `ingested_at` / `fetched_at`; prefer freshest.
- **Ground + cite.** Answer only from retrieved evidence.

---

## Why this design

| Goal | Decision | Rationale |
|---|---|---|
| Minimal in-model knowledge | 0.8B base, no trivia training | Capacity caps knowledge automatically; you never install it |
| Amazing tool calling | Trace-SFT from GLM-5.2 + Grok + gold datasets | Behavior cloning of strong teachers into the student's native tool format |
| Richer per-token signal | Logit KD from Qwen3.6-27B | Same tokenizer, so the student learns the teacher's full distribution, not just the argmax |
| Retrieval-first behavior | System prompt + GRPO reward (phase 2) | Trains the reflex to distrust memory and call a tool |
| 1M–2M context | Qwen3.5-0.8B Gated DeltaNet hybrid | Linear-attn layers are O(1)/token; only 1-in-4 softmax layers cost length |
| Safe tool execution | Docker sandboxes | Untrusted code isolated; web egress contained |

**Not** doing: training from scratch (re-learns knowledge), cross-tokenizer logit
KD from GLM/Grok (tokenizer mismatch, so behavior cloning only there), knowledge
"removal" (can't surgically excise; a small base already has little). We DO logit
KD from **Qwen3.6-27B**, which is `model_type: qwen3_5` and shares the student's
tokenizer, so the KL is well defined token-for-token (`docs/DISTILLATION.md`).

---

## Architecture

```
seedgen ─▶ generate_traces ──▶ filter_traces ──▶ build_dataset ──▶ train_sft ─▶ train_kd ─▶ outputs
           (GLM-5.2 + Grok)     (reject bad)      (+ xLAM gold,     (unsloth      (logit KD,
           best-of-N (--samples)                   decontaminate)    16-bit LoRA)  Qwen3.6-27B)
              │                                                          │
              ▼ executes tools in                                       ▼
        ┌─────────────────┐                                     bench_ab (before/after)
        │  sandbox (Docker)│  code_exec  -> fresh disposable container (no net)
        │  net pool        │  web_*      -> pooled egress container
        │  rag (host)      │  rag_search -> local chromadb vector store
        └─────────────────┘
```

Tool calls run in Docker at **both** trace-generation time (grounded teacher
data) and inference time (`serve.py`). Same `tools.dispatch`, same isolation.

### Sandbox isolation tiers (`sandbox.py`)
- **code_exec** = UNTRUSTED (model writes it). Fresh `docker run` per call:
  `--network none`, `cap_drop ALL`, `no-new-privileges`, read-only rootfs,
  mem/pids/cpu limits. Isolation over speed.
- **web_search / web_fetch** = trusted code, short string arg. Pooled long-lived
  egress containers via `exec` (speed). argv delivery, so no shell injection.
- **rag_search** = our code + local store, runs host-side (no container needed).

---

## Setup: everything in Docker, nothing on the host

```bash
cp .env.example .env             # paste your Z.ai GLM key
scripts/build_images.sh          # sandbox + netbox execution images
docker compose build             # app (data plane) + trainer (GPU plane)
docker compose up -d chroma      # RAG vector store as a service
```

- **chroma** service = RAG store (no host process).
- **app** container = trace-gen / filter / build / agent loop; spawns MCP servers
  *inside itself* and code/web sandboxes as *sibling* containers via the mounted
  docker socket.
- **trainer** container (GPU) = `train_*`, `eval`, `serve`.

```bash
docker compose run --rm app     toolsmith.generate_traces --workers 4 --mcp
docker compose run --rm app     toolsmith.filter_traces
docker compose run --rm app     toolsmith.build_dataset --xlam
docker compose run --rm trainer toolsmith.train_sft --epochs 3
docker compose run --rm trainer toolsmith.bench_ab --tuned outputs/sft
```

Bare-metal dev still works (`uv venv && uv pip install -e ".[data,eval]"`), but the
containerized path is canonical. Search is keyless (DuckDuckGo) by default; set
`TS_SEARCH_BACKEND=tavily|brave` + the key for better results.

> Socket note: mounting `/var/run/docker.sock` is docker-out-of-docker, the
> sandbox siblings are still containers, but the app has host-daemon access. For
> production, run rootless Docker or a socket proxy.

> **Security:** `.env` holds your API key and is gitignored + chmod 600. The key
> pasted during setup was shared in plaintext, so **rotate it in the Z.ai console.**

---

## Quickstart: run the pipeline end-to-end

```bash
# 0. seeds: templated (controlled coverage) + teacher-synthesized (open variety)
python -m toolsmith.seedgen --n 3000
python -m toolsmith.generate_traces --synthesize 2000
# 1. teacher traces (real sandboxed tools); best-of-N rejection sampling
python -m toolsmith.generate_traces --workers 4 --samples 4
# 2. reject bad traces
python -m toolsmith.filter_traces
# 3. dataset (+ Salesforce xLAM-60k gold, decontaminated vs eval); opt-in gold mixes:
#    --toolace N (Team-ACE/ToolACE), --glaive N (filtered glaive-v2),
#    --squad-neg N (SQuAD-v2 unanswerable -> abstention), --dolly N (plain no-tool answers)
python -m toolsmith.build_dataset --xlam --toolace 5000 --glaive 5000 --squad-neg 1000 --dolly 1000
# 4. (optional) RAG corpus
python -m toolsmith.ingest
# 5. SFT (unsloth 16-bit LoRA, tool-weighted loss)
python -m toolsmith.train_sft --epochs 3
# 6. (optional) logit KD refine on the SFT checkpoint
python -m toolsmith.train_kd --teacher Qwen/Qwen3.6-27B --alpha 0.5
# 7. before/after benchmarks
python -m toolsmith.bench_ab --tuned outputs/sft --qa-limit 50
```

Or `scripts/run_all.sh`. On the GB10 box, `scripts/spark_run_unsloth.sh` runs the
curriculum inside the reusable image (see **GB10 training path** below).

### Data mix target
~50–150k trajectories: ~40% GLM/Grok traces on your tool distribution, ~40% gold
sets (xLAM, ToolACE via `--toolace`, filtered glaive via `--glaive`), ~20% hard
cases (parallel calls, multi-turn, failure→recovery, no-tool negatives via
`--squad-neg` / `--dolly`). **Rejection-filtering the teacher traces is
mandatory**: a 0.8B poisons fast on bad calls. Next planned mixes (see
`docs/DATASETS.md`): a curated `Agent-Ark/Toucan-1.5M` slice (real-MCP
multi-turn executions, Apache-2.0) and the `nvidia/When2Call` train + preference
splits (abstention, CC-BY-4.0). APIGen-MT stays excluded (CC-BY-NC).

### Training curriculum
Each stage fixes what the previous leaves; effort weight rises with the
teacher/student gap. Full rationale in `docs/DISTILLATION.md` + `docs/METHODOLOGY.md`.

| Stage | Module | What it adds |
|---|---|---|
| Trace SFT | `train_sft` (unsloth) / `train_sft_hf` (portable) | tool-call format + discover-then-act reflex; loss weighted on tool tokens, plus teacher reasoning-span weighting (`--reasoning-weight`) |
| Gold-verified QA traces | `gen_qa_traces` | QA-train-seeded teacher loop (hotpot/musique/2wiki), keep only correct-answer traces -> distills retrieval STRATEGY, not just syntax |
| **Logit KD** | `cache_teacher_logits` -> `train_kd --cached-logits` | soft-label refinement from same-tokenizer Qwen3.6-27B (top-k KL + CE); teacher top-k cached ONCE offline so KD runs at ~SFT speed |
| Single-step GRPO | `train_grpo` / `train_grpo_hf` + `rewards` | verifiable reward: valid tool + schema args + retrieval reflex + faithfulness/abstention |
| On-policy flywheel | `onpolicy_distill` + `scripts/flywheel.sh` | student rollouts, teacher-graded, fixes exposure bias |
| Multi-turn GRPO | `train_grpo_multiturn` (verifiers) / `train_multiturn` (minimal) + `env` | full agentic rollouts, reward = final-answer correctness + hygiene |
| 2M long context | `train_longctx` | progressive continued-pretrain (ring attention, DeltaNet kernels) |

Supporting levers: best-of-N (`generate_traces --samples`), decontamination
(`build_dataset`), observation compression (`compress`), grammar-constrained
decoding (`eval` / vLLM guided decode), and the retrieval stack in `rag.py`
(multi-query expansion, hybrid BM25+dense RRF, rerank; embedder upgraded
MiniLM -> bge-small/e5, see below).

---

## Benchmarks (before/after is the deliverable)

Every metric is run on **base** (`Qwen/Qwen3.5-0.8B`) and **tuned**
(`outputs/sft`); the delta is the result. The eval plan follows the 2026 survey in
[`docs/RESEARCH_BENCHMARKS.md`](docs/RESEARCH_BENCHMARKS.md): the honest
difficulty band for a 0.8B is **single-hop long-tail factuality** (SimpleQA-
Verified, PopQA), where closed-book is near zero and tool-augmented lift can be
dramatic (Lucy-1.7B: 78.3 on SimpleQA with search; peers on BFCL v3-overall:
xLAM-2-1b 54.0, Qwen3-1.7B 55.5). Multi-hop (HotpotQA/MuSiQue) is the harder tail:
measured on `contains` the retrieval-lift still persists (+0.230 / +0.190, n=100,
CIs > 0) but shrinks with hop depth and the absolute tool score stays low (the
0.8B is capacity-limited on composition, F1~0 under strict exact-match). See
[`FINDINGS.md`](FINDINGS.md#multi-hop-tail-2-4-hop-the-lift-persists-does-not-collapse).

| Benchmark | Command | Measures | Status |
|---|---|---|---|
| Tool-call correctness | `bench_ab` (tool group) / `eval_endpoint` (vLLM, seconds) | name/arg accuracy, hallucination, false/missed call | **run** |
| Discriminative retrieval-lift | `bench_ab --qa-file configs/qa_retrieval.jsonl` | base-hard compute + fact Qs where a tool clearly beats memory | **run** |
| **SimpleQA-Verified lift** | `bench_ab --qa-file` on a SimpleQA-Verified sample | **planned headline: closed-book vs tool-augmented, peer-comparable to Lucy-1.7B / Jan-nano** | planned |
| **PopQA lift** | `bench_ab --qa-file` on a PopQA sample | popularity-stratified lift curve (the retrieval-first thesis figure) | planned |
| NQ-open lift | `bench_ab --nq` / `agentic_qa --nq` | single-hop open QA (gold alias lists, best-over-golds scoring) | ready |
| BFCL V4 | `eval_bfcl --category all` | external scoreboard: AST (simple/parallel/multiple) wired; V4 `web_search` category = an external retrieval-lift measurement | AST ready; web_search planned |
| When2Call | tiny MCQ eval over the vLLM endpoint | abstention: call vs clarify vs refuse (external check on our 0-hallucination / 0-false-call result) | planned |
| HotpotQA / MuSiQue multi-hop | `multibench --sources hotpot musique` | multi-hop retrieval-lift: measured +0.230 / +0.190 (n=100, contains, CIs>0); lift persists but shrinks with hop depth | **run** |
| Long-context retrieval | `eval_longctx --lengths 131072 1000000` (+ `--multihop`) | needle hit-rate + multi-hop synthesis @ 1M/2M | ready |
| HumanEval pass@1 | `eval_humaneval --models ...` | did tool-SFT hurt coding; where 0.8B lands vs bigger Qwen3.5 | ready |
| SWE-bench (stretch) | `benchmarks/README.md` (mini-swe-agent) | agentic-loop robustness (expect low at 0.8B) | stretch |

```bash
# discriminative retrieval eval: base-hard compute + fact Qs where a tool clearly beats memory
python -m toolsmith.bench_ab --base Qwen/Qwen3.5-0.8B --tuned outputs/sft \
  --qa-file configs/qa_retrieval.jsonl
```
prints a base/tuned/delta table and writes `outputs/bench_ab.json`. The default
famous-fact QA leaks into parametric memory (weak lift signal); `qa_retrieval.jsonl`
picks compute + fact questions a 0.8B genuinely cannot answer closed-book, so the tool
lift is real. For a fast tool-call loop, serve once and score against the endpoint:
`scripts/serve_vllm_docker.sh outputs/sft 8000` then
`python -m toolsmith.eval_endpoint --model toolsmith`.

### Results (final, honest, 2026-07-09)

The north-star is **retrieval-lift**: tool-augmented accuracy minus closed-book, on
SimpleQA-Verified (n=30, curated, real web tools). Higher lift = the model makes up for
missing knowledge by retrieving. Measured across every approach:

| Model | closed-book | tool-augmented | lift |
|---|---|---|---|
| **base Qwen3.5-0.8B** | 0.000 | **0.533** | **+0.533** |
| gemma-4-E2B-it (2B-class) | 0.033 | 0.400 | +0.367 |
| 939-data SFT | 0.000 | 0.367 | +0.367 |
| multi-turn RL 6-step (local) | 0.000 | 0.367 | +0.367 |
| multi-turn RL 15-step (GB10, scaled) | 0.000 | 0.300 | +0.300 |

The n=30 curated number above is confirmed by a **firm n=100 per benchmark, paired
bootstrap 95% CI** run: single-hop mean retrieval-lift **+0.453** (`contains`) /
**+0.507** (GLM semantic judge); multi-hop mean **+0.210** (HotpotQA +0.230,
MuSiQue +0.190). Every CI lower bound is above zero. Full tables in
[`FINDINGS.md`](FINDINGS.md) / [`RESULTS.md`](RESULTS.md).

- **Thesis PROVEN.** The base 0.8B knows none of these facts closed-book (0.000) yet reaches
  **0.533 with tools**: a novel sub-1B SimpleQA-with-search number (peers: Lucy-1.7B 78.3,
  Jan-nano-4B ~80, at 2-5x the params; no published sub-1B figure exists).
- **No feasible-scale training beats the base end-to-end.** SFT, logit-KD, multi-turn RL, and a
  bigger base (gemma) all land at +0.367, below the base +0.533. SFT/KD/RL teach tool FORMAT
  (SFT: static name_acc 0.536 -> 0.679, +0.143 on the old test) but narrow the agentic retrieval
  the base already does well. RL was fragile at 6 steps; scaling it needs compute infeasible on
  a 24GB card / a no-egress box.
- **Shippable asset = base Qwen3.5-0.8B + this 8-tool Docker harness + retrieval stack + 262K
  context** (perfect needle recall). Full breakdown, per-run tables, and the post-mortems in
  `STATUS.md` and `docs/BENCHMARKS.md`.

We do not overclaim: the base is the strong retrieval agent; distillation at feasible scale did
not improve it. That is the honest deliverable.

---

## Context extension (1M / 2M)

Qwen3.5-0.8B: **262K native, 1M extensible**. The Gated DeltaNet hybrid (3:1
linear:softmax) is why length is cheap here: linear layers hold a fixed-size
recurrent state, only the softmax quarter grows a KV cache.

- **≤1M:** config-only YaRN, no training:
  `python -m toolsmith.longctx --model outputs/sft --target 1000000`
- **2M (beyond native ceiling):** YaRN alone degrades. Short continued-pretrain /
  long-context SFT on 1M–2M concatenated docs (books, repos, multi-doc) via
  `train_longctx.py` (progressive 256K->2M LoRA), then validate with
  `python -m toolsmith.eval_longctx --model outputs/longctx_1048576 --lengths 2097152`
  (add `--multihop` for the two-fact synthesis test, not just single-needle).
  Cheap at 0.8B, not zero. Each length is VRAM-checked and SKIPPED (not truncated)
  if its KV cache would not fit.

Because retrieval *is* long context here, 1M covers most real use; treat true 2M
as a stretch you turn on when the needle eval says you need it.

---

## Phase 2 (run after the SFT baseline clears the benchmarks)

Phase 1 (SFT) taught the tool *format* well but did **not** move retrieval-lift
(the 0.8B is capacity-limited on multi-hop composition: the lift persists but
stays small in absolute terms, see Results). Phase 2 is where the
retrieval *strategy* actually gets trained:

1. **Gold-verified data** (`gen_qa_traces.py`): re-seed the teacher loop with
   real QA that has gold answers, keep only traces that reached the correct
   answer -> each one demonstrates a retrieval path that works. Seed sources:
   `--qa-source hotpot|musique|2wiki|local`, seeded from `--split train`
   (the tool refuses `--split validation`, which is the agentic_qa eval split).
2. **Cached logit KD** (`cache_teacher_logits.py` -> `train_kd --cached-logits`):
   precompute the frozen 27B teacher's top-k ONCE, then distill at ~SFT speed.
3. **GRPO** (`train_grpo.py` + `rewards.py`): verifiable reward = valid tool +
   schema-correct args + retrieval reflex + faithfulness/abstention (ground the
   answer, reward look-it-up, penalize confident hallucination). Gaming-proof.
4. **On-policy distillation** (`onpolicy_distill.py`): student rolls out, GLM
   teacher judges, passing rollouts become new SFT data; fixes exposure bias.
5. **Multi-turn GRPO** (`env.py` + trainers): reward the WHOLE trajectory.

```bash
docker compose run --rm app     toolsmith.gen_qa_traces --qa-source hotpot --split train --workers 4
docker compose run --rm trainer toolsmith.cache_teacher_logits --topk 64
docker compose run --rm trainer toolsmith.train_kd --cached-logits data/processed/teacher_logits
docker compose run --rm trainer toolsmith.onpolicy_distill --model outputs/sft --k 4
scripts/flywheel.sh                                        # iterate onpolicy rounds
docker compose run --rm trainer toolsmith.train_grpo       --model outputs/sft
docker compose run --rm trainer toolsmith.train_grpo_multiturn --model outputs/grpo --qa-hf
```
Multi-turn agentic RL executes tools mid-rollout and rewards the final answer.
Two paths, same reward philosophy: the heavy `train_grpo_multiturn.py` (verifiers
env, usually over vLLM; SkyRL / veRL are heavier swaps) and the minimal
self-contained `train_multiturn.py` (`ToolEnv` + a REINFORCE loop, no vLLM). The
single-step GRPO fixes selection + args + reflex first.

## Capabilities + MCP

`docs/CAPABILITIES.md` is the living list of what to train: meta-skills (query
formulation, multi-hop retrieval, grounding, abstain, failure recovery) weighted
heaviest, plus the tool surface. Any MCP server in `configs/mcp_servers.json`
(context7, grep.app, ast-grep, Obsidian, HackMD, Composio, Playwright, ...)
auto-joins training data via `generate_traces --mcp`, no code changes. The 0.8B
base is a VLM, so image *input* is already native.

### Retrieval stack (`rag.py`)
`rag_search` is host-side (our code, local chroma store). Three model-independent
upgrades are opt-in behind flags (default path stays byte-identical for existing traces):

- **multi-query expansion** (`expand=true`): rule-based paraphrase/sub-queries (HyDE upgrade later).
- **hybrid dense + BM25** (`hybrid=true`): reciprocal-rank fusion of dense + keyword ranking
  (falls back to dense-only without `rank-bm25`).
- **rerank** (`rerank=true`): token-overlap + normalized dense score (cross-encoder upgrade later).

The embedder moved from MiniLM to a retrieval-tuned model (`config.EMBED_MODEL`,
default `BAAI/bge-small-en-v1.5`; e5 also supported, with the right asymmetric
query/document prefix). The index is embedder-specific, so **after changing
`EMBED_MODEL` you must re-index:** `python -m toolsmith.ingest --reset`.

### Datasets: high-quality + reusable is a standing rule
Every dataset we produce must be high-quality, reusable, and HF-uploadable.
`export_dataset.py` is the gate: it turns the processed splits into a
`datasets.DatasetDict` with a datasheet-style card, runs export-time quality gates
(schema validation, empty-turn / tool-arg checks, content-hash dedup), and pushes
to the Hub on demand (`--push --repo-id you/toolsmith-traces`, reads `HF_TOKEN`).

### Deploy / export
- **vLLM endpoint (in Docker):** `scripts/serve_vllm_docker.sh outputs/sft 8000`
  serves an OpenAI-compatible endpoint with server-side grammar/guided decoding, so
  `eval_endpoint.py` scores the whole test set in seconds and external frameworks can
  hit it. `scripts/serve_vllm.sh` is the host-side equivalent.
- **GGUF (llama.cpp / Ollama):** `scripts/export_gguf.sh --adapter outputs/sft --quant Q4_K_M`
  merges the LoRA, converts, and quantizes inside Docker. **Caveat:** the student is
  `model_type qwen3_5` (Gated DeltaNet hybrid); if the pinned llama.cpp has no GGUF
  writer for that arch the script DETECTS it and prints exactly what is missing instead
  of emitting an unloadable file. `--check` prints the plan without running anything.

---

## GB10 training path (unsloth / cu130)

Training happens on an NVIDIA **GB10** (Grace-Blackwell, aarch64, **sm_121**, ~128GB
unified). The stack is torch **cu130** + **unsloth** + DeltaNet fast-path kernels
(**fla** + **causal_conv1d** built from source).

- `docker/Dockerfile.gb10` bakes the full stack ONCE -> image `toolsmith-gb10:latest`,
  so runs start instantly (no per-run reinstall or kernel recompile).
  ```bash
  docker build -f docker/Dockerfile.gb10 -t toolsmith-gb10:latest .
  docker run --rm --gpus all -v $PWD:/work -w /work toolsmith-gb10 \
    python -m toolsmith.train_sft --epochs 3
  ```
- `scripts/spark_run_unsloth.sh` runs the curriculum (SFT -> GRPO -> measure) inside
  a screen on the box.
- Recipe: **16-bit LoRA** (r16, 7 target modules, `gradient_checkpointing="unsloth"`),
  NOT full-FT, NOT 4-bit; optim `adamw_8bit`. `uv` only, never pip.
- **Gotcha**: `uv pip install unsloth` clobbers cu130 torch with a CPU wheel; the
  scripts force-reinstall `torch torchvision --index-url .../cu130` afterwards.
- **sm_121**: set `TORCH_CUDA_ARCH_LIST=12.1` so causal_conv1d builds only that arch.

`train_sft_hf.py` / `train_grpo_hf.py` (plain transformers + PEFT) are the portable
CPU / AMD-ROCm fallbacks with the same data schema.

---

## Files

```
toolsmith/
  config.py            paths, teachers (GLM/Grok), student id, sandbox/rag/search (.env)
  sandbox.py           Docker execution: compute (disposable) + net pool
  tools.py             tool schemas (OpenAI fmt) + validation + dispatch
  rag.py  ingest.py    local chromadb retriever + corpus ingest; multi-query / hybrid
                       BM25+dense RRF / rerank (opt-in flags); bge/e5 embeddings (--demo)
  seedgen.py           templated seeds per capability + meta-skill (--demo)
  generate_traces.py   GLM/Grok agentic loop -> traces; best-of-N (--samples),
                       score_trajectory, --synthesize seeds, --mcp (--demo)
  gen_qa_traces.py     gold-verified trace-gen: --qa-source hotpot|musique|2wiki|local,
                       --split train (validation refused: eval-leak guard), keep only
                       correct-answer traces, capture teacher reasoning (--demo)
  filter_traces.py     reject invalid/unsuccessful/dup traces (--demo)
  build_dataset.py     merge GLM/Grok + gold mixes (--xlam, --toolace N, --glaive N,
                       --squad-neg N, --dolly N), decontaminate vs eval, split (--demo)
  export_dataset.py    processed splits -> HF DatasetDict + datasheet card + --push (--demo)
  train_sft.py         unsloth 16-bit LoRA SFT, response-only + tool-weighted loss
  train_sft_hf.py      portable transformers+PEFT SFT (ToolWeightMixin) + teacher
                       reasoning-span weighting (--reasoning-weight) (--demo)
  cache_teacher_logits.py  precompute frozen 27B teacher top-k logits offline (--demo)
  train_kd.py          logit KD from same-tokenizer Qwen3.6-27B (top-k KL + CE);
                       --cached-logits reads the precomputed cache -> ~SFT speed (--demo)
  train_grpo.py        single-step GRPO retrieval-reflex RL (unsloth)
  train_grpo_hf.py     single-step GRPO, portable transformers+PEFT (CPU/AMD)
  train_grpo_multiturn.py  multi-turn agentic GRPO via verifiers env
  train_multiturn.py   minimal self-contained multi-turn REINFORCE over ToolEnv (--demo)
  env.py               multi-turn RL env (sandboxed tools + full-trajectory outcome reward);
                       verifiers path + self-contained ToolEnv path (--demo)
  rewards.py           verifiable GRPO reward + faithfulness/abstention (--demo)
  onpolicy_distill.py  on-policy ReST/RFT distillation (API teacher-judged rollouts)
  longctx.py           YaRN config for 1M/2M, no training (--demo)
  train_longctx.py     progressive 2M continued-pretrain (256K->2M, ring attention)
  compress.py          observation compression to query-relevant spans (--demo)
  eval.py              tool-call metrics + needle long-context + grammar-constrained
                       tool-call header helper (--constrain) (--demo)
  eval_endpoint.py     fast tool-eval vs a vLLM OpenAI endpoint (guided decoding) (--demo)
  eval_bfcl.py         BFCL external tool-calling scoreboard (AST categories) (--demo)
  eval_longctx.py      needle + multi-hop long-context recall over depth x length (--demo)
  eval_humaneval.py    HumanEval pass@1 ladder (base 0.8B vs tuned vs bigger Qwen3.5)
  serve.py             student agent loop (interactive / benchmark reuse)
  agentic_qa.py        flagship info-gathering benchmark, EM/F1/judge, --qa-file,
                       --nq (NQ-open validation, best-over-golds alias scoring) (--demo)
  bench_ab.py          before/after suite -> delta table + retrieval lift, --qa-file, --nq
  mcp.py               MCP hub: any server's tools -> training data + runtime
docker/                Dockerfile.gb10 (GB10 image), sandbox + netbox images, tool runner
docs/                  ARCHITECTURE, DISTILLATION, METHODOLOGY, CAPABILITIES, DATASETS,
                       BENCHMARKS, RESEARCH_BENCHMARKS (see below)
benchmarks/            BFCL + mini-swe-agent/SWE-bench wiring
configs/               seeds.jsonl, qa_eval.jsonl, qa_retrieval.jsonl, mcp_servers.json
Dockerfile[.gpu]       app (data) + trainer (GPU) images
docker-compose.yml     chroma + app + trainer, everything in containers
scripts/               demo (one-command retrieval-lift demo) + demo_qa driver,
                       build_images, serve_vllm, serve_vllm_docker, export_gguf, run_all,
                       flywheel, spark_run_unsloth, spark_eval, scale_train, measure
STATUS.md              live training status (compute, data, curriculum, results)
```

Every module with real logic ships a `--demo` self-check. Run them:
`for m in seedgen filter_traces build_dataset export_dataset train_sft_hf cache_teacher_logits train_kd generate_traces gen_qa_traces compress eval eval_endpoint eval_bfcl eval_longctx longctx agentic_qa rewards env train_multiturn rag onpolicy_distill; do python -m toolsmith.$m --demo; done`

---

## Docs

| Doc | Covers |
|---|---|
| **`docs/ARCHITECTURE.md`** | **start here:** the whole system on one page (data flow diagram, curriculum, eval suite, retrieval stack, serving, hardware split, results) with links into every deep-dive below |
| **`RESULTS.md`** | **one-page result:** the measured retrieval-lift and the honest "base wins, training does not beat it" conclusion |
| **`DEPLOY.md`** | **run/serve the shipped asset:** `scripts/demo.sh` + local transformers (`serve.py` / `agentic_qa`) + production vLLM endpoint (`serve_vllm_docker.sh`), the 8 tools, hardware notes |
| `docs/DISTILLATION.md` | every distillation method (trace SFT, logit KD, best-of-N, on-policy, GRPO) and how they compose into the curriculum |
| `docs/METHODOLOGY.md` | the sharpened objective, assumptions + failure modes, metrics, architecture stance |
| `docs/CAPABILITIES.md` | living capability + tool taxonomy: what to train and how to weight it |
| `docs/DATASETS.md` | concrete HuggingFace dataset ids to mix with the teacher traces |
| `docs/BENCHMARKS.md` | before/after charts + real base-vs-tuned numbers (regenerate with `python -m toolsmith.report`), eval-suite map, honest conclusions |
| `docs/RESEARCH_BENCHMARKS.md` | 2026 benchmark + dataset survey (verified sources): what a 0.8B can honestly climb, peer small-model numbers, license notes; the source of the planned eval table |
| `STATUS.md` | live status: compute (GB10), real data counts, curriculum progress, fixed bugs |

---

## Honest limits
- 0.8B nails *tool selection + arg filling* (SFT proved this: +0.143 name_acc/arg_valid,
  0 hallucination), but it's **capacity-limited on multi-hop composition**: with tools the
  base still gets a real retrieval-lift on multi-hop (HotpotQA +0.230, MuSiQue +0.190, n=100,
  CIs>0), but the *absolute* score stays low (MuSiQue tool 0.200) and SFT did not move it.
  Retrieval STRATEGY is the open problem, not tool FORMAT. Keep long-horizon orchestration outside the model.
- Endpoint/model ids for Z.ai and the exact vLLM tool-parser (`hermes` vs
  `qwen3_coder`) may drift; verify against current docs; both are env/flag knobs.
- SWE-bench at 0.8B ≈ 0% resolved. It's a robustness probe, not a KPI.
- GGUF export depends on llama.cpp shipping a `qwen3_5` / Gated-DeltaNet writer (see Deploy).

## Roadmap / TODO
- **Active sequence (in order):** gold-verified dataset (in generation, HotpotQA-train
  seeds) -> merged retrain with `--reasoning-weight` -> GRPO on top of that SFT
  checkpoint (round 1 from the raw base already showed RL alone underperforms SFT) ->
  the SimpleQA-Verified / PopQA / BFCL-V4 / When2Call eval table
  (`docs/RESEARCH_BENCHMARKS.md`). Cached-KD (`outputs/kd2`) runs in parallel.
- **Then: Toucan mix.** Curate an `Agent-Ark/Toucan-1.5M` slice (search/fetch/code/fs
  MCP families, irrelevance + multi-turn subsets) + When2Call train/preference splits.
- **Backlog: `google/gemma-4-E2B` base comparison**: does a ~2B base clear the multi-hop
  capacity floor? A/B the same curriculum against the 0.8B.
- **Backlog: delegation EMPHASIS**: the `delegate` tool is already built and wired
  (schema in `tools.py`, `_delegate` routing, `config.specialists()`, a `delegate` capability
  domain in `generate_traces`), so the student CAN orchestrate specialist LLMs today. What is
  deferred for v1 is the training emphasis: heavy delegation-seed distillation and tuning the
  student to prefer delegating hard hops rather than doing every hop itself.
