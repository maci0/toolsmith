# toolsmith

Distill three teachers into a tiny **Qwen3.5-0.8B** student that knows almost
nothing but is excellent at *gathering* knowledge: web lookup, RAG, code
execution, all sandboxed in Docker, with a 1M+ context window.

| Teacher | Signal | Method |
|---|---|---|
| **GLM-5.2** + **Grok** | tool-call trajectories | behavior cloning (works across tokenizers) |
| **Qwen3.6-27B** | full next-token distribution | logit KD (shares the student's tokenizer) |

Training runs on an NVIDIA **GB10** (Grace-Blackwell, aarch64, sm_121) via a
reusable image (`toolsmith-gb10:latest`); a portable transformers+PEFT path runs
anywhere. See `docs/` for the full method and `STATUS.md` for live progress.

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
`TS_SEARCH_BACKEND=tavily|exa|serper|brave` + the key for better results.

> Socket note: mounting `/var/run/docker.sock` is docker-out-of-docker, the
> sandbox siblings are still containers, but the app has host-daemon access. For
> production, run rootless Docker or a socket proxy.

> **Security:** `.env` holds your API key and is gitignored + chmod 600. The key
> pasted during setup was shared in plaintext, so **rotate it in the Z.ai console.**

---

## Run the pipeline

```bash
# 0. seeds: templated (controlled coverage) + teacher-synthesized (open variety)
python -m toolsmith.seedgen --n 3000
python -m toolsmith.generate_traces --synthesize 2000
# 1. teacher traces (real sandboxed tools); best-of-N rejection sampling
python -m toolsmith.generate_traces --workers 4 --samples 4
# 2. reject bad traces
python -m toolsmith.filter_traces
# 3. dataset (+ Salesforce xLAM-60k gold, decontaminated vs eval)
python -m toolsmith.build_dataset --xlam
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
~50–150k trajectories: ~40% GLM/Grok traces on your tool distribution, ~40% xLAM/
ToolACE gold, ~20% hard cases (parallel calls, multi-turn, failure→recovery,
no-tool negatives). **Rejection-filtering the teacher traces is mandatory**: a
0.8B poisons fast on bad calls.

### Training curriculum
Each stage fixes what the previous leaves; effort weight rises with the
teacher/student gap. Full rationale in `docs/DISTILLATION.md` + `docs/METHODOLOGY.md`.

| Stage | Module | What it adds |
|---|---|---|
| Trace SFT | `train_sft` (unsloth) / `train_sft_hf` (portable) | tool-call format + discover-then-act reflex; loss weighted on tool tokens |
| **Logit KD** | `train_kd` | soft-label refinement from same-tokenizer Qwen3.6-27B (top-k KL + CE) |
| Single-step GRPO | `train_grpo` / `train_grpo_hf` | verifiable reward: valid tool + schema args + retrieval reflex |
| On-policy flywheel | `onpolicy_distill` + `scripts/flywheel.sh` | student rollouts, teacher-graded, fixes exposure bias |
| Multi-turn GRPO | `train_grpo_multiturn` + `env` | full agentic rollouts, reward = final-answer correctness |
| 2M long context | `train_longctx` | progressive continued-pretrain (ring attention, DeltaNet kernels) |

Supporting levers: best-of-N (`generate_traces --samples`), decontamination
(`build_dataset`), observation compression (`compress`), grammar-constrained
decoding (`eval` / vLLM guided decode).

---

## Benchmarks (before/after is the deliverable)

Every metric is run on **base** (`Qwen/Qwen3.5-0.8B`) and **tuned**
(`outputs/sft`); the delta is the result.

| Benchmark | Command | Measures |
|---|---|---|
| Tool-call correctness | `bench_ab` (tool group) | name/arg accuracy, hallucination, false/missed call |
| **Agentic info-gathering** | `agentic_qa` / `bench_ab` (qa group) | **EM/F1/judge on multi-hop QA, the thesis** |
| Long-context retrieval | `eval --needle --lengths 131072 1000000` | needle hit-rate @ 1M/2M |
| HumanEval pass@1 | `eval_humaneval --models ...` | did tool-SFT hurt coding; where 0.8B lands vs bigger Qwen3.5 |
| BFCL | `benchmarks/README.md` | external function-calling scoreboard |
| SWE-bench (stretch) | `benchmarks/README.md` (mini-swe-agent) | agentic-loop robustness (expect low at 0.8B) |

```bash
python -m toolsmith.bench_ab --base Qwen/Qwen3.5-0.8B --tuned outputs/sft
```
prints a base/tuned/delta table and writes `outputs/bench_ab.json`.

**Hypothesis:** tuned ≫ base on tool mechanics + info-gathering; both weak on
closed-book trivia (correct: neither should recall without retrieving). SWE-bench
is a *shape* check (does it drive a loop?), not a headline number, at this size.

External frameworks hit an OpenAI-compatible endpoint:
`scripts/serve_vllm.sh outputs/sft 8000`.

---

## Context extension (1M / 2M)

Qwen3.5-0.8B: **262K native, 1M extensible**. The Gated DeltaNet hybrid (3:1
linear:softmax) is why length is cheap here: linear layers hold a fixed-size
recurrent state, only the softmax quarter grows a KV cache.

- **≤1M:** config-only YaRN, no training:
  `python -m toolsmith.longctx --model outputs/sft --target 1000000`
- **2M (beyond native ceiling):** YaRN alone degrades. Short continued-pretrain /
  long-context SFT on 1M–2M concatenated docs (books, repos, multi-doc), then
  validate: `python -m toolsmith.eval --model outputs/sft --needle --lengths 2000000`.
  Cheap at 0.8B, not zero.

Because retrieval *is* long context here, 1M covers most real use; treat true 2M
as a stretch you turn on when the needle eval says you need it.

---

## Phase 2 (run after the SFT baseline clears the benchmarks)

1. **On-policy distillation** (`onpolicy_distill.py`): the student rolls out
   trajectories, the GLM teacher judges them, passing ones become new SFT data.
   Fixes multi-step brittleness (the 0.8B weak spot). True logit-GKD needs a
   *local* teacher; with the GLM API this ReST/RFT loop is the equivalent.
2. **GRPO** (`train_grpo.py` + `rewards.py`): verifiable reward = valid tool +
   schema-correct args + retrieval reflex (penalize closed-book answers when a
   tool was available). This *trains the reflex*, gaming-proof (programmatic reward).

```bash
docker compose run --rm trainer toolsmith.onpolicy_distill --model outputs/sft --k 4
scripts/flywheel.sh                                        # iterate onpolicy rounds
docker compose run --rm trainer toolsmith.train_grpo       --model outputs/sft
docker compose run --rm trainer toolsmith.train_grpo_multiturn --model outputs/grpo --qa-hf
```
Multi-turn agentic RL (`train_grpo_multiturn.py` + `env.py`) executes tools
mid-rollout and rewards the final answer via the `verifiers` env (SkyRL / veRL are
heavier swaps). The single-step GRPO fixes selection + args + reflex first.

## Capabilities + MCP

`docs/CAPABILITIES.md` is the living list of what to train: meta-skills (query
formulation, multi-hop retrieval, grounding, abstain, failure recovery) weighted
heaviest, plus the tool surface. Any MCP server in `configs/mcp_servers.json`
(context7, grep.app, ast-grep, Obsidian, HackMD, Composio, Playwright, ...)
auto-joins training data via `generate_traces --mcp`, no code changes. The 0.8B
base is a VLM, so image *input* is already native.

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
  rag.py  ingest.py    local chromadb retriever + corpus ingest
  seedgen.py           templated seeds per capability + meta-skill (--demo)
  generate_traces.py   GLM/Grok agentic loop -> traces; best-of-N (--samples),
                       score_trajectory, --synthesize seeds, --mcp (--demo)
  filter_traces.py     reject invalid/unsuccessful/dup traces (--demo)
  build_dataset.py     merge GLM/Grok + xLAM, decontaminate vs eval, split (--demo)
  train_sft.py         unsloth 16-bit LoRA SFT, response-only + tool-weighted loss
  train_sft_hf.py      portable transformers+PEFT SFT (ToolWeightMixin) (--demo)
  train_kd.py          logit KD from same-tokenizer Qwen3.6-27B (top-k KL + CE) (--demo)
  train_grpo.py        single-step GRPO retrieval-reflex RL (unsloth)
  train_grpo_hf.py     single-step GRPO, portable transformers+PEFT (CPU/AMD)
  train_grpo_multiturn.py  multi-turn agentic GRPO via verifiers env
  env.py               verifiers multi-turn RL env (sandboxed tools + outcome reward)
  rewards.py           verifiable GRPO reward components (--demo)
  onpolicy_distill.py  on-policy ReST/RFT distillation (API teacher-judged rollouts)
  longctx.py           YaRN config for 1M/2M, no training (--demo)
  train_longctx.py     progressive 2M continued-pretrain (256K->2M, ring attention)
  compress.py          observation compression to query-relevant spans (--demo)
  eval.py              tool-call metrics + needle long-context + grammar-constrained
                       tool-call header helper (--constrain) (--demo)
  eval_humaneval.py    HumanEval pass@1 ladder (base 0.8B vs tuned vs bigger Qwen3.5)
  serve.py             student agent loop (interactive / benchmark reuse)
  agentic_qa.py        flagship info-gathering benchmark, EM/F1/judge (--demo)
  bench_ab.py          before/after suite -> delta table + retrieval lift
  mcp.py               MCP hub: any server's tools -> training data + runtime
docker/                Dockerfile.gb10 (GB10 image), sandbox + netbox images, tool runner
docs/                  DISTILLATION, METHODOLOGY, CAPABILITIES, DATASETS (see below)
benchmarks/            BFCL + mini-swe-agent/SWE-bench wiring
configs/               seeds.jsonl, qa_eval.jsonl, mcp_servers.json
Dockerfile[.gpu]       app (data) + trainer (GPU) images
docker-compose.yml     chroma + app + trainer, everything in containers
scripts/               build_images, serve_vllm, run_all, flywheel, spark_run_unsloth,
                       spark_eval, scale_train, measure
STATUS.md              live training status (compute, data, curriculum, results)
```

Every module with real logic ships a `--demo` self-check. Run them:
`for m in seedgen filter_traces build_dataset train_sft_hf train_kd generate_traces compress eval longctx agentic_qa rewards onpolicy_distill; do python -m toolsmith.$m --demo; done`

---

## Docs

| Doc | Covers |
|---|---|
| `docs/DISTILLATION.md` | every distillation method (trace SFT, logit KD, best-of-N, on-policy, GRPO) and how they compose into the curriculum |
| `docs/METHODOLOGY.md` | the sharpened objective, assumptions + failure modes, metrics, architecture stance |
| `docs/CAPABILITIES.md` | living capability + tool taxonomy: what to train and how to weight it |
| `docs/DATASETS.md` | concrete HuggingFace dataset ids to mix with the teacher traces |
| `STATUS.md` | live status: compute (GB10), real data counts, curriculum progress, fixed bugs |

---

## Honest limits
- 0.8B nails *tool selection + arg filling*; it's thin on long autonomous
  planning. Keep orchestration outside the model.
- Endpoint/model ids for Z.ai and the exact vLLM tool-parser (`hermes` vs
  `qwen3_coder`) may drift; verify against current docs; both are env/flag knobs.
- SWE-bench at 0.8B ≈ 0% resolved. It's a robustness probe, not a KPI.
