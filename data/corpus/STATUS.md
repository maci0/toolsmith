# toolsmith — live training status

Goal: make Qwen3.5-0.8B the best-possible small model at tool calling + knowledge
retrieval (little baked-in knowledge, retrieval-first, 2M context, sandboxed tools).

## Compute
- **Local** (this box): AMD RX 7900 XTX 24GB, ROCm 7.2. Dev + trace-gen.
- **Remote spark1** (192.168.0.211): NVIDIA GB10 (Grace-Blackwell, aarch64, ~128GB
  unified). Training HERE. SSH key: ~/.config/NVIDIA/Sync/config/nvsync.key (alias `spark1`).
- **Stack**: clean `nvidia/cuda:13.0.1` base + `uv venv` (py3.12) + **torch 2.12.1+cu130**
  + **unsloth** (loads on GB10). NOT the prebuilt pytorch container (it fought us).
- **unsloth gotcha**: `uv pip install unsloth` clobbers cu130 torch with a CPU wheel;
  MUST `uv pip install --reinstall torch torchvision --index cu130` AFTER. Baked into
  scripts/spark_run_unsloth.sh.
- Screen on spark1: **`toolsmith`** (attach: `ssh spark1 -t screen -r toolsmith`).
- Rule: uv only, never pip/--break-system-packages (even in containers).

## Data (real, generated from GLM-5.2 + Grok teachers, sandboxed tools)
- 158 raw traces -> 141 valid (94% yield), balanced GLM/Grok.
- Dataset: 140 train / 12 val / 6 test (data/processed/).
- Tool usage in traces: web_search, web_fetch, rag_search, code_exec, current_time.

## Curriculum (status) — now on UNSLOTH (cu130/GB10)
| Stage | Script | Status |
|---|---|---|
| SFT | train_sft.py (unsloth) | ▶ running on GB10, ~3.8s/it |
| single-step GRPO | train_grpo.py (unsloth) | queued (same screen run) |
| tool-eval base vs tuned | measure.py | queued (same run) |
| multi-turn GRPO | train_grpo_multiturn.py | queued (needs verifiers+vllm) |
| 2M long-context | train_longctx.py | queued |

Recipe (unsloth Qwen3.5 + DGX Station docs): **16-bit LoRA** (r16, 7 modules,
gradient_checkpointing="unsloth"), NOT full-FT, NOT 4-bit; optim adamw_8bit;
transformers v5. DeltaNet fast-path kernels: **fla + causal_conv1d==1.6.0 built
from source** via `uv pip install --no-build-isolation` (nvcc from -devel image).
**GB10 = compute cap 12.1 (sm_121)** -> set `TORCH_CUDA_ARCH_LIST=12.1` so
causal_conv1d builds ONLY that arch (else it compiles every arch = slow).
train_sft_hf.py (plain transformers+PEFT) is the portable fallback.

## Evaluation plan (does tool-calling improve outcomes?)
Compare **base 0.8B vs tuned vs higher-param Qwen3.5 bases (2B/4B/9B/35B — all on HF)**:
| Eval | Harness | What it shows |
|---|---|---|
| tool-call accuracy | measure.py (test set) | did SFT improve tool selection/args |
| retrieval-lift | bench_ab (closed-book vs tool) | north-star: retrieval beats memory |
| **HumanEval pass@1** | eval_humaneval.py | did tool-SFT hurt coding; where 0.8B lands vs 4B/9B |
| **SWE-bench-Lite** | mini-swe-agent -> vLLM endpoint | agentic-loop: does tool-use lift real coding |
| BFCL / MCPMark | external, vLLM endpoint | tool-call + MCP scoreboards |
Tuned 0.8B should punch UP toward bigger bases on tool/agentic evals while staying
near base on pure closed-book coding (HumanEval) — that gap IS the thesis.

Note: uv only (never pip/--break-system-packages), even in containers
(`uv venv --system-site-packages`).

## Known real bugs fixed (found by execution)
chromadb dep; GLM 429 retries; Qwen template dict-args (normalize_tool_args);
trl VLM-config patch; **Qwen3.5 uses qwen3_coder XML tool format** (parser + vLLM
flag fixed); LoRA adapter loading in eval; ROCm dual-GPU (pin HIP_VISIBLE_DEVICES=0).

## Last local result (6-step CPU smoke)
loss 2.63 -> 1.08, token-acc 0.62 -> 0.78. Proved pipeline; now scaling on GB10.

## Next
Scale traces (teachers handle concurrency; scale to eval plateau, not a fixed 10k),
run full curriculum on GB10, measure retrieval-lift (closed-book vs tool-augmented).

_Updated as stages complete._
