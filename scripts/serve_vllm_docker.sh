#!/usr/bin/env bash
# Serve the tuned student via vLLM INSIDE Docker as an OpenAI-compatible endpoint,
# so `python -m toolsmith.eval_endpoint` can score tool calls in SECONDS against
# grammar-constrained (guided) decoding instead of slow per-call transformers
# generate. Same tool-call machinery as scripts/serve_vllm.sh, containerized.
#
# Reuses the baked GB10 image (toolsmith-gb10:latest: torch cu130 + deps) and
# installs vllm into its venv on first run, restoring cu130 torch afterwards (the
# same wheel-clobber gotcha unsloth has). Bake `uv pip install vllm` into
# docker/Dockerfile.gb10 to skip the per-run install. aarch64/GB10 fallback: set
# TS_VLLM_IMAGE to an nvcr.io/nvidia vllm image that already ships vllm.
#
#   scripts/serve_vllm_docker.sh outputs/sft 8000                     # full model
#   scripts/serve_vllm_docker.sh outputs/lora 8000 Qwen/Qwen3.5-0.8B  # LoRA adapter
#
# Then, from the host:
#   python -m toolsmith.eval_endpoint --base-url http://localhost:8000/v1 --model toolsmith
set -euo pipefail
MODEL="${1:-outputs/sft}"                 # model dir, relative to the repo root
PORT="${2:-8000}"
BASE_MODEL="${3:-${BASE_MODEL:-}}"        # set (or an adapter_config.json in MODEL) -> LoRA mode
IMAGE="${TS_VLLM_IMAGE:-toolsmith-gb10:latest}"
PROJ="${TS_PROJ:-$(cd "$(dirname "$0")/.." && pwd)}"
mkdir -p "$PROJ/.hfcache" "$PROJ/.uvcache"

# LoRA mode when MODEL is an adapter dir (or a base is passed). vLLM then serves
# the base weights and exposes the adapter as the requestable name "toolsmith"
# via --lora-modules, so clients hit the tuned adapter. Full-model mode instead
# renames the served weights to "toolsmith" directly.
SERVED_NAME="--served-model-name toolsmith"
LORA=""
if [[ -n "$BASE_MODEL" || -f "$PROJ/$MODEL/adapter_config.json" ]]; then
  [[ -n "$BASE_MODEL" ]] || BASE_MODEL="Qwen/Qwen3.5-0.8B"
  SERVE_MODEL="$BASE_MODEL"                # HF id or /work path; pulled into .hfcache
  LORA="--enable-lora --lora-modules toolsmith=/work/$MODEL --max-lora-rank 16"
  SERVED_NAME=""                           # "toolsmith" resolves to the LoRA module
else
  SERVE_MODEL="/work/$MODEL"
fi

exec docker run --rm --gpus all --ipc=host \
  -p "$PORT:$PORT" \
  -v "$PROJ:/work" -w /work \
  -e HF_HOME=/work/.hfcache -e UV_CACHE_DIR=/work/.uvcache \
  -e VLLM_USE_V1="${VLLM_USE_V1:-1}" \
  "$IMAGE" bash -c "
    set -e
    export PATH=/opt/v/bin:/root/.local/bin:\$PATH
    . /opt/v/bin/activate 2>/dev/null || true
    command -v vllm >/dev/null 2>&1 || {
      echo '[serve] installing vllm into the baked venv (uv, one-time)...'
      uv pip install -q vllm
      uv pip install -q --reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu130
    }
    exec vllm serve $SERVE_MODEL \
      --host 0.0.0.0 --port $PORT \
      $SERVED_NAME $LORA \
      --enable-auto-tool-choice \
      --tool-call-parser qwen3_coder \
      --guided-decoding-backend xgrammar \
      --max-model-len ${MAX_MODEL_LEN:-262144}
  "
