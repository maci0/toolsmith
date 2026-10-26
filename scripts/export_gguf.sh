#!/usr/bin/env bash
# Export the tuned toolsmith student as a tiny llama.cpp / Ollama deployable.
#
# Pipeline (all INSIDE Docker, host stays clean):
#   1. merge the LoRA adapter into the base weights   -> a standalone HF dir
#      (scripts/merge_lora.py, peft merge_and_unload)
#   2. convert that dir to GGUF f16                    -> llama.cpp convert_hf_to_gguf.py
#   3. quantize f16 -> the target (default Q4_K_M)     -> llama.cpp llama-quantize
#
# Reuses the baked GB10 image (toolsmith-gb10:latest: torch + peft + transformers)
# and clones/builds llama.cpp into a disk-backed project cache (.llamacpp) on first
# run, so nothing lands on the host and later runs are fast. Override the image with
# TS_GGUF_IMAGE (e.g. an nvcr.io image that already ships the conversion deps).
#
#   scripts/export_gguf.sh --adapter outputs/sft --quant Q4_K_M
#   scripts/export_gguf.sh --adapter outputs/tuned --base Qwen/Qwen3.5-0.8B \
#     --quant Q5_K_M --out outputs/gguf/toolsmith.Q5_K_M.gguf
#   scripts/export_gguf.sh --adapter outputs/sft --check     # validate + print plan, run nothing
#
# =====================================================================================
# CAVEAT: llama.cpp may NOT yet support this architecture for GGUF conversion.
# -------------------------------------------------------------------------------------
# The student is Qwen3.5-0.8B: model_type `qwen3_5`, a VLM with a Gated DeltaNet
# hybrid (linear-attention) backbone. llama.cpp's convert_hf_to_gguf.py only knows
# architectures it has an explicit writer for. If `qwen3_5` / Gated DeltaNet has no
# writer in the pinned llama.cpp, step 2 FAILS (typically "Model <Arch> is not
# supported" or a missing-tensor-mapping KeyError). This script DETECTS that failure
# and prints exactly which arch is missing and what to do, instead of emitting a
# half-written, unloadable .gguf.
#
# If unsupported, your options are:
#   * export a Qwen3.5-DENSE (plain-attention) variant of the student, which
#     llama.cpp's Qwen writers do handle, then re-run this script against it; or
#   * update llama.cpp (TS_LLAMACPP_REF) to a commit that adds a qwen3_5 /
#     Gated-DeltaNet GGUF writer, then re-run.
# The commands above/below are correct either way, so the moment support lands this
# script just works.
# =====================================================================================
set -euo pipefail

ADAPTER="outputs/sft"          # LoRA adapter dir, relative to repo root (has adapter_config.json)
BASE=""                        # base model id/path; empty -> read from adapter_config.json
QUANT="Q4_K_M"                 # target quant: Q4_K_M | Q5_K_M | Q8_0 | F16
OUT=""                         # output .gguf path; empty -> outputs/gguf/toolsmith.<QUANT>.gguf
CHECK=0                        # --check: validate inputs + print the plan, run nothing

IMAGE="${TS_GGUF_IMAGE:-toolsmith-gb10:latest}"
LLAMACPP_REF="${TS_LLAMACPP_REF:-master}"   # llama.cpp git ref cloned/built in the container
PROJ="${TS_PROJ:-$(cd "$(dirname "$0")/.." && pwd)}"

usage() {
  echo "usage: $0 [--adapter DIR] [--base ID] [--quant Q4_K_M|Q5_K_M|Q8_0|F16] [--out FILE] [--check]"
  exit 1
}
while [[ $# -gt 0 ]]; do
  case "$1" in
    --adapter) ADAPTER="$2"; shift 2;;
    --base)    BASE="$2"; shift 2;;
    --quant)   QUANT="$2"; shift 2;;
    --out)     OUT="$2"; shift 2;;
    --check)   CHECK=1; shift;;
    -h|--help) usage;;
    *) echo "unknown arg: $1"; usage;;
  esac
done

case "$QUANT" in
  Q4_K_M|Q5_K_M|Q8_0|F16) ;;
  *) echo "error: unsupported --quant '$QUANT' (want Q4_K_M | Q5_K_M | Q8_0 | F16)"; exit 1;;
esac
[[ -n "$OUT" ]] || OUT="outputs/gguf/toolsmith.${QUANT}.gguf"

# Resolve base for display (the merge step reads it authoritatively from adapter_config).
ADAPTER_CFG="$PROJ/$ADAPTER/adapter_config.json"
BASE_SHOWN="$BASE"
if [[ -z "$BASE_SHOWN" && -f "$ADAPTER_CFG" ]]; then
  BASE_SHOWN="$(grep -o '"base_model_name_or_path"[^,]*' "$ADAPTER_CFG" | sed 's/.*: *"//; s/"$//')"
fi
[[ -n "$BASE_SHOWN" ]] || BASE_SHOWN="Qwen/Qwen3.5-0.8B (fallback)"

# Container-internal, disk-backed paths (mounted from the project, never /tmp/tmpfs).
MERGED="/work/.gguf_tmp/${ADAPTER//\//_}_merged"
F16="/work/.gguf_tmp/toolsmith.f16.gguf"
LLAMACPP="/work/.llamacpp"
QUANT_BIN="$LLAMACPP/build/bin/llama-quantize"

plan() {
  cat <<PLAN
export_gguf plan
  adapter   : $ADAPTER  ($([[ -d "$PROJ/$ADAPTER" ]] && echo present || echo MISSING))
  base      : $BASE_SHOWN
  quant     : $QUANT
  out       : $OUT
  image     : $IMAGE
  llama.cpp : ref=$LLAMACPP_REF, cloned+built into .llamacpp (cached)
  steps     : (1) merge LoRA -> $MERGED
              (2) convert    -> $F16   [may fail: unsupported arch, see header CAVEAT]
              (3) quantize   -> /work/$OUT   ($QUANT)
PLAN
}

if [[ "$CHECK" == "1" ]]; then
  rc=0
  echo "== export_gguf --check =="
  [[ -d "$PROJ/$ADAPTER" ]] || { echo "FAIL: adapter dir not found: $PROJ/$ADAPTER"; rc=1; }
  [[ -f "$ADAPTER_CFG" ]]   || { echo "WARN: no adapter_config.json in $ADAPTER (not a LoRA adapter dir?)"; }
  if command -v docker >/dev/null 2>&1; then
    docker image inspect "$IMAGE" >/dev/null 2>&1 \
      || echo "WARN: image '$IMAGE' not found locally (build: docker build -f docker/Dockerfile.gb10 -t $IMAGE .)"
  else
    echo "FAIL: docker not found on PATH"; rc=1
  fi
  echo
  plan
  echo
  [[ $rc -eq 0 ]] && echo "check OK (nothing was run)" || echo "check found blocking problems above"
  exit $rc
fi

[[ -d "$PROJ/$ADAPTER" ]] || { echo "error: adapter dir not found: $PROJ/$ADAPTER"; exit 1; }
command -v docker >/dev/null 2>&1 || { echo "error: docker not found on PATH"; exit 1; }
mkdir -p "$PROJ/.gguf_tmp" "$PROJ/.llamacpp" "$PROJ/.hfcache" "$PROJ/.uvcache" "$PROJ/$(dirname "$OUT")"
plan

BASE_ARG=""
[[ -n "$BASE" ]] && BASE_ARG="--base $BASE"

exec docker run --rm --gpus all --ipc=host \
  -v "$PROJ:/work" -w /work \
  -e HF_HOME=/work/.hfcache -e UV_CACHE_DIR=/work/.uvcache -e PYTHONPATH=/work \
  "$IMAGE" bash -c "
    set -euo pipefail
    export PATH=/opt/v/bin:/root/.local/bin:\$PATH
    . /opt/v/bin/activate 2>/dev/null || true

    echo '[1/3] merge LoRA adapter into the base ...'
    python scripts/merge_lora.py --adapter '$ADAPTER' $BASE_ARG --out '$MERGED'

    echo '[2/3] fetch + prepare llama.cpp ...'
    [ -d '$LLAMACPP/.git' ] || git clone --depth 1 --branch '$LLAMACPP_REF' \
      https://github.com/ggml-org/llama.cpp '$LLAMACPP'
    uv pip install -q -r '$LLAMACPP/requirements/requirements-convert_hf_to_gguf.txt'

    echo '[2/3] convert merged model -> GGUF f16 ...'
    if ! python '$LLAMACPP/convert_hf_to_gguf.py' '$MERGED' --outfile '$F16' --outtype f16; then
      echo
      echo '================================ CONVERSION FAILED ================================'
      echo \"arch: qwen3_5 (Qwen3.5-0.8B VLM, Gated DeltaNet hybrid) from '$MERGED'\"
      echo 'llama.cpp (ref=$LLAMACPP_REF) has no GGUF writer for this architecture yet.'
      echo 'Fix: export a Qwen3.5-DENSE variant of the student and re-run, OR set'
      echo '     TS_LLAMACPP_REF to a commit that adds a qwen3_5 / Gated-DeltaNet writer.'
      echo 'No .gguf was produced (intentionally, so nothing downstream loads a broken file).'
      echo '=================================================================================='
      exit 3
    fi

    echo '[3/3] build llama-quantize (once, cached) + quantize -> $QUANT ...'
    if [ ! -x '$QUANT_BIN' ]; then
      command -v cmake >/dev/null 2>&1 || { apt-get update && apt-get install -y --no-install-recommends cmake; }
      cmake -S '$LLAMACPP' -B '$LLAMACPP/build' -DLLAMA_CURL=OFF -DBUILD_SHARED_LIBS=OFF >/dev/null
      cmake --build '$LLAMACPP/build' --target llama-quantize -j\"\$(nproc)\" >/dev/null
    fi
    if [ '$QUANT' = 'F16' ]; then
      cp '$F16' '/work/$OUT'
    else
      '$QUANT_BIN' '$F16' '/work/$OUT' '$QUANT'
    fi
    echo \"[done] wrote /work/$OUT\"
    echo \"run it: llama-cli -m $OUT -p 'hello'   (or import into Ollama with a Modelfile FROM ./$OUT)\"
  "
