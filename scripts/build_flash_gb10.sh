#!/usr/bin/env bash
# Build flash-attn for the GB10 (Blackwell aarch64, sm_121, torch 2.12+cu130) into
# a persistent venv on /work that inherits the image's site-packages. flash uses
# is_causal (no dense [seq,seq] mask), which is the wall blocking >262K training.
# Compile is RAM-heavy: cap MAX_JOBS so it cannot OOM the box (learned the hard way).
set -u
cd "$HOME/GLM5.2"
LOG=outputs/flash_build.log
: > "$LOG"
docker run --rm --name ts_flashbuild -v "$HOME/GLM5.2":/work -w /work \
  -e HF_HOME=/work/.hfcache \
  -e TORCH_CUDA_ARCH_LIST="12.1" \
  -e MAX_JOBS=4 \
  toolsmith-gb10 bash -lc '
    set -e
    PYBASE=/opt/v/bin/python
    echo "base python: $PYBASE"
    uv venv --python "$PYBASE" --system-site-packages --clear /work/.venv-fa
    . /work/.venv-fa/bin/activate
    python -c "import torch;print(\"torch visible\",torch.__version__)"
    uv pip install packaging ninja wheel setuptools
    # try a prebuilt wheel first; if none, it builds from source with the
    # already-present torch (--no-build-isolation)
    uv pip install flash-attn --no-build-isolation
    python -c "import flash_attn; print(\"FLASH_ATTN_OK\", flash_attn.__version__)"
  ' 2>&1 | tee -a "$LOG"
echo "[done $(date -u +%H:%M:%S)] flash build exited rc=$?" | tee -a "$LOG"
