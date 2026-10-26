#!/usr/bin/env bash
# Runs ON spark1 (GB10). unsloth on clean CUDA-13 base. Key gotcha: `uv pip
# install unsloth` clobbers our cu130 torch with a CPU wheel -> we force-restore
# torch+torchvision from the cu130 index AFTER unsloth. Screen `toolsmith`.
set -euo pipefail
PROJ=/home/maci/GLM5.2
mkdir -p "$PROJ/outputs" "$PROJ/.hfcache" "$PROJ/.uvcache"

screen -dmS toolsmith bash -lc "
docker run --rm --gpus all --ipc=host \
  -v $PROJ:/work -w /work \
  -e HF_HOME=/work/.hfcache -e UV_CACHE_DIR=/work/.uvcache \
  -e TOKENIZERS_PARALLELISM=false -e PYTHONPATH=/work \
  nvidia/cuda:13.0.1-devel-ubuntu24.04 bash -c '
    set -e
    # -devel image: has nvcc + gcc so Triton can JIT-compile unsloth kernels
    apt-get update -q >/dev/null 2>&1 && apt-get install -y -q curl git build-essential >/dev/null 2>&1
    curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
    export PATH=/root/.local/bin:\$PATH
    uv venv --python 3.12 /opt/v >/dev/null 2>&1 && . /opt/v/bin/activate
    echo \"[spark] torch cu130 + unsloth (DGX Station recipe)...\"
    uv pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu130
    uv pip install -q unsloth unsloth_zoo
    uv pip install -q --reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu130   # undo unsloth torch clobber
    uv pip install -q jsonschema pillow
    # NOTE: DeltaNet kernels (fla + causal_conv1d, TORCH_CUDA_ARCH_LIST=12.1) are a
    # SEPARATE speed experiment (scripts/build_kernels.sh) - a broken build segfaults
    # unsloth import. Baseline runs on torch-fallback DeltaNet (~3.8s/it), which works.
    python -c \"import torch,importlib.util as u; from unsloth import FastLanguageModel; print(\\\"unsloth ready | cuda\\\",torch.cuda.is_available(),torch.cuda.get_device_name(0),\\\"| fla:\\\",bool(u.find_spec(\\\"fla\\\")),\\\"| causal_conv1d:\\\",bool(u.find_spec(\\\"causal_conv1d\\\")))\"
    echo \"=== STAGE 1: SFT (unsloth) ===\"
    python -m toolsmith.train_sft --epochs 3 --max-seq 2048 --out outputs/sft
    echo \"=== STAGE 2: GRPO (unsloth) ===\"
    python -m toolsmith.train_grpo --model outputs/sft --out outputs/grpo || echo \"grpo failed (non-fatal)\"
    echo \"=== STAGE 3: measure base vs tuned ===\"
    python scripts/measure.py || true
    echo \"=== CURRICULUM DONE ===\"
  ' 2>&1 | tee $PROJ/outputs/spark_train.log
"
echo \"unsloth screen 'toolsmith' started on spark1\"
