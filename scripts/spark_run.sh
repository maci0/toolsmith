#!/usr/bin/env bash
# Runs ON spark1 (GB10). Clean CUDA-13 base + our own uv venv (latest torch cu130,
# transformers, trl, fla). No prebuilt-container fighting. Screen `toolsmith`.
# Attach: screen -r toolsmith
set -euo pipefail
PROJ=/home/maci/GLM5.2
mkdir -p "$PROJ/outputs" "$PROJ/.hfcache" "$PROJ/.uvcache"

screen -dmS toolsmith bash -lc "
docker run --rm --gpus all --ipc=host \
  -v $PROJ:/work -w /work \
  -e HF_HOME=/work/.hfcache -e UV_CACHE_DIR=/work/.uvcache \
  -e TOKENIZERS_PARALLELISM=false -e PYTHONPATH=/work \
  nvidia/cuda:13.0.1-runtime-ubuntu24.04 bash -c '
    set -e
    apt-get update -q >/dev/null 2>&1 && apt-get install -y -q curl git >/dev/null 2>&1
    curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
    export PATH=/root/.local/bin:\$PATH
    uv venv --python 3.12 /opt/v >/dev/null 2>&1 && . /opt/v/bin/activate
    echo \"[spark] installing stack via uv (cu130, py3.12)...\"
    uv pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu130
    uv pip install -q transformers trl peft datasets accelerate jsonschema pillow
    python -c \"import torch; print(\\\"torch\\\",torch.__version__,\\\"cuda\\\",torch.cuda.is_available(),torch.cuda.get_device_name(0))\"
    echo \"=== STAGE 1: SFT (batch 8) ===\"
    python -m toolsmith.train_sft_hf --epochs 3 --max-seq 2048 --batch 8 --accum 1 --out outputs/sft
    echo \"=== STAGE 2: single-step GRPO ===\"
    python -m toolsmith.train_grpo_hf --model outputs/sft --steps 60 --num-gen 8 --out outputs/grpo || echo \"grpo failed (non-fatal)\"
    echo \"=== STAGE 3: measure base vs tuned ===\"
    python scripts/measure.py || true
    echo \"=== CURRICULUM DONE ===\"
  ' 2>&1 | tee $PROJ/outputs/spark_train.log
"
echo \"screen 'toolsmith' started on spark1. log: $PROJ/outputs/spark_train.log\"
