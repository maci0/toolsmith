#!/usr/bin/env bash
# Runs ON spark1 AFTER training. HumanEval pass@1 ladder: base 0.8B vs tuned vs
# higher-param Qwen3.5. Screen `tseval`. uv only.
set -euo pipefail
PROJ=/home/maci/GLM5.2
screen -dmS tseval bash -lc "
docker run --rm --gpus all --ipc=host -v $PROJ:/work -w /work \
  -e HF_HOME=/work/.hfcache -e TOKENIZERS_PARALLELISM=false -e PYTHONPATH=/work \
  nvcr.io/nvidia/pytorch:26.03-py3 bash -c '
    set -e
    export PATH=/root/.local/bin:\$PATH
    command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
    uv venv --system-site-packages /opt/tsvenv
    . /opt/tsvenv/bin/activate
    uv pip install -q -U transformers peft datasets jsonschema
    echo \"=== HumanEval ladder ===\"
    python -m toolsmith.eval_humaneval --models Qwen/Qwen3.5-0.8B outputs/sft Qwen/Qwen3.5-4B --limit 40
  ' 2>&1 | tee $PROJ/outputs/spark_eval.log
"
echo \"eval screen 'tseval' started on spark1\"
