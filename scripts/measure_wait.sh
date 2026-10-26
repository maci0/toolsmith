#!/usr/bin/env bash
set -euo pipefail
cd /home/maci/Desktop/GLM5.2
source .venv/bin/activate
export HF_HOME=~/.cache/huggingface TOKENIZERS_PARALLELISM=false PYTHONPATH=/home/maci/Desktop/GLM5.2
until grep -q "SFT retrain complete" outputs/scale_train.log 2>/dev/null; do sleep 30; done
echo "[measure] retrain done, measuring base vs tuned..."
python scripts/measure.py
