#!/usr/bin/env bash
# Waits for the scale trace-gen to finish, then merges -> filters -> builds ->
# retrains SFT on the full real dataset with more steps. Runs unattended.
set -euo pipefail
cd /home/maci/Desktop/GLM5.2
source .venv/bin/activate
export HF_HOME=~/.cache/huggingface TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=$(nproc)

# 1. wait until generate_traces exits
while pgrep -f "generate_traces" >/dev/null 2>&1; do sleep 15; done
echo "[scale_train] trace-gen done"

# 2. merge all real traces
cat data/raw/traces.jsonl data/raw/traces2.jsonl data/raw/scale.jsonl 2>/dev/null > data/raw/all.jsonl
echo "[scale_train] merged $(wc -l < data/raw/all.jsonl) raw traces"

# 3. filter + build
python -m toolsmith.filter_traces --in data/raw/all.jsonl --out data/processed/filtered.jsonl
python -m toolsmith.build_dataset
echo "[scale_train] dataset: $(wc -l < data/processed/train.jsonl) train"

# 4. retrain SFT on the full set (more steps now that data is bigger)
python -m toolsmith.train_sft_hf --epochs 3 --max-seq 1024 --out outputs/sft
echo "[scale_train] SFT retrain complete -> outputs/sft"
