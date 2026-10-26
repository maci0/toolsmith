#!/usr/bin/env bash
# On-policy distillation flywheel (ReST / RFT loop).
#
# Each round the CURRENT student rolls out K trajectories per prompt, the GLM
# teacher judges each final answer, passing trajectories are appended to the
# train set, and the student is retrained on the merged set. Because the data is
# sampled from the current student (on-policy), it fixes the exposure-bias and
# multi-step brittleness that offline trace-SFT leaves behind; and because each
# round produces a stronger student, the next round's rollouts are higher quality.
# That compounding is the flywheel.
#
# Run INSIDE the GB10 image (toolsmith-gb10 bakes torch cu130 + unsloth + deps).
# Build it once on spark1, then run this script in a container from the repo root:
#
#   docker build -f docker/Dockerfile.gb10 -t toolsmith-gb10:latest .
#   docker run --rm --gpus all --ipc=host \
#     -v ~/GLM5.2:/work -w /work \
#     -e HF_HOME=/work/.hfcache -e UV_CACHE_DIR=/work/.uvcache \
#     -e PYTHONPATH=/work -e GLM_API_KEY="$GLM_API_KEY" \
#     toolsmith-gb10 scripts/flywheel.sh --rounds 3 --k 4 --limit 500
#
# Prereqs: an initial student (train_sft -> outputs/sft) and a built train set
# (build_dataset -> data/processed/train.jsonl). GLM_API_KEY must be set: the
# teacher judge needs it. The tool rollouts also need the docker sandbox images
# (scripts/build_images.sh) reachable via the mounted docker socket.
set -euo pipefail
cd "$(dirname "$0")/.."

ROUNDS=3            # number of flywheel iterations
K=4                # rollouts per prompt (first passing one is kept)
LIMIT=500          # prompts sampled per round (empty -> all)
MODEL=outputs/sft  # starting student; retrains overwrite outputs/sft in place
EPOCHS=2           # SFT epochs per round (ReST retrains from the base each round)

TRAIN=data/processed/train.jsonl

usage() {
  echo "usage: $0 [--rounds R] [--k K] [--limit N] [--model DIR] [--epochs E]"
  exit 1
}
while [[ $# -gt 0 ]]; do
  case "$1" in
    --rounds)  ROUNDS="$2"; shift 2;;
    --k)       K="$2"; shift 2;;
    --limit)   LIMIT="$2"; shift 2;;
    --model)   MODEL="$2"; shift 2;;
    --epochs)  EPOCHS="$2"; shift 2;;
    -h|--help) usage;;
    *) echo "unknown arg: $1"; usage;;
  esac
done

[[ -f "$TRAIN" ]] || { echo "missing $TRAIN (run: python -m toolsmith.build_dataset)"; exit 1; }
[[ -d "$MODEL" ]] || { echo "missing starting model $MODEL (run: python -m toolsmith.train_sft)"; exit 1; }
[[ -n "${GLM_API_KEY:-}" ]] || { echo "GLM_API_KEY unset (teacher judge needs it)"; exit 1; }

for r in $(seq 1 "$ROUNDS"); do
  OUT="data/processed/onpolicy_round${r}.jsonl"
  echo "=== flywheel round $r/$ROUNDS: rollout + judge (model=$MODEL k=$K limit=$LIMIT) ==="

  # 1. current student rolls out K trajectories/prompt; GLM teacher judges each;
  #    passing ones are written in the build_dataset schema to the per-round file.
  python -m toolsmith.onpolicy_distill --model "$MODEL" --k "$K" --limit "$LIMIT" --out "$OUT"

  # 2. merge this round's on-policy data into the train set. train_sft reads
  #    data/processed/train.jsonl directly, so appending is the merge. Per-round
  #    filenames keep the append idempotent (re-running a round overwrites its file).
  if [[ -s "$OUT" ]]; then
    cat "$OUT" >> "$TRAIN"
    echo "round $r: merged $(wc -l < "$OUT") on-policy examples -> $TRAIN"
  else
    echo "round $r: no passing trajectories, skipping retrain"; continue
  fi

  # 3. retrain SFT on the merged set -> outputs/sft. The next round rolls out
  #    from this stronger checkpoint. (Swap train_sft -> train_sft_hf if unsloth
  #    is unavailable on the target box.)
  echo "=== flywheel round $r/$ROUNDS: retrain SFT ($EPOCHS epochs) ==="
  python -m toolsmith.train_sft --epochs "$EPOCHS" --out outputs/sft
  MODEL=outputs/sft
done

echo "flywheel done: $ROUNDS rounds. final student -> outputs/sft"
