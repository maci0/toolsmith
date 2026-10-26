#!/usr/bin/env bash
# Autoresearch sweep: run the fixed runner across a config grid. Each config is a
# JSON override merged into experiment.CONFIG via AR_CONFIG. runner.py keeps the
# best (results.jsonl + best/). Fast configs (epochs 2, seq 1024) so ~8min/round.
# Run inside the toolsmith-gb10 image on the GB10:
#   docker run --rm --gpus all --ipc=host -v ~/GLM5.2:/work -w /work \
#     -e HF_HOME=/work/.hfcache -e PYTHONPATH=/work toolsmith-gb10 bash autoresearch/sweep.sh
set -uo pipefail

FAST='"epochs":2,"max_seq":1024'
CONFIGS=(
  "{$FAST,\"note\":\"fast baseline r16 lr2e-4 tw2\"}"
  "{$FAST,\"lr\":3e-4,\"note\":\"lr 3e-4\"}"
  "{$FAST,\"lr\":1e-4,\"note\":\"lr 1e-4\"}"
  "{$FAST,\"lora_r\":32,\"lora_alpha\":32,\"note\":\"lora r32\"}"
  "{$FAST,\"lora_r\":64,\"lora_alpha\":64,\"lr\":1e-4,\"note\":\"lora r64 lr1e-4\"}"
  "{$FAST,\"tool_weight\":3.0,\"note\":\"tool_weight 3\"}"
  "{$FAST,\"tool_weight\":1.0,\"note\":\"tool_weight 1 (off)\"}"
  "{\"epochs\":4,\"max_seq\":1024,\"note\":\"4 epochs\"}"
  "{$FAST,\"lr\":3e-4,\"lora_r\":32,\"lora_alpha\":64,\"note\":\"lr3e-4 r32 a64\"}"
)

i=0
for cfg in "${CONFIGS[@]}"; do
  i=$((i+1))
  echo "=== SWEEP $i/${#CONFIGS[@]}: $cfg ==="
  AR_CONFIG="$cfg" python -m autoresearch.runner || echo "config $i failed (non-fatal)"
done
echo "=== SWEEP DONE ==="
echo "best:"; cat autoresearch/best_config.json 2>/dev/null
