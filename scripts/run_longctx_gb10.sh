#!/usr/bin/env bash
# Progressive 2M continued-pretrain on the GB10, with a memory watchdog that
# kills the run before unified-memory exhaustion can take sshd down (learned the
# hard way during RL). Training runs in a named container so the watchdog can
# target it precisely. Tops out wherever memory allows: 2M on a single GB10 may
# OOM (the 1-in-4 softmax layers hold a full-length KV cache); 1M is the likely
# single-node ceiling. That is reported, not hidden.
set -u
cd "$HOME/GLM5.2"
LOG=outputs/longctx.log
CNAME=ts_longctx
DATADIR=data/pg19_local
MIN_AVAIL_MB=6000   # kill if MemAvailable drops below this (sshd headroom)

# Pre-download a few pg19 shards to local disk ONCE. Streaming a bare HF id over
# HTTP drops the client on long runs; local parquet is reliable. 3 shards (~books)
# is plenty for 200-step stages.
if [ ! -d "$DATADIR" ] || [ -z "$(ls -A "$DATADIR" 2>/dev/null)" ]; then
  echo "[prep $(date -u +%H:%M:%S)] downloading pg19 shards -> $DATADIR" | tee -a "$LOG"
  docker run --rm --name ts_longctx_prep -v "$HOME/GLM5.2":/work -w /work \
    -e HF_HOME=/work/.hfcache toolsmith-gb10-fa \
    hf download emozilla/pg19 --repo-type dataset \
      --include "data/train-0000[0-2]*.parquet" --local-dir "/work/$DATADIR" 2>&1 | tee -a "$LOG"
fi

# watchdog: background loop, kills the training container on low memory
(
  while true; do
    avail=$(free -m | awk '/^Mem:/{print $7}')
    if [ "${avail:-0}" -lt "$MIN_AVAIL_MB" ]; then
      echo "[watchdog $(date -u +%H:%M:%S)] MemAvailable ${avail}MB < ${MIN_AVAIL_MB}MB -> killing $CNAME" | tee -a "$LOG"
      docker kill "$CNAME" 2>/dev/null
      break
    fi
    # stop watching once the container is gone
    docker ps --format '{{.Names}}' | grep -q "^${CNAME}$" || break
    sleep 20
  done
) &
WATCH=$!

docker run --rm --name "$CNAME" --gpus all --ipc=host \
  -v "$HOME/GLM5.2":/work -w /work \
  -e HF_HOME=/work/.hfcache -e PYTHONPATH=/work \
  toolsmith-gb10-fa \
  accelerate launch -m toolsmith.train_longctx \
    --model Qwen/Qwen3.5-0.8B \
    --dataset "$DATADIR" \
    --schedule ${SCHEDULE:-524288 1048576 2097152} \
    --steps ${STEPS:-40} --grad-accum ${GRAD_ACCUM:-2} --ce-chunk 8192 2>&1 | tee -a "$LOG"
# Schedule starts at 524288: 262144 is the base's NATIVE window (needle 1.00, no
# training needed), so the first extension stage is 512K. steps 40 / grad-accum 2
# keep each stage tractable: a 128K step already costs ~10min at grad-accum 8;
# the longer stages are far slower, so we trade batch size + step count for
# wall-clock and still adapt the RoPE positions. Chunked CE (--ce-chunk 8192) is
# what lets 512K+ fit at all (logits never materialized full-length).

kill "$WATCH" 2>/dev/null
echo "[done $(date -u +%H:%M:%S)] longctx run exited" | tee -a "$LOG"
