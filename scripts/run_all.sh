#!/usr/bin/env bash
# End-to-end pipeline, fully containerized (nothing runs on host).
# Steps are independent; comment out what's done. Assumes `.env` is filled and
# `docker compose build` + `scripts/build_images.sh` have run.
set -euo pipefail
cd "$(dirname "$0")/.."

R="docker compose run --rm"

# 0. sandbox exec images + services
scripts/build_images.sh
docker compose up -d chroma

# 1. seeds: templated coverage + teacher-synthesized variety
$R app toolsmith.seedgen --n 3000
$R app toolsmith.generate_traces --synthesize 2000

# 2. multi-teacher traces (GLM + Grok), real sandboxed tools, MCP tools included
$R app toolsmith.generate_traces --workers 4 --mcp

# 3. reject bad traces, build dataset (+ gold datasets: see docs/DATASETS.md)
$R app toolsmith.filter_traces
$R app toolsmith.build_dataset --xlam

# 4. (optional) RAG corpus
# $R app toolsmith.ingest

# 5. curriculum: SFT -> on-policy -> single-step GRPO -> multi-turn GRPO
$R trainer toolsmith.train_sft --epochs 3
# $R trainer toolsmith.onpolicy_distill --model outputs/sft --k 4   # then re-run train_sft on merged data
$R trainer toolsmith.train_grpo --model outputs/sft
# $R trainer toolsmith.train_grpo_multiturn --model outputs/grpo --qa-hf   # needs .[rl]

# 6. before/after: tool-eval + agentic QA + retrieval-lift (north-star)
$R trainer toolsmith.bench_ab --base "$STUDENT_MODEL" --tuned outputs/grpo --qa-limit 50

# 7. long context
# $R trainer toolsmith.longctx --model outputs/grpo --target 1000000
# $R trainer toolsmith.eval --model outputs/grpo --needle --lengths 131072 1000000

echo "done"
