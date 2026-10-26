#!/usr/bin/env bash
# One-command demo of the shipped asset: base Qwen3.5-0.8B + the 8-tool Docker
# harness. Shows the retrieval-first behavior on 1-2 questions a 0.8B cannot
# answer from memory: it answers them ANYWAY by retrieving with tools.
#
# What it does:
#   1. brings up chroma (the RAG vector store) as a Docker service
#   2. runs the base model on 1-2 demo questions in BOTH modes
#        closed-book     - no tools, parametric memory only (should miss)
#        tool-augmented  - the full agentic loop, tools run in Docker (should hit)
#   3. prints the two answers side by side so the retrieval-lift is visible
#
# This is the LOCAL (transformers) path: the model runs in-process via
# AgentRunner, tools execute in Docker sandboxes / the net pool / host RAG. It is
# for a quick look, not throughput. The PRODUCTION path (vLLM OpenAI endpoint,
# server-side guided decoding) is in DEPLOY.md.
#
# Usage:
#   scripts/demo.sh                 # base model, 2 questions
#   scripts/demo.sh --limit 1       # one question, fastest
#   scripts/demo.sh --model outputs/sft   # try a tuned adapter instead of base
#   scripts/demo.sh --help
#
# Prereqs (see README "Setup" + DEPLOY.md):
#   - .env filled (web_search backend is keyless DuckDuckGo by default)
#   - scripts/build_images.sh has built the sandbox + netbox images
#   - a Python env with the deps (uv venv && uv pip install -e ".[data,eval]":
#     torch+transformers for the model, docker+chromadb for tool exec + RAG)
set -euo pipefail
cd "$(dirname "$0")/.."

for arg in "$@"; do
  case "$arg" in
    -h|--help)
      sed -n '2,28p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
  esac
done

echo "== toolsmith demo: retrieval-first, base Qwen3.5-0.8B =="

# 1. RAG store up (idempotent; rag_search reads it host-side)
echo "[1/2] ensuring chroma (RAG vector store) is up..."
docker compose up -d chroma

# heads-up if the tool-exec images are missing (web/code tools run in them)
if ! docker image inspect toolsmith-netbox:latest >/dev/null 2>&1; then
  echo "  note: toolsmith-netbox image not found; run scripts/build_images.sh first"
  echo "        (web_search/web_fetch/code_exec execute inside those sandboxes)"
fi

# 2. closed-book vs tool-augmented, side by side
echo "[2/2] running the base model closed-book vs tool-augmented..."
uv run python scripts/demo_qa.py "$@"

echo
echo "Done. See RESULTS.md for the measured retrieval-lift (+0.533 on SimpleQA-Verified)"
echo "and DEPLOY.md for the production vLLM-served path."
