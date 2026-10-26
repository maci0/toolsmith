#!/usr/bin/env bash
# Serve a model as an OpenAI-compatible endpoint for external benchmark
# frameworks (BFCL, mini-swe-agent). Enables native tool-call parsing.
#   scripts/serve_vllm.sh outputs/sft 8000
set -euo pipefail
MODEL="${1:-outputs/sft}"
PORT="${2:-8000}"

vllm serve "$MODEL" \
  --port "$PORT" \
  --served-model-name toolsmith \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --guided-decoding-backend xgrammar \
  --max-model-len 262144
#
# Grammar-constrained / structured decoding (PRIMARY, most robust route)
# --------------------------------------------------------------------------
# `--guided-decoding-backend xgrammar` lets the server enforce structure per
# request so every emitted tool call is STRUCTURALLY VALID (the 0.8B student can
# no longer produce malformed <function=...>...</function> XML or a bad name).
#
# 1) Force a tool call and let vLLM constrain to your tool schemas. Pass the same
#    `tools` you send normally and set tool_choice="required" (or a named tool);
#    the qwen3_coder parser + xgrammar guarantee a valid call:
#
#      curl -s localhost:$PORT/v1/chat/completions -H 'content-type: application/json' -d '{
#        "model": "toolsmith",
#        "messages": [{"role":"user","content":"weather in Paris?"}],
#        "tools": [{"type":"function","function":{"name":"get_weather",
#          "parameters":{"type":"object","properties":{"city":{"type":"string"}},
#          "required":["city"]}}}],
#        "tool_choice": "required"
#      }'
#
# 2) Constrain free-form output to an arbitrary JSON schema via guided_json (an
#    extra_body / request field), independent of the tool-call machinery:
#
#      ... -d '{"model":"toolsmith","messages":[...],
#               "guided_json":{"type":"object","properties":{"answer":{"type":"string"}},
#                              "required":["answer"]}}'
#
# 3) Or supply an EBNF grammar directly with "guided_grammar":"<gbnf...>" for the
#    exact qwen3_coder call shape. See vLLM docs: Structured Outputs.
#
# The transformers backend (toolsmith.serve --constrain-tools / toolsmith.eval
# --constrain) offers a lighter constrained-START fallback for offline use.
#
# For 1M/2M: patch config with `python -m toolsmith.longctx --model $MODEL --target 1000000`
# then raise --max-model-len (and expect higher VRAM for the softmax-layer KV cache).
