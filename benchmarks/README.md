# External benchmarks (before/after)

The local suite (`toolsmith.bench_ab`) is the fast inner loop. These external
frameworks are the credible, comparable scoreboards. Run each on **base** and
**tuned**, report the delta.

BFCL, mini-swe-agent and MCPMark talk to an OpenAI-compatible endpoint, so serve
the model first:

```bash
scripts/serve_vllm.sh outputs/sft 8000      # tuned
# or, for the base A/B run:
scripts/serve_vllm.sh Qwen/Qwen3.5-0.8B 8001
export OPENAI_API_BASE=http://localhost:8000/v1
export OPENAI_API_KEY=dummy
```

`serve_vllm.sh` serves under `--served-model-name toolsmith` and enables
`--enable-auto-tool-choice --tool-call-parser qwen3_coder`.

## 0. Grammar-constrained decoding (turn it on for tool-call runs)
A 0.8B emits malformed `<function=...>` XML far more than a 27B, so constrain the
output before scoring tool mechanics:

- **Primary (served):** `serve_vllm.sh` already passes
  `--guided-decoding-backend xgrammar`. Send your normal `tools` with
  `tool_choice="required"` and every emitted call is structurally valid; or use
  `guided_json` / `guided_grammar` request fields for free-form structure. Examples
  are in `scripts/serve_vllm.sh`.
- **Offline fallback (transformers):** `eval.build_toolcall_prefix_allowed_tokens`
  forces a valid `<function=NAME` header, exposed as `toolsmith.eval --constrain`
  and `toolsmith.serve --constrain-tools`. Lighter (constrained start only); prefer
  the vLLM route for fully-validated calls.

## 1. HumanEval pass@1 ladder: did tool-tuning damage coding?
`toolsmith.eval_humaneval` runs pass@1 on a ladder: **base 0.8B vs tuned vs a
higher-param Qwen3.5** (4B as the ceiling reference). Answers two questions: (1) did
tool-calling SFT/KD regress base coding (tuned vs base)? (2) how far below the bigger
base does the tiny tuned model sit? Generated code executes in a subprocess with a
timeout, so run on a throwaway box/container.

```bash
python -m toolsmith.eval_humaneval \
  --models Qwen/Qwen3.5-0.8B outputs/sft Qwen/Qwen3.5-4B --limit 40
```

## 2. Retrieval-lift: the flagship (already local)
`toolsmith.bench_ab` is the thesis metric. It runs the full suite closed-book vs
tool-augmented on base and tuned and prints a delta table; the `lift` rows are
`acc(tool-augmented) - acc(closed-book)` (em/f1/contains/judge). A knowledge-light
model that retrieves well should show a large lift. Weight this heaviest.

```bash
python -m toolsmith.bench_ab --base Qwen/Qwen3.5-0.8B --tuned outputs/sft
python -m toolsmith.bench_ab --tuned outputs/sft --qa-hf --qa-limit 200   # HotpotQA
```

For a bigger external set, point `--qa-hf` at HotpotQA or wire FRAMES/GAIA the same
way. Needle-in-haystack (long-context) is a separate call: `eval --needle`.

## 3. BFCL (Berkeley Function-Calling Leaderboard): tool-call correctness
Primary function-calling scoreboard. Categories: simple, parallel, multiple,
multi-turn, relevance (should-not-call).

```bash
uv pip install bfcl-eval
bfcl generate --model toolsmith --backend openai \
  --base-url $OPENAI_API_BASE --num-threads 8
bfcl evaluate --model toolsmith
```
Run once per model, diff the category scores. (Verify current BFCL CLI flags,
the harness moves; treat the above as the shape, not gospel.)

## 4. MCPMark: MCP tool use
Matches our MCP-native design (`toolsmith.mcp`): exercises tool use over real MCP
servers against the served endpoint. Run base vs tuned, diff the task success rate.
Point it at `$OPENAI_API_BASE` with model `toolsmith`, same as the others.

## 5. mini-swe-agent + SWE-bench-Lite: agentic-loop robustness (stretch)
A 0.8B will resolve ~0% of SWE-bench, so this is **not** a headline metric. It
measures whether the model can *drive an agent loop* (read files, run commands, stay
coherent over many turns), useful signal, low absolute score. Use SWE-bench-Lite,
small sample.

```bash
uv pip install mini-swe-agent
export MSWEA_MODEL_NAME=openai/toolsmith
export OPENAI_API_BASE=http://localhost:8000/v1
export OPENAI_API_KEY=dummy
mini-extra swebench --subset lite --split test --slice :50 \
  --model openai/toolsmith --workers 4
```
Compare resolved-count base vs tuned. Expect single digits at most; the *shape* of
the trajectories (does it use tools sensibly?) matters more than the count.

## What to report
| benchmark | metric | why |
|---|---|---|
| HumanEval | pass@1 (base / tuned / 4B) | tool-tuning didn't break coding |
| bench_ab `lift` | tool-augmented - closed-book (em/f1/judge) | **retrieval-lift (thesis)** |
| BFCL | per-category accuracy | tool-call mechanics |
| MCPMark | task success rate | MCP tool use |
| needle (`eval --needle`) | hit-rate @ 1M/2M | long-context retrieval |
| SWE-bench-Lite | resolved % | agentic-loop robustness (stretch) |

Base vs tuned deltas on the retrieval-lift and tool-mechanics rows are the real
deliverable. The hypothesis: tuned >> base on info-gathering and tool mechanics,
roughly equal on stored-knowledge trivia (which neither should do well without
retrieval).
