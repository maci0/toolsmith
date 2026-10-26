# Tool-calling / agentic datasets (HuggingFace)

Concrete HF dataset IDs to mix with our multi-teacher traces. Priority is for the
goal: best-possible small model at tool calling + retrieval. Verify licenses
before commercial use.

**Primary data is teacher-synthesized.** GLM + Grok generate both the seeds
(`generate_traces.CAP_PROMPTS`, 11 capability domains) and the trajectories on
our own tool distribution, with best-of-N rejection sampling
(`generate_traces.score_trajectory` keeps the top-scoring of N samples) plus
decontamination against eval sets. These in-distribution traces are the signal
that makes the student generalize to our actual tools. The curated HF datasets
below are a supplement for scale, format diversity, and meta-skills (recovery,
abstain, multi-turn), not the base.

## Tier 1 — use these first

| HF id | Size | What it teaches | Format |
|---|---|---|---|
| `Salesforce/xlam-function-calling-60k` | 60k | clean single/parallel call targets, 3.6k APIs | query+tools+answers (wired: build_dataset --xlam; **gated, needs HF_TOKEN**) |
| `Salesforce/APIGen-MT-5k` | 5k | **multi-turn** verified trajectories; xLAM-2 beat GPT-4o on tau-bench/BFCL with this | multi-turn messages |
| `nvidia/Nemotron-SFT-Agentic-v2` | ~1.2M | single + multi-turn + **multi-step** tool use at scale | messages/tool trajectories |
| `DJLougen/hermes-agent-traces-filtered` | 3.7k | **self-correction, verification, error recovery** (our meta-skills) | reasoning + tool traces |
| `When2Call` (search HF) | - | **when NOT to call** (abstain) — matches our no-tool negatives | preference/decision |

## Tier 2 — diversity + volume

| HF id | Size | Notes |
|---|---|---|
| `NousResearch/hermes-function-calling-v1` | mixed | structured JSON, single/multi/parallel |
| ToolACE (`Team-ACE/*` / paper release) | 500k+ dialogs, 26k APIs | multi-turn self-evolution diversity |
| `glaiveai/glaive-function-calling-v2` | ~113k | large, noisier — augmentation only |
| `nvidia/Nemotron-Agentic-Tool-Use-v1` | - | 3-role simulated multi-turn (user/agent/tool env) |
| `nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Pivot-v1` | - | RL-shaped agentic data |
| ToolMind (arXiv 2511.15718) | large | aggregates xlam + glaive + ToolACE + APIGen-MT + tau-bench, reasoning-enhanced |

## Retrieval / multi-hop QA (for agentic_qa + RL rewards)
- `hotpot_qa` (distractor/fullwiki) — 2-hop (wired: agentic_qa --hf)
- `2WikiMultihopQA`, `musique`, `bamboogle`, `google/frames-benchmark` — multi-hop
- `mandarjoshi/trivia_qa`, `natural_questions`, `ms_marco` — open-domain grounding

## Eval-only (scoreboards, do NOT train on)
- BFCL (Berkeley Function Calling Leaderboard) — function-call correctness
- tau-bench / tau2-bench — multi-turn agent, tool + user simulation
- MCPMark — MCP tool use (matches our MCP-native design)
- RULER / needle — long-context retrieval

## Wiring

`build_dataset.py` has the xLAM normalizer + a documented pattern. To add one:
write a `normalize_<name>()` that emits our schema `{messages, tools, source}` and
call it in `run()`. Datasets already in OpenAI `messages` format (Nemotron, Hermes)
need only light remapping; xLAM-style (query/tools/answers) need the call-target
conversion shown for xLAM.

**Priority for a small retrieval-first model:** APIGen-MT-5k (multi-turn) +
hermes-agent-traces-filtered (recovery) + When2Call (abstain) give the highest
signal-per-token for the meta-skills. Nemotron-SFT-Agentic-v2 adds scale. Blend
these with our multi-teacher (GLM + Grok) traces on YOUR tool distribution — the
in-distribution traces are what make it generalize to your actual tools.
