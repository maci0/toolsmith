# Tool-calling / agentic datasets (HuggingFace)

TL;DR: primary data is our own teacher-synthesized traces; curated HF datasets are
a supplement for scale, format diversity, and meta-skills. Four gold mixes are
wired into `build_dataset` today (`--toolace`, `--glaive`, `--squad-neg`,
`--dolly` on top of `--xlam`); the next planned mixes are a curated Toucan-1.5M
slice and the When2Call train splits. License is a hard gate: APIGen-MT is
excluded (CC-BY-NC). Source survey with verdicts:
[`RESEARCH_BENCHMARKS.md`](RESEARCH_BENCHMARKS.md) sec 4. One-page map:
[`ARCHITECTURE.md`](ARCHITECTURE.md).

**Primary data is teacher-synthesized.** GLM + Grok generate both the seeds
(`generate_traces.CAP_PROMPTS`, 13 capability domains) and the trajectories on
our own tool distribution, with best-of-N rejection sampling
(`generate_traces.score_trajectory` keeps the top-scoring of N samples) plus
decontamination against eval sets. These in-distribution traces are the signal
that makes the student generalize to our actual tools. Nobody else ships
sandboxed-real-execution traces with gold-verified retrieval strategy for a 0.8B
target; that stays the differentiator. The curated HF datasets below are a
supplement, not the base.

**Gold-verified traces** (`gen_qa_traces.py`) are a second in-house source: the
same teacher loop seeded with real QA that has GOLD answers, keeping ONLY traces
whose final answer matches the gold. These teach retrieval STRATEGY (a path that
reached the right answer), not just tool format, and preserve the teacher's
`reasoning_content` for reasoning-span distillation. Seed sources:
`--qa-source hotpot|musique|2wiki|local`, seeded from `--split train`; the tool
refuses `--split validation` because that is the agentic_qa eval split (hard
leak guard).

**STANDING RULE: every dataset we produce is high-quality, reusable, and
HF-uploadable.** `export_dataset.py` is the gate: it emits a `datasets.DatasetDict`
plus a datasheet-style card, runs export-time quality gates (schema validation,
empty-turn / tool-arg checks, content-hash dedup), and pushes to the Hub on demand
(`--push --repo-id you/toolsmith-traces`, reads `HF_TOKEN` from the env, never
hardcoded). `tools` is exported as a JSON-encoded string column (Arrow cannot unify
the conflicting parameter-schema types across rows); decode with `json.loads`.

## Wired now (build_dataset flags)

| Flag | HF id | License | What it adds |
|---|---|---|---|
| `--xlam` (+`--xlam-limit`) | `Salesforce/xlam-function-calling-60k` | CC-BY-4.0 (gated, needs `HF_TOKEN`) | clean single/parallel call targets, 3.6k APIs. Known issue: models overfit to xLAM naming conventions; keep it one voice among several |
| `--toolace N` | `Team-ACE/ToolACE` | Apache-2.0 | 11.3k multi-turn tool dialogues over a 26.5k-API pool; best license/quality ratio for API-schema diversity on top of xLAM |
| `--glaive N` | `glaiveai/glaive-function-calling-v2` | Apache-2.0 | 113k multi-turn dialogues, aged 2023 synthetic with documented schema drift; our normalizer parses/filters hard (rows that fail parse are dropped), so take a sliver, not the bulk |
| `--squad-neg N` | `rajpurkar/squad_v2` (unanswerable) | CC-BY-SA-4.0 | unanswerable questions -> no-tool ABSTENTION rows |
| `--dolly N` | `databricks/databricks-dolly-15k` | CC-BY-SA-3.0 | plain no-tool answers |

`--squad-neg` + `--dolly` counteract over-calling: they teach that not every turn
needs a tool. Example build:

```bash
python -m toolsmith.build_dataset --xlam --toolace 5000 --glaive 5000 --squad-neg 1000 --dolly 1000
```

## Planned mixes (next, in priority order)

| HF id | Size | License | Why |
|---|---|---|---|
| **`Agent-Ark/Toucan-1.5M`** | 1.65M trajectories, 495 real MCP servers, 2k+ tools | **Apache-2.0** | the 2025 de-facto large agentic set: real tool EXECUTIONS (not simulated), multi-turn/parallel calls, deliberate error-handling, an irrelevance subset. Plan: filter to our tool families (search/fetch/code/filesystem MCPs), take the irrelevance + multi-turn subsets, dedupe against eval; a 30-80k curated slice adds the real-execution multi-turn diversity our small SFT set lacks |
| **`nvidia/When2Call` train + preference** | ~15k SFT + preference pairs | CC-BY-4.0 | purpose-built call/clarify/refuse decisions; the preference split drops into GRPO/DPO with zero re-labeling. Pair with an in-house R-Tuning pass so the refusal boundary matches THIS model's knowledge |
| `NousResearch/hermes-function-calling-v1` | ~11.5k | Apache-2.0 | format diversity (JSON-schema outputs); includes the cleaned glaive-5k slice |

## Excluded / superseded (license or quality)

- **`Salesforce/APIGen-MT-5k`: EXCLUDED.** CC-BY-NC-4.0 + OpenAI-competition
  clause; excellent quality (the data behind xLAM-2) but the license blocks a
  permissively-licensed model release. Fine to study, not to train on.
- **ToolMind** (`Nanbeige/ToolMind`, ~360k): reasoning-enhanced multi-turn, but it
  literally aggregates xLAM/glaive/ToolACE/When2Call/APIGen-MT, so it overlaps our
  mixes (and inherits the APIGen-MT license question). Dedupe-heavy; skip unless a
  clean subset is carved out.
- ToolBench/ToolLLM (stale RapidAPIs), AgentInstruct (1.9k, superseded by Toucan),
  AgentBank (breadth over quality): skip.
- Nemotron agentic sets (`nvidia/Nemotron-SFT-Agentic-v2` etc.): scale option if
  ever needed; Toucan dominates on realism per token for our tool families.

License watch-outs: everything wired or planned above is Apache-2.0 / MIT /
CC-BY-4.0 except the CC-BY-SA sources (squad_v2, dolly; share-alike propagates to
dataset redistribution, not the model, under current common practice - note it in
the datasheet).

## Gold-answer QA seeds (for gen_qa_traces)

| Source | Train split | HF id | License | Verdict |
|---|---|---|---|---|
| HotpotQA (`--qa-source hotpot`) | 90k | `hotpotqa/hotpot_qa` | CC-BY-SA-4.0 | in use (current gold-gen); most famous/contaminated, eval stays on validation |
| 2WikiMultihopQA (`--qa-source 2wiki`) | 167k | `xanhho/2WikiMultihopQA` | Apache-2.0 | best next seed source: explicit evidence chains let the verifier check the PATH, not just the answer |
| MuSiQue-ans (`--qa-source musique`) | 19.9k | `dgslibisey/MuSiQue` | CC-BY-4.0 | hard 2-4-hop compositional seeds for the GRPO stage |
| NQ-open | 87.9k | `google-research-datasets/nq_open` | CC-BY-SA-3.0 | single-hop seeds at the 0.8B's actual capability tier (also the `--nq` eval source; seed from train only) |
| TriviaQA | 87k | `mandarjoshi/trivia_qa` | research-standard | easier single-hop tier |
| local (`--qa-source local`) | - | `configs/qa_eval.jsonl` | ours | smoke-scale seeds |

## Eval-only (scoreboards and lift sets; do NOT train on)

- `google/simpleqa-verified` (1k, MIT) - **planned headline retrieval-lift set**
- `akariasai/PopQA` (14k, MIT) - popularity-stratified lift curve (no train split; keep clean)
- BFCL V4 (Apache-2.0) - function-call scoreboard incl. the `web_search` category
- `nvidia/When2Call` eval split (CC-BY-4.0) - abstention MCQs
- `chiayewken/bamboogle`, `google/frames-benchmark`, FreshQA - OOD / RAG-stack probes
- tau2-bench, MCPMark - frontier agent benchmarks (run tau2 once for the comparability table)
- RULER / needle - long-context retrieval

Full feasibility and license table: [`RESEARCH_BENCHMARKS.md`](RESEARCH_BENCHMARKS.md).

## Wiring

`build_dataset.py` has normalizers for xLAM, ToolACE, glaive, squad-neg, and dolly.
To add one: write a `normalize_<name>()` that emits our schema
`{messages, tools, source}` and call it in `run()`. Datasets already in OpenAI
`messages` format (Hermes, Toucan) need only light remapping; xLAM-style
(query/tools/answers) need the call-target conversion shown for xLAM.

**Priority for a small retrieval-first model:** the abstention axis (squad-neg +
dolly now, When2Call train next) plus ToolACE schema diversity give the highest
signal-per-token on top of xLAM; the Toucan slice adds real-execution multi-turn
scale. Blend these with our multi-teacher (GLM + Grok) traces on YOUR tool
distribution - the in-distribution traces are what make it generalize to your
actual tools.
