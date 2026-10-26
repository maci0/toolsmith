# Benchmark + dataset landscape for a tiny tool-caller / retrieval-first agent

Survey date: 2026-07-08. Scope: what to evaluate and what to train
Qwen3.5-0.8B ("toolsmith") on, given the north-star metric
`retrieval_lift = acc(tool-augmented) - acc(closed-book)` and the measured fact
that the 0.8B is capacity-floored on HotpotQA-style multi-hop (F1 ~0 base and
tuned). Everything below was checked against current (2025-2026) sources; URLs
inline. Feasibility verdicts are honest, not aspirational.

Already in-house: own tool-eval (`bench_ab`/`eval_endpoint`), BFCL AST
(`eval_bfcl`), HumanEval, HotpotQA-based retrieval-lift, long-context needle.
Training data: xlam-function-calling-60k, GLM-5.2 + Grok teacher traces,
HotpotQA gold-verified traces.

---

## 1. Function / tool-calling benchmarks (2025-2026 state)

The field consolidated around three tiers: **BFCL** (single/multi-turn schema
correctness, the universal scoreboard), **tau2-bench** (user-in-the-loop
policy-following agents), and **MCP-era live benchmarks** (MCP-Universe,
MCPMark). Older suites (API-Bank, Tool-Alpaca, Seal-Tools, NexusRaven) survive
mainly as the "generalization panel" in small-model papers (Hammer popularized
that panel: https://arxiv.org/abs/2410.04587).

| Benchmark | Measures | Size | 0.8B-feasible | How to run | License | Verdict |
|---|---|---|---|---|---|---|
| **BFCL v3 (within V4 suite)** | single/parallel/multiple FC via AST, live user-contributed, relevance detection, multi-turn state | ~4.7k entries total; multi-turn 800 | Yes. xLAM-2-1b scores ~54 overall, Qwen3-1.7B ~55, so a 0.8B lands ~35-50: low but on-scale | `bfcl` pip pkg, github.com/ShishirPatil/gorilla (`berkeley-function-call-leaderboard`); serve via vLLM OpenAI endpoint | Apache-2.0 | KEEP (already have). Report overall + multi-turn + irrelevance separately. https://gorilla.cs.berkeley.edu/leaderboard.html |
| **BFCL v4 Agentic: Web Search** | multi-hop (2-4 hop) QA answered ONLY via `duckduckgo_search` + `fetch_url_content` tools, with injected failures (503s, missing snippets); exact-match on final answer | 200 entries (100 base + 100 perturbed) | Partially. 2-hop items reachable; the blog itself confirms accuracy collapses with search disabled, which is literally our retrieval-lift construct | Same BFCL harness, category `web_search`; needs live network | Apache-2.0 | **ADD. Highest-priority external benchmark: an external, third-party retrieval-lift measurement.** https://gorilla.cs.berkeley.edu/blogs/15_bfcl_v4_web_search.html |
| **BFCL v4 Agentic: Memory** | tool-based read/write memory over long dialogs | 465 entries | Marginal (long-horizon) | Same harness | Apache-2.0 | Optional later, pairs with the 1M-context claim. https://gorilla.cs.berkeley.edu/blogs/16_bfcl_v4_memory.html |
| **tau-bench / tau2-bench** | multi-turn agent + simulated user, policy compliance, DB-state correctness, pass^k reliability; airline/retail/telecom | ~50-115 tasks per domain | No as headline. Requires an LLM user-simulator (cost) and frontier models sit <50-80%; sub-2B models score near floor. xLAM-2-3b is roughly the smallest model with non-trivial numbers | github.com/sierra-research/tau2-bench (leaderboard: taubench.com) | MIT | Run once for the release table (peers report it), do not optimize against it. https://github.com/sierra-research/tau2-bench |
| **ACEBench** | atomic API calls, ambiguous instructions ("special": when input is broken), multi-turn agent tasks; EN+ZH | ~2k cases (normal/special/agent splits) | Normal + special: yes. Agent split: marginal | github ACEBench (paper https://www.emergentmind.com/topics/acebench); HF mirror `oliveirabruno01/acebench` | check repo (research) | Useful second opinion, esp. the "special" (robustness/no-call) split, which matches our hallucination metrics. Not must-have |
| **ToolSandbox** (Apple) | stateful conversational tool use (device state, implicit deps), on-policy with user simulator | ~1.9k scenarios | No (user simulator + frontier-gap design) | github.com/apple/ToolSandbox | Apple research license | SKIP for now. https://arxiv.org/abs/2408.04682 |
| **Seal-Tools** | large-scale tool selection/filling incl. nested + multi-tool; JSON output metrics | 4,076 APIs, ~14k instances (dedicated test) | Yes (format-level, like BFCL AST) | github.com/fairyshine/Seal-Tools | research | Only as part of the Hammer-style generalization panel. https://arxiv.org/abs/2405.08355 |
| **API-Bank** | L1 call / L2 retrieve+call / L3 plan, annotated dialogues | 314 dialogues, 753 calls | Yes | github.com/AlibabaResearch/DAMO-ConvAI (api-bank) | MIT | Legacy but still cited by every small-model release; cheap to add to the panel. https://arxiv.org/abs/2304.08244 |
| **StableToolBench** | ToolBench (RapidAPI) tasks with virtualized/cached API server for stability | ~16k solvable queries subsets | Marginal (ReAct loops, long) | github.com/THUNLP-MT/StableToolBench | Apache-2.0 | SKIP: superseded in practice by MCP-era benchmarks; keep off the table |
| **NexusRaven eval / "NexusBench"** | zero-shot function calling on 65 APIs | 318 examples | Yes | github.com/nexusflowai/NexusRaven | research | Panel filler only; largely dormant since 2024 |
| **ToolHop** | multi-hop TOOL use: chained tool calls with verifiable final answers, locally executable tools | 995 queries / 3,912 tools | Marginal: GPT-4o gets 49%, so 0.8B will floor on deep chains; 2-hop slice usable | HF `bytedance-research/ToolHop` | research (ByteDance) | Interesting diagnostic for "retrieval STRATEGY" once GRPO lands; measure 2-hop slice only. https://arxiv.org/abs/2501.02506 |
| **When2Call** (NVIDIA) | when NOT to call: call vs clarify vs refuse vs can't-comply, multiple-choice format | ~3.5k eval MCQs (+ train) | **Yes, ideal**: MCQ scoring, no agent loop | github.com/NVIDIA/When2Call + HF `nvidia/When2Call` | CC-BY-4.0 (commercial OK) | **ADD. Direct external validation of our 0-hallucination / 0-false-call claims.** https://huggingface.co/datasets/nvidia/When2Call |
| **MCP-Universe** (Salesforce) | real MCP servers, 6 domains, execution-based | 231 tasks | No (GPT-5-High: 44%) | github.com/SalesforceAIResearch/MCP-Universe | Apache-2.0 | Aspirational only; mention, don't run. https://arxiv.org/abs/2508.14704 |
| **MCPMark** | stress-test CRUD workflows on real MCP services | 127 tasks | No (frontier <55%) | github.com/eval-sys/mcpmark | Apache-2.0 | Already on STATUS wishlist; treat as stretch goal, not eval table |

Takeaway: the 2026-standard scoreboard for a tool-caller is **BFCL V4** (which
contains v3 categories); everything else is either a robustness panel
(API-Bank, Seal-Tools, Tool-Alpaca, NexusRaven, When2Call) or an agentic
frontier benchmark (tau2, MCP-Universe/MCPMark) that a 0.8B cannot
meaningfully climb.

**JobBench (`github.com/Job-Bench/job-bench-eval`, HF `JobBench/job-bench`) - OUT
OF SCOPE, evaluated 2026-07-14.** Not a tool-calling benchmark despite the name:
it is an *agentic-CLI* benchmark for frontier coding agents (Claude Code, Codex
CLI, OpenCode). 65 full + 63 easy tasks across 35 white-collar professions; the
agent works inside a task folder, discovers materials, and must emit real
deliverables (xlsx/docx/pdf/ipynb) that an LLM judge (grok-4-1-fast on xAI,
~$2/pass) scores against weighted rubrics (`RUBRICS.json`), reporting `pass_rate`
+ `total_score/max_score`. SKIP for this project: (1) our deliverable is a 0.8B
retrieval QA loop that emits tool-call XML, not a file-manipulating coding agent
that generates documents; (2) running it would require serving the model behind an
OpenCode provider + an xAI judge key, and the outcome is predetermined ~0
(professional multi-file reconciliation defeats GPT-5-class agents); (3) it is
orthogonal to the thesis (tiny model = retrieval SKILL, not autonomous
professional agency). Belongs in the same "aspirational, do not run" bucket as
MCP-Universe/GAIA.

---

## 2. Agentic search / retrieval QA benchmarks

Ordered by difficulty. The key insight from 2025-2026 small-model work
(Jan-nano https://arxiv.org/abs/2506.22760, Lucy
https://arxiv.org/abs/2508.00360, Search-R1 https://arxiv.org/abs/2503.09516):
**SimpleQA-with-search and single-hop open QA (NQ/TriviaQA/PopQA) are exactly
the difficulty band where sub-2B models show huge retrieval lift**, while
BrowseComp/GAIA/AssistantBench are frontier-only.

| Benchmark | Measures | Size | 0.8B-feasible | How to run | License | Verdict |
|---|---|---|---|---|---|---|
| **SimpleQA / SimpleQA Verified** | short-form factuality, single-hop, long-tail; designed so models FAIL closed-book | 4,326 (orig, `basicv8vc/SimpleQA` mirror) / 1,000 (Verified, `google/simpleqa-verified`) | **Yes, the sweet spot.** Closed-book a 0.8B scores ~1-3%; with search tools Lucy-1.7B hits 78.3% and Jan-nano-4B ~80% using an MCP search stack. Lift can be 40-70 points | Grader prompt from openai simple-evals (or the Verified autograder); run twice: no tools vs web_search+fetch | MIT (both) | **ADD as the headline retrieval-lift number.** Directly comparable to Menlo's published small-model line. https://huggingface.co/datasets/google/simpleqa-verified |
| **FreshQA** | fast-changing world knowledge + false premises; refreshed weekly (latest update 2026-04) | ~600 questions | Yes with tools; closed-book is ~0 by construction on fast-changing slice | github.com/freshllms/freshqa (FreshEval relaxed autograder needs an LLM judge) | Apache-2.0 | Strong secondary lift metric (freshness-lift); slight ops cost (judge + refresh). https://github.com/freshllms/freshqa |
| **NQ-open** | single-hop open QA, real user queries, EM/F1 | 3,610 dev (87,925 train) | **Yes.** Search-R1 Qwen2.5-3B: 34.1 EM with retrieval; a 0.8B with good tools should reach 15-30 EM vs <5 closed-book | HF `google-research-datasets/nq_open`; our bench_ab qa-file format | CC-BY-SA-3.0 | **ADD to internal lift set (replace HotpotQA as PRIMARY).** Train split usable as trace seeds after decontamination |
| **TriviaQA (unfiltered/rc)** | single-hop trivia, EM/F1; models memorize more of it (closed-book higher) | 11k+ validation | Yes; good "easy" anchor. Search-R1 3B: 54.5 with retrieval | HF `mandarjoshi/trivia_qa` | Apache-2.0 (code); questions crawled, research-standard | Good secondary; higher closed-book baseline makes lift smaller: report but don't lead with it |
| **PopQA** | long-tail entity QA graded by entity popularity; built to show where retrieval beats parametric memory (Mallen et al.) | 14k | **Yes, thesis-perfect**: literature explicitly shows small models + retrieval match much bigger models here | HF `akariasai/PopQA` | MIT | **ADD. The popularity-stratified lift curve is a publishable figure for the retrieval-first thesis.** https://arxiv.org/abs/2212.10511 |
| **HotpotQA** | 2-hop Wiki QA | 7,405 dev (fullwiki) | Measured: F1 ~0 at 0.8B end-to-end | in-house already | CC-BY-SA-4.0 | DEMOTE to secondary/diagnostic; keep for trend line after GRPO |
| **2WikiMultihopQA** | 2-hop with explicit evidence chains, more templated (easier) than HotpotQA | 167k train / 12.5k dev | Marginal; slightly easier than HotpotQA, still multi-hop | HF `framolfese/2WikiMultihopQA` (or `xanhho/2WikiMultihopQA`) | Apache-2.0 | Use TRAIN as gold-verified trace seeds; eval only as diagnostic |
| **MuSiQue (ans)** | 2-4 hop compositional, hardest of the family | 19.9k train / 2.4k dev | No (harder than HotpotQA) | github.com/stonybrooknlp/musique; HF `dgslibisey/MuSiQue` | CC-BY-4.0 | Seed source for hard traces only; do not put in eval table yet |
| **Bamboogle** | 125 hand-written 2-hop questions search engines fail on | 125, test-only | Marginal | HF `chiayewken/bamboogle` | research | Cheap OOD probe (Search-R1 reports it); no train split |
| **FRAMES** (Google) | 824 multi-hop (2-15 wiki articles) RAG questions: factuality + retrieval + reasoning | 824, test-only | No as end-to-end (multi-constraint reasoning); usable as RAG-stack diagnostic with oracle docs | HF `google/frames-benchmark` | Apache-2.0 | Not for the 0.8B eval table; good for benchmarking OUR rag.py stack independent of the model. https://huggingface.co/datasets/google/frames-benchmark |
| **BrowseComp** (OpenAI) | adversarially hard web-hunting; GPT-4o with browsing: 1.9% | 1,266 | No, categorically | github openai/simple-evals | MIT | SKIP. https://openai.com/index/browsecomp/ |
| **GAIA** | general assistant tasks, tools + multimodality | 466 | No (frontier benchmark) | HF `gaia-benchmark/GAIA` (gated) | research | SKIP |
| **AssistantBench** | realistic time-consuming open-web tasks; SOTA <25 pts | 214 (33 val / 181 test) | No | HF `AssistantBench/AssistantBench` | research | SKIP. https://assistantbench.github.io/ |
| **Mind2Web / WebArena / WebVoyager** | GUI/browser action grounding | n/a | No, and out of scope (we are API-tool, not GUI) | n/a | mixed | SKIP: different modality |

---

## 3. Hallucination / abstention benchmarks

| Benchmark | Measures | Size | 0.8B-feasible | How to run | License | Verdict |
|---|---|---|---|---|---|---|
| **AbstentionBench** (Meta, NeurIPS 2025) | abstention across 20 datasets, 6 scenarios (unanswerable, underspecified, false premise, stale, subjective); finding: reasoning-tuning HURTS abstention by ~24% | 20 sub-datasets; sampled config ~few k | Yes (QA-style; judge is an LLM but recipes ship with repo) | github.com/facebookresearch/AbstentionBench + HF `facebook/AbstentionBench` | CC-BY-NC-4.0 | **ADD (subset).** Directly measures the abstain-when-tools-can't-help behavior our GRPO reward targets. NC license fine for eval. https://arxiv.org/abs/2506.09038 |
| **When2Call** | tool-specific abstention (call vs clarify vs refuse) | ~3.5k MCQ | Yes, trivially | HF `nvidia/When2Call` | CC-BY-4.0 | ADD (also a training set; see below) |
| **SimpleQA closed-book (attempted vs correct)** | calibration: correct / incorrect / not-attempted taxonomy | 1k-4.3k | Yes | simple-evals grader | MIT | Free by-product of the SimpleQA lift run: report not-attempted rate closed-book |

---

## 4. Training datasets to reuse (verified 2026)

### Tool-calling SFT

| Dataset | HF id | Size | License | Notes / known issues |
|---|---|---|---|---|
| **xlam-function-calling-60k** (have) | `Salesforce/xlam-function-calling-60k` | 60k single-turn | CC-BY-4.0 | Still the standard base layer. Known issue: models overfit to xLAM naming conventions; Hammer's function-masking paper exists precisely to counter this (https://arxiv.org/abs/2410.04587). Keep, but mask/perturb function names |
| **ToolACE** | `Team-ACE/ToolACE` | 11.3k conversations, 26.5k API pool | **Apache-2.0** | High API diversity, dual-layer verified; powered ToolACE-8B to GPT-4-level BFCL. Best license/quality ratio of the classic sets. https://huggingface.co/datasets/Team-ACE/ToolACE |
| **APIGen-MT-5k** | `Salesforce/APIGen-MT-5k` | 5k multi-turn trajectories | CC-BY-NC-4.0, gated, OpenAI-competition clause | The data behind xLAM-2's tau-bench wins. Quality is excellent but the license blocks a permissively-licensed model release; use only if the final model stays research-only |
| **glaive-function-calling-v2** | `glaiveai/glaive-function-calling-v2` | 113k | Apache-2.0 | Aged (2023 synthetic). Documented issues: ground-truth tools missing from the tool set, param name/type inconsistencies; every serious adopter filters it hard (Hermes kept a cleaned 5k slice). Low marginal value on top of xLAM+ToolACE; skip or take a filtered sliver |
| **Hermes function-calling v1** | `NousResearch/hermes-function-calling-v1` | ~11.5k (FC + structured output) | Apache-2.0 | Clean, includes the cleaned glaive-5k; useful for format diversity (JSON-schema outputs) |
| **Toucan-1.5M** (IBM+UW, Oct 2025) | `Agent-Ark/Toucan-1.5M` | 1.65M trajectories, 495 real MCP servers, 2k+ tools | **Apache-2.0** | The new de-facto large agentic set: real tool EXECUTIONS (not simulated), multi-turn/parallel calls, deliberate error-handling examples, irrelevance subset. Generated by Qwen3-32B / Kimi-K2 / GPT-OSS-120B. Fine-tunes beat larger closed models on BFCL v3. This is the biggest thing we'd have missed. https://arxiv.org/abs/2510.01179 |
| **ToolMind** (Nanbeige, Nov 2025) | `Nanbeige/ToolMind` | ~360k (160k synth + 200k augmented from xLAM/glaive/ToolACE/When2Call/APIGen-MT/tau) | check card (research) | Reasoning-enhanced multi-turn with turn-level filtering, self-correction traces. Overlaps our existing sets (it literally contains them); dedupe before mixing. https://arxiv.org/abs/2511.15718 |

### Abstention / no-tool

| Dataset | HF id | Size | License | Notes |
|---|---|---|---|---|
| **When2Call train + preference** | `nvidia/When2Call` | ~15k SFT + preference pairs | CC-BY-4.0 | Purpose-built for call/clarify/refuse decisions; has a DPO-ready preference split that plugs into our GRPO abstention reward. Best single pickup for the abstention axis |
| R-Tuning-style self-generated | build in-house | n/a | n/a | Standard recipe (https://arxiv.org/abs/2311.09677): probe the 0.8B's own knowledge boundary, relabel uncertain answers as "retrieve or abstain". Fits our pipeline better than any fixed dataset because the boundary is model-specific |

### Multi-hop QA with gold answers (verified trace-gen seeds)

| Dataset | Train split | HF id | License | Seed verdict |
|---|---|---|---|---|
| HotpotQA (have) | 90k train | `hotpotqa/hotpot_qa` | CC-BY-SA-4.0 | Keep, but it is the most contaminated/famous; decontaminate eval |
| **2WikiMultihopQA** | 167k train | `framolfese/2WikiMultihopQA` | Apache-2.0 | **Best next seed source**: explicit evidence chains let the verifier check the PATH, not just the answer |
| **MuSiQue-ans** | 19.9k train | `dgslibisey/MuSiQue` (github stonybrooknlp/musique) | CC-BY-4.0 | Hard compositional seeds for the GRPO stage; composed from single hops so partially decomposable for curriculum |
| Bamboogle | none (125 test) | `chiayewken/bamboogle` | research | Eval-only OOD probe, never train |
| FRAMES | none (824 test) | `google/frames-benchmark` | Apache-2.0 | Eval-only |
| FreshQA | none (refreshed test) | github freshllms/freshqa | Apache-2.0 | Eval-only (answers rot by design) |
| NQ-open | 87.9k train | `google-research-datasets/nq_open` | CC-BY-SA-3.0 | **Single-hop seeds at the 0.8B's actual capability level; use for retrieval-lift-targeted traces** |
| TriviaQA | 87k train | `mandarjoshi/trivia_qa` | research-standard | Same role, easier tier |
| PopQA | none (14k test) | `akariasai/PopQA` | MIT | Eval-only (keep clean for the popularity-lift figure) |

### Agentic trajectories (legacy, for completeness)

- **AgentInstruct** (`THUDM/AgentInstruct`, 1,866 trajectories, research
  license): historic, small, superseded by Toucan.
- **ToolBench/ToolLLM** (RapidAPI): stale APIs, known quality problems;
  superseded by StableToolBench for eval and Toucan for training. Skip.
- **AgentBank** (~50k trajectories, https://arxiv.org/abs/2410.07706):
  breadth over quality; Toucan dominates it for tool use. Skip.
- Teacher traces (ours) remain the differentiator: nobody ships
  sandboxed-real-execution traces with gold-verified retrieval strategy at
  this scale for a 0.8B target.

---

## 5. What peer small tool-callers report (the comparability table)

Current sub-3B specialist releases and their published eval surface:

| Model | Base | Evals reported | Training data |
|---|---|---|---|
| xLAM-2-1b/3b-fc-r (Salesforce, 2025) | Qwen2.5 | BFCL v3 (overall + multi-turn), tau-bench (retail/airline) | APIGen-MT (https://apigen-mt.github.io/) |
| Hammer2.1-0.5b/1.5b/3b (MadeAgents) | Qwen2.5-Coder | BFCL, plus generalization panel: API-Bank, Tool-Alpaca, NexusRaven, Seal-Tools | xLAM-60k + irrelevance augmentation + function masking (https://github.com/MadeAgents/Hammer) |
| Arch-Function-1.5B/3B (Katanemo) | Qwen2.5 | BFCL | undisclosed synthetic (https://huggingface.co/katanemo/Arch-Function-3B) |
| watt-tool-8B (watt-ai) | Llama-3.1 | BFCL | undisclosed (based on xLAM-style data) |
| ToolACE-8B (Huawei/Team-ACE) | Llama-3.1 | BFCL, API-Bank | ToolACE (https://huggingface.co/Team-ACE/ToolACE-8B) |
| **Jan-nano-4B / Lucy-1.7B (Menlo, 2025)** | Qwen3 | **SimpleQA with MCP search stack** (Jan-nano ~80.7, Lucy 78.3 vs DeepSeek-V3-class closed-book) | RLVR on search behavior (https://arxiv.org/abs/2508.00360) |
| Search-R1-3B (UIUC, 2025) | Qwen2.5-3B | NQ 34.1 / TriviaQA 54.5 / HotpotQA 32.4 EM with retrieval, + PopQA, 2Wiki, MuSiQue, Bamboogle | RL with search engine (https://arxiv.org/abs/2503.09516) |

Reference points for a 0.8B on BFCL v3-overall (from the TinyLLM edge survey,
https://arxiv.org/abs/2511.22138): Qwen3-1.7B 55.5, xLAM-2-1b 54.0,
xLAM-2-3b 65.7, Qwen3-4B 62.0. A tuned 0.8B in the 45-55 band would be a
credible headline next to these.

**Implied standard eval table for our release** (so reviewers can compare):

1. BFCL V4: overall, multi-turn, irrelevance, web_search (base vs tuned)
2. When2Call accuracy (call / clarify / refuse breakdown)
3. SimpleQA-Verified: closed-book vs tool-augmented (+ not-attempted rate) = retrieval_lift
4. NQ-open + PopQA EM: closed-book vs tool-augmented (Search-R1-comparable)
5. tau2-bench (one run, expectation-managed footnote)
6. HumanEval pass@1 (no-regression check, already in-house)

---

## 6. Recommendations (prioritized)

### The core insight

Our HotpotQA-based lift metric asks the 0.8B to do the ONE thing it
structurally cannot do yet (multi-hop composition). The 2025-2026 small-model
literature (Lucy, Jan-nano, Search-R1, PopQA line of work) shows the honest
and still impressive story lives one difficulty tier down: **single-hop
long-tail factuality, where closed-book 0.8B is near zero and tool-augmented
can be dramatic.** Move the north-star measurement there; keep multi-hop as
the growth diagnostic.

### Top 3 benchmarks to add

1. **SimpleQA-Verified retrieval-lift** (`google/simpleqa-verified`, 1k, MIT).
   Run closed-book vs web_search+fetch through bench_ab. This becomes the
   headline number, directly comparable to Lucy-1.7B (78.3) and Jan-nano-4B
   (~80) which use the same benchmark-with-search methodology. Expected shape:
   ~1-3% closed-book, 30-60% with tools at 0.8B; a 30-50 point lift is a
   strong, honest result. Add PopQA (`akariasai/PopQA`, MIT) in the same
   harness for the popularity-stratified lift curve (the single best figure
   for the "don't store knowledge in weights" thesis).
2. **BFCL V4 web_search category** (200 entries, Apache-2.0, same harness we
   already run for AST). It is an external, adversarially maintained,
   multi-hop, failure-injected version of exactly our thesis; even a modest
   score with a large closed-book-vs-tools delta is publishable. Costs almost
   nothing since eval_bfcl already exists.
3. **When2Call eval** (`nvidia/When2Call`, CC-BY-4.0, MCQ so trivially
   cheap). Externally validates the 0-hallucination / 0-false-call result and
   gives the abstention axis a standard number. Complement with a sampled
   AbstentionBench subset (CC-BY-NC, eval-only) once GRPO abstention rewards
   land.

Explicitly not recommended as headline evals: BrowseComp, GAIA,
AssistantBench, MCP-Universe/MCPMark (frontier-only floors at 0.8B),
ToolSandbox and full tau2-bench (user-simulator cost; run tau2 once for the
comparability table only), WebArena-family (GUI, wrong modality).

### Top 3 datasets to mix

1. **`Agent-Ark/Toucan-1.5M`** (Apache-2.0). Filter to the tool families we
   care about (search/fetch/code/filesystem MCPs), take the irrelevance and
   multi-turn subsets, dedupe against eval. Even a 30-80k curated slice adds
   real-execution multi-turn diversity our 657-example SFT set lacks, and it
   is the single largest 2025 development we were not using.
2. **`nvidia/When2Call` train + preference splits** (CC-BY-4.0). Direct fuel
   for the abstention/no-tool axis; the preference pairs drop into GRPO/DPO
   with zero re-labeling. Pair with an in-house R-Tuning pass so the refusal
   boundary matches THIS model's knowledge.
3. **`Team-ACE/ToolACE`** (Apache-2.0, 11.3k) for API-schema diversity on top
   of xLAM-60k, plus **`framolfese/2WikiMultihopQA` train** (Apache-2.0) and
   **`dgslibisey/MuSiQue` train** (CC-BY-4.0) as the next gold-verified
   trace-gen seeds after HotpotQA: 2Wiki's explicit evidence chains let
   gen_qa_traces verify the retrieval PATH, and NQ-open train
   (`google-research-datasets/nq_open`) supplies single-hop seeds at the
   model's actual capability tier.

License watch-outs: APIGen-MT-5k (CC-BY-NC + OpenAI clause) and xLAM model
weights (CC-BY-NC) are fine to study, not fine to train a permissively
released model on. Everything recommended above is Apache-2.0 / MIT /
CC-BY-4.0 except AbstentionBench (eval-only use, so NC is acceptable) and
CC-BY-SA sources (share-alike propagates to the DATASET redistribution, not
the model, under current common practice; note it in the datasheet).

### Suggested eval-table wiring (minimal work)

- bench_ab `--qa-file`: generate qa_retrieval.jsonl v2 from SimpleQA-Verified
  + PopQA + NQ-open dev samples (single-hop primary), keep a HotpotQA/2Wiki
  slice as the multi-hop diagnostic section.
- eval_bfcl: bump harness to BFCL V4 checkout, enable `web_search` category
  (needs outbound network from the eval box).
- New tiny eval_when2call.py: MCQ scoring, ~50 lines, reuses vLLM endpoint.

---

Sources are linked inline throughout. Key ones: BFCL V4
(https://gorilla.cs.berkeley.edu/leaderboard.html,
https://gorilla.cs.berkeley.edu/blogs/15_bfcl_v4_web_search.html), tau2-bench
(https://github.com/sierra-research/tau2-bench), Toucan
(https://arxiv.org/abs/2510.01179), When2Call
(https://huggingface.co/datasets/nvidia/When2Call), AbstentionBench
(https://arxiv.org/abs/2506.09038), SimpleQA-Verified
(https://huggingface.co/datasets/google/simpleqa-verified), FreshQA
(https://github.com/freshllms/freshqa), FRAMES
(https://huggingface.co/datasets/google/frames-benchmark), Lucy
(https://arxiv.org/abs/2508.00360), Jan-nano
(https://arxiv.org/abs/2506.22760), Search-R1
(https://arxiv.org/abs/2503.09516), Hammer
(https://arxiv.org/abs/2410.04587), ToolHop
(https://arxiv.org/abs/2501.02506), MCP-Universe
(https://arxiv.org/abs/2508.14704), ToolMind
(https://arxiv.org/abs/2511.15718), PopQA/when-not-to-trust-LMs
(https://arxiv.org/abs/2212.10511), TinyLLM sub-3B survey
(https://arxiv.org/abs/2511.22138).
