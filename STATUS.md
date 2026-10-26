# toolsmith - live training status

## Findings (bottom line first, 2026-07-08)

The retrieval-first **thesis is proven, by the BASE model**: `Qwen3.5-0.8B` goes
from 0.000 closed-book to **0.533** with real web tools on SimpleQA-Verified
(n=30, curated), a **+0.533 retrieval-lift** and a novel sub-1B number (no
published sub-1B SimpleQA-with-search score exists). The **262K native context is
real** (perfect needle recall to 262K; 1M/2M needs continued-pretrain, not a
config flag). **SFT is not the lever**: the 939-data adapter wins static
tool-format on the original split (+0.143 name_acc, 0 hallucination / 0 false
calls) but **regresses** end-to-end retrieval (SimpleQA lift 0.367 < base 0.533),
changes nothing on When2Call (0.24 acc / 0.41 over-call, both), and every
gold-merged SFT retrain collapsed (-0.56 / -0.63 / -0.68, over-calling) - so
imitation SFT on this data is a confirmed dead end. The **next lever is
outcome-RL with live tools** (multi-turn GRPO with F1/cover reward, needs live
Docker rollouts on the training box) **or a stronger base with an adapted
harness** (gemma is inconclusive today only because our loop parses one tool
format). The shippable asset is the base + the tool/retrieval/262K harness; do
not overclaim the tuned adapter. Full table:
[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

TL;DR (2026-07-08): the SFT baseline made the 0.8B a **better tool-caller**
(+0.143 name_acc/arg_valid, 0 hallucination, 0 false calls) but did **not** move
end-to-end **retrieval-lift** (capacity-floored on multi-hop). GRPO round 1 from
the RAW base underperformed SFT (tool_score 1.04 vs 1.2), confirming the order:
SFT-on-gold first, GRPO on top. Active sequence: gold-verified dataset (in
generation) -> merged retrain with reasoning-weight -> GRPO -> the
SimpleQA-Verified / PopQA / BFCL-V4 / When2Call eval table
([`docs/RESEARCH_BENCHMARKS.md`](docs/RESEARCH_BENCHMARKS.md)). Cached-KD run in
progress (`outputs/kd2`). System overview:
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

Goal: make Qwen3.5-0.8B the best-possible small model at tool calling + knowledge
retrieval (little baked-in knowledge, retrieval-first, 2M context, sandboxed tools).

## Compute
- **Local** (this box): AMD RX 7900 XTX 24GB, ROCm 7.2. Dev + trace-gen.
- **Remote spark1** (192.168.0.211): NVIDIA GB10 (Grace-Blackwell, aarch64, ~128GB
  unified). Training HERE. SSH key: ~/.config/NVIDIA/Sync/config/nvsync.key (alias `spark1`).
- **Stack**: clean `nvidia/cuda:13.0.1` base + `uv venv` (py3.12) + **torch 2.12.1+cu130**
  + **unsloth** (loads on GB10). NOT the prebuilt pytorch container (it fought us).
- **unsloth gotcha**: `uv pip install unsloth` clobbers cu130 torch with a CPU wheel;
  MUST `uv pip install --reinstall torch torchvision --index cu130` AFTER. Baked into
  scripts/spark_run_unsloth.sh.
- Screen on spark1: **`toolsmith`** (attach: `ssh spark1 -t screen -r toolsmith`).
- Rule: uv only, never pip/--break-system-packages (even in containers).

## Data (real, generated from GLM-5.2 + Grok teachers, sandboxed tools)
- Early v1 generation: 158 raw traces -> 141 valid (94% yield), balanced GLM/Grok;
  split 140 train / 12 val / 6 test (data/processed/). Superseded (see next line).
- NOTE: the shipped **1.31-baseline adapter** in Results was NOT trained on this early
  split. It used the later 657-example SFT set (28-example test); the trace pipeline was
  regenerated after the trace-quality fixes below (RAG/sandbox/code_exec). The 158-raw
  numbers here are the FIRST generation, kept for history. See "Trace quality" and
  "Results so far" for the current dataset the reported metrics come from.
- Tool usage in traces: web_search, web_fetch, rag_search, code_exec, current_time.
- **Gold-verified QA traces** (gen_qa_traces.py): seeded from `--qa-source
  hotpot|musique|2wiki|local` on `--split train` (a hard guard refuses `validation`,
  the agentic_qa eval split), keep ONLY correct-answer traces (contains or F1>=0.5 vs
  gold), teacher `reasoning_content` preserved. These teach retrieval STRATEGY
  (a path that actually reached the right answer), not just tool format.
- **Gold dataset mixes** (build_dataset.py): `--xlam` plus opt-in `--toolace N`
  (Team-ACE/ToolACE, Apache-2.0), `--glaive N` (filtered glaive-v2), `--squad-neg N`
  (SQuAD-v2 unanswerable -> no-tool abstention rows), `--dolly N` (plain no-tool
  answers). squad-neg + dolly counteract over-calling.
- All exports go through export_dataset.py (quality gates + datasheet card + opt-in `--push`).

## Curriculum (status) - now on UNSLOTH (cu130/GB10)
| Stage | Script | Status |
|---|---|---|
| SFT | train_sft.py (unsloth) / train_sft_hf.py (`--reasoning-weight`) | ✔ 1.31-baseline adapter trained; tuned beats base on tool-call |
| gold-verified QA traces | gen_qa_traces.py | ▶ generating (HotpotQA-train seeds, keep-correct-only; musique/2wiki next) |
| offline teacher logit cache | cache_teacher_logits.py | ready (precompute 27B top-k once) |
| logit KD | train_kd.py (`--cached-logits`) | ▶ cached-KD run in progress (`outputs/kd2`), numbers pending |
| single-step GRPO | train_grpo.py (unsloth) + rewards.py (faithfulness/abstention) | round 1 ran from RAW base: underperforms SFT (1.04 vs 1.2, see GRPO round 1); re-run on top of gold-SFT queued |
| multi-turn GRPO | train_grpo_multiturn.py (verifiers) / train_multiturn.py (minimal) + env.py | queued |
| 2M long-context | train_longctx.py (train) + eval_longctx.py (needle/multihop) | queued |
| tool-eval base vs tuned | bench_ab.py / eval_endpoint.py (vLLM) | ✔ ran (see Results) |
| external scoreboard | eval_bfcl.py (BFCL AST) | ready |

Recipe (unsloth Qwen3.5 + DGX Station docs): **16-bit LoRA** (r16, 7 modules,
gradient_checkpointing="unsloth"), NOT full-FT, NOT 4-bit; optim adamw_8bit;
transformers v5. DeltaNet fast-path kernels: **fla + causal_conv1d==1.6.0 built
from source** via `uv pip install --no-build-isolation` (nvcc from -devel image).
**GB10 = compute cap 12.1 (sm_121)** -> set `TORCH_CUDA_ARCH_LIST=12.1` so
causal_conv1d builds ONLY that arch (else it compiles every arch = slow).
train_sft_hf.py (plain transformers+PEFT) is the portable fallback.

## Evaluation plan (does tool-calling improve outcomes?)
Plan per the 2026 survey ([`docs/RESEARCH_BENCHMARKS.md`](docs/RESEARCH_BENCHMARKS.md)):
headline = single-hop long-tail retrieval-lift, the band where sub-2B models show
huge lift (Lucy-1.7B 78.3 on SimpleQA-with-search; BFCL v3-overall peers:
xLAM-2-1b 54.0, Qwen3-1.7B 55.5, so a tuned 0.8B in the 45-55 band is credible).
Compare base 0.8B vs tuned vs higher-param Qwen3.5 bases (2B/4B/9B/35B, all on HF).

| Eval | Harness | What it shows | Status |
|---|---|---|---|
| tool-call accuracy | bench_ab / eval_endpoint (vLLM, seconds) | did SFT improve tool selection/args | **RUN** (see Results) |
| discriminative retrieval-lift | bench_ab `--qa-file configs/qa_retrieval.jsonl` | retrieval beats memory on base-hard compute+fact Qs | **RUN** |
| **SimpleQA-Verified lift** | bench_ab `--qa-file` (google/simpleqa-verified sample) | **planned headline**: closed-book vs tool-augmented, peer-comparable (Lucy/Jan-nano) | PLANNED |
| **PopQA lift** | bench_ab `--qa-file` (akariasai/PopQA sample) | popularity-stratified lift curve | PLANNED |
| NQ-open lift | bench_ab `--nq` / agentic_qa `--nq` | single-hop open QA, best-over-golds alias scoring | ready |
| BFCL V4 | eval_bfcl.py (AST wired) + V4 `web_search` category | external tool-call scoreboard + external retrieval-lift | AST ready; web_search PLANNED |
| When2Call | tiny MCQ eval (nvidia/When2Call, CC-BY-4.0) | abstention: call vs clarify vs refuse; validates 0-hallucination externally | PLANNED |
| HotpotQA multi-hop | bench_ab `--qa-hf` | diagnostic ONLY: 0.8B capacity-floored (F1 ~0), keep for post-GRPO trend | **RUN** (diagnostic) |
| long-context | eval_longctx.py (needle + `--multihop`) | 2M working-memory claim (A4) | ready |
| HumanEval pass@1 | eval_humaneval.py | did tool-SFT hurt coding; where 0.8B lands vs 4B/9B | ready |
| SWE-bench-Lite | mini-swe-agent -> vLLM endpoint | agentic-loop shape check, not a KPI | stretch |

Tuned 0.8B should punch UP toward bigger bases on tool/agentic evals while staying
near base on pure closed-book coding (HumanEval) - that gap IS the thesis.

Note: uv only (never pip/--break-system-packages), even in containers
(`uv venv --system-site-packages`).

## Known real bugs fixed (found by execution)
chromadb dep; GLM 429 retries; Qwen template dict-args (normalize_tool_args);
trl VLM-config patch; **Qwen3.5 uses qwen3_coder XML tool format** (parser + vLLM
flag fixed); LoRA adapter loading in eval; ROCm dual-GPU (pin HIP_VISIBLE_DEVICES=0).
**KD was unusable** (~61s/step teacher forward = 3.7h/run, plus a pickle-save crash);
fixed by offline top-k caching (cache_teacher_logits.py) + `train_kd --cached-logits`,
which precomputes the frozen teacher's distribution once and trains at ~SFT speed.
Empty RAG KB / broken code_exec docker-out-of-docker path (see Trace quality below).

## Last local result (6-step CPU smoke)
loss 2.63 -> 1.08, token-acc 0.62 -> 0.78. Proved pipeline; now scaling on GB10.

## Next
Finish gold-verified trace-gen (HotpotQA-train seeds) -> merged retrain with
`--reasoning-weight` -> GRPO on top of that checkpoint -> the
SimpleQA-Verified / PopQA / BFCL-V4 / When2Call eval table. Cached-KD
(`outputs/kd2`) in parallel. Full plan in Roadmap below.

_Updated as stages complete._

## Trace quality (fixed 2026-07-08)
Reviewed real traces, found + fixed gaps that were producing degenerate data:
- RAG KB empty ([] every call) -> ingested 258 chunks (112 Wikipedia + docs). Grounded.
- Sandbox had no repo -> mounted real sample repo at /work/repo (rg/ast-grep/git find real files).
- **code_exec 96% broken** (73/76 errored) via docker-out-of-docker path mismatch (app-container
  path vs host path for sibling bind-mounts) -> fixed with _host() translation + TS_HOST_DATA. Now 0 err.
- Added redundancy penalty (score_trajectory) + don't-retry-empty / don't-refetch-unless-aged prompt.
Clean trace-gen restarted on 1318 seeds: rich grounded multi-tool traces (code+rag+shell+web+research chains).
Kept 276 v1 traces (good shell/web/rag) as supplementary.

## Results so far (HONEST, 2026-07-08)
Charts + regenerable report: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) (rebuild with
`python -m toolsmith.report`). Adapter = the 1.31-baseline (657-data SFT, r16 lr2e-4 3ep).
Three findings, kept separate (the third is GRPO round 1, detailed at the bottom):

**1. Tuned is a better TOOL-CALLER (real, holds on the 28-ex test).**
| metric | base | tuned | delta |
|---|---|---|---|
| name_acc | 0.536 | 0.679 | **+0.143** |
| arg_valid | 0.536 | 0.679 | **+0.143** |
| missed_call | 0.071 | 0.000 | -0.071 |
| hallucination / false_call | 0.000 | 0.000 | 0 |

SFT taught the tool FORMAT cleanly: it selects the right tool with schema-valid args,
never invents a tool, never calls when none is needed. (`arg_exact` 0.107->0 is a
metric artifact: our args are too diverse for exact string match, ignore it.)

**2. SFT did NOT improve end-to-end RETRIEVAL-LIFT (the north-star). Do not overclaim.**
On HotpotQA multi-hop (8 Q, `bench_hotpot.json`): tuned lift.f1 **-0.024** vs base **-0.001**
(tuned marginally WORSE). On an easier 8-QA set (`bench_ab_15.json`): tuned +0.011 vs base
-0.001 (marginally better). BOTH models are near-zero on multi-hop (f1 ~0.01-0.05, em 0):
a 0.8B is **capacity-floored on multi-hop QA** regardless of tuning, so these deltas are noise.

**3. GRPO round 1 (from the RAW base): RL alone underperforms SFT** - tool_score 1.04 vs
SFT 1.2 (full detail in "GRPO round 1 result" below). Correct sequence queued: SFT on the
gold-verified merged dataset, then GRPO on top. Cached-KD run in progress (`outputs/kd2`),
numbers pending.

CONCLUSION: SFT taught tool FORMAT, not retrieval STRATEGY. Moving retrieval-lift needs the
levers below, not more SFT: RL (GRPO grounding/faithfulness reward + multi-turn full-trajectory
reward) ON TOP of the gold-SFT checkpoint, better gold-verified retrieval traces,
offline-cached logit KD, and possibly a bigger base. That is the current push. The re-measure
happens on the right-difficulty sets (SimpleQA-Verified / PopQA / NQ-open lift), with HotpotQA
kept only as the multi-hop diagnostic.

## New capability round (2026-07-08) - built, wired, self-checked
Each ships a `--demo` (pure-logic self-check) or a `--check` dry-run. Status = code landed;
the training payoff is still to be measured (see Results, the point is these are the levers).

| Capability | What it adds | Run |
|---|---|---|
| Discriminative retrieval eval | base-hard compute+fact Qs where a tool clearly beats memory (sharper lift signal than famous-fact QA) | `python -m toolsmith.bench_ab --tuned outputs/sft --qa-file configs/qa_retrieval.jsonl` |
| Gold-verified multi-hop traces | teacher loop seeded from QA train splits (`--qa-source hotpot\|musique\|2wiki\|local`, `--split train`; validation refused), KEEP ONLY correct-answer traces, distill teacher `reasoning_content` | `python -m toolsmith.gen_qa_traces --qa-source hotpot --split train --workers 4` |
| Gold dataset mixes | ToolACE / filtered glaive / SQuAD-v2 abstention / dolly plain-answer rows in the build | `python -m toolsmith.build_dataset --xlam --toolace 5000 --glaive 5000 --squad-neg 1000 --dolly 1000` |
| NQ-open single-hop lift | gold alias lists scored best-over-golds (EM/F1 vs the best-matching gold) | `python -m toolsmith.bench_ab --tuned outputs/sft --nq` / `python -m toolsmith.agentic_qa --nq` |
| Retrieval stack (`rag.py`) | multi-query expansion, hybrid BM25+dense RRF, rerank (opt-in flags); embedder MiniLM -> bge-small/e5 | `python -m toolsmith.ingest --reset` (re-index after `TS_EMBED_MODEL` change) |
| Offline logit caching | precompute 27B teacher top-k ONCE -> KD at ~SFT speed (fixes 3.7h/run + the pickle-save crash) | `python -m toolsmith.cache_teacher_logits --topk 64` then `train_kd --cached-logits data/processed/teacher_logits` |
| vLLM-in-Docker serving | grammar/guided decoding endpoint -> whole tool-eval in seconds | `scripts/serve_vllm_docker.sh outputs/sft 8000` then `python -m toolsmith.eval_endpoint --model toolsmith` |
| HF dataset export | DatasetDict + datasheet card + `push_to_hub` (see standing rule below) | `python -m toolsmith.export_dataset --push --repo-id you/toolsmith-traces` |
| Reasoning-span distillation | up-weight loss on teacher reasoning (`<think>`) tokens | `python -m toolsmith.train_sft_hf --reasoning-weight 2.0` |
| Faithfulness + abstention rewards | ground answers, reward look-it-up, penalize confident hallucination | `python -m toolsmith.rewards --demo` (used inside GRPO) |
| Multi-turn agentic RL | full-trajectory reward (searches/reads/answers for real) vs single-step GRPO | `python -m toolsmith.train_multiturn --model outputs/sft` |
| 2M long-context | validate + train the 2M working-memory claim | `python -m toolsmith.eval_longctx --model outputs/sft --lengths 131072 1000000 --multihop` |
| BFCL benchmark | external, standard tool-calling scoreboard (AST: simple/parallel/multiple) | `python -m toolsmith.eval_bfcl --category all` |
| GGUF export | tiny llama.cpp/Ollama deployable (with the qwen3_5-unsupported caveat) | `scripts/export_gguf.sh --adapter outputs/sft --quant Q4_K_M` |

**STANDING RULE (new):** every dataset we produce must be high-quality, reusable, and
HF-uploadable. `export_dataset.py` is the gate: schema validation, empty-turn / tool-arg
checks, content-hash dedup, a datasheet card, and opt-in `--push`.

## Roadmap / TODO
- **Active sequence (in order):** gold-verified dataset (in generation, HotpotQA-train
  seeds; musique/2wiki next) -> merged retrain with `--reasoning-weight` -> GRPO on top
  of that SFT checkpoint (round 1 from the raw base confirmed RL alone underperforms
  SFT) -> the SimpleQA-Verified / PopQA / BFCL-V4 (incl. web_search) / When2Call eval
  table. Cached-KD (`outputs/kd2`) in parallel. Measuring sticks: the right-difficulty
  lift sets + `qa_retrieval.jsonl`; HotpotQA stays diagnostic.
- **Then: Toucan mix**: curate an `Agent-Ark/Toucan-1.5M` slice (Apache-2.0, 1.65M
  real-MCP trajectories; filter to search/fetch/code/fs tool families, take the
  irrelevance + multi-turn subsets, dedupe vs eval) + `nvidia/When2Call` train and
  preference splits for the abstention axis. APIGen-MT excluded (CC-BY-NC).
- **Backlog: google/gemma-4-E2B base comparison**: does a ~2B base clear the multi-hop
  capacity floor the 0.8B hits? A/B the same curriculum.
- **Backlog: delegation EMPHASIS**: the `delegate` tool is SHIPPED and wired (schema
  in `tools.py`, `_delegate` routing, `config.specialists()`, a `delegate` capability domain in
  `generate_traces`), so the student can already call specialist LLMs. Deferred for v1 is only
  the training emphasis: heavy delegation-seed distillation and tuning the student to prefer
  delegating hard hops rather than doing every hop itself. Noted so it is not lost.

## Full code + docs review (2026-07-08) - 5 reviewers, all findings fixed
Adversarial review across training / eval / data / retrieval-infra / docs. Confirmed bugs fixed:
- CRITICAL: agentic_qa.contains() did substring-on-joined-tokens so gold "no" matched inside "known" - verified WRONG yes/no answers as gold. Fixed to word-level subsequence. The live gold-gen it was poisoning was killed + quarantined (qa_traces_poisoned.jsonl) + restarted clean.
- Training: train_sft / train_longctx / train_grpo were missing the VLM tokenizer-getattr and/or text_config and save_strategy="no" fixes (guaranteed crashes on the Qwen3.5 Processor + the SFTConfig pickle-save crash). All aligned to the train_kd known-good pattern. max_seq_length -> max_length in train_sft/train_longctx SFTConfig.
- KD: autoresearch/experiment.py imported attach_kd which did not exist -> KD branch crashed. Implemented attach_kd in train_kd.py.
- Eval: eval._coerce was schema-blind (corrupted string args like zip "94103" -> int) and crashed on unicode digits; eval.score was positional not order-free. Fixed schema-aware coercion + crash-guard + order-free multi-call match, in parity with eval_endpoint / eval_bfcl.
- Data: gen_qa_traces best-of-N picked the format-winner then gold-verified only it (dropped questions where a lower-format sample was correct) -> now gold-aware best-of-N. build_dataset._load_glm dropped gold_verified/gold/reasoning_content and never merged qa_traces.jsonl -> now preserved + merged. HotpotQA train/eval leak closed: gen seeds from train split, eval stays on validation, with a hard guard.
- Retrieval/serve: default-on curation silently changed eval behavior -> agentic_qa eval defaults curate_memory=False (opt-in --curate); self-consistency honors --no-curate; rag 0.0-score sort fix.
- Docs: removed unimplemented exa/serper web backends (real set: duckduckgo|tavily|brave); delegate documented as SHIPPED (only training emphasis deferred); domain count 11->13, tools 7->8; STATUS dataset sections reconciled.
- Security note (by design, acknowledged): shell_exec(network=true) has unrestricted egress in a hardened container; no host-escape / injection found in the sandbox.
All modules re-verified (--demo green), synced to spark1.

## GRPO round 1 result (2026-07-08)
Single-step GRPO from the RAW BASE (not from SFT; sft adapter was absent on the training box):
tool_score 1.04 (name_acc 0.52, hallucination 0, false_call 0) vs SFT 1.2. Honest read: RL alone
on the base underperforms SFT, as expected (the trainer docstring itself says start from the SFT
checkpoint). Correct sequence, queued: SFT on the gold-verified merged dataset, then GRPO on top.

## Gold retrain v1 post-mortem (2026-07-08)
v1 scored tool_score -0.56 from two pipeline bugs, both fixed:
1. Mask-aug replicas leaked into VAL (75/205 rows had random function names): mask_augment is a
   training augmentation and now runs post-split, train only.
2. max_seq 2048 truncated away the assistant spans (median trace ~4k tokens, p90 ~12k): the model
   trained on doctrine prefixes, silently. Same failure class as the KD all-labels--100 crash,
   but SFT does not crash, it just learns nothing useful. Config now seq8192 batch1 accum8.
v2 dataset: 3005 train (997 natural + mask replicas + 100 irrelevance) / 57 val (0 leak) / 28 test.
LESSON: any seq-length change must be checked against the token-length distribution of the data,
and augmentations never cross the train/eval boundary.

## HEADLINE (2026-07-08): SimpleQA-Verified retrieval-lift works
Base Qwen3.5-0.8B, n=30, working-memory curation on, real web tools in Docker:
- closed-book: contains 0.000 (f1 0.015) - the model knows none of these facts
- tool-augmented: contains 0.533 (f1 0.06; verbose answers, contains is the honest metric)
- RETRIEVAL LIFT: +0.533 on the RAW BASE. The thesis (store the skill of retrieving, not
  the knowledge) demonstrated on the right-difficulty benchmark. No published sub-1B
  SimpleQA-with-search number exists; peers: Lucy-1.7B 78.3, Jan-nano-4B ~80 (2-5x params).
Tuned-adapter number pending (gold retrain v2 in progress).

## Calibration + gold-retrain regression (2026-07-08, honest)
Gold-merge SHIFTED the eval distribution: base name_acc on the NEW test=28 is 0.107 (was 0.536 on
the old test), so tool_score across the gold-merge boundary is NOT comparable to the 1.2/1.31 baselines.
Gold retrain v2 = -0.625 (name_acc 0.23 > base 0.107 but false_call 1.0: over-calls every no-tool ex).
Cause: Hammer mask-aug replicas (1276 masked random-name rows) outnumber natural tool rows (997), and
the gold QA traces always call - the model learned to always emit a (often garbage-named) call.
FIX (queued): clean retrain = gold traces + 939 base, mask-aug MINORITY (<=25%) or off, measure on
FIXED external benchmarks (SimpleQA, When2Call), not the shifting internal val.
STABLE WINS unaffected: base SimpleQA lift +0.533 (curated n=30), base When2Call 0.24 acc / 0.41 over-call.

## Long-context: measured (2026-07-08)
Needle-in-haystack recall, base Qwen3.5-0.8B on GB10, single-needle at depths 0.1/0.5/0.9:
  32K: 1.00 | 128K: 1.00 | 262K: 1.00 (PERFECT, no depth degradation)
  524K, 1M: SKIP (> native max_position_embeddings 262,144).
So 262K is real + clean out of the box. Beyond needs RoPE/YaRN extension (toolsmith.longctx
--target N, built) then re-ladder. 1M plausible on GB10 128GB (DeltaNet hybrid: 3/4 layers linear,
KV grows only on the softmax quarter); 2M is the stretch goal, unproven. #40 partially answered.

## Long-context extension: measured (2026-07-08)
YaRN factor-4 RoPE patch (no continued-pretrain), needle recall depths 0.1/0.5/0.9:
  262K: 1.00 | 524K: 0.33 | 1M: 0.00
CONCLUSION: 262K native is perfect out of the box. YaRN alone does NOT hold past native (524K
half-breaks, 1M fails). Real 1M/2M needs the train_longctx continued-pretrain stage (built, unrun,
multi-hour). 262K is the honest shipped context today; 2M is a training run, not a config flag.

## SimpleQA base-vs-tuned: SFT HURT end-to-end retrieval (2026-07-08, key finding)
SimpleQA-Verified, n=30, curated, real web tools:
  BASE:  closed 0.000 -> tool 0.533 (lift +0.533)
  TUNED (939-SFT, +0.143 static name_acc): closed 0.000 -> tool 0.367 (lift +0.367)
The tool-format SFT improved STATIC tool-call metrics but REGRESSED end-to-end agentic retrieval
(0.533 -> 0.367). Base already gathers better in the open loop; imitating trace format narrows it.
IMPLICATION: the base is the model to beat and imitation SFT does not. The lever is RL that
optimizes the OUTCOME (GRPO/multi-turn with F1/cover reward + teacher-injection), not more SFT,
plus agentic-trajectory data over tool-format traces. Retrieval-first THESIS proven (by base);
distillation value on the end-to-end metric NOT yet demonstrated. Honest.

## When2Call base-vs-tuned + honest project conclusion (2026-07-08)
When2Call (n=100): base AND tuned both accuracy 0.24, over-call 0.41 - SFT changed nothing on abstention.
FULL external A/B (base vs 939-SFT tuned): SimpleQA lift +0.533 vs +0.367 (SFT WORSE); When2Call 0.24/0.24;
static tool-eval name_acc +0.143 (SFT better, but that is trace-format imitation, not capability).
HONEST PROJECT CONCLUSION: the retrieval-first THESIS is proven - a 0.8B with tools reaches 0.533
contains on SimpleQA-Verified it scores 0.0 on closed-book (novel sub-1B number). BUT imitation SFT
does not improve the base end-to-end; it improves static tool-format while slightly hurting agentic
retrieval. The remaining lever is OUTCOME-RL (multi-turn GRPO with F1/cover reward + teacher-injection,
built in env.py/train_multiturn.py) which needs agentic rollouts WITH live Docker tools on the training
box - an infra step not yet done. That, or a stronger base (gemma-4-E2B, backlog). Do not overclaim the
tuned model; the shippable asset today is base + the tool/retrieval harness + 262K context.

## SFT loop STOPPED (2026-07-08): 3 regressions, confirmed dead end
Gold-merged SFT v1 -0.56, v2 -0.63, v3 -0.68 - all false_call 1.0 (over-call every no-tool example).
Minority-mask (v3) did NOT fix it, so the over-calling comes from the gold QA traces (which always
call a tool to answer), not the Hammer masking. Combined with SimpleQA (939-SFT lift 0.367 < base 0.533),
imitation SFT on this data is a dead end. STOPPING SFT variants. Best tuned artifact remains the
original 939-SFT (outputs/sft, +0.143 static name_acc) but it regresses agentic retrieval.
NEXT: (a) base-capacity test - gemma base SimpleQA (does a stronger base clear base-Qwen's 0.533 for
free); (b) outcome-RL with live tools (real lever, needs infra). Not more SFT.

## gemma-4-E2B base-capacity test: inconclusive (harness mismatch, 2026-07-08)
gemma-4-E2B-it SimpleQA n=30: closed-book contains 0.033 (low baked knowledge, thesis-compatible);
tool-augmented contains 0.0 - WORSE than closed, because gemma emits a DIFFERENT tool-call format
(not qwen3_coder XML) so our harness parses zero calls and the agentic loop returns nothing useful.
NOT a capability verdict: a fair gemma number needs a gemma tool-call parser + its chat/tool format
wired into eval/serve (medium infra). Its low closed-book confirms it would also be a retrieval-first
candidate, but comparing base capacity needs that harness work first. (base gemma-4-E2B has no
chat_template; must use -it.)

## Base-capacity fork RESOLVED: Qwen3.5-0.8B wins (2026-07-08)
After fixing the gemma tool-call parser (gemma-4 emits `call:name{k:v}` fenceless, NOT the
```tool_code``` fence a sub-agent assumed; caught by dumping real gemma output), the FAIR SimpleQA:
  base Qwen3.5-0.8B (0.8B):  closed 0.000 -> tool 0.533 (lift +0.533)  <- BEST
  gemma-4-E2B-it (~2B eff):  closed 0.033 -> tool 0.400 (lift +0.367)
  939-SFT (Qwen 0.8B):       closed 0.000 -> tool 0.367
Qwen3.5-0.8B BEATS the 2B-class gemma on retrieval-lift. Base-SIZE is not the free lever; Qwen3.5's
native tool-calling is genuinely strong sub-1B. Validates the base choice + harness. gemma pipeline
fork CLOSED. Remaining lever to exceed base 0.533 = outcome-RL with live tools (infra), else ship
base + harness (a legitimately strong, novel sub-1B retrieval agent; no published peer number exists).

## RL-with-live-tools loop VALIDATED (2026-07-08) - the last lever works
Built sandbox+netbox images on spark1; DooD verified (gb10 container spawns sibling sandboxes,
run_compute=42); multi-turn REINFORCE smoke (base, 3 Q x 4 rollouts) ran END-TO-END: live agentic
rollouts (real web/rag/code tools) -> trajectory_reward (F1/cover) -> group advantage -> policy grad
-> saved adapter. mean_r 0.13/-0.05/-0.11 (live signal). This is the only lever shown to POTENTIALLY
exceed base 0.533. Scaling next: --limit 8 --num-gen 4 --steps ~6 --teacher-inject, then SimpleQA vs 0.533.

## RL runnable at last (2026-07-09): local LoRA + grad-checkpointing fits 24GB
spark1 has no web egress (live-web RL dead there). Local AMD 24GB: full-FT OOM -> LoRA-wrap OOM
(long web-rollout backprop) -> LoRA + gradient_checkpointing + num-gen 2 FITS. Smoke saved, real
rewards. Scaling the RL-vs-base run now (limit 8, num-gen 3, steps 6, teacher-inject).

## FINAL VERDICT (2026-07-09): base Qwen3.5-0.8B is the deliverable
RL adapter (multi-turn REINFORCE, teacher-inject, 6 steps) SimpleQA: closed 0.000 -> tool 0.367
(lift +0.367) = SAME as SFT, BELOW base 0.533. Teacher-injection pulls toward BC-on-traces, the
same regression SFT showed. EVERY training approach now measured:
  base Qwen3.5-0.8B  +0.533  <- BEST, the shippable asset
  gemma-4-E2B-it     +0.367  (2B-class, loses)
  939-SFT            +0.367
  RL (mt, 6 steps)   +0.367
DEFINITIVE: on the end-to-end retrieval north-star, no feasible-scale training here (SFT/KD/RL) beats
the base; the base is already an excellent retrieval-first agent. SHIPPABLE ASSET = base Qwen3.5-0.8B
+ the 8-tool Docker harness + retrieval stack + 262K context. The retrieval-first THESIS is proven
(base 0.0 closed -> 0.533 with tools, novel sub-1B, no published peer). Further gains would need
much larger RL compute (hundreds of steps, big rollout batch - infeasible on 24GB local / no-egress
GB10) or a from-scratch pretrain with deliberately minimal baked knowledge. Project at honest end-state.

## RL-at-scale on GB10: definitive negative (2026-07-09)
User correctly reopened RL-on-DGX-Spark (the GB10 128GB is the right box; egress works; earlier
failures were my bugs: unified-memory exhaustion from stacking num_gen graphs for one backward,
fixed with per-trajectory-backward accumulation - memory then bounded at 15GB the whole run, box safe).
Proper-scale RL: multi-turn REINFORCE, 12 Q x 4 rollouts x 15 steps, teacher-injection, on GPU.
Reward trend FLAT (-0.207 -> -0.220, pure format-annealing decline, no learning). SimpleQA-Verified:
closed 0.000 -> tool 0.300 (lift +0.300) - BELOW base 0.533 AND below SFT/6-step-RL 0.367.
DEFINITIVE: no training approach beats the base at feasible compute (SFT +0.367, KD, gemma +0.367,
RL-6step +0.367, RL-15step-scaled +0.300; all < base +0.533). RL is fragile/uninformative at 0.8B
even with teacher-injection at 15 steps (matches the research: needs hundreds of steps + big batch,
which is many days of live-web rollouts). SHIP base Qwen3.5-0.8B + the 8-tool harness + 262K context.
Thesis proven (base retrieval-lift +0.533, novel sub-1B); distillation/RL not a net win at this scale.

## Multi-benchmark retrieval-lift - the north-star result, now n=100 + CI95 (2026-07-13)
Base Qwen3.5-0.8B, DDG, n=100/benchmark, tool-augmented vs closed-book (contains), paired bootstrap
95% CI (2000 iters):
  simpleqa  0.020 -> 0.620  lift +0.600  CI95[0.50, 0.70]
  triviaqa  0.150 -> 0.740  lift +0.590  CI95[0.48, 0.69]
  popqa     0.160 -> 0.510  lift +0.350  CI95[0.25, 0.45]
  nq        0.120 -> 0.320  lift +0.200  CI95[0.10, 0.30]
  MEAN retrieval-lift +0.435 across 4 single-hop QA benchmarks.
ALL 4 lifts positive AND every CI95 lower bound > 0 = STATISTICALLY SIGNIFICANT, not just directional.
n=100 mean +0.435 matches the earlier n=15 directional +0.417. NQ weakest (0.8B struggles to produce
NQ answers even with retrieval) but still firmly positive. EM-lift is ~0 everywhere: exact-match is too
strict for free-form answers (verbose model vs short gold span); contains/F1 is the honest metric (a
real EM needs normalized/semantic match, --judge available). Data: outputs/multibench_n100.json; run:
TS_SEARCH_BACKEND=duckduckgo python scripts/multibench.py --limit 100. Superseded n=15: simpleqa +0.600,
triviaqa +0.533, popqa +0.267, nq +0.267, mean +0.417 (directional).

## SEMANTIC-JUDGE cross-check DONE (2026-07-14)
GLM-5.2 judge (--judge), n=100 per set, SAME run scores both metrics. MEAN judge-lift +0.507 > contains
+0.453: the retrieval-lift is NOT a substring artifact, it survives a meaning-aware grader and reads
HIGHER, so contains is a conservative floor. Per set: simpleqa +0.730[0.64,0.81], triviaqa +0.510[0.41,0.61],
popqa +0.490[0.39,0.59], nq +0.300[0.20,0.40]; all judge CI95 lower bounds > 0. Judge > contains on 3/4;
triviaqa is the lone exception (judge 0.510 < contains 0.560) and is biased DOWN by judge-API 500s during
its tool pass that fall back to 0 (conservative, never inflates). Data: outputs/multibench_judge.json.

## MULTI-HOP retrieval-lift DONE (2026-07-15)
n=100, contains, DDG, paired bootstrap CI. HotpotQA (2-hop): closed 0.190 -> tool 0.420 = LIFT +0.230 [0.12,0.34].
MuSiQue (2-4 hop, hardest): closed 0.010 -> tool 0.200 = LIFT +0.190 [0.11,0.28]. Mean +0.210, both CI95
lower bounds > 0. FINDING: retrieval-lift PERSISTS on multi-hop, does NOT collapse (the F1~0 prior was
exact-match; contains catches partial-correct). Two honest caveats: lift SHRINKS with hop depth (single-hop
+0.453 -> multi-hop +0.210); absolute multi-hop tool score LOW (musique 0.200 = 0.8B capacity-limited on
composition), retrieval just moves it off a ~0 closed-book floor. Data: outputs/multibench_multihop.json.
Note: local AMD box has a 2nd unsupported GPU - eval must pin HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0
CUDA_VISIBLE_DEVICES=0 or model init crashes with HIP "invalid device function".

## RL COLLAPSES the 0.8B - definitive (2026-07-09)
Multi-turn REINFORCE (teacher-inject) SimpleQA tool-augmented contains by training length:
  base 0.600 -> RL 15-step 0.300 -> RL 100-step 0.133.
MONOTONIC COLLAPSE: more RL steps = worse, not better. Without a strong learning signal the
policy degrades (reward was annealing-dominated / flat; advantages too noisy at 0.8B). Killed the
200-step run at ~step 100 (it was destroying the model, not improving). RL is not just "doesnt beat
base" - it actively HARMS the 0.8B at this scale/recipe. Confirms the research (RL fragile sub-1B).
FINAL: ship base + harness. Training (SFT/KD/RL/gemma-base) does not help; the base + good retrieval
is the deliverable (mean multi-benchmark retrieval-lift +0.417).

## gemma-4-E2B SFT: defective training, directional-only (2026-07-10)
Ran the same SFT recipe on gemma-4-E2B-it (GB10 128GB, 2 epochs, 438 steps, ~4.9h; local 24GB
OOM'd on the multimodal towers ~20GB). Result: SimpleQA n=15 tool 0.067, closed-book 0.067,
lift +0.000 - the model ignores tools. Directional only, NOT a clean verdict: train_loss ~18.33
(healthy SFT <2) - the gemma trace rendering + tool-token weighting (keys on the Qwen marker, inert
for gemma) did not match gemma-4's chat format, so it learned noise. RE-VERIFIED after fixing a loader
bug (see below): with the adapter correctly attached (410 LoRA modules) the numbers are identical, so
the loss-18 adapter is effectively inert, not harmful. SOLID gemma comparison stays the BASE:
gemma-4-E2B +0.367 < Qwen3.5-0.8B. SFT did not rescue gemma (same direction as Qwen); do not cite the
+0.000 as a strong number. Adapter outputs/gemma_sft_local/gemma_sft; logs outputs/gemma_eval_*2.log.

## Loader bug fixed: silent base-eval trap (2026-07-10)
serve.py loaded LoRA-adapter dirs via AutoModelForCausalLM.from_pretrained, which relies on the
transformers-peft auto-hook. That hook SILENTLY DROPS the adapter when the arch is not a plain
CausalLM: gemma's Gemma4ForConditionalGeneration flagged the LoRA tensors UNEXPECTED and evaluated the
BASE model while looking tuned. Fix: _load_model() detects adapter_config.json, loads the named base +
PeftModel.from_pretrained explicitly, and asserts n_lora>0 (fails loud instead of eval-ing bare base as
tuned). Verified: Qwen SFT 192 modules attach, gemma SFT 410 attach. IMPORTANT: the Qwen SFT/RL eval
numbers were NEVER affected - plain-CausalLM Qwen adapters DID attach through the old path (confirmed
independently: SFT 0.367 != base 0.533, so the adapter was clearly applied). Only the gemma multimodal
arch hit the silent-drop; that eval is now re-run correctly (result unchanged: +0.000, inert adapter).

## 2M continued-pretrain: attempted on GB10, hit a hard memory wall (2026-07-10)
Ran the progressive continued-pretrain (base Qwen3.5-0.8B, schedule 262144 -> 524288 -> 1048576 ->
2097152, LoRA r16, pg19 packed, scripts/run_longctx_gb10.sh, watchdog kills container if MemAvailable
< 6GB to protect sshd). Fixed FOUR data-loading bugs to get it running (pg19 loading-script removed ->
emozilla/pg19; HF streaming httpx client-closed -> local parquet; huggingface-cli download deprecated
to a no-op -> hf download). It then reached the training loop and IMMEDIATELY exhausted memory at STAGE
ONE (262144), before step 1: MemAvailable hit 0 / 120GB used. Killed the container to protect the box
(freed to 117GB; sshd survived).

ROOT CAUSE (quantified, not KV as first guessed): the LM-head LOGITS. transformers 5.5.0 standard
forward materializes logits of shape [1, seq, vocab] = [1, 262144, 152064] -> 79GB in bf16 at 262K,
and 155/310/620GB at 512K/1M/2M. That single tensor is the wall, not attention (Xformers keeps
attention O(n); DeltaNet linear layers are O(1)). The fix everyone uses is fused/chunked cross-entropy
(Liger / cut-cross-entropy) that never materializes full logits - but liger is ABSENT in the image and,
more fundamentally, Qwen3.5 (`qwen3_5`, a nested-config VLM) is too new for unsloth's or liger's fused-CE
patch registry, so it falls back to the memory-heavy standard path. Safe trainable seq on one GB10 is
therefore ~180-200K (logits ~55-60GB + headroom) - BELOW the 262K the base already handles natively.

HONEST OUTCOME: long-context continued-pretrain past ~200K is BLOCKED on this box with the current
stack. It needs one of: (a) fused linear cross-entropy with qwen3_5 support (custom - the arch is
bleeding-edge, not yet in liger/unsloth), or (b) multi-device tensor/context parallelism to shard the
logits (one spark = one device, unavailable). The base is ALREADY 262K-native (needle 1.00, task #40,
ZERO training). So 262K ships free today; 512K/1M/2M are not reachable here without the fused-CE work.
Not claiming any extended length. This is a real hardware/software ceiling, characterized precisely.

## UPDATE: chunked-CE built - logit wall unblocked; real run in progress (2026-07-10)
Followed option (a) above: implemented chunked cross-entropy in-repo (toolsmith/train_longctx.py
chunked_ce_loss + _make_chunked_trainer_cls). Runs the text transformer for hidden states, then
computes CE in sequence-chunks each checkpointed, so peak logit memory is chunk*vocab (~2.5GB at
chunk=8192) instead of seq*vocab (79GB at 262K). VALIDATED: numeric selftest (chunked==full CE, loss
+grads, `--selftest`); on-GPU probe (my logits == model logits exactly; MODEL loss == CHUNKED loss ==
0.5478 identical). 128K trains at 47GB GPU mem where the old full-logit path hit 0GB-avail.
Two more bugs fixed on the way: (1) the VLM module tree - Qwen3_5ForConditionalGeneration keeps the
decoder at model.language_model and lm_head at top level, found separately; (2) the killer - the old
code OVERWROTE config.rope_scaling with a generic YaRN block, but Qwen3.5 uses mRoPE (mrope_interleaved,
mrope_section [11,11,10], rope_theta 1e7, partial_rotary_factor 0.25); clobbering it sent loss to 15.4.
Fix: do NOT touch rope_scaling - unsloth's from_pretrained(max_seq_length=target) already handles the
extension; only raise max_position_embeddings. After the fix, 128K loss is 1.86 (was 15.4), matching the
stock-CE reference 1.94.
Real run LAUNCHED (screen tslongctx, scripts/run_longctx_gb10.sh): progressive 524288 -> 1048576 ->
2097152 (262K is native, skipped), 40 steps/stage, grad-accum 2, ce-chunk 8192, watchdog<6GB.

## FINAL OUTCOME: chunked-CE solved the logit wall; a SECOND wall caps training at ~262K (2026-07-10)
The 512K stage OOM'd at step 0, and the diagnosis is conclusive. With chunked-CE the logits are no
longer the problem; the binding wall is the DENSE CAUSAL MASK. The stack (unsloth + transformers 5.5.0
on this box) materializes an explicit [seq, seq] attention mask for the 6 full-attention (softmax)
layers instead of using a flag-based causal path: at 512K that mask is 256GB (it is 16GB@128K,
64GB@256K, 256GB@512K), a hard CUDA OOM. Two escape hatches were tried and both are unavailable here:
  * attention_mask=None - does not help; the mask is built internally by create_causal_mask.
  * attn_implementation="flex_attention" (BlockMask, O(n)) - transformers 5.5.0 raises
    "Qwen3_5ForConditionalGeneration does not support flex_attention".
  * flash_attention_2 - flash_attn is not installed and does not build cleanly on this aarch64/Blackwell
    (sm_121) box.
So on a SINGLE GB10 with this stack, trainable context is capped at ~256K, essentially the 262K the base
already serves natively (needle 1.00, zero training). Going past 262K via continued-pretrain needs one
of: flash-attn for this arch/hardware, flex-attention support landing for qwen3_5 in transformers, or
multi-device tensor/context parallelism - none available on one spark today.

WHAT WAS ACHIEVED (real, kept): chunked cross-entropy (toolsmith/train_longctx.py) removes the LM-head
logit wall (79GB->~2.5GB at 262K), validated numerically (selftest) and on-GPU (logits/loss identical to
stock), and trains cleanly at 128K (loss 1.86 == stock 1.94). It is a reusable long-context-training
primitive. The rope-clobber bug (generic YaRN destroying native mRoPE -> loss 15) was also found and
fixed. The remaining blocker is purely the dense-attention-mask infra, not logits and not rope.
HONEST BOTTOM LINE: 262K native is the shippable context ceiling on this hardware. No trained 2M (or any
>262K) adapter exists; none is claimed.

## UPDATE: flash-attn built, dense-mask wall REMOVED - but an O(seq) ACTIVATION wall caps ~300K (2026-07-10)
The "flash_attn does not build" claim above was wrong: it DOES build for this box. Built flash-attn
2.8.3.post1 from source for the GB10 (Blackwell aarch64 sm_121, torch 2.12+cu130, TORCH_CUDA_ARCH_LIST
12.1, MAX_JOBS 4) into a derived image `toolsmith-gb10-fa` (docker/Dockerfile.flash). Set
attn_implementation="flash_attention_2". This REMOVED the dense-mask wall: at 512K the model no longer
allocates the 256GB [seq,seq] mask (flash uses the is_causal path, no mask tensor). Confirmed - 512K got
past the instant 256GB OOM.
BUT a THIRD wall appeared, and it is the real single-device ceiling: training ACTIVATION memory is O(seq).
Gradient checkpointing keeps O(seq * layers) boundary activations, so it lowers the constant but not the
linear growth. Measured: 128K trains at ~47GB; 384K and 512K both OOM at ~121GB (0 GB-avail). Attempts to
shave it (grad-ckpt on the text submodule; then running the full model forward with lm_head swapped to
nn.Identity so out.logits is the normed hidden - avoids the 79GB logits while KEEPING unsloth's
checkpointing; expandable_segments) did not bring 512K under the 128GB limit. So on ONE 128GB GB10 the
trainable continued-pretrain length is ~300K, only marginally above the 262K the base already serves
natively. 512K/1M/2M need MULTI-DEVICE activation sharding (FSDP / tensor or context parallel /
ring-attention) - one spark is one GPU, so unavailable here.
COST: a bare-`docker run` 384K smoke had NO memory watchdog and drove the box to 0-avail, wedging sshd
(needed a hard power-cycle). RULE: every long-context smoke MUST go through scripts/run_longctx_gb10.sh
(watchdog kills at <6GB avail) or carry its own watchdog - never a bare docker run.
THE FLASH NUMBER (honest answer): flash-attn cleared the O(n^2) mask wall (a real infra win, kept in
train_longctx.py + the -fa image), but the single-GB10 trainable ceiling (~300K, activation-limited) is
essentially the native 262K window, so NO meaningful >262K needle number was produced. No >262K adapter
was trained, saved, or needle-evaluated - none is claimed. Reaching 2M needs a multi-GPU box.
KEPT + REUSABLE (all in toolsmith/train_longctx.py, validated): chunked cross-entropy (logit wall),
the mRoPE-preservation fix, the Identity-head trick (checkpointed forward without full logits), and the
--selftest. Plus the toolsmith-gb10-fa image with flash-attn for future multi-device work.

## 0.5M (512K) context: answered (2026-07-13)
User asked whether we can get the model to 512K. Two answers. SERVING at 512K: yes, now - inference
needs no backward/optimizer, fits the GB10 easily; patch YaRN (python -m toolsmith.longctx --model <dir>
--target 524288) + flash_attention_2. Caveat: needle recall at 524K without continued-pretrain is ~0.33
(vs 1.00 at 262K native). TRAINED 512K (native-quality recall): needs MULTI-DEVICE. Ran a memory profile
(train_longctx now prints PEAK_GPU; SCHEDULE via run_longctx_gb10.sh env); 128K trains @~47GB but 320K
already spikes the single GB10 to 0-avail. GB10 memory is UNIFIED (GPU==system RAM) so there is no CPU
pool to offload activations to - the standard long-ctx-training trick is unavailable. Measured trainable
ceiling on one GB10 is ~256K ~= native. HARDENED RULE: do NOT run >200K continued-pretrain on a single
GB10 - the spike-to-0 outruns the 20s watchdog poll AND starves the watchdog (it cannot fork docker-kill
at 0-mem), so even the protected launcher does not save the box; the 320K profile wedged sshd (kernel
OOM-killer / power-cycle to recover). Use multi-device or inference-only for >262K.

## PROJECT COMPLETE (base deliverable; long-context extension in progress) (2026-07-10)
Deliverable: base Qwen3.5-0.8B + tool/retrieval harness + 262K native context. Multi-benchmark
retrieval-lift +0.417 mean (positive on all 4 single-hop QA sets). No training approach (SFT, logit-KD,
RL at 6/15/100 steps, gemma-base, gemma-SFT) beats the base; RL actively harms it (monotonic collapse).
Ship RESULTS.md / demo.sh / DEPLOY.md. Open backlog (not blocking ship): #15 delegate tool; a Tavily
key would enable a clean non-rate-limited search-backend test (Brave free tier throttled at eval load).
