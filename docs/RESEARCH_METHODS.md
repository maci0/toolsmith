# Training methods survey: how the successful small tool-callers and search agents trained

Survey date: 2026-07-08. Companion to [`RESEARCH_BENCHMARKS.md`](RESEARCH_BENCHMARKS.md)
(what to measure); this doc is HOW the models that win those benchmarks were trained,
and what our pipeline should copy. Every claim carries its source URL; recipe numbers
are quoted from papers/code where published, and "not published" is said out loud.
Load-bearing claims were re-verified against primary sources.

Our pipeline today: teacher-trace SFT (tool-weighted + reasoning-span loss) +
gold-verified HotpotQA trajectories, cached logit-KD from Qwen3.6-27B, single-step
GRPO (schema/reference reward), multi-turn RL env, faithfulness/abstention rewards.
Measured: SFT lifts tool format (+0.143 name_acc) but not retrieval-lift;
GRPO-from-base < SFT.

---

## 1. xLAM / xLAM-2 (Salesforce): verify-then-train at industrial scale

### APIGen (the data engine behind xlam-function-calling-60k)

Paper: https://arxiv.org/abs/2406.18518. Dataset:
https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k

- **API library**: 3,673 executable APIs in 21 categories (3,539 cleaned ToolBench
  REST APIs + 134 hand-collected Python functions). Cleaning: doc-parse filtering,
  live accessibility testing, docstring regeneration.
- **Three-stage verification, every sample**:
  1. Format checker: strict JSON, fields present, no hallucinated functions/args
     (calls referencing tools not in the given list are dropped).
  2. Execution checker: actually run it (Python in subprocess, REST called live);
     fine-grained failure categories (type errors, timeouts, missing args).
  3. Semantic checker: LLM judges call-vs-query alignment, tool choice, call count,
     result relevance. Passing data feeds back as future seeds.
- **Filter rates are brutal and generator-dependent**: DeepSeek-Coder-33B kept only
  34.4% of its generations; DeepSeek-V2-Chat 84.2%. The released 60k comes only from
  the two strongest generators.
- **The ablation that matters for us** (paper Fig. 5): adding the rejected data back
  in hurts, and hurts the SMALL model most: putting execution-check failures back
  costs xLAM-1B 12.17 BFCL points (7B: 5.94); semantic-check failures cost the 1B
  9.59 points (7B: 4.06). Verification strictness is worth more per point at small
  scale. This is direct support for our mandatory `filter_traces` gate.
- Diversity: four query styles (simple / multiple / parallel / parallel-multiple),
  temperature 0.7, sampled prompt templates and seed examples.

### xLAM v1 training recipe (arXiv 2409.03215)

- **Unified format** for every trajectory (instruction / tools / format / few-shot /
  query / steps), which enables systematic error inspection and augmentation.
- **Augmentation** (the underrated half of the recipe):
  - Order shuffling: tool list order, key order inside each tool, tool_calls order,
    input section order.
  - Format diversity: 15 output formats (JSON, XML, YAML, plain text...) with
    matching format instructions, explicitly to avoid overfitting one rendering.
  - Instruction rephrasing by strong LLMs, re-verified afterwards.
- **Mix ratios**: general instruct data is 20-30% of the total mix; the fc-r
  specialists are 50% APIGen function-calling data / 50% everything else.
- **Recipe**: SFT (full FT, FSDP, cosine LR, 100 warmup steps) then DPO (LoRA).
  Exact LR/batch/epochs not published. Ablation (7B): augmentation +2.3% ToolBench,
  +5.8% Webshop, +18.3% ToolQuery; cleaning a further +23.3% ToolQuery.
- xLAM-1b-fc-r = DeepSeek-Coder-1.3B (really 1.35B). BFCL v1 74.41 -> v2 75.43,
  but collapses to 25.12 on BFCL v3 (multi-turn added). Version labels matter when
  citing "1B beats GPT-4" numbers.

### APIGen-MT / xLAM-2 (arXiv 2504.03601)

- **Phase 1, blueprint generation**: sample APIs + policies + personas, LLM proposes
  (intent, ground-truth action sequence, expected outputs); verify by format check,
  execution check, policy check, then an LLM-judge committee with majority voting,
  then reflection-based repair of failures. **The feedback loop takes task-config
  success from 28% to 70%**, the single biggest factor they report. Simple validated
  tasks are recombined into complex ones (concatenate action sequences, re-verify).
- **Phase 2, simulated human-agent interplay**: LLM user simulator (best-of-4 with
  self-critique; cuts tau-bench variance from 11.1 to 2.6 for gpt-4o) against a
  test agent; keep a trajectory only if final environment state matches the
  ground-truth actions AND final responses match expected outputs. 67% pass.
- **xLAM-2 training**: bases Qwen2.5 (1.5B/3B/32B) and Llama 3.1/3.2; data =
  xlam-60k + APIGen-MT; full FT, DeepSpeed ZeRO-3, bf16, AdamW, at most 3 epochs.
  LR/batch not published.
- **Results (BFCL v3 overall / tau-bench)**: xLAM-2-70b 78.19 / 56.2;
  xLAM-2-3b 65.11 / 38.2; xLAM-2-1b 58.90 / 21.8. The "1b" is architecturally
  Qwen2.5-1.5B (hidden 1536, 28 layers), so treat 58.9 as a 1.5B result. Its
  multi-turn subscore (43.12) beats gpt-4o (~41): verified multi-turn trajectories
  are what cracked multi-turn at small scale.
- ActionStudio (arXiv 2503.22673) open-sources their training stack; published
  sweep: seq 8-16k, batch 32-96, LR 2e-6 to 2e-4, cosine + 5% warmup, LoRA r=32
  alpha=64 on q/k/v/o. Their data ablation: raw data fine-tune scored WORSE than
  the untuned baseline (0.72 vs 0.74); processed data 0.85. Bad traces poison.

**What they attribute gains to**: verified data (both generations), the agentic
feedback loop in generation, format/order augmentation, and unified-format training.
Not architecture, not scale of the student.

---

## 2. Hammer (MadeAgents): function masking, the anti-memorization trick

Paper: https://arxiv.org/abs/2410.04587. Code: https://github.com/MadeAgents/Hammer
(recipe verified in `train/data_processing.py`).

### The exact augmentation recipe (from the released code)

- **Function names** -> random junk strings, length 5-15, alphabet
  `[A-Za-z0-9_.]`, renamed consistently in the gold call. Not `func_1`
  placeholders: true random strings.
- **Parameter names** -> random strings length 4-10, renamed in schema and gold
  arguments.
- **Default values**: when the gold argument equals the schema default (the model
  could cheat by copying), the default is perturbed (int +1..4, float +rand, string
  -> random 5 chars) and substituted into the description and query. Kills
  default-value memorization.
- **Descriptions are never masked.** That is the whole point: with names gone, the
  only remaining signal is the description text, so the model must read the schema.
- **Masking ratio**: dataset (xlam-60k + 7.5k irrelevance) is replicated 3x
  (202,500 rows), shuffled, each row masked all-or-nothing with p = 2/3
  (code comment: `masking ratio p=1-1/3=0.67`). Tool list is re-padded with
  duplicates and shuffled after masking.
- **Irrelevance augmentation**: 7,500 rows sampled from xlam-60k with the correct
  function REMOVED from the candidate list and the label replaced by an empty list
  (https://huggingface.co/datasets/MadeAgents/xlam-irrelevance-7.5k). Ablation:
  ~10% irrelevance share is optimal.

### Training and gains

- Trainer: LLaMA-Factory SFT, **LoRA r=32 on all modules, lr 5e-5, cosine, 1 epoch,
  cutoff 2048, batch 4x2, ZeRO-2** (from `scripts/train.sh`; the paper publishes no
  hyperparameters). Hammer2.0 bases: Qwen2.5; Hammer2.1: Qwen2.5-Coder-Instruct.
- Masking attribution: no single BFCL delta published, but (a) under test-time
  name obfuscation xLAM-1.3B drops ~12 F1 points while Hammer-1.5B drops ~4-5;
  (b) masking-ratio ablation on API-Bank (different naming conventions than
  training): full masking ~0.84-0.87 F1 vs no masking ~0.75-0.80, i.e. **roughly
  6-9 F1 points of out-of-convention generalization**, while on Seal-Tools
  (similar naming) masking is neutral. Higher ratio = better generalization.
- Hammer2.1-0.5b: BFCL v3 overall **45.02** (single-turn AST 69.12, live 62.46,
  irrelevance 74.47, multi-turn 2.88). The best published sub-1B tool-caller.

**Directly applicable to us?** Yes, and cheaply. We train on xlam-60k gold + our
own traces with a fixed tool set; a 0.8B will memorize `rag_search`/`web_fetch`
names and default args exactly the way xLAM models memorized theirs. The recipe is
~100 lines in `build_dataset.py`. One caveat: for OUR fixed deployed toolset we
want the model to also know the real names, hence keep p well below 1 (Hammer's
2/3 on a replicated dataset means every sample is seen both ways; replication does
the same for us).

---

## 3. ToolACE: self-evolving APIs + complexity targeting + dual verification

Paper: https://arxiv.org/abs/2409.00920 (ICLR 2025). Model:
https://huggingface.co/Team-ACE/ToolACE-8B

- **Tool Self-Evolution Synthesis**: 26,507 synthetic APIs. Speciation (hierarchical
  API context tree extracted from pretraining docs), adaptation (sample subtrees per
  API), evolution (LLM synthesizes new APIs with mutations: new params, constraints,
  type changes; generated APIs feed back as examples).
- **Complexity curriculum, the clever part**: sample complexity is measured by the
  TARGET model's loss on the sample. The generator (user/assistant/tool multi-agent
  loop) is steered to keep dialogs inside the band the target model finds neither
  trivial nor impossible. Ablation: a medium-complexity 60k subset beats both the
  easy and the hard subsets.
- **Dual-layer verification**: rule layer (schema compliance, required params,
  regex formats, call/response consistency, executability) + model layer
  (hallucinated argument values, task completion, response/API alignment).
  Ablation: full verification > rule-only > none, and this is their most decisive
  component.
- **Training**: LLaMA-3.1-8B-Instruct, LoRA r=16 alpha=32, lr 1e-4, warmup 0.1,
  cosine, batch 48, 3 epochs. BFCL v3 (09/2024) 59.22 vs GPT-4-turbo 59.49:
  GPT-4-level with an 8B LoRA.
- Their scaling study fine-tunes Qwen-1.5 0.5B-7B and shows gains at every size
  (exact small-size scores are figure-only). Follow-ups: ToolACE-2 (68.39 BFCL v3),
  ToolACE-R (iterative model-aware curriculum, AAAI 2026,
  https://arxiv.org/abs/2504.01400), ToolACE-DEV (self-evolution for lightweight
  models, https://arxiv.org/abs/2505.07512), ToolACE-MT
  (https://arxiv.org/abs/2508.12685).

**What moved the needle**: verification first, complexity targeting second, API
diversity third (accuracy rises monotonically with API cluster count, mostly via
better relevance/irrelevance detection). All three are data properties, not
training-algorithm properties.

---

## 4. The RL-for-search wave: Search-R1, ReSearch, R1-Searcher, DeepResearcher, ZeroSearch

The 2025 recipe family that taught 3B/7B models to interleave `<search>` and
reasoning. What follows is the distilled engineering, then the sub-1B evidence.

### Loss masking of retrieved tokens: consensus, and the one non-negotiable

Every major recipe masks retrieved/observation tokens out of the policy-gradient
loss; the model is never trained to produce text it did not choose.

| Recipe | Masks observations? | Evidence |
|---|---|---|
| Search-R1 | Yes ("retrieved token masking") | Ablation, Qwen2.5-7B-base: avg EM **0.431 with masking vs 0.343 without** (~25% relative), plus stability. https://arxiv.org/abs/2503.09516 |
| ReSearch | Yes (mask retrieval results in loss) | https://arxiv.org/abs/2503.19470 |
| R1-Searcher / ++ | Yes (mask `<begin_of_documents>` spans) | https://arxiv.org/abs/2503.05592 |
| DeepResearcher | Yes (observations excluded) | https://arxiv.org/abs/2504.03160 |
| ZeroSearch | Yes, own ablation confirms | https://arxiv.org/abs/2505.04588 |
| StepSearch / AutoRefine | Yes | https://arxiv.org/abs/2505.15107, https://arxiv.org/abs/2505.11277 |

Our SFT already masks to assistant turns (`train_on_responses_only`) and
`train_multiturn._assistant_logprob` masks correctly; the verifiers-driven
`train_grpo_multiturn` path must be audited to guarantee the same.

### Reward design: what worked and what did not

- **Outcome metric: F1 or capped cover-EM, not strict EM.** ZeroSearch: EM reward
  caused reward hacking, "excessively long answers to increase the chance of
  including the correct answer"; they switched to F1. R1-Searcher++ used cover-EM
  with a 10-word answer cap for the same reason.
- **Format reward: small and only for weak starts.** The Search-R1 follow-up study
  (https://arxiv.org/abs/2505.15117) is the definitive reference: a format term
  with lambda_f = 0.2 lifts Qwen2.5-3B-base PPO from 0.303 to 0.389 avg EM and
  speeds convergence, but HURTS instruct models (3B-instruct GRPO 0.336 -> 0.319),
  and too-large lambda_f overfits to format.
- **Intermediate retrieval rewards (substring-EM on raw retrieved docs): useless to
  harmful.** Same study, Table 2: adding it drops 3B PPO 0.389 -> 0.340. What DOES
  help is rewarding evidence the model itself surfaces: AutoRefine's bonus when the
  gold answer appears inside the model's own `<refine>` block (+0.029 avg, and the
  refinement gets ~20% better), and David-GRPO's evidence-coverage term (below).
- ReSearch: F1 with a 0.1 format floor. DeepResearcher: -1 bad format else F1.
  StepSearch: step-level information-gain minus redundancy penalty on re-retrieved
  docs (fixes the repeated-identical-query failure mode). R1-Searcher stage 1
  rewards merely INVOKING retrieval (+0.5) plus format (+0.5) with no answer term,
  then stage 2 switches to answer F1 with format as a penalty. That two-stage split
  is the cheapest "teach the reflex first" curriculum on record.

### Algorithm and scale

- No consensus winner. Search-R1: GRPO converges faster, PPO is more stable, GRPO
  showed late-training reward collapse; final best checkpoints similar. ZeroSearch
  at 3B: REINFORCE 34.47 > GRPO 33.17 > PPO 32.67. R1-Searcher/++: REINFORCE++.
  Three independent reports of GRPO collapse in the search setting (Search-R1,
  2505.15117 on R1-distilled starts, StepSearch at higher LR); the failure is
  formalized as Lazy Likelihood Displacement (https://arxiv.org/abs/2512.04220,
  regularizer gives +45.2% over vanilla GRPO at 3B).
- Typical scale: Qwen2.5-3B/7B, batch 256-512, group 5 (Search-R1/ReSearch) to 16
  (DeepResearcher, R1-Searcher), lr 1e-6, KL beta 0.001, 200-500 steps, max 4-10
  tool calls, retriever = local E5 over 2018 Wikipedia, top-3. NQ+HotpotQA train
  is the standard data mix; ReSearch used MuSiQue only.
- **Base vs instruct**: at 3B/7B base catches up to instruct (Search-R1). Below
  3B it does not (see next).
- ZeroSearch's contribution is cost: a fine-tuned 3B-14B LLM SIMULATES the search
  engine, with a noise curriculum (noise probability rises on an exponential
  schedule, base b=4, slow early / fast late); matches training against real
  Google at ~1/16 the cost. Also a warning in the follow-up study: training
  against a noisy/weak search engine teaches the model to STOP searching.

### Sub-3B evidence: where recipes break, and the two fixes that work

- **Bare Search-R1 collapses below ~1.5B.** DGPO (https://arxiv.org/abs/2508.20324):
  Qwen2.5-0.5B-Instruct starts at 0.006 avg EM; PPO/GRPO destabilize by ~step 800
  (sparse rewards, all-zero groups). David-GRPO (https://arxiv.org/abs/2601.21699)
  reproduces: Search-R1-style training at 0.5B scores literal 0.0 EM on all six
  benchmarks; standard GRPO under a low budget never leaves the zero-reward regime.
  Tree-GRPO saw base-model degeneration at 1.5B and models that stop retrieving
  entirely (zero search actions), answering from parametric memory.
- **Fix 1, distillation-guided RL (DGPO)**: KD cold start from a teacher's
  task-guided outputs, then PPO with selective KL-to-teacher applied only on
  incorrect rollouts. 0.5B: 0.006 -> 0.329 avg EM, approaching its 3B teacher
  (0.353) and beating it on 3 of 7 datasets. Notably, plain SFT warm-start + RL
  barely helped (0.275 -> 0.289, paper v4): the soft-distribution KD and the
  in-loop teacher KL are what carried it.
- **Fix 2, expert injection + evidence reward (David-GRPO)**: inject ONE off-policy
  expert trajectory into each GRPO group (needs only a handful of expert demos
  total), reward R = 0.5 * evidence-coverage (retrieved-docs vs annotated support
  set) + 0.5 * outcome, plus prefix continuation from the last evidence-gaining
  step. 4x RTX 3090, 144 rollouts/step. 1.5B: HotpotQA 24.8 EM (vs 12.9 for
  low-budget Tree-GRPO); 0.5B: 10.8 HotpotQA where Search-R1-style is 0.0.
- Perspective for the north star: even at 3B, Search-R1's multi-hop numbers are
  modest (MuSiQue 0.049, Bamboogle 0.088, HotpotQA 0.284 at 3B-base), and the
  shaped-reward follow-ups (StepSearch 3B HotpotQA 0.329, AutoRefine 3B avg 0.405)
  earn their gains from denser rewards, not more compute. A 0.8B should be pointed
  at single-hop (NQ/PopQA/SimpleQA-band) where Search-R1-3B gets 0.406 NQ, not at
  MuSiQue.

### The transferable 0.8B recipe (synthesis)

1. Never RL from base; start from the SFT+KD checkpoint (instruct-grade start).
2. Mask observation tokens from the loss (non-negotiable, 25% relative at 7B and
   the difference between learning and collapse lower down).
3. F1 or 10-word-capped cover-EM outcome; format term ~0.2 only while format
   errors are still common; no substring rewards on raw retrieved text.
4. Densify: evidence-coverage term (we HAVE gold supporting facts in
   HotpotQA/2Wiki seeds) and/or R1-Searcher-style stage-1 invoke-reward.
5. Inject one gold-verified teacher trajectory per GRPO group (we already generate
   these in `gen_qa_traces`), or DGPO-style selective teacher-KL, to escape the
   all-zero-reward regime.
6. Small groups (5-8), lr ~1e-6, KL beta ~0.001, watch for GRPO likelihood
   collapse; REINFORCE++/PPO as fallback.
7. Local deterministic retrieval during training (our chroma/rag.py plays the role
   of Search-R1's E5+wiki18); noisy web search early teaches a small model to stop
   searching.

---

## 5. Jan-nano-4B and Lucy-1.7B (Menlo): RLVR-only, but read the fine print

Papers: https://arxiv.org/abs/2506.22760 (Jan-nano), https://arxiv.org/abs/2508.00360
(Lucy). Models: https://huggingface.co/Menlo/Jan-nano, https://huggingface.co/Menlo/Lucy

- **Jan-nano-4B**: Qwen3-4B + multi-stage RLVR using DAPO, explicitly NO SFT.
  Three stages: (1) 8K ctx, tool-usage mechanics; (2) 8K, answer correctness;
  (3) 40K, context extension. "Force non-thinking" to stop overthinking (their
  ablation: 4B non-think 71.0 beats 8B think 62.2 on a SimpleQA subset).
  Training data: **10,325 MuSiQue-Ans samples** (67.8% 2-hop). Training
  environment is NOT live web: a local RAG server simulating search
  (E5-base-v2 + FAISS + MiniLM reranker) with `websearch` and `scrape` tools.
  SimpleQA 80.7 (Jan-nano-128k: 83.2) evaluated with mcp-server-serper (Google).
- **Lucy-1.7B**: Qwen3-1.7B, same 10,325 MuSiQue samples, RLVR only. Rewards:
  binary substring correctness, XML/format validity, tool-execution success, a
  visit/search-ratio term (penalize excessive querying, reward actually opening
  documents), and an "efficient thinking" length reward shaped as a skew-normal
  over think-token count (mu=35, sigma=150, alpha=-5). Stage 1 gates components
  logarithmically; stage 2 is a binary all-must-pass gate. SimpleQA 78.3.
  Relevant finding for us: **inverse test-time scaling**, more thinking does not
  help a 1.7B that lacks the base knowledge to fill it, and Lucy failed mainly at
  query formulation for unfamiliar entities.
- **Fine print**: all numbers are self-evaluated on their own Serper-backed
  MCP harness; the judge model, DAPO hyperparameters, batch/rollout counts, LR,
  and steps are not published; the companion `deep-research` repo that held the
  eval methodology is now a 404. No independent reproduction exists. And the
  later family reversed course on SFT: Jan-v1-4B (SimpleQA 91.1 claimed) is
  two-stage SFT-then-RLVR, and Jan-v1-edge (1.7B, ~83 claimed) is SFT-distilled
  from Jan-v1 then RLVR (https://huggingface.co/janhq/Jan-v1-edge). The
  "no SFT needed" story quietly became "distill first, then RLVR" as they pushed
  quality and smaller sizes, which matches the DGPO finding.

Takeaway for us: their durable ideas are (a) train in a cheap local simulated
search env, (b) multi-stage rewards (mechanics -> correctness), (c) explicit
anti-overthinking length shaping at small scale, (d) distill-then-RL for the edge
model. Their headline numbers are not independently verified.

---

## 6. Abstention training: R-Tuning, When2Call, adaptive retrieval

- **R-Tuning** (https://arxiv.org/abs/2311.09677, NAACL 2024): single pass of the
  model over its own training set, split into known (answered correctly) vs
  unknown, append "I am sure/unsure" (or replace unknown answers with refusals),
  plain SFT. Works at 3B (multi-task avg 61.09 vs 58.24 vanilla) but gains grow
  with scale; nothing sub-1B published. The knowledge-boundary probe must be run
  on the STUDENT, which is exactly how our planned self-probing recipe is framed.
- **When2Call** (https://arxiv.org/abs/2504.18851, NVIDIA, NAACL 2025): the direct
  numbers for tool-abstention training on a small model (Mistral-NeMo-Minitron-4B):
  - SFT on public tool data: When2Call F1 29.7 (BFCL Live AST 57.9)
  - SFT with When2Call train mixed in: 48.1, but BFCL Live AST regresses 6.2
    points (57.9 -> 51.7)
  - SFT then **RPO on When2Call preference pairs: 51.0, with a smaller BFCL
    regression (54.0, i.e. -3.9 vs -6.2) and improved BFCL Irrelevance**
  Preference pairs: chosen = correct response type, rejected = wrong type or a
  corrupted tool call (missing required param / corrupted value / dropped call),
  1:1 mix. DPO works with the released `train_pref` split (CC-BY-4.0).
  Lesson: train abstention as a PREFERENCE stage, not by mixing into SFT.
- **Adaptive retrieval / "know when to search"**: Adapt-LLM
  (https://arxiv.org/abs/2404.19705) SFTs a `<RET>` token using the model's own
  zero-shot correctness as the label (R-Tuning logic applied to retrieval,
  beats always-retrieve on PopQA). SR-RAG (https://arxiv.org/abs/2504.01018)
  binds the decision to knowledge verbalization, 20-40% fewer retrievals at equal
  or better accuracy (smallest model 3.8B). MASH
  (https://arxiv.org/html/2510.01152) gets abstention as a FREE by-product of a
  per-search cost penalty in RL at 3B. Abstain-R1 (2026,
  https://arxiv.org/html/2604.17073) SFT-cold-start + GRPO with
  0.3 refusal / 0.7 verified-clarification reward at 3B.
- **Honest gap**: no published result trains the abstain/search decision inside a
  sub-1B generator. Closest transferable evidence: When2Call RPO at 4B and the
  770M external router of Adaptive-RAG (https://arxiv.org/abs/2403.14403).
  AbstentionBench's finding that reasoning-tuning HURTS abstention (~24%) says we
  should measure abstention after every reasoning-heavy stage, not once.

---

## 7. Distillation: logits for structure, short traces for small students

### Logit-KD and tool-calling / structured outputs

- No paper cleanly A/Bs off-policy soft-label KD vs SFT on schema exactness. The
  best evidence is adjacent but consistent:
  - **Qwen3's strong-to-weak distillation** (https://arxiv.org/pdf/2505.09388),
    0.6B-14B students: off-policy response distillation, then ON-policy logit KL
    on student rollouts. Claim: distillation "significantly outperforms RL in
    performance and training efficiency", ~1/10 GPU hours, and improves pass@64
    where RL does not. The closest published analogue to our exact setting
    (same-tokenizer Qwen teacher, sub-1B student).
  - **Thinking Machines on-policy distillation**
    (https://thinkingmachines.ai/blog/on-policy-distillation/): per-token reverse
    KL on student-sampled trajectories, ~9-30x cheaper than RL/SFT routes to the
    same quality; dense per-token signal is "unhackable" relative to outcome RL.
  - Production endorsements of plain logit-KD at ~1B: Gemma 2/3 pretraining
    distillation (https://arxiv.org/pdf/2408.00118), Llama 3.2 1B/3B trained with
    8B/70B logits as token-level targets
    (https://pytorch.org/blog/llama-into-torchtune/).
  - Structured-output-specific (2026): "Extrapolation Cliff in On-Policy
    Distillation of Near-Deterministic Structured Outputs"
    (https://arxiv.org/pdf/2605.08737): a 1.7B student reaches parity with an 8B
    SFT baseline on JSON tasks, BUT parse validity collapses sharply past a
    critical optimization threshold. Watch format validity DURING on-policy KD,
    not just at the end. Failure-mode fixes in
    https://arxiv.org/html/2603.25562v2 (teacher top-K local support matching,
    +19.8% over sampled-token OPD).
- Net: our cached top-k KD is well supported; the literature says its bigger
  payoff comes when it goes ON-policy (student rollouts, reverse-KL/top-K
  matching), which is exactly the `onpolicy_distill` + flywheel slot, and that at
  sub-1B distillation is the primary lever with RL as the finisher, not the
  reverse.

### Reasoning-trace distillation at small scale

- **s1** (https://arxiv.org/abs/2501.19393) and **LIMO**
  (https://arxiv.org/abs/2502.03387): 1k/817 curated long-CoT samples work on
  32B bases ONLY; neither paper tests small bases. The tiny-data recipe elicits
  latent ability; sub-1B bases have little to elicit.
- **Small Model Learnability Gap** (https://arxiv.org/abs/2502.12143): students
  <=3B learn better from SHORT, simple CoT and from weaker teachers;
  Qwen2.5-3B-Instruct MATH: long-CoT SFT 56.2 vs short-CoT 61.0 (Mix-Long 64.7).
  **Mix Distillation: long:short at 1:4** (alpha=0.2, shown optimal; same ratio
  for strong:weak teacher) recovers +7-8 points over long-only.
- **DeepSeek-R1-Distill-1.5B**: what worked at 1.5B was BULK (800K traces) plain
  SFT, three orders of magnitude more data than s1. And R1's own comparison:
  32B RL-from-base 47.0 AIME vs 32B distilled 72.6, "smaller models relying on
  large-scale RL... may not achieve distillation performance"
  (https://arxiv.org/html/2501.12948v1).
- 0.8B-specific: Compress-Distill (https://arxiv.org/html/2606.05988) tested a
  Qwen3.5-0.8B-Base student: raw traces 0.528 vs compressed 0.500-0.506 vs
  answer-only 0.390. Keep reasoning spans, keep them SHORT; never answer-only.
- RL-from-base at 0.5B collapses (no correct rollouts to reinforce,
  https://arxiv.org/pdf/2511.04902); cold-start SFT "unlocks RL" at 3B
  (https://arxiv.org/pdf/2505.22334). Converges with DGPO and our own
  GRPO-from-base < SFT measurement. Our curriculum order (SFT -> KD -> RL) is the
  one the literature backs; the mistake would be expecting RL to do the lifting.

---

## 8. What is realistically achievable under 1B

- **BFCL v3**: best published sub-1B is **Hammer2.1-0.5b at 45.02 overall**
  (single-turn AST 69.12, live 62.46, irrelevance 74.47, multi-turn 2.88).
  xLAM-2-1b (58.90) is really 1.5B. Nothing under 1B has cracked multi-turn
  (~25% of v3 weight); the proven path to multi-turn at small scale is verified
  multi-turn trajectory data (APIGen-MT). Realistic 0.8B target: **single-turn
  AST/live in the 60s, overall v3 in the 40s; past ~50 requires multi-turn
  progress no sub-1B has published.**
- **SimpleQA-with-search**: no sub-1B number exists. Lucy-1.7B's 78.3 is the
  smallest, self-evaluated. Interpolating from the DGPO/David-GRPO single-hop
  results and Lucy's failure mode (query formulation for unfamiliar entities),
  a 0.8B with a good retrieval stack landing anywhere in the 40-65 band on
  SimpleQA-with-search would be state of the art for its size, and even 30+
  would demonstrate the retrieval-lift thesis (closed-book is ~1-3%).
- **Search-RL QA (EM)**: at 0.5B the published ceiling is DGPO's 0.329 7-dataset
  avg (with teacher support) and David-GRPO's 10.8 HotpotQA; at 1.5B, 24.8-29.5
  HotpotQA. Our 0.8B sits between; single-hop NQ/PopQA/TriviaQA is where the
  lift is claimable, multi-hop stays a diagnostic (consistent with our F1~0
  HotpotQA measurement and with RESEARCH_BENCHMARKS.md).
- The niche nobody has filled: a sub-1B model with BOTH a solid BFCL single-turn
  score AND a demonstrated SimpleQA/NQ retrieval-lift. That intersection is the
  publishable result.

---

## Comparison table

| Model / method | Size | Method | Key trick | Result |
|---|---|---|---|---|
| xLAM-1b-fc-r | 1.35B | SFT+DPO on APIGen 60k | 3-stage verify (format/exec/semantic) | BFCL v1 74.41 / v2 75.43; v3 25.12 |
| xLAM-2-1b-fc-r | ~1.5B (labeled 1b) | full-FT SFT on APIGen-MT + 60k | verified multi-turn trajectories, 28->70% blueprint pass via feedback loop | BFCL v3 58.90, multi-turn 43.12, tau 21.8 |
| xLAM-2-70b | 70B | same | same | BFCL v3 78.19 (rank 1, 03/2025) |
| Hammer2.1-0.5b | 0.5B | LoRA SFT, 1 epoch | function/param-name masking p=0.67 + 10% irrelevance rows | BFCL v3 45.02 (best sub-1B); multi-turn 2.88 |
| Hammer-7b | 7B | same | same | BFCL 83.92 (09/2024); +6-9 F1 OOD naming from masking |
| ToolACE-8B | 8B (LoRA r16) | SFT on synthetic verified data | 26.5k self-evolved APIs, target-loss complexity band, dual verification | BFCL v3 59.22 ~= GPT-4-turbo 59.49 |
| Search-R1 | 3B/7B | PPO/GRPO, EM reward | retrieved-token loss masking (0.431 vs 0.343) | 7B avg EM 0.431 (+41% vs RAG); 3B 0.303 (+20%) |
| Search-R1 follow-up | 3B-14B | PPO/GRPO | format reward lambda 0.2 for base starts; retrieval reward harmful | 3B base 0.303 -> 0.389 |
| ReSearch | 7B/32B | GRPO, F1 + format floor | observation masking; MuSiQue-only train | ~+15.8 avg over RAG baselines |
| R1-Searcher | 7B/8B | REINFORCE++, two-stage | stage 1 rewards invoking retrieval only | HotpotQA 0.654 cover-EM |
| ZeroSearch | 3B/7B | REINFORCE, F1 | LLM-simulated search engine + exponential noise curriculum (b=4) | 3B avg EM 34.47 >= real-Google training, ~1/16 cost |
| StepSearch | 3B/7B | step-wise PPO | information-gain minus redundancy step reward | 3B HotpotQA 0.329 vs Search-R1 0.272 |
| AutoRefine | 3B/7B | GRPO | reward gold-in-<refine> evidence, not raw retrieval | 3B avg 0.405 vs 0.312 |
| DeepResearcher | 7B | GRPO, real web | web transfer; local-RAG-trained models transfer poorly | +7.2 MBE OOD vs local-RAG training |
| DGPO | 0.5B | KD cold start + PPO + selective teacher-KL | teacher KL only on incorrect rollouts | 0.006 -> 0.329 avg EM (teacher 3B: 0.353) |
| David-GRPO | 0.5B/1B/1.5B | GRPO + expert injection | 1 expert trajectory per group + evidence-coverage reward | 1.5B HotpotQA 24.8 EM; 0.5B 10.8 where baseline is 0.0 |
| Jan-nano-4B | 4B | multi-stage DAPO RLVR, no SFT | local simulated-search training env; force non-thinking | SimpleQA+MCP 80.7 (self-eval) |
| Lucy | 1.7B | RLVR only | skew-normal think-length reward (mu=35); visit/search ratio | SimpleQA+MCP 78.3 (self-eval) |
| Jan-v1-edge | 1.7B | SFT-distill from Jan-v1, then RLVR | distill-then-RL (reversal of "no SFT") | SimpleQA ~83 (self-eval) |
| When2Call RPO | 4B/8B | SFT then RPO on preference pairs | corrupted-call rejected samples | F1 29.7 -> 51.0; BFCL drop 3.9 vs 6.2 for SFT-mixing |
| R-Tuning | 3B-13B | self-probe + refusal SFT | model-specific knowledge boundary labels | +2.85 multi-task AP at 3B |
| Qwen3 distill | 0.6B-14B | off-policy + on-policy logit KD | distillation replaces RL at 1/10 GPU hours | beats RL incl. pass@64 |
| R1-Distill-Qwen-1.5B | 1.5B | bulk SFT, 800K traces | volume, not curation, at small scale | AIME24 28.9 pass@1 |
| Mix Distillation | 0.5B-3B | SFT mix | long:short CoT 1:4 for <=3B students | +7-8 MATH points vs long-only |

---

## ACTIONABLE: top 5 changes to our pipeline, ranked by expected gain

Ranking logic: retrieval-lift is the north star and multi-turn RL is its only
demonstrated lever at this scale, so the RL survival kit ranks first even though
masking augmentation is cheaper.

### 1. Small-model RL survival kit for the multi-turn env (expected gain: the difference between GRPO collapsing and working)

The literature is unambiguous that our current single-step-GRPO-then-multi-turn
plan will hit the all-zero-reward collapse at 0.8B unless we add teacher support
and denser rewards. Changes, in order:
- Confirm observation-token masking in the verifiers path of
  `train_grpo_multiturn.py` (the self-contained `train_multiturn.py` already
  masks; Search-R1's ablation says this alone is ~25% relative).
- Switch trajectory outcome from EM toward F1 or 10-word-capped cover-EM in
  `env.py::outcome_reward` (ZeroSearch/R1-Searcher++ anti-hacking findings).
- Add an evidence-coverage term: fraction of gold supporting facts present in the
  union of retrieved observations (we have supporting facts in HotpotQA/2Wiki
  seeds; David-GRPO weights it 0.5).
- Inject one gold-verified teacher trajectory (from `gen_qa_traces` output) into
  each GRPO group as an off-policy member, David-GRPO style; and/or DGPO-style
  selective KL-to-teacher on incorrect rollouts (the 27B teacher is already
  resident for KD).
- Keep format reward ~0.2 only until format errors are rare, group size 5-8,
  lr 1e-6, KL 0.001; fall back to REINFORCE++/PPO on GRPO likelihood collapse.
Effort: ~1-2 weeks. Files: `env.py`, `rewards.py`, `train_grpo_multiturn.py`,
`train_multiturn.py`, `gen_qa_traces.py` (emit trajectories in group-injectable
form).

### 2. Hammer-style function masking + irrelevance augmentation (expected gain: +5-9 points on OOD tool naming, cheap insurance against xLAM memorization)

Port the verified recipe into `build_dataset.py` as an augmentation pass:
replicate rows ~3x, mask each replica with p~=2/3 (function names -> random
strings 5-15 chars, param names 4-10 chars, perturb defaults that match the gold
argument, leave descriptions intact, shuffle/pad tool list), and add ~10%
irrelevance rows built by dropping the gold tool from the candidate list with an
empty-call label (we already have squad_neg for no-tool; this adds the
wrong-toolset case, which is what BFCL irrelevance measures). Known payoff at
exactly 0.5B scale (Hammer2.1-0.5b, best published sub-1B).
Effort: ~2-3 days including re-export and an A/B on `bench_ab` + `eval_bfcl`
irrelevance. Files: `build_dataset.py` (+ tests), `export_dataset.py` gates.

### 3. Rebalance the curriculum toward distillation as the primary lever (expected gain: RL-level quality at ~1/10 the RL compute, per Qwen3)

Qwen3's strong-to-weak pipeline (0.6B student included), DeepSeek-R1's distill-vs-RL
comparison, DGPO, and Jan-v1-edge all converge: at sub-1B, distill first and
hardest, use RL only to finish. Concretely:
- Promote `onpolicy_distill` + flywheel from "exposure-bias fix" to a first-class
  stage between KD and GRPO: reverse-KL (or teacher top-K support matching) on
  student-sampled trajectories, monitoring parse/schema validity per step (the
  extrapolation-cliff failure mode is format collapse under aggressive OPD).
- Cap reasoning-span length in traces: teachers emit long CoT, and <=3B students
  learn better from short traces; mix long:short ~1:4 (`gen_qa_traces` already
  preserves reasoning_content; add a compression/length-mix step in
  `build_dataset.py`, and keep `--reasoning-weight` on the short spans).
Effort: ~1 week (mostly plumbing OPD into the flywheel + a length-mix flag).
Files: `onpolicy_distill.py`, `train_kd.py`, `build_dataset.py`,
`gen_qa_traces.py`.

### 4. When2Call preference stage for abstention (expected gain: +20 F1-class improvement on when-NOT-to-call, with roughly half the BFCL regression of SFT-mixing)

Add a short preference-optimization stage (DPO, or RPO if we adopt it) on
nvidia/When2Call `train_pref` (CC-BY-4.0), plus our own pairs: chosen =
gold-verified call or abstention, rejected = corrupted call (drop required arg /
wrong value / hallucinated tool), mirroring NVIDIA's construction. NVIDIA's own
baselines show mixing When2Call into SFT costs ~6 BFCL Live AST points while the
preference stage costs only ~3.9 while gaining abstention AND BFCL irrelevance
(watch our own BFCL AST during this stage either way). This directly trains what
our faithfulness/abstention GRPO rewards only nudge, and When2Call MCQ is already
on our eval shortlist, giving a clean before/after.
Effort: ~3-4 days (a `train_dpo.py` on TRL is small; pair-construction reuses
`rewards.py` corruption logic). Files: new `train_dpo.py`, `build_dataset.py`
(pair emission), `docs/DATASETS.md`.

### 5. Retarget RL seeds and rewards to the single-hop band + local-sim curriculum (expected gain: a claimable retrieval-lift instead of noise at F1~0)

Our own measurements and every sub-3B datapoint say multi-hop HotpotQA is above
the 0.8B's RL-reachable band, while NQ/PopQA/SimpleQA-band single-hop is where
small models show 40-70 point lifts. Concretely: make NQ-open/PopQA-style
single-hop the PRIMARY seed source for `gen_qa_traces` and the multi-turn env
(HotpotQA/2Wiki stay as the hard tail and diagnostics), order rollout data
easy -> hard (R1-Searcher difficulty buckets by rollout success count), and keep
training retrieval deterministic and local (our chroma stack is the analogue of
the E5+wiki18 setup every reproducible recipe uses; Jan-nano trained entirely on
a local simulated search env). Optionally add ZeroSearch-style noise injection
late in training for robustness.
Effort: ~2-3 days (seed-source flag exists; add nq/popqa sources + difficulty
bucketing). Files: `gen_qa_traces.py`, `agentic_qa.py`, `env.py` (curriculum
ordering), `configs/qa_retrieval.jsonl`.

Honorable mentions (do later, lower expected gain): xLAM-style order-shuffling and
multi-format output augmentation in `build_dataset.py`; ToolACE-style
target-loss complexity filtering of traces (keep the band the 0.8B finds neither
trivial nor impossible); Toucan-1.5M as a multi-turn data layer once masking-aug
is in; MASH-style per-search cost penalty in `env.py` once the model over-searches
(today it under-searches).
