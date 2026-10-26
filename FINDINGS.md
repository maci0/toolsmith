# toolsmith: complete findings

One authoritative retrospective of the whole project: what was tried, what it
measured, what worked, what did not, and why. Every number here is measured, not
projected. Detailed docs are cross-referenced; this is the single "everything"
page. Live status: `STATUS.md`. One-page result: `RESULTS.md`.

## The thesis (proven)

Do not store knowledge in a tiny model's weights. Store the *skill of retrieving
it*. A 0.8B model cannot hold the world, so make it an excellent tool-caller and
let web search + RAG + a large context be its memory.

North-star metric: **retrieval-lift** = tool-augmented accuracy minus closed-book
accuracy. It isolates the skill (gathering) from the thing we deliberately do not
train (memorized facts).

## Headline result (firm, n=100, bootstrap 95% CI)

Base **Qwen3.5-0.8B** + tool/retrieval harness, DuckDuckGo backend, `contains`
metric, paired bootstrap 95% CI (2000 iters), n=100 per benchmark:

| Benchmark | closed-book | tool-augmented | retrieval-lift | 95% CI |
|---|---|---|---|---|
| SimpleQA-Verified | 0.020 | 0.620 | **+0.600** | [0.50, 0.70] |
| TriviaQA | 0.150 | 0.740 | **+0.590** | [0.48, 0.69] |
| PopQA | 0.160 | 0.510 | **+0.350** | [0.25, 0.45] |
| NQ-open | 0.120 | 0.320 | **+0.200** | [0.10, 0.30] |
| **mean** | | | **+0.435** | all CIs > 0 |

Every lift is positive and every CI lower bound is above zero: the retrieval-lift
is **statistically significant**, not directional, on all four single-hop QA sets.
No published sub-1B SimpleQA-with-search number exists; the closest peers
(Lucy-1.7B 78.3, Jan-nano-4B ~80) are 2-5x the parameters. Data:
`outputs/multibench_n100.json`. Reproduce: `TS_SEARCH_BACKEND=duckduckgo
python scripts/multibench.py --limit 100`.

Metric honesty: exact-match (EM) lift is ~0 everywhere. Not because retrieval
fails, but because the 0.8B answers in free-form ("Paris is the capital") while
the gold is a short span ("Paris"), so strict string-equality never fires.
`contains`/token-F1 is the right metric; a proper EM needs a normalized or
semantic-judge match (a GLM semantic-judge pass is wired via
`scripts/multibench.py --judge`).

Judge validation (GLM-5.2 semantic match, n=100 per benchmark, same run for both
metrics, `outputs/multibench_judge.json`):

| Benchmark | contains-lift | judge-lift | judge 95% CI |
|---|---|---|---|
| SimpleQA-Verified | +0.610 | **+0.730** | [0.64, 0.81] |
| TriviaQA | +0.560 | +0.510 | [0.41, 0.61] |
| PopQA | +0.410 | **+0.490** | [0.39, 0.59] |
| NQ-open | +0.230 | **+0.300** | [0.20, 0.40] |
| **mean** | **+0.453** | **+0.507** | |

(This is a separate run from the headline table above, so its `contains` column
differs slightly: +0.453 here vs +0.435 there. Live web search is
nondeterministic, so per-run contains wobbles a few points; both runs land the
same conclusion.)

The semantic judge reads the mean lift *higher* than `contains` (+0.507 vs
+0.453), so the retrieval-lift is not a substring artifact: it survives a
stricter, meaning-aware grader. `contains` is a conservative floor. Judge beats
contains on 3 of 4 sets; TriviaQA is the lone exception (judge +0.510 < contains
+0.560), and that gap is downward-biased by judge-API 500s during TriviaQA's tool
pass that fall back to 0 (which only lowers the judge tool score, never inflates
it). Every judge-lift CI lower bound is still above zero.

### Multi-hop tail (2-4 hop): the lift persists, does not collapse

The headline sets are single-hop. The prior expectation was that a 0.8B is
capacity-floored on multi-hop (HotpotQA end-to-end F1 ~0). Measured on `contains`
(n=100, DuckDuckGo, paired bootstrap 95% CI):

| Benchmark | hops | closed-book | tool-augmented | retrieval-lift | 95% CI |
|---|---|---|---|---|---|
| HotpotQA | 2 | 0.190 | 0.420 | **+0.230** | [0.12, 0.34] |
| MuSiQue | 2-4 | 0.010 | 0.200 | **+0.190** | [0.11, 0.28] |
| **mean** | | | | **+0.210** | both CIs > 0 |

The retrieval-lift **survives multi-hop**: both lifts are positive with CI lower
bounds above zero. On MuSiQue the model knows essentially nothing closed-book
(0.010) and tools carry it to 0.200 (a real +0.190), so retrieval genuinely helps
even on the hardest 2-4 hop compositions. Two honest caveats: (1) the lift
**shrinks with hop depth**, from a single-hop mean of +0.453 to a multi-hop mean
of +0.210; (2) the *absolute* multi-hop tool score stays low (MuSiQue 0.200), so
the 0.8B is still capacity-limited on composition, retrieval just moves it off the
floor. Data: `outputs/multibench_multihop.json`. The F1~0 prior was for
exact-match; `contains` captures the partial-but-correct answers EM misses.

## The deliverable

**base Qwen3.5-0.8B + the tool/retrieval harness + 262K native context.** No
fine-tune ships; the base is the asset (see the experiment ledger for why).

- 8 Docker-sandboxed tools: `current_time`, `rag_search`, `research`,
  `web_search`, `web_fetch`, `code_exec`, `shell_exec`, `delegate`.
- Two isolation tiers: disposable per-call containers for untrusted code/shell;
  a pooled egress-only net tier for web (`toolsmith/sandbox.py`).
- Retrieval stack: multi-query + hybrid BM25/dense (RRF) + rerank, bge/e5
  embeddings; working-memory curation + self-consistency at inference time.
- Emits qwen3_coder XML tool calls; a gemma `call:name{...}` parser is also wired
  (multi-model).
- Serve: `python -m toolsmith.serve` (self-contained loop) or vLLM endpoint
  (`scripts/serve_vllm.sh`); GGUF/llama.cpp export for tiny deploys. See
  `DEPLOY.md`, `scripts/demo.sh`.

## Experiment ledger: no training approach beats the base

Every method measured on the SAME SimpleQA-Verified retrieval-lift.

| Approach | lift | verdict |
|---|---|---|
| **base Qwen3.5-0.8B** | **+0.533 to +0.600** | the asset |
| SFT (939 gold-verified traces) | +0.367 | improves static tool-call *format* (name_acc 0.536->0.679) but narrows agentic retrieval |
| logit-KD (Qwen3.6-27B teacher) | <= base | no gain |
| multi-turn RL, 6 steps | +0.367 | below base |
| multi-turn RL, 15 steps | +0.300 | worse |
| multi-turn RL, 100 steps | +0.133 | **monotonic collapse** - killed the 200-step run |
| gemma-4-E2B base (2B-class) | +0.367 | a bigger base LOSES to Qwen 0.8B |
| gemma-4-E2B SFT | +0.000 | defective run (train_loss ~18, adapter inert); directional only |

Key conclusions:
- **RL actively harms the 0.8B** at feasible scale (monotonic 0.60 -> 0.30 ->
  0.13). Fragile advantages + weak reward at 0.8B; more steps = worse. Beating the
  base would need a different order of compute (hundreds of steps, large rollout
  batch = days of live-web rollouts) or a from-scratch minimal-knowledge pretrain.
- **Base size is not the free lever.** gemma-4-E2B (2B-class) trails Qwen3.5-0.8B;
  Qwen3.5's native tool-calling is genuinely strong sub-1B.
- **SFT's paradox:** it improves the *static* tool-call format but overwrites the
  base's exploration policy, so net agentic lift drops. The only training shape
  with a real chance is behavior-preserving (KL-anchored) format SFT or on-policy
  self-distillation on the base's own good trajectories (see `docs/IMPROVEMENTS.md`).

## Long-context: 262K ships free; 2M is an infra wall, precisely characterized

Needle-in-a-haystack recall, base model, GB10:

| length | recall | note |
|---|---|---|
| 32K / 128K / 262K | 1.00 | native, zero training |
| 524K (YaRN, no continued-pretrain) | 0.33 | positions never trained |
| 1M (YaRN, no continued-pretrain) | 0.00 | |

262K is real out of the box. Extending via continued-pretrain hit a chain of
walls; the fixes are real and reusable, the ceiling is hardware:

1. **Data loading** (4 bugs): pg19 loading-script removed -> `emozilla/pg19`
   parquet; HF streaming httpx client-closed -> pre-download shards + stream local;
   `huggingface-cli download` deprecated to a no-op -> `hf download`.
2. **LM-head logits** = [1, seq, 152064] = 79GB@262K (155/310/620GB at
   512K/1M/2M). **SOLVED:** in-repo chunked cross-entropy
   (`toolsmith/train_longctx.py` `chunked_ce_loss`) - never materializes the full
   logit tensor (~2.5GB peak). Validated numerically (`--selftest`) and on-GPU
   (logits/loss identical to stock); trains at 128K, loss 1.86 == stock 1.94.
3. **mRoPE clobber** (loss 15.4): the old code overwrote Qwen3.5's native mRoPE
   (`mrope_interleaved`, `mrope_section [11,11,10]`, rope_theta 1e7,
   partial_rotary 0.25) with a generic YaRN block. **FIXED:** preserve native rope
   (unsloth's `max_seq_length` handles extension). Loss 15.4 -> 1.86.
4. **Dense causal mask** = 256GB@512K: the stack materialized an explicit
   [seq,seq] mask for the softmax layers. `attention_mask=None` did not avoid it;
   `flex_attention` is unsupported for `qwen3_5`. **SOLVED:** built flash-attn
   2.8.3 from source for the GB10 (Blackwell aarch64 sm_121, torch 2.12+cu130,
   image `toolsmith-gb10-fa`, `docker/Dockerfile.flash`) -> `flash_attention_2`
   uses `is_causal`, no mask tensor.
5. **Activation memory** = O(seq): the binding limit. Gradient checkpointing keeps
   O(seq x layers) boundary activations; 128K trains at ~47GB, 384K and 512K both
   OOM at ~121GB. Even the checkpointed forward (Identity-head trick: run the full
   model with `lm_head` swapped to `nn.Identity` to avoid full logits while keeping
   unsloth's checkpointing) cannot bring 512K under 128GB.

**Honest ceiling (measured):** on a single 128GB GB10, trainable continued-pretrain
length is ~256K, essentially the 262K the base already serves natively. 128K trains
at ~47GB; 320K, 384K, and 512K all spike the box to 0-avail memory. The activation
term grows steeply with sequence and the GB10's memory is **unified** (GPU mem ==
system RAM), so there is no separate CPU pool to offload activations to - the
standard long-context-training escape hatch does not exist here. 512K/1M/2M need
**multi-device** activation sharding (FSDP / tensor or context parallel /
ring-attention). **No >262K adapter was trained, saved, or needle-evaluated; none
is claimed.** flash-attn + chunked-CE + the mRoPE fix are real, reusable primitives
for a future multi-device run.

**Can we get to 0.5M (512K)?** Two answers:
- *Serving/inference at 512K: yes, now.* Inference needs no backward/optimizer, so
  512K fits the GB10 easily. Patch YaRN (`python -m toolsmith.longctx --model <dir>
  --target 524288`) and serve with `flash_attention_2`. Caveat: needle recall at
  524K without continued-pretrain is ~0.33 (vs 1.00 at 262K native) - it attends
  over 512K but far-position retrieval degrades.
- *Trained 512K (native-quality recall): needs multi-device.* Measured: 320K
  training already maxes one GB10; 512K is out of reach on a single device.

**Box-safety note (learned twice):** a `>300K` training step spikes unified memory
to 0 *faster than a 20s watchdog poll*, and at 0-avail the watchdog itself cannot
fork `docker kill` (it is starved too) - so even the watchdog-protected launcher
did not save the box; sshd wedged and needed the kernel OOM-killer / a power-cycle.
Rule, hardened: **do not run >200K continued-pretrain on a single GB10 at all**;
use multi-device or inference-only for >262K. Long-context smokes still go through
`scripts/run_longctx_gb10.sh` (the `<6GB` watchdog helps for *gradual* growth, not
a spike-to-0).

## Bugs found and fixed (correctness)

- **serve.py silent base-eval trap:** LoRA-adapter dirs loaded via
  `AutoModelForCausalLM.from_pretrained` silently dropped the adapter on non-plain
  CausalLM archs (gemma multimodal), evaluating the BASE while looking tuned. Fix:
  `_load_model` loads base + `PeftModel` explicitly and asserts `n_lora>0` (fails
  loud). Qwen SFT/RL numbers were never affected (192 modules always attached;
  SFT 0.367 != base 0.533 proves it); only gemma hit the drop.
- **NetPool** did not forward the search-backend env (Brave key never reached the
  egress container) - fixed. Brave then rate-limited at eval load (free tier);
  DuckDuckGo is the reproducible backend.

## Code map (where things live)

- `toolsmith/serve.py` - the agent loop (the product); `_load_model` adapter loader.
- `toolsmith/sandbox.py` - Docker isolation tiers + net pool.
- `toolsmith/agentic_qa.py` - retrieval-lift benchmark harness; `_judge` semantic grader.
- `toolsmith/train_longctx.py` - chunked-CE, mRoPE handling, Identity-head trainer, `--selftest`.
- `toolsmith/train_sft.py`, `train_kd.py`, `train_multiturn.py` - the (non-shipping) training paths.
- `toolsmith/longctx.py` - YaRN config; `eval_longctx.py` - needle ladder.
- `scripts/multibench.py` - multi-benchmark lift + bootstrap CI + `--judge`.
- `scripts/run_longctx_gb10.sh` - watchdog-protected long-ctx launcher.
- `docker/Dockerfile.flash` - flash-attn build for the GB10.

## Honest limits

- Search backend is throttled DuckDuckGo; a Tavily/Brave key would likely raise
  tool scores (the harness forwards the key). The *lift direction* is robust
  regardless.
- `contains` is lenient; the semantic-judge pass (`--judge`) gives the
  phrasing-tolerant correctness number that guards against substring inflation.
- Multi-hop (MuSiQue/HotpotQA) decomposition is where a scaffold most helps a tiny
  model and is not yet measured end-to-end.
- No training approach beat the base at feasible scale; that is the finding, not a
  gap to paper over.

## Doc index

- `README.md` - runnable pipeline + operating doctrine.
- `RESULTS.md` - one-page measured result.
- `STATUS.md` - live progress log (append-only, dated).
- `MODEL_CARD.md` - model card.
- `DEPLOY.md` - serve the shipped asset (transformers + vLLM).
- `docs/ARCHITECTURE.md` - whole system on one page.
- `docs/BENCHMARKS.md` - all measured numbers.
- `docs/CAPABILITIES.md` - what the harness can do.
- `docs/METHODOLOGY.md` - how evals are run.
- `docs/DATASETS.md` - HF-uploadable datasets built.
- `docs/DISTILLATION.md` - the (non-shipping) distillation pipeline.
- `docs/IMPROVEMENTS.md` - ranked roadmap of what to do next.
- `docs/RESEARCH_BENCHMARKS.md`, `docs/RESEARCH_METHODS.md` - the landscape survey.
