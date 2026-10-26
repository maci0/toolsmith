# How to improve toolsmith (ranked, honest)

The findings constrain what "improvement" means here. Two are load-bearing:

1. The base Qwen3.5-0.8B is the strong retriever; **every training pass we tried
   (SFT, logit-KD, RL, gemma) lands at or below it, and RL collapses it.** So the
   lever is *not* "train the LM harder."
2. The north-star (retrieval-lift) is measured at small n; the *direction* is
   solid but the *magnitudes* have wide error bars.

So the improvements below are about (a) making the result credible, (b) raising
the tool-augmented ceiling through the harness, and (c) the one training shape
that might help without collapse. Ranked by expected value / cost.

---

## Tier 1: cheap, high-value (do first, no GPU training)

### 1. Eval rigor (makes the lift numbers publication-grade)
Current: n=15-30, lenient `contains` metric, no confidence intervals. That is
enough to show *direction*, not magnitude. Two of four multibench lifts (PopQA,
NQ at +0.267) are not individually significant at n=15.
- Bump n to 100-200 per benchmark (just eval wall-clock; local AMD while GB10
  trains long-context).
- Report exact-match AND the semantic judge (`--judge`) alongside `contains`, so
  a lucky-substring inflation shows up.
- Add bootstrap 95% CIs on each lift. A lift of +0.27 [CI -0.02, +0.55] is honest;
  a bare +0.27 is not.
- Cost: hours of eval, zero training. Highest credibility gain per token.

### 2. Discriminative retrieval eval (the cleanest proof)
The strongest evidence that knowledge is *retrieved not recalled* is a set of
facts the model cannot have memorized: post-cutoff events, private/synthetic
facts (task #17 built a start). Expand it to n>=100 with paired closed-book vs
tool. closed-book near 0 there is unfakeable; it is a better headline than
SimpleQA because it removes the "maybe it half-knew it" confound.

### 3. Search backend A/B (raise the retrieval ceiling directly)
Tool-augmented accuracy is capped by search quality. We only have a clean
DuckDuckGo number; Brave was rate-limited, Tavily untried. A Tavily key would let
us measure lift under a real retrieval API. If Tavily/Brave lifts SimpleQA from
0.60 to 0.75, that is a bigger, cheaper win than any model change. One env var
(`TS_SEARCH_BACKEND`), already wired end-to-end into the sandbox.

---

## Tier 2: capability, moderate cost (harness, not weights)

### 4. Multi-hop query decomposition
Single-hop QA (SimpleQA/PopQA/NQ) is where the base shines. Compositional
questions (MuSiQue/HotpotQA) need decompose -> retrieve-per-hop -> compose. The
retrieval stack (multi-query + RRF + rerank) exists; add an explicit sub-question
planner in the loop and measure lift on a multi-hop set. This is where a small
model most needs the scaffold, so the lift should be largest.

### 5. Answer-faithfulness gate at inference (not training)
We have a faithfulness/abstention *reward* (train-time). Convert the same signal
to an inference-time gate: after drafting, a cheap self-check "is every claim
supported by a retrieved snippet? if not, retrieve again or abstain." Trades a
few tokens for fewer confident-wrong answers, which directly raises `contains`
precision and abstention accuracy (When2Call is currently 0.24, weak).

### 6. Agentic-loop budget tuning
`MAX_STEPS=8`. Measure lift vs step budget: if most wins land by step 4, tighten
it (faster, cheaper); if hard questions need 10-12, the cap is silently costing
lift. Also measure the wasted-step rate from tool-call parse failures and fix the
top failure mode. Pure harness ROI.

---

## Tier 3: the one training shape that might not collapse

### 7. Behavior-preserving format SFT (KL-anchored)
The SFT paradox: it improves *static* tool-call format (name_acc 0.536 -> 0.679)
but *narrows* agentic retrieval, so net lift drops. Cause is almost certainly the
adapter overwriting the base's exploration policy. Two ways to get the format win
without the retrieval loss:
- KL-anchor the SFT loss to the base (penalize divergence from base logits on
  non-tool tokens), or train at a much lower LR / fewer steps and early-stop on
  *agentic* lift, not train loss.
- Self-distill: rejection-sample the base's OWN successful trajectories and SFT on
  those, so the target distribution is the base's good behavior, not a teacher's
  different one. This is the on-policy flywheel (#12) done right.
This is the only training direction with a real chance; everything else is
harness or eval.

---

## Tier 4: long-context and reach

### 8. Long-context: 262K native is real; 2M needs CP
The 2M continued-pretrain is running (see STATUS.md), but a single GB10 tops out
near 1M (softmax-layer KV cache is the wall). Honest options: report the true
single-node ceiling (likely ~1M) and needle recall there, or add multi-device
ring-attention for a genuine 2M. Also worth testing: is 262K + good RAG chunking
actually better than naive 2M-stuffing for real tasks? Often yes, and it is free.

### 9. Delegate tool (#15, deferred)
Let the 0.8B orchestrate a larger specialist for the hard residual (the questions
it gets wrong even with tools). Measures whether "tiny router + big specialist on
demand" beats "tiny model alone." Keep it optional; it changes the deployment
story (no longer a single sub-1B), so it is a separate product, not this one.

---

## What NOT to do (learned)
- More RL at this scale/recipe: it collapses the 0.8B monotonically (6/15/100
  steps = +0.367/+0.300/+0.133). Do not burn the box on it again without a
  materially different recipe (large rollout batch, hundreds of steps, stable
  reward), which is days of live-web rollouts.
- Chasing a bigger base for free: gemma-4-E2B (2B-class) *lost* to Qwen 0.8B.
  Base size is not the lever; the base's native tool-calling is.
- Reporting `contains`-only lifts as final: add EM + judge + CIs first.
