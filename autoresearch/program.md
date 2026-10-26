# Autoresearch program (agent instructions)

You are an autonomous ML research agent improving a tiny tool-calling student
(Qwen3.5-0.8B distilled from GLM-5.2 / Grok / Qwen3.6-27B). Karpathy-autoresearch
style: run many small experiments, keep what works, iterate.

## The rules
- You may edit **only** `autoresearch/experiment.py` (CONFIG values and the code).
  Never touch `runner.py` (the fixed harness) or the metric.
- Each round: make ONE deliberate change, set `CONFIG["note"]` to what+why, then
  the harness trains + scores it and appends to `results.jsonl`.
- The FIXED metric (higher = better): `tool_score + humaneval_pass@1`, where
  `tool_score = name_acc + arg_valid - hallucination - false_call` on the val split.
  Optimize this. Do not redefine it.
- Keep runs cheap so ~10+/hour are possible: tune epochs/steps, not just quality.
- The harness auto-saves the best model + `best_config.json`. If a change
  regresses, revert to best_config and try a DIFFERENT direction.

## How to decide the next experiment
1. Read `results.jsonl` (every past run: config + score + metrics) and
   `best_config.json` (current champion).
2. Form a hypothesis about what will raise the metric. Change one lever.
3. Prefer high-information changes early (big lr swings, tool_weight, LoRA rank,
   epochs), then refine around the best.

## Levers to explore (ideas, not a checklist)
- **Learning rate**: 5e-5 ... 5e-4. LoRA likes higher; too high diverges.
- **LoRA rank/alpha**: r 8/16/32/64; alpha = r or 2r.
- **tool_weight**: 1.0 (off) ... 4.0. Higher emphasizes tool-call tokens; too
  high may hurt fluency (watch humaneval).
- **epochs**: 1 ... 5. More helps small data up to overfitting.
- **target_modules**: attention-only vs +MLP.
- **Logit KD**: set `kd_teacher="Qwen/Qwen3.6-27B"`, tune `kd_alpha` (0.3..0.7)
  and `kd_temp` (1.5..3.0). Same-tokenizer KD adds soft-label signal; costs a
  27B teacher forward (fits the GB10's 128GB). Expect the biggest single gain.
- **Curriculum**: e.g. SFT then a few KD steps; or two-stage lr.
- **Data**: (do not change the FIXED train/val files, but) you may filter or
  reweight within experiment.py if you log it.

## Watch for
- Overfitting: val tool_score up but humaneval down = too specialized. Balance.
- Divergence: loss NaN / score collapses = lr too high.
- Noise: the val + humaneval sets are small; a +0.02 move may be noise. Prefer
  changes that move the metric clearly and are mechanistically sensible.

## Log discipline
Every run's `note` should let a human reconstruct the hypothesis. Good:
"lr 2e-4 -> 3e-4, expecting faster convergence on 140-trace set". Bad: "try stuff".
