"""Multi-benchmark retrieval-lift on one model, DDG backend. Loads the model
once and runs tool-augmented + closed-book on each single-hop source, printing a
lift table. This is the variance-robust version of the one-off SimpleQA number.

  TS_SEARCH_BACKEND=duckduckgo python scripts/multibench.py --model Qwen/Qwen3.5-0.8B --limit 50
"""
import argparse
import json

from toolsmith import agentic_qa as aq
from toolsmith.sandbox import NetPool


def score(runner, questions, net, closed, tag="", judge=False):
    """Return aggregate metrics AND per-question 0/1 vectors (for bootstrap CIs).
    With judge=True, also grade each answer with the GLM semantic judge (phrasing-
    tolerant correctness), which is the honest counterpart to lenient `contains`.
    Also returns the raw (question, gold, answer) rows so a re-judge never needs to
    re-run the model."""
    metrics = ["em", "f1", "contains"] + (["judge"] if judge else [])
    per = {k: [] for k in metrics}
    raw = []
    for i, q in enumerate(questions):
        print(f"  {tag} {i + 1}/{len(questions)}", flush=True)   # visible progress
        ans = runner.closed_book(q["question"]) if closed else \
            runner.run(q["question"], net)["answer"]
        gold = q["answer"]
        best = aq._best_over_golds if isinstance(gold, list) else None
        for k, fn in (("em", aq.em), ("f1", aq.f1), ("contains", aq.contains)):
            per[k].append(best(fn, ans, gold) if best else fn(ans, gold))
        if judge:
            gold_s = gold[0] if isinstance(gold, list) else gold
            try:
                per["judge"].append(aq._judge(q["question"], gold_s, ans))
            except Exception as e:              # judge API hiccup: fall back, don't crash the run
                print(f"  [judge error {e}]", flush=True)
                per["judge"].append(0)
        raw.append({"q": q["question"], "gold": gold, "ans": ans})
    n = max(len(questions), 1)
    agg = {k: round(sum(v) / n, 4) for k, v in per.items()}
    return agg, per, raw


def _bootstrap_lift_ci(tool_vec, closed_vec, metric="contains", iters=2000):
    """Paired bootstrap 95% CI for the retrieval-lift (tool - closed) on one metric.
    Tool and closed are evaluated on the SAME questions in the same order, so we
    resample question indices and recompute the mean difference."""
    import random
    t, c = tool_vec[metric], closed_vec[metric]
    n = len(t)
    if n == 0:
        return [0.0, 0.0]
    idx = list(range(n))
    diffs = []
    for _ in range(iters):
        s = [random.choice(idx) for _ in range(n)]   # resample with replacement
        diffs.append(sum(t[j] - c[j] for j in s) / n)
    diffs.sort()
    lo = diffs[int(0.025 * iters)]
    hi = diffs[int(0.975 * iters) - 1]
    return [round(lo, 4), round(hi, 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--sources", nargs="+",
                    default=["simpleqa", "nq", "popqa", "triviaqa"])
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--out", default="outputs/multibench.json")
    ap.add_argument("--judge", action="store_true",
                    help="also grade answers with the GLM semantic judge (needs GLM_API_KEY)")
    a = ap.parse_args()

    from toolsmith.serve import AgentRunner
    runner = AgentRunner(a.model)          # load once
    rows = {}
    with NetPool() as net:
        for src in a.sources:
            qs = aq._load_questions(src, a.limit)
            tool, tool_v, tool_raw = score(runner, qs, net, closed=False,
                                           tag=f"{src}/tool", judge=a.judge)
            closed, closed_v, closed_raw = score(runner, qs, net, closed=True,
                                                 tag=f"{src}/closed", judge=a.judge)
            lift = {k: round(tool[k] - closed[k], 4) for k in tool}
            ci_metrics = ["contains", "em"] + (["judge"] if a.judge else [])
            ci = {k: _bootstrap_lift_ci(tool_v, closed_v, k) for k in ci_metrics}
            rows[src] = {"n": len(qs), "tool": tool, "closed": closed,
                         "lift": lift, "lift_ci95": ci,
                         "raw": {"tool": tool_raw, "closed": closed_raw}}
            j = (f"  JUDGE_lift={lift['judge']:+.3f} CI95{ci['judge']}"
                 if a.judge else "")
            print(f"{src:10} n={len(qs):3}  closed.contains={closed['contains']:.3f}  "
                  f"tool.contains={tool['contains']:.3f}  "
                  f"LIFT={lift['contains']:+.3f} CI95{ci['contains']}{j}",
                  flush=True)

    with open(a.out, "w") as f:
        json.dump({"model": a.model, "rows": rows}, f, indent=2)
    print(f"\nsaved -> {a.out}")
    for metric in (["contains", "judge"] if a.judge else ["contains"]):
        lifts = [r["lift"][metric] for r in rows.values()]
        print(f"mean retrieval-lift ({metric}) over {len(lifts)} benchmarks: "
              f"{sum(lifts) / max(len(lifts), 1):+.3f}")


if __name__ == "__main__":
    main()
