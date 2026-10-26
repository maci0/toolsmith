"""Multi-turn agentic RL environment: reward the WHOLE trajectory, not one call.

Single-step GRPO (train_grpo.py) rewards one tool call. This rewards the WHOLE
trajectory: the model searches, reads, refines, answers - tools execute for real
in our Docker sandboxes mid-rollout - and the reward is final-answer correctness
plus tool-use hygiene. That is what trains multi-hop retrieval + recovery, not
just single-call accuracy. The correctness term is programmatic (gold reference,
reusing agentic_qa), so it cannot be gamed by fluent prose; shaping only nudges
the process.

Two interchangeable rollout paths, same reward philosophy:

  1. verifiers path (`load_environment` + `train_grpo_multiturn.py`): the heavy,
     production route. verifiers drives rollouts (usually over vLLM) and hands
     trajectories to a Rubric; veRL / SkyRL are heavier swaps with the same env
     contract. `outcome_reward` + `hygiene_reward` feed the Rubric.
  2. self-contained path (`ToolEnv` + `trajectory_reward` + `train_multiturn.py`):
     no vLLM, no verifiers. Reuses the deployed loop (`AgentRunner.run` +
     `dispatch` + `NetPool`) to execute a trajectory, then scores it with a PURE
     `trajectory_reward`. `ToolEnv.rollout(q, gold, n)` returns n scored
     trajectories whose rewards form a GRPO/RLOO group (advantage = reward minus
     group mean, see `group_advantages`). This is the smallest thing you can plug
     into a REINFORCE loop; `train_multiturn.py` is that minimal starting point.

`trajectory_reward` / `outcome_reward` / `hygiene_reward` are pure functions,
unit-tested in `demo()` on mock data with no model / Docker / GPU.

  # verifiers path:  uv pip install -e ".[rl]"  then see train_grpo_multiturn.py
  # minimal path:    python -m toolsmith.train_multiturn --model outputs/grpo --demo
"""
from __future__ import annotations

import json

from . import config
from .agentic_qa import _norm, contains, em, f1
from .eval import parse_tool_calls
from .rewards import anneal_weight
from .sandbox import NetPool
from .tools import TOOL_NAMES, dispatch, validate_args

MAX_TURNS = 8


def _execute_turn(messages: list, net: NetPool, mcp=None) -> tuple[list, dict]:
    """Given a trajectory whose last message is the assistant's, run its tool
    calls and return the tool-result messages + a per-turn hygiene tally."""
    text = messages[-1].get("content") or ""
    calls = parse_tool_calls(text)
    tally = {"calls": len(calls), "valid": 0, "hallucinated": 0}
    out = []
    for i, c in enumerate(calls):
        if c["name"] not in TOOL_NAMES and not (mcp and mcp.owns(c["name"])):
            tally["hallucinated"] += 1
        res = dispatch(c["name"], c["arguments"], net=net, mcp=mcp)
        tally["valid"] += int(res.ok)
        out.append({"role": "tool", "tool_call_id": f"call_{i}",
                    "content": res.as_content()[:8000]})
    return out, tally


F1_W = 0.7        # token-F1: dense partial credit, the gradient a sub-1B can climb
COVER_W = 0.3     # cover-EM (contains): crisp "said the answer" component
COVER_CAP = 10    # content words: contains() pays out only for answers this short
                  # (ZeroSearch: EM/contains rewards long stuffed answers;
                  #  R1-Searcher++ fixed it with a 10-word cover-EM cap)


def outcome_reward(final_answer: str, gold: str | list[str]) -> float:
    """Correctness of the final answer: token-F1 primary + capped cover-EM.

    F1 gives dense signal (a partially right answer scores > 0), which is what
    keeps a small model out of the all-zero-reward regime; the contains() term
    only counts when the answer stays under COVER_CAP content words, so padding
    the answer with candidates cannot farm it. List golds (nq_open aliases)
    score as the best alias."""
    golds = gold if isinstance(gold, list) else [gold]
    short = len(_norm(final_answer)) <= COVER_CAP
    return max((F1_W * f1(final_answer, g)
                + COVER_W * (contains(final_answer, g) if short else 0)
                for g in golds), default=0.0)


def evidence_coverage(observations: list[str], gold_facts: list[str]) -> float:
    """Share of gold supporting facts covered by the retrieved observations.

    Per fact: the fraction of its content tokens that appear anywhere in the
    union of observation texts; averaged over facts (David-GRPO's evidence
    term, arXiv 2601.21699). Rewards RETRIEVING the right evidence even before
    the model can compose the right answer from it. 0.0 when there are no
    facts to cover."""
    if not gold_facts:
        return 0.0
    seen: set[str] = set()
    for o in observations:
        seen.update(_norm(o))
    per_fact = []
    for fact in gold_facts:
        toks = _norm(fact)
        per_fact.append(sum(t in seen for t in toks) / len(toks) if toks else 0.0)
    return sum(per_fact) / len(per_fact)


def hygiene_reward(tallies: list[dict]) -> float:
    """Shaping: reward valid calls, punish hallucinated tools, punish never
    calling a tool, and apply a small per-step penalty so the model gathers
    EFFICIENTLY instead of looping (a real failure mode for small models)."""
    total = sum(t["calls"] for t in tallies)
    if total == 0:
        return -0.5
    valid = sum(t["valid"] for t in tallies)
    halluc = sum(t["hallucinated"] for t in tallies)
    step_penalty = 0.05 * len(tallies)   # each extra retrieval round costs a little
    return max(-0.5, 0.3 * (valid / total) - 0.5 * (halluc / total) - step_penalty)


def load_environment(dataset, system_prompt: str, net: NetPool, mcp=None):
    """Build a verifiers MultiTurnEnv. `dataset` rows: {question, answer}."""
    import verifiers as vf

    class ToolsmithEnv(vf.MultiTurnEnv):
        def is_completed(self, messages, state, **kw) -> bool:
            if state.get("turns", 0) >= MAX_TURNS:
                return True
            last = messages[-1]
            return last.get("role") == "assistant" and not parse_tool_calls(last.get("content") or "")

        def env_response(self, messages, state, **kw):
            tool_msgs, tally = _execute_turn(messages, net, mcp)
            state.setdefault("tallies", []).append(tally)
            state["turns"] = state.get("turns", 0) + 1
            return tool_msgs, state

    def reward_correct(completion, answer, state, **kw):
        final = completion[-1]["content"] if completion else ""
        return outcome_reward(final, answer)

    def reward_hygiene(state, **kw):
        return hygiene_reward(state.get("tallies", []))

    rubric = vf.Rubric(funcs=[reward_correct, reward_hygiene], weights=[1.0, 0.3])
    return ToolsmithEnv(
        dataset=dataset,
        system_prompt=system_prompt,
        rubric=rubric,
        max_turns=MAX_TURNS,
    )


# --------------------------------------------------------------------------- #
# self-contained path: ToolEnv runs the deployed loop + one PURE trajectory reward
# (no verifiers, no vLLM; feeds the minimal REINFORCE stub in train_multiturn.py)
# --------------------------------------------------------------------------- #

# reward weights (tune per dataset; group-relative advantage rescales anyway)
CORRECT_W = 1.0          # weight on the outcome term (f1 + capped cover-EM): primary
EM_BONUS = 0.5           # exact normalized match, on top of the outcome term
EVIDENCE_W = 0.5         # gold-evidence coverage, when supporting facts exist (David-GRPO)
MAX_REWARDED_CALLS = 6   # cap the call bonus so spamming calls cannot farm reward
# the valid-call bonus weight is NOT a constant: it anneals from rewards.FORMAT_W0
# (~0.2) to 0 with training progress (see rewards.anneal_weight), so late training
# is outcome-dominated instead of format-farming
BAD_OBS_PENALTY = 0.10   # per empty or errored observation (broken retrieval)
GROUNDED_BONUS = 0.20    # answer is supported by some retrieved observation
NO_TOOL_PENALTY = 0.50   # answered from parametric memory with zero tool calls
FREE_STEPS = 4           # assistant steps allowed before the dithering penalty
STEP_PENALTY = 0.05      # per step beyond FREE_STEPS
REWARD_CLAMP = (-1.0, 2.5)  # headroom for outcome + em + evidence so a perfect
                            # trajectory does not saturate away the evidence term


def _trajectory_from_messages(question: str, messages: list, answer: str) -> dict:
    """Reconstruct a scored-ready trajectory from an `AgentRunner.run` message list.

    Reuses the primitives the loop already ran: `validate_args` (the exact
    jsonschema validation tools.py / rewards.py use) for call validity, and the
    "ERROR: " prefix `ToolResult.as_content` emits for a failed tool."""
    calls, observations = [], []
    for m in messages:
        for tc in (m.get("tool_calls") or []):
            fn = tc.get("function", {})
            name = fn.get("name", "")
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args or "{}")
                except json.JSONDecodeError:
                    args = {}
            calls.append({"name": name, "arguments": args,
                          "valid": not validate_args(name, args)})
        if m.get("role") == "tool":
            content = m.get("content", "") or ""
            observations.append({"content": content,
                                 "ok": not content.startswith("ERROR:"),
                                 "empty": not content.strip()})
    num_steps = sum(1 for m in messages if m.get("role") == "assistant")
    return {"question": question, "answer": answer, "calls": calls,
            "observations": observations, "num_steps": num_steps, "messages": messages}


def trajectory_reward(traj: dict, gold: str | list[str], golds_evidence: list[str] | None = None,
                      progress: float = 0.0) -> tuple[float, dict]:
    """Score a full trajectory against a gold answer. Pure: no model / Docker / GPU.

    Returns (reward, breakdown). `traj` is the shape from `_trajectory_from_messages`
    (answer, calls, observations, num_steps). Correctness reuses `outcome_reward`
    so this path and the verifiers Rubric agree on what "correct" means.

    `golds_evidence` (default off): gold supporting facts (HotpotQA/2Wiki
    supporting_facts sentences or titles); when given, retrieval that COVERS
    them earns up to EVIDENCE_W even before the answer is right - the dense
    mid-trajectory signal David-GRPO shows a sub-1B needs. `progress` is the
    training step fraction in [0, 1]; it anneals the format/validity shaping
    (rewards.anneal_weight) so late training is outcome-dominated."""
    answer = traj.get("answer", "") or ""
    calls = traj.get("calls", [])
    observations = traj.get("observations", [])
    num_steps = traj.get("num_steps", len(calls))
    golds = gold if isinstance(gold, list) else [gold]

    # primary: final-answer correctness vs gold (shared outcome metric)
    r = CORRECT_W * outcome_reward(answer, gold)
    b = {"outcome": round(r, 4)}
    if any(em(answer, g) for g in golds):
        r += EM_BONUS
        b["em"] = EM_BONUS

    # dense: retrieved observations cover the gold supporting facts (opt-in)
    if golds_evidence:
        cov = EVIDENCE_W * evidence_coverage([o["content"] for o in observations],
                                             golds_evidence)
        r += cov
        b["evidence"] = round(cov, 4)

    # shaping: used real tools, in valid syntax (capped so it can't be farmed;
    # weight anneals to 0 with progress so format cannot be farmed late either)
    valid_calls = sum(1 for c in calls if c["valid"])
    call_bonus = anneal_weight(progress) * min(valid_calls, MAX_REWARDED_CALLS) / MAX_REWARDED_CALLS
    r += call_bonus
    b["valid_calls"] = round(call_bonus, 4)

    # shaping: retrieval that broke or came back empty
    bad_obs = sum(1 for o in observations if o["empty"] or not o["ok"])
    if bad_obs:
        r -= BAD_OBS_PENALTY * bad_obs
        b["bad_obs"] = round(-BAD_OBS_PENALTY * bad_obs, 4)

    # shaping: the cardinal sin - answered from memory, never retrieved
    if not calls:
        r -= NO_TOOL_PENALTY
        b["no_tool"] = -NO_TOOL_PENALTY

    # shaping: answer grounded in retrieved evidence (contains(obs, answer))
    if answer.strip() and observations and contains(
            " ".join(o["content"] for o in observations), answer):
        r += GROUNDED_BONUS
        b["grounded"] = GROUNDED_BONUS

    # shaping: dithering past the free step budget
    extra = max(0, num_steps - FREE_STEPS)
    if extra:
        r -= STEP_PENALTY * extra
        b["excess_steps"] = round(-STEP_PENALTY * extra, 4)

    lo, hi = REWARD_CLAMP
    reward = max(lo, min(hi, r))
    b["total"] = round(reward, 4)
    return reward, b


def group_advantages(trajectories: list[dict]) -> list[float]:
    """GRPO-style group-relative advantage: reward minus the group mean. (RLOO uses
    the leave-one-out mean instead; swap the baseline here if you prefer that.)"""
    rewards = [t["reward"] for t in trajectories]
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    return [r - mean for r in rewards]


# --------------------------------------------------------------------------- #
# teacher-trajectory injection (David-GRPO, arXiv 2601.21699): one gold-verified
# off-policy exemplar per GRPO group, so the group advantage never flatlines at
# all-zero - the collapse mode that kills bare GRPO below ~1.5B
# --------------------------------------------------------------------------- #


def load_teacher_pool(path: str | None = None) -> list[dict]:
    """Gold-verified teacher traces (gen_qa_traces output, data/raw/qa_traces.jsonl)
    usable as GRPO group exemplars. Returns [] when the file is missing, so
    injection degrades to off rather than crashing."""
    import os
    p = path or str(config.QA_TRACES)
    if not os.path.exists(p):
        return []
    pool = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("gold_verified") and rec.get("gold") and rec.get("messages"):
                pool.append(rec)
    return pool


def teacher_trajectory(question: str, pool: list[dict], golds_evidence: list[str] | None = None,
                       progress: float = 0.0) -> dict | None:
    """Build ONE scored teacher trajectory for a GRPO group. Prefers a teacher
    whose seed question matches `question`; falls back to any teacher, always
    scored against the teacher's OWN gold so the exemplar stays positive.
    Pure over the pool (no model / Docker); None when the pool is empty."""
    rec = next((r for r in pool if r.get("seed") == question), pool[0] if pool else None)
    if rec is None:
        return None
    msgs = rec["messages"]
    answer = next((m.get("content") or "" for m in reversed(msgs)
                   if m.get("role") == "assistant" and not m.get("tool_calls")), "")
    matched = rec.get("seed") == question
    traj = _trajectory_from_messages(rec.get("seed") or question, msgs, answer)
    reward, breakdown = trajectory_reward(traj, rec["gold"],
                                          golds_evidence if matched else None, progress)
    # gold_verified means gen_qa_traces already checked this final answer against
    # gold at generation time, so credit the outcome term in full: teachers write
    # verbose prose that token-F1 under-scores, and an exemplar that is not
    # clearly positive cannot pull a flat-zero group. Shaping terms still apply,
    # so a clean teacher outranks a sloppy one.
    boost = CORRECT_W - breakdown["outcome"]
    if boost > 0:
        reward = min(REWARD_CLAMP[1], reward + boost)
        breakdown["outcome"] = CORRECT_W
        breakdown["total"] = round(reward, 4)
    traj.update(gold=rec["gold"], reward=reward, breakdown=breakdown, teacher=True)
    return traj


def inject_teacher(group: list[dict], question: str, pool: list[dict],
                   golds_evidence: list[str] | None = None, progress: float = 0.0) -> list[dict]:
    """Return `group` plus one teacher trajectory (unchanged when the pool is
    empty). The teacher's high reward pulls the group mean up, giving every
    student rollout a real advantage signal even when all students score 0."""
    t = teacher_trajectory(question, pool, golds_evidence, progress)
    return group + [t] if t is not None else group


class ToolEnv:
    """Runs the student's real agentic loop and scores whole trajectories.

    Owns an `AgentRunner` (the deployed loop) and a `NetPool` (Docker egress
    sandboxes). Context-manager so the pool is torn down:

        with ToolEnv("outputs/grpo") as env:
            trajs = env.rollout("Who won the 2024 Booker Prize?", "Samantha Harvey", n=8)
            adv = group_advantages(trajs)

    Pass an existing `net` to share one pool across many questions (cheaper)."""

    def __init__(self, model_dir: str, net: NetPool | None = None):
        from .serve import AgentRunner  # lazy: pulls torch / transformers
        self.runner = AgentRunner(model_dir)
        self._net = net
        self._owns_net = net is None

    def __enter__(self) -> "ToolEnv":
        if self._net is None:
            self._net = NetPool().__enter__()  # lazy: needs docker
        return self

    def __exit__(self, *exc) -> None:
        if self._owns_net and self._net is not None:
            self._net.__exit__(*exc)
            self._net = None

    def run(self, question: str, gold: str, temperature: float = 0.0,
            golds_evidence: list[str] | None = None, progress: float = 0.0) -> dict:
        """Execute one trajectory and attach its reward. temperature>0 for diverse
        rollouts (a GRPO/RLOO group needs variance); 0.0 for greedy eval."""
        if self._net is None:
            raise RuntimeError("ToolEnv used outside its context manager (no net pool)")
        res = self.runner.run(question, self._net, temperature=temperature)
        traj = _trajectory_from_messages(question, res["messages"], res["answer"])
        reward, breakdown = trajectory_reward(traj, gold, golds_evidence, progress)
        traj.update(gold=gold, reward=reward, breakdown=breakdown)
        return traj

    def rollout(self, question: str, gold: str, n: int, temperature: float = 1.0,
                teacher_pool: list[dict] | None = None,
                golds_evidence: list[str] | None = None, progress: float = 0.0) -> list[dict]:
        """n scored trajectories for one question - a GRPO/RLOO group. Sampled
        (temperature=1.0) so rewards vary and advantages are informative.
        `teacher_pool` (load_teacher_pool): append one gold-verified teacher
        trajectory to the group, David-GRPO style."""
        group = [self.run(question, gold, temperature=temperature,
                          golds_evidence=golds_evidence, progress=progress)
                 for _ in range(n)]
        if teacher_pool:
            group = inject_teacher(group, question, teacher_pool, golds_evidence, progress)
        return group


def demo() -> None:
    # pure reward logic, no model/lib needed
    assert outcome_reward("Berlin", "Berlin") == 1.0
    assert outcome_reward("I think Paris", "Berlin") < 0.2
    assert outcome_reward("Berlin", ["Paris", "Berlin"]) == 1.0  # best over gold aliases

    # F1-blend ordering: exact > loose hit > partial-F1 > stuffed-long > wrong.
    # F1 is the dense term (partial credit); contains() only pays under COVER_CAP
    # words, so stuffing candidates into a long answer cannot farm the cover-EM.
    exact = outcome_reward("Samantha Harvey", "Samantha Harvey")
    loose = outcome_reward("It was Samantha Harvey", "Samantha Harvey")
    partial = outcome_reward("Harvey", "Samantha Harvey")
    stuffed = outcome_reward("Samantha Harvey " + "or maybe some other candidate " * 4,
                             "Samantha Harvey")
    wrong_o = outcome_reward("Paul Lynch", "Samantha Harvey")
    assert exact == 1.0 and exact > loose > partial > 0.0, (exact, loose, partial)
    assert stuffed < loose and wrong_o == 0.0, (stuffed, loose, wrong_o)

    # evidence coverage: per-fact token overlap vs the union of observations
    obs_texts = ["Samantha Harvey wrote Orbital.", "The prize was awarded in 2024."]
    assert evidence_coverage(obs_texts, ["Samantha Harvey", "Orbital 2024"]) == 1.0
    assert evidence_coverage(obs_texts, ["completely absent fact"]) == 0.0
    assert evidence_coverage([], ["Samantha Harvey"]) == 0.0
    assert evidence_coverage(obs_texts, []) == 0.0           # no facts -> term is off
    assert evidence_coverage(obs_texts, ["Samantha Harvey", "absent zzz"]) == 0.5
    assert evidence_coverage(["Samantha"], ["Samantha Harvey"]) == 0.5  # half the fact

    assert hygiene_reward([]) == -0.5                       # never called a tool
    assert hygiene_reward([{"calls": 2, "valid": 2, "hallucinated": 0}]) > 0
    assert hygiene_reward([{"calls": 1, "valid": 0, "hallucinated": 1}]) < 0

    # full-trajectory reward on mock trajectories (no model / Docker / GPU)
    def _obs(text, ok=True):
        return {"content": text, "ok": ok, "empty": not text.strip()}

    def _call(name, args, valid=True):
        return {"name": name, "arguments": args, "valid": valid}

    gold = "Samantha Harvey"
    good = {"answer": "Samantha Harvey",
            "calls": [_call("web_search", {"query": "2024 Booker Prize winner"})],
            "observations": [_obs("The 2024 Booker Prize was won by Samantha Harvey for Orbital.")],
            "num_steps": 2}
    wrong = {"answer": "Paul Lynch",
             "calls": [_call("web_search", {"query": "booker prize"})],
             "observations": [_obs("An unrelated page about literary prizes.")],
             "num_steps": 2}
    from_memory = {"answer": "Samantha Harvey", "calls": [], "observations": [], "num_steps": 1}

    r_good, b_good = trajectory_reward(good, gold)
    r_wrong, _ = trajectory_reward(wrong, gold)
    r_mem, b_mem = trajectory_reward(from_memory, gold)
    # correctness dominates: right answer >> wrong answer
    assert r_good > r_wrong, (r_good, r_wrong)
    # grounding + EM + valid-call shaping all fired on the good trajectory
    assert b_good.get("grounded") == GROUNDED_BONUS and b_good.get("em") == EM_BONUS, b_good
    assert b_good["valid_calls"] > 0, b_good
    # no-tool penalty applies even to a textually correct memorized answer, and it
    # costs vs actually retrieving the same answer (the retrieval-first thesis)
    assert b_mem.get("no_tool") == -NO_TOOL_PENALTY and r_good > r_mem, (b_mem, r_good, r_mem)

    # errored / empty observations penalize
    broken = {**good, "observations": [_obs("boom", ok=False), _obs("")]}
    r_broken, b_broken = trajectory_reward(broken, gold)
    assert b_broken["bad_obs"] < 0 and r_broken < r_good, b_broken
    # excessive steps penalize
    r_long, b_long = trajectory_reward({**good, "num_steps": FREE_STEPS + 3}, gold)
    assert b_long["excess_steps"] < 0 and r_long < r_good, b_long
    # invalid tool calls earn no call bonus
    _, b_inv = trajectory_reward({**good, "calls": [_call("web_search", {}, valid=False)]}, gold)
    assert b_inv["valid_calls"] == 0.0, b_inv
    # group advantage centers on the group mean
    adv = group_advantages([{"reward": 1.0}, {"reward": 0.0}, {"reward": -1.0}])
    assert abs(sum(adv)) < 1e-9 and adv[0] > adv[2], adv

    # evidence term (opt-in): covering the gold supporting facts pays extra
    r_ev, b_ev = trajectory_reward(good, gold, golds_evidence=["Samantha Harvey", "Orbital"])
    assert b_ev["evidence"] == EVIDENCE_W and r_ev > r_good, b_ev
    r_uncov, b_uncov = trajectory_reward(wrong, gold, golds_evidence=["Samantha Harvey"])
    assert b_uncov.get("evidence", 0.0) == 0.0, b_uncov      # nothing covered, no pay
    assert "evidence" not in b_good                          # default off

    # format-weight annealing: the valid-call bonus decays with training progress
    v0 = trajectory_reward(good, gold, progress=0.0)[1]["valid_calls"]
    v5 = trajectory_reward(good, gold, progress=0.5)[1]["valid_calls"]
    v1 = trajectory_reward(good, gold, progress=1.0)[1]["valid_calls"]
    assert v0 > v5 > v1 == 0.0, (v0, v5, v1)                 # outcome-dominated late

    # teacher injection (David-GRPO): one gold-verified exemplar joins the group
    q = "Who won the 2024 Booker Prize?"
    pool = [
        {"seed": "other question", "gold": "Elsewhere", "gold_verified": True,
         "messages": [{"role": "user", "content": "other question"},
                      {"role": "assistant", "content": "Elsewhere"}]},
        {"seed": q, "gold": gold, "gold_verified": True,
         "messages": [
             {"role": "user", "content": q},
             {"role": "assistant", "content": "", "tool_calls": [
                 {"id": "1", "function": {"name": "web_search",
                  "arguments": '{"query": "2024 Booker Prize winner"}'}}]},
             {"role": "tool", "content": "The 2024 Booker Prize was won by Samantha Harvey."},
             {"role": "assistant", "content": "Samantha Harvey"}]},
    ]
    students = [{"reward": 0.0}, {"reward": 0.0}]            # the all-zero collapse case
    group = inject_teacher(students, q, pool)
    assert len(group) == 3 and group[-1].get("teacher"), group[-1].get("breakdown")
    t = group[-1]
    assert t["gold"] == gold and t["answer"] == "Samantha Harvey"  # matched seed preferred
    assert t["reward"] > 1.0, t["breakdown"]                 # positive exemplar
    g_adv = group_advantages(group)
    assert g_adv[0] < 0 < g_adv[-1]                          # flat-zero group now has signal
    # a verbose gold-verified teacher (low token-F1) still lands as a positive
    # exemplar: outcome is credited in full because generation verified it
    verbose_pool = [{"seed": q, "gold": gold, "gold_verified": True,
                     "messages": [
                         {"role": "user", "content": q},
                         {"role": "assistant", "content":
                          "**Samantha Harvey.** She won the 2024 Booker Prize for her "
                          "novel Orbital, set aboard the International Space Station."}]}]
    tv = teacher_trajectory(q, verbose_pool)
    assert tv["breakdown"]["outcome"] == CORRECT_W and tv["reward"] > 0.4, tv["breakdown"]
    # unmatched question falls back to any teacher, scored against ITS OWN gold
    fb = teacher_trajectory("never seen before", pool)
    assert fb is not None and fb["gold"] == "Elsewhere" and fb["teacher"]
    assert inject_teacher(students, q, []) == students       # empty pool: no-op
    assert teacher_trajectory(q, []) is None

    print("env reward demo ok")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    demo()  # env has no standalone run mode; --demo is the self-check
