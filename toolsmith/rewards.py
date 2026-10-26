"""Verifiable rewards for GRPO. Pure functions -> unit-testable, no model needed.

The reward encodes the whole thesis: call a tool when the query needs retrieval,
call the RIGHT tool, with schema-valid args; do NOT answer from memory when a
tool was available. Signal is programmatic (schema + reference), not a learned
reward model, so it cannot be gamed by fluent text.

Components (summed, then clamped to [-1, 1]):
  +0.20 format      exactly one well-formed tool call when one is expected
  +0.30 schema      args validate against the selected tool's JSON schema
  +0.30 tool_match  selected tool == reference tool (when a reference exists)
  +0.20 arg_match   args == reference args
  -1.00 missed      needs retrieval but answered with no tool call (the cardinal sin)
  -0.50 false_call  no tool needed but called one anyway

RETRIEVAL-FIRST extras (pure functions over strings, folded into score_completion
via optional weights, default off so single-step scoring is unchanged):
  faithfulness_reward  answer content grounded in the retrieved observations
                       (+) vs. specifics absent from every retrieval, i.e.
                       hallucination (-)
  abstention_reward    when the model has no grounding, reward saying it must
                       look it up / declining to guess (+) and punish a
                       confident specific answer (-)
Multi-turn trainers (env.py) fold these over a whole trajectory; the single-step
path can enable them per weight.

  anneal_weight        format/validity shaping schedule: ~0.2 early (while the
                       model still fumbles syntax), linearly decaying with
                       training progress so late training is outcome-dominated.
                       The Search-R1 follow-up (arXiv 2505.15117) shows a 0.2
                       format term helps weak starts but hurts once format is
                       learned; env.trajectory_reward consumes this schedule.
"""
from __future__ import annotations

import json
import string

from jsonschema import Draft202012Validator

from .eval import parse_tool_calls

_ARTICLES = {"a", "an", "the"}
_ABSTAIN_MARKERS = (
    "i don't know", "i dont know", "i do not know", "not sure",
    "let me search", "let me look", "let me check", "need to look",
    "need to search", "look it up", "look this up", "search for",
    "i should search", "i'll search", "ill search", "cannot answer",
    "can't answer", "cant answer", "unable to answer", "no information",
    "not enough information", "insufficient information", "i'm not certain",
    "im not certain",
)


FORMAT_W0 = 0.2  # early format/validity shaping weight (2505.15117 lambda_f)


def anneal_weight(progress: float, w0: float = FORMAT_W0, w_min: float = 0.0) -> float:
    """Format-reward annealing: linearly decay a shaping weight from `w0` to
    `w_min` as training progresses. `progress` is the completed step fraction
    (step / total_steps), clamped to [0, 1]. Early on, format/validity shaping
    (~0.2) gives a small model gradient while outcomes are still all-zero; late
    on it must fade so the policy optimizes the outcome, not the ritual."""
    p = min(max(progress, 0.0), 1.0)
    return w0 * (1.0 - p) + w_min * p


def _toks(s: str) -> list[str]:
    """SQuAD-style content tokens: lowercase, strip punctuation and articles.
    Mirrors agentic_qa._norm; kept local so rewards stay a cheap pure module."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    return [w for w in s.split() if w not in _ARTICLES]


def _schema_for(name: str, tools: list[dict]):
    for t in tools:
        if t["function"]["name"] == name:
            return t["function"]["parameters"]
    return None


def faithfulness_reward(answer: str, retrieved_texts: list[str]) -> float:
    """Reward answer content that is supported by the retrieved observations.

    Pure token-overlap grounding check: the share of the answer's content tokens
    that appear in ANY retrieved text. Maps support s in [0,1] to [-1,1] via
    2*s-1, so a fully grounded answer scores +1 and an answer whose specifics are
    absent from every retrieval (hallucination) scores -1. Returns 0.0 when the
    answer asserts nothing (no content tokens) -> nothing to (un)support."""
    a = _toks(answer)
    if not a:
        return 0.0
    grounded = set()
    for txt in retrieved_texts:
        grounded |= set(_toks(txt))
    support = sum(1 for w in a if w in grounded) / len(a)
    return 2.0 * support - 1.0


def _is_abstention(answer: str) -> bool:
    """True when the answer declines to guess: a tool call (looking it up) or a
    prose marker of not-knowing / needing to search."""
    if parse_tool_calls(answer):
        return True
    low = answer.lower()
    return any(m in low for m in _ABSTAIN_MARKERS)


def abstention_reward(answer: str, has_grounding: bool) -> float:
    """Reward calibrated abstention. With NO grounding, saying you need to look
    it up (or issuing a tool call) is correct (+1) and a confident specific
    answer is a hallucination risk (-1). WITH grounding, answer from it: punting
    anyway wastes the turn (-0.5), a substantive answer is fine (0.0)."""
    abstained = _is_abstention(answer)
    if not has_grounding:
        return 1.0 if abstained else -1.0
    return -0.5 if abstained else 0.0


def score_completion(
    text: str,
    tools: list[dict],
    needs_retrieval: bool,
    gold_name: str | None = None,
    gold_args: dict | None = None,
    retrieved_texts: list[str] | None = None,
    has_grounding: bool | None = None,
    w_faith: float = 0.0,
    w_abstain: float = 0.0,
) -> float:
    """Reward one model completion. gold_* optional (reference-free if absent).

    faithfulness / abstention are opt-in: pass their inputs AND a non-zero
    weight to fold them in. With the defaults both are off and the score is
    identical to the schema+reference+reflex signal (backward-compatible)."""
    base = _base_reward(text, tools, needs_retrieval, gold_name, gold_args)
    extra = 0.0
    if w_faith and retrieved_texts is not None:
        extra += w_faith * faithfulness_reward(text, retrieved_texts)
    if w_abstain and has_grounding is not None:
        extra += w_abstain * abstention_reward(text, has_grounding)
    if extra == 0.0:
        return base
    return max(-1.0, min(1.0, base + extra))


def _base_reward(
    text: str,
    tools: list[dict],
    needs_retrieval: bool,
    gold_name: str | None,
    gold_args: dict | None,
) -> float:
    calls = parse_tool_calls(text)
    tool_names = {t["function"]["name"] for t in tools}

    # retrieval reflex: the dominant term
    if not needs_retrieval:
        # a no-tool example: reward staying hands-off
        return -0.5 if calls else 0.5
    if not calls:
        return -1.0  # needed a tool, answered from memory

    r = 0.2 if len(calls) == 1 else 0.05  # format: prefer a single clean call
    p = calls[0]
    if p["name"] not in tool_names:
        return -0.5  # hallucinated tool
    schema = _schema_for(p["name"], tools)
    if schema is not None and not list(Draft202012Validator(schema).iter_errors(p["arguments"])):
        r += 0.3
    if gold_name is not None:
        r += 0.3 if p["name"] == gold_name else 0.0
        if gold_args is not None and p["arguments"] == gold_args:
            r += 0.2
    return max(-1.0, min(1.0, r))


def demo() -> None:
    tools = [{"type": "function", "function": {"name": "web_search",
              "parameters": {"type": "object", "properties": {"query": {"type": "string"}},
                             "required": ["query"], "additionalProperties": False}}}]
    good = '<tool_call>{"name": "web_search", "arguments": {"query": "gdp of france"}}</tool_call>'
    # perfect call vs reference
    assert score_completion(good, tools, True, "web_search", {"query": "gdp of france"}) == 1.0
    # right tool, wrong args -> partial
    s = score_completion(good, tools, True, "web_search", {"query": "other"})
    assert 0 < s < 1.0
    # needed retrieval, answered from memory -> cardinal sin
    assert score_completion("The GDP is 3 trillion.", tools, True) == -1.0
    # no tool needed, stayed hands-off -> positive
    assert score_completion("Paris.", tools, False) == 0.5
    # no tool needed but called one -> penalty
    assert score_completion(good, tools, False) == -0.5
    # hallucinated tool
    bad = '<tool_call>{"name": "ghost", "arguments": {}}</tool_call>'
    assert score_completion(bad, tools, True) == -0.5

    # --- faithfulness: answers supported by retrieval beat hallucinations ---
    docs = ["The GDP of France was about 3.03 trillion USD in 2023."]
    grounded = "The GDP of France was about 3.03 trillion USD in 2023."
    hallucinated = "Napoleon personally owned 47 quadrillion yen of silk."
    assert faithfulness_reward(grounded, docs) > faithfulness_reward(hallucinated, docs)
    assert faithfulness_reward(grounded, docs) > 0        # supported -> positive
    assert faithfulness_reward(hallucinated, docs) < 0    # specifics absent -> negative
    assert faithfulness_reward("", docs) == 0.0           # asserts nothing -> neutral

    # --- abstention: no grounding -> punt beats confident guess ---
    punt = "I don't know, let me search for that."
    guess = "The GDP is exactly 3 trillion dollars."
    assert abstention_reward(punt, has_grounding=False) > abstention_reward(guess, has_grounding=False)
    assert abstention_reward(punt, has_grounding=False) == 1.0
    assert abstention_reward(guess, has_grounding=False) == -1.0
    assert abstention_reward(good, has_grounding=False) == 1.0   # a tool call counts as looking it up
    assert abstention_reward(guess, has_grounding=True) == 0.0   # with facts, answering is fine

    # --- folding into score_completion (opt-in) leaves the base score alone ---
    ans = "Paris is the capital of France."
    base = score_completion(ans, tools, False)
    assert score_completion(ans, tools, False, retrieved_texts=docs) == base  # no weight -> unchanged
    folded = score_completion(ans, tools, False, retrieved_texts=["Paris is the capital of France."],
                              w_faith=0.5)
    assert folded > base  # grounded answer rewarded once faithfulness is switched on

    # --- format-weight annealing: starts at ~0.2, decays monotonically to w_min ---
    assert anneal_weight(0.0) == FORMAT_W0 == 0.2
    assert anneal_weight(1.0) == 0.0
    assert anneal_weight(0.5) == 0.1
    ws = [anneal_weight(i / 10) for i in range(11)]
    assert all(a >= b for a, b in zip(ws, ws[1:])), ws       # monotone non-increasing
    assert anneal_weight(-0.5) == FORMAT_W0                  # clamped below
    assert anneal_weight(2.0) == 0.0                         # clamped above
    assert anneal_weight(1.0, w_min=0.05) == 0.05            # optional floor holds
    print("rewards demo ok")


if __name__ == "__main__":
    demo()
