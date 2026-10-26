"""Working-memory curation + self-consistency voting: pure, model-free logic.

Two levers for a small retrieval-first agent, both harness-side (no model):

* CURATION - as the tool loop accumulates observations they pile up in the
  context. A huge window still needs curation: capacity is not usefulness. We
  dedupe near-duplicates, rank by query relevance + recency, tag each with its
  source tool, and keep a bounded budget (top-k or a token budget), dropping the
  least useful. The model then reasons over a ranked, deduped memory, not a raw
  append log.
* VOTING - self-consistency across N independent rollouts. Normalize each final
  answer, pick the majority; break ties toward the answer with the most
  tool-grounding. A small model punches up by agreeing with itself.

Everything here is a pure function over plain data (an Observation is just a
tag + text + order), so it is unit-testable with no gpu/model/docker. serve.py
wires curate() into AgentRunner.run and vote() into run_self_consistent.
"""
from __future__ import annotations

import string
import time
from dataclasses import dataclass, field

_STOP = {"a", "an", "the", "of", "to", "in", "is", "and", "or", "for", "on", "at", "by"}


def _tokens(s: str) -> list[str]:
    s = s.lower().translate(str.maketrans("", "", string.punctuation))
    return [w for w in s.split() if w not in _STOP and len(w) > 2]


def _tokset(s: str) -> set[str]:
    return set(_tokens(s))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


@dataclass
class Observation:
    """One tool result in the loop. `step` is creation order (higher == newer);
    `ts` is a wall-clock stamp for provenance. `content` is immutable evidence."""
    tool: str
    content: str
    step: int
    ts: float = field(default_factory=time.time)

    def tagged(self) -> str:
        """Render with a source-tool + recency tag so the model sees provenance."""
        return f"[{self.tool} #{self.step}] {self.content}"


def _relevance(obs: Observation, q: set[str]) -> int:
    return len(_tokset(obs.content) & q)


def rank(observations: list[Observation], query: str,
         recency_weight: float = 0.3) -> list[tuple[float, Observation]]:
    """Score each observation by query-token overlap plus a recency bonus, both
    normalized to [0,1]. Returns (score, obs) pairs, highest first."""
    if not observations:
        return []
    q = _tokset(query)
    rels = [_relevance(o, q) for o in observations]
    max_rel = max(rels) or 1
    steps = [o.step for o in observations]
    lo, span = min(steps), (max(steps) - min(steps)) or 1
    scored = []
    for o, rel in zip(observations, rels):
        rec = (o.step - lo) / span
        scored.append((rel / max_rel + recency_weight * rec, o))
    scored.sort(key=lambda x: -x[0])
    return scored


def dedupe(ranked: list[tuple[float, Observation]],
           threshold: float = 0.85) -> list[tuple[float, Observation]]:
    """Drop near-duplicate observations, keeping the higher-scored one. Assumes
    `ranked` is already sorted best-first, so the survivor is the better copy."""
    kept: list[tuple[float, Observation]] = []
    kept_toks: list[set[str]] = []
    for score, o in ranked:
        toks = _tokset(o.content)
        if any(_jaccard(toks, kt) >= threshold for kt in kept_toks):
            continue
        kept.append((score, o))
        kept_toks.append(toks)
    return kept


def curate(observations: list[Observation], query: str, k: int = 6,
           token_budget: int | None = None, dedupe_threshold: float = 0.85,
           recency_weight: float = 0.3) -> list[Observation]:
    """Rank -> dedupe -> bound. Returns the kept observations, most useful first.

    Budget is top-`k` by default; pass `token_budget` to cap by cumulative word
    count instead (the tighter of the two wins when both are set). Pure function:
    same inputs, same output, no model."""
    ranked = dedupe(rank(observations, query, recency_weight), dedupe_threshold)
    kept: list[Observation] = []
    used = 0
    for _, o in ranked:
        if k is not None and len(kept) >= k:
            break
        cost = len(o.content.split())
        if token_budget is not None and kept and used + cost > token_budget:
            continue
        kept.append(o)
        used += cost
    return kept


def vote(samples: list[dict], norm=None) -> dict:
    """Majority vote over self-consistency samples.

    Each sample is {"answer": str, "grounding": int}. Answers are normalized
    (default: agentic_qa._norm) so phrasing differences collapse to one bucket.
    The largest bucket wins; ties break toward the bucket with the most total
    tool-grounding, then the earliest sample. Returns the winning raw answer,
    its support count, and agreement fraction."""
    if not samples:
        return {"answer": "", "support": 0, "agreement": 0.0}
    if norm is None:
        from .agentic_qa import _norm as norm
    buckets: dict[str, dict] = {}
    for i, s in enumerate(samples):
        key = " ".join(norm(s.get("answer", "")))
        b = buckets.setdefault(key, {"answer": s.get("answer", ""), "count": 0,
                                     "grounding": 0, "first": i})
        b["count"] += 1
        b["grounding"] += int(s.get("grounding", 0))
    best = max(buckets.values(),
               key=lambda b: (b["count"], b["grounding"], -b["first"]))
    return {"answer": best["answer"], "support": best["count"],
            "agreement": round(best["count"] / len(samples), 4)}


def demo() -> None:
    """Pure-logic self-check: curation dedupes + ranks + respects budget; voting
    picks the majority answer and uses grounding to break ties. No gpu/model."""
    obs = [
        Observation("web_search", "Marie Curie won the Nobel Prize in Physics in 1903", 0),
        Observation("web_fetch", "Marie Curie won the Nobel Prize in Physics in 1903.", 1),  # near-dup
        Observation("rag_search", "unrelated note about quarterly revenue and sales", 2),
        Observation("web_fetch", "Marie Curie also won the Nobel Prize in Chemistry in 1911", 3),
    ]
    query = "which Nobel Prizes did Marie Curie win"

    kept = curate(obs, query, k=6)
    contents = [o.content for o in kept]
    assert len(kept) == 3, contents                       # one near-dup removed
    assert any("1903" in c for c in contents)             # relevant kept
    assert any("1911" in c for c in contents)

    # under budget pressure the least useful (irrelevant note) is dropped first
    top2 = curate(obs, query, k=2)
    assert len(top2) == 2, top2
    assert all("Marie Curie" in o.content for o in top2)  # relevance beats the note
    assert obs[2].content not in [o.content for o in top2]

    # token budget also bounds the kept set
    tight = curate(obs, query, k=6, token_budget=8)
    assert 1 <= len(tight) <= 2, tight

    # ranking puts a high-overlap observation ahead of a low-overlap one
    scored = rank(obs, query)
    assert _relevance(scored[0][1], _tokset(query)) >= _relevance(scored[-1][1], _tokset(query))

    _id = lambda s: s.lower().split()  # tiny stand-in norm, no agentic_qa import
    # majority vote: "Paris" appears 3x, wins outright
    v = vote([{"answer": "Paris", "grounding": 0}, {"answer": "paris", "grounding": 1},
              {"answer": "Paris", "grounding": 0}, {"answer": "Lyon", "grounding": 5}], norm=_id)
    assert v["answer"].lower() == "paris" and v["support"] == 3, v
    assert v["agreement"] == 0.75

    # tie (2 vs 2): grounding decides -> the better-grounded bucket wins
    v2 = vote([{"answer": "Berlin", "grounding": 1}, {"answer": "Berlin", "grounding": 1},
               {"answer": "Munich", "grounding": 9}, {"answer": "Munich", "grounding": 9}],
              norm=_id)
    assert v2["answer"] == "Munich", v2
    print("working_memory demo ok")


if __name__ == "__main__":
    demo()
