"""Observation compression: distill a big tool result to the spans that matter.

A 0.8B model drowns in raw web pages / search dumps even with a 1M window - it
can attend to length but can't reason well over noise. So the HARNESS compresses
every large observation to query-relevant spans before feeding it back. This is
one of the biggest levers for a small retrieval-first model.

Default is cheap extractive scoring (term overlap) - no model, no latency. Swap
in a summarizer model later by replacing compress_observation; the interface is
stable. Training should use compressed observations so train/serve match.
"""
from __future__ import annotations

import re
import string

_ARTICLES = {"a", "an", "the", "of", "to", "in", "is", "and", "or", "for", "on"}
_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def _terms(s: str) -> set[str]:
    s = s.lower().translate(str.maketrans("", "", string.punctuation))
    return {w for w in s.split() if w not in _ARTICLES and len(w) > 2}


def compress_observation(text: str, query: str, max_chars: int = 2000) -> str:
    """Keep the highest query-overlap sentences, in original order, under budget."""
    if len(text) <= max_chars:
        return text
    q = _terms(query)
    if not q:
        return text[:max_chars]
    sents = [s.strip() for s in _SPLIT.split(text) if s.strip()]
    scored = []
    for i, s in enumerate(sents):
        overlap = len(_terms(s) & q)
        if overlap:
            scored.append((overlap, i, s))
    scored.sort(key=lambda x: (-x[0], x[1]))
    picked, size = [], 0
    for _, i, s in scored:
        if size + len(s) > max_chars:
            continue
        picked.append((i, s))
        size += len(s) + 1
    if not picked:  # nothing overlapped -> head fallback
        return text[:max_chars]
    picked.sort()
    return " ".join(s for _, s in picked)


def demo() -> None:
    text = ("Paris is the capital of France. " * 1 +
            "The weather is often mild. " * 50 +
            "The Eiffel Tower was completed in 1889. " * 1 +
            "Random filler about nothing. " * 50)
    out = compress_observation(text, "when was the Eiffel Tower completed", max_chars=200)
    assert "1889" in out                    # relevant span kept
    assert "Random filler" not in out       # noise dropped
    assert len(out) <= 220
    # short text passes through
    assert compress_observation("short", "q") == "short"
    print("compress demo ok")


if __name__ == "__main__":
    demo()
