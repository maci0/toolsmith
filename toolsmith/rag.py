"""Local RAG retriever. Host-side (our code, local vector store -> no sandbox needed).

Dense embeddings come from a sentence-transformers model (config.EMBED_MODEL,
default BAAI/bge-small-en-v1.5). We embed explicitly on both sides rather than
relying on chroma's bundled ONNX default, because retrieval models want an
ASYMMETRIC prefix: the query and the document are encoded differently (see
embed_prefix). This needs torch on whatever box runs ingest/query; the import
stays lazy so the pure-logic path below carries no heavy dependency.

CAVEAT: the vector index is embedder-specific. Embeddings from different models
are not comparable (and all three supported ones happen to be 384-dim, so a
mismatch would NOT raise, it would silently corrupt ranking). After changing
config.EMBED_MODEL the collection MUST be rebuilt: `python -m toolsmith.ingest --reset`.

Retrieval stack (all model-independent, opt-in behind flags so the default path
stays byte-identical for existing traces):

  - multi-query expansion  : rule-based paraphrase/sub-queries (expand=True).
                             Upgrade: an LLM rewriter (HyDE) that hypothesises a
                             passage and embeds that instead of these heuristics.
  - hybrid dense + BM25     : reciprocal-rank fusion of the dense ranking
                             with a rank-bm25 keyword ranking (hybrid=True).
                             Falls back to dense-only if rank-bm25 is absent.
  - reranking               : token-overlap + normalised dense score (rerank=True).
                             Upgrade: a cross-encoder (e.g. bge-reranker) scoring
                             (query, passage) pairs directly.

The pure-logic pieces (expand_query, rrf, dedupe_hits, rerank_hits) take plain
data and need no chroma; `python -m toolsmith.rag --demo` self-checks them.
"""
from __future__ import annotations

import re
from functools import lru_cache

from . import config

# --- tokenisation shared by BM25, keyword expansion, and rerank overlap ---
_STOP = frozenset((
    "a an the of to in on for and or is are was were be been being this that these "
    "those it its as by at with from how what why when where who which do does did "
    "not no yes can could would should will may might about into over under then than"
).split())


def _tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", (text or "").lower())]


# ---------------------------------------------------------------------------
# Embedding (lazy: sentence-transformers pulls torch, only load when embedding)
# ---------------------------------------------------------------------------
def embed_prefix(model_name: str, *, is_query: bool) -> str:
    """The retrieval prefix a model expects, asymmetric by query vs document.

    Retrieval-tuned embedders want the two sides encoded differently:
      - e5    : "query: " on queries, "passage: " on documents.
      - bge   : a short search instruction on the query only; documents bare.
      - MiniLM (and anything else): no prefix, symmetric encoding.
    Pure and case-insensitive on the model name so demo() can self-check it.
    """
    name = model_name.lower()
    if "e5" in name:
        return "query: " if is_query else "passage: "
    if "bge" in name:
        return "Represent this sentence for searching relevant passages: " if is_query else ""
    return ""  # MiniLM / unknown: symmetric, no prefix


@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer  # lazy: heavy (torch)

    return SentenceTransformer(config.EMBED_MODEL)


def _embed(texts: list[str], *, is_query: bool) -> list[list[float]]:
    """Encode texts with the model's query/passage prefix, L2-normalised for cosine."""
    prefix = embed_prefix(config.EMBED_MODEL, is_query=is_query)
    inputs = [prefix + t for t in texts]
    vecs = _embedder().encode(inputs, normalize_embeddings=True)
    return vecs.tolist()


# ---------------------------------------------------------------------------
# Chroma access (lazy: only imported/needed when a live store is actually hit)
# ---------------------------------------------------------------------------
def _client():
    import chromadb  # lazy: only needed when RAG is actually used

    # Containerized: talk to the chroma service. Falls back to a local persistent
    # store only if TS_CHROMA_HOST is unset (bare-metal dev).
    if config.CHROMA_HOST:
        return chromadb.HttpClient(host=config.CHROMA_HOST, port=config.CHROMA_PORT)
    return chromadb.PersistentClient(path=str(config.RAG_STORE))


@lru_cache(maxsize=1)
def _collection():
    return _client().get_or_create_collection(
        name=config.RAG_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )


def reset_collection() -> None:
    """Drop and recreate the collection. REQUIRED after changing config.EMBED_MODEL:
    the old vectors were produced by a different embedder and must not be mixed in."""
    client = _client()
    try:
        client.delete_collection(config.RAG_COLLECTION)
    except Exception:
        pass  # nothing to drop on a fresh store
    _collection.cache_clear()
    _corpus.cache_clear()
    global _bm25_cache
    _bm25_cache = _BM25_UNSET


def add_documents(ids: list[str], texts: list[str], metadatas: list[dict] | None = None) -> None:
    if not ids:
        return
    # Embed on the document side (passage prefix) so the index matches the query path.
    _collection().upsert(
        ids=ids, documents=texts, metadatas=metadatas,
        embeddings=_embed(texts, is_query=False),
    )


def _hit(doc_id, text, meta, dist=None) -> dict:
    """Internal hit shape (carries `id` for dedupe/fusion). `_public` strips it."""
    return {
        "id": doc_id,
        "text": text,
        "source": (meta or {}).get("source", "unknown"),
        "ingested_at": (meta or {}).get("ingested_at"),  # recency of this knowledge
        "score": None if dist is None else round(1 - dist, 4),  # cosine dist -> sim
    }


def _public(h: dict) -> dict:
    """Drop the internal `id` so the tool output stays backward-compatible."""
    return {k: h[k] for k in ("text", "source", "ingested_at", "score")}


def _query_dense(query: str, k: int) -> list[dict]:
    """Dense retrieval -> internal hits with `id`. Empty if store empty.
    Embeds the query with the query-side prefix so it matches the indexed docs."""
    col = _collection()
    n = col.count()
    if n == 0:
        return []
    res = col.query(query_embeddings=_embed([query], is_query=True), n_results=min(k, n))
    ids = res.get("ids", [[]])[0]
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0] or [{}] * len(docs)
    dists = res.get("distances", [[]])[0] or [None] * len(docs)
    return [_hit(i, t, m, d) for i, t, m, d in zip(ids, docs, metas, dists)]


@lru_cache(maxsize=1)
def _corpus():
    """Whole corpus (ids, texts, metas) for BM25. Cached per process; re-ingest
    happens in a separate process so staleness within a run is a non-issue."""
    col = _collection()
    if col.count() == 0:
        return [], [], []
    got = col.get()  # ids + documents + metadatas for the full collection
    return got.get("ids", []), got.get("documents", []), got.get("metadatas", []) or []


def _corpus_hit(doc_id: str) -> dict:
    """Build an internal hit for a BM25-only candidate (no dense score)."""
    ids, texts, metas = _corpus()
    try:
        i = ids.index(doc_id)
    except ValueError:
        return _hit(doc_id, "", {})
    meta = metas[i] if i < len(metas) else {}
    return _hit(doc_id, texts[i], meta)


# BM25 index is expensive to build; cache it. Sentinel distinguishes
# "not built yet" from "rank-bm25 unavailable" (a permanent None).
_BM25_UNSET = object()
_bm25_cache = _BM25_UNSET


def _bm25_ranking(query: str, top_n: int) -> list[str] | None:
    """Ranked doc ids by BM25 keyword score, or None if rank-bm25 is missing."""
    global _bm25_cache
    if _bm25_cache is _BM25_UNSET:
        try:
            from rank_bm25 import BM25Okapi
        except ModuleNotFoundError:
            _bm25_cache = None  # permanent: the package will not appear mid-run
            return None
        ids, texts, _ = _corpus()
        if not ids:
            return None  # do not cache an empty corpus; it may fill later
        _bm25_cache = (BM25Okapi([_tokenize(t) for t in texts]), ids)
    if _bm25_cache is None:
        return None
    bm25, ids = _bm25_cache
    scores = bm25.get_scores(_tokenize(query))
    order = sorted(range(len(ids)), key=lambda i: scores[i], reverse=True)[:top_n]
    return [ids[i] for i in order]


# ---------------------------------------------------------------------------
# Pure logic (no chroma). Self-checked by demo().
# ---------------------------------------------------------------------------
def expand_query(query: str, n_queries: int = 3) -> list[str]:
    """Rule-based multi-query expansion: [original, keyword-only, and-split subs].

    Deterministic and dependency-free. An LLM rewriter (HyDE) is the real upgrade;
    this recovers recall cheaply when no LLM is on hand. Deduped, capped to
    n_queries, original always first.
    """
    base = query.strip()
    variants = [base]
    kw = [t for t in _tokenize(query) if t not in _STOP]
    if kw:
        variants.append(" ".join(kw))  # keyword-only: drops stopwords for recall
    if re.search(r"\band\b", query, flags=re.IGNORECASE):
        for part in re.split(r"\band\b", query, flags=re.IGNORECASE):
            p = part.strip(" ,.;:")
            if p:
                variants.append(p)  # each conjunct as its own sub-query
    seen: set[str] = set()
    out: list[str] = []
    for v in variants:
        key = v.lower()
        if v and key not in seen:
            seen.add(key)
            out.append(v)
        if len(out) >= n_queries:
            break
    return out


def rrf(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Reciprocal-rank fusion. score(d) = sum_lists 1/(k + rank(d)), rank 1-based.
    Combines heterogeneous rankings (dense, bm25, per-paraphrase) with no score
    calibration needed: only positions matter."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


def _sortkey(h: dict) -> float:
    s = h.get("score")
    return s if s is not None else float("-inf")


def dedupe_hits(hits: list[dict]) -> list[dict]:
    """Merge hits sharing an id, keeping the highest-scoring copy. First-seen
    order is preserved among ties (dict insertion order)."""
    best: dict[str, dict] = {}
    for h in hits:
        cur = best.get(h["id"])
        if cur is None or _sortkey(h) > _sortkey(cur):
            best[h["id"]] = h
    return list(best.values())


def token_overlap(query: str, text: str) -> float:
    """Fraction of query content tokens present in text (overlap coefficient)."""
    q = {t for t in _tokenize(query) if t not in _STOP}
    if not q:
        return 0.0
    d = {t for t in _tokenize(text) if t not in _STOP}
    return len(q & d) / len(q)


def rerank_hits(query: str, hits: list[dict], alpha: float = 0.5) -> list[dict]:
    """Rerank candidates by alpha*token_overlap + (1-alpha)*normalised_dense.

    A cheap stand-in for a cross-encoder: lexical overlap rescues passages the
    embedder ranked low on surface terms, while the normalised dense score keeps
    semantic matches in play. Candidates without a dense score (BM25-only) take 0.
    """
    if not hits:
        return hits
    valid = [h["score"] for h in hits if h.get("score") is not None]
    lo, hi = (min(valid), max(valid)) if valid else (0.0, 1.0)
    span = (hi - lo) or 1.0

    def key(h: dict) -> float:
        s = h.get("score")
        dense_norm = 0.0 if s is None else (s - lo) / span
        return alpha * token_overlap(query, h.get("text", "")) + (1 - alpha) * dense_norm

    return sorted(hits, key=key, reverse=True)


# ---------------------------------------------------------------------------
# Public retrieval entry points
# ---------------------------------------------------------------------------
def search(query: str, k: int | None = None, *, expand: bool = False,
           hybrid: bool = False, rerank: bool = False, n_queries: int = 3) -> list[dict]:
    """Return [{text, source, ingested_at, score}] ranked by relevance.

    Default (all flags off) is the original single-query dense search, unchanged.
    Flags stack: expand -> multi-query, hybrid -> add BM25 + RRF, rerank ->
    token-overlap rerank of the merged candidates.
    """
    k = k or config.RAG_TOP_K
    if not (expand or hybrid or rerank):
        return [_public(h) for h in _query_dense(query, k)]
    if hybrid:
        return search_hybrid(query, k, expand=expand, rerank=rerank, n_queries=n_queries)

    # dense multi-query and/or rerank (no BM25)
    queries = expand_query(query, n_queries) if expand else [query]
    cand_k = max(k * 4, 20)  # over-fetch so merge/rerank has room to reorder
    hits: list[dict] = []
    for q in queries:
        hits.extend(_query_dense(q, cand_k))
    merged = dedupe_hits(hits)
    if rerank:
        merged = rerank_hits(query, merged)
    else:
        merged.sort(key=lambda h: h["score"] if h.get("score") is not None else -1.0, reverse=True)
    return [_public(h) for h in merged[:k]]


def search_multi(query: str, k: int | None = None, n_queries: int = 3) -> list[dict]:
    """Multi-query dense retrieval: expand -> run each -> dedupe by id -> top-k by
    max score. The named, self-contained form of `search(expand=True)`."""
    k = k or config.RAG_TOP_K
    hits: list[dict] = []
    for q in expand_query(query, n_queries):
        hits.extend(_query_dense(q, k))
    merged = dedupe_hits(hits)
    merged.sort(key=lambda h: h["score"] if h.get("score") is not None else -1.0, reverse=True)
    return [_public(h) for h in merged[:k]]


def search_hybrid(query: str, k: int | None = None, *, expand: bool = False,
                  rerank: bool = False, n_queries: int = 3) -> list[dict]:
    """Dense + BM25 fused with reciprocal-rank fusion. Falls back to dense-only if
    rank-bm25 is not installed. Optionally multi-query (expand) and reranked."""
    k = k or config.RAG_TOP_K
    cand_k = max(k * 4, 20)
    queries = expand_query(query, n_queries) if expand else [query]

    rankings: list[list[str]] = []
    hit_map: dict[str, dict] = {}
    for q in queries:
        dense = _query_dense(q, cand_k)
        rankings.append([h["id"] for h in dense])
        for h in dense:
            hit_map.setdefault(h["id"], h)  # keep the dense copy (has a score)

    bm25_ids = _bm25_ranking(query, cand_k)
    if bm25_ids:
        rankings.append(bm25_ids)
        for doc_id in bm25_ids:
            if doc_id not in hit_map:
                hit_map[doc_id] = _corpus_hit(doc_id)

    fused = rrf(rankings)
    candidates = list(hit_map.values())
    if rerank:
        ranked = rerank_hits(query, candidates)
    else:
        ranked = sorted(candidates, key=lambda h: fused.get(h["id"], 0.0), reverse=True)
    return [_public(h) for h in ranked[:k]]


# ---------------------------------------------------------------------------
# Self-check for the pure-logic pieces (no chroma / no live store required)
# ---------------------------------------------------------------------------
def demo() -> None:
    """Exercise RRF math, dedupe, expansion, and rerank on mock inputs."""
    # 1. multi-query expansion: original first, keyword-only, and-split subs.
    qs = expand_query("cats and dogs", n_queries=4)
    assert qs[0] == "cats and dogs", qs
    assert "cats dogs" in qs, qs          # keyword-only variant (stopword 'and' dropped)
    assert "cats" in qs and "dogs" in qs, qs  # and-split sub-queries
    print("expand_query           ->", qs)

    # 2. reciprocal-rank fusion: id top of both lists must win.
    fused = rrf([["b", "a", "c"], ["b", "c", "d"]], k=60)
    order = sorted(fused, key=fused.get, reverse=True)
    assert order[0] == "b", (order, fused)
    print("rrf fusion order       ->", order)

    # 3. dedupe by id keeps the max-score copy.
    merged = {h["id"]: h for h in dedupe_hits([
        {"id": "x", "text": "", "score": 0.2},
        {"id": "x", "text": "", "score": 0.9},
        {"id": "y", "text": "", "score": 0.5},
    ])}
    assert merged["x"]["score"] == 0.9, merged
    print("dedupe max-score        ->", {i: h["score"] for i, h in merged.items()})

    # 4. rerank: strong lexical overlap beats a higher bare dense score.
    ranked = rerank_hits("quick brown fox", [
        {"id": "1", "text": "the quick brown fox", "score": 0.10},
        {"id": "2", "text": "quantum chromodynamics", "score": 0.90},
    ])
    assert ranked[0]["id"] == "1", ranked
    print("rerank overlap-wins     ->", [h["id"] for h in ranked])

    # 5. token overlap bounds.
    assert token_overlap("alpha beta", "alpha gamma") == 0.5
    assert token_overlap("the and of", "anything") == 0.0  # all-stopword query
    print("token_overlap           -> ok")

    # 6. embedding prefix is asymmetric (query vs passage) and model-aware.
    assert embed_prefix("BAAI/bge-small-en-v1.5", is_query=True).startswith("Represent")
    assert embed_prefix("BAAI/bge-small-en-v1.5", is_query=False) == ""   # bge: doc bare
    assert embed_prefix("intfloat/e5-small-v2", is_query=True) == "query: "
    assert embed_prefix("intfloat/e5-small-v2", is_query=False) == "passage: "
    assert embed_prefix("all-MiniLM-L6-v2", is_query=True) == ""          # MiniLM: none
    assert embed_prefix("all-MiniLM-L6-v2", is_query=False) == ""
    print("embed_prefix            -> ok")
    print("demo ok")


if __name__ == "__main__":
    import sys
    if "--demo" in sys.argv:
        demo()
    else:
        print("usage: python -m toolsmith.rag --demo")
