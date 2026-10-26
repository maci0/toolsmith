"""Ingest documents from data/corpus into the RAG vector store.

Drop .txt / .md files under data/corpus, run this, and rag_search can retrieve
them. Documents are embedded with config.EMBED_MODEL (the passage side of the
query/passage prefix convention, see rag._embed). Chunking is fixed-size with
overlap: good enough, swap for semantic chunking only if retrieval quality demands it.

  python -m toolsmith.ingest            # (re-)embed the corpus into the collection
  python -m toolsmith.ingest --reset    # drop the collection first, then re-embed

IMPORTANT: the index is embedder-specific. After changing config.EMBED_MODEL you
MUST recreate the collection with --reset. Different embedders are not comparable,
and the supported ones are all 384-dim, so a mix would NOT raise: it would just
silently degrade ranking. Re-ingesting without --reset upserts fresh vectors onto
existing ids but leaves stale vectors from any removed files behind, so --reset is
the clean path after an embedder swap.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone

from . import config, rag

CHUNK = 1200      # chars
OVERLAP = 200


def _chunks(text: str):
    step = CHUNK - OVERLAP
    for i in range(0, len(text), step):
        piece = text[i:i + CHUNK].strip()
        if piece:
            yield piece


def run(reset: bool = False) -> None:
    if reset:
        rag.reset_collection()
        print("collection reset; re-embedding from scratch")
    files = [p for p in config.RAG_CORPUS.rglob("*") if p.suffix in (".txt", ".md")]
    if not files:
        print(f"no .txt/.md under {config.RAG_CORPUS}")
        return
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    ids, texts, metas = [], [], []
    for p in files:
        text = p.read_text(encoding="utf-8", errors="replace")
        for j, ch in enumerate(_chunks(text)):
            uid = hashlib.sha256(f"{p}:{j}".encode()).hexdigest()[:16]
            ids.append(uid)
            texts.append(ch)
            # timestamp every entry: retrieved knowledge must carry its recency
            metas.append({"source": str(p.relative_to(config.RAG_CORPUS)), "ingested_at": now})
    rag.add_documents(ids, texts, metas)
    print(f"ingested {len(ids)} chunks from {len(files)} files with {config.EMBED_MODEL}")


if __name__ == "__main__":
    import sys
    run(reset="--reset" in sys.argv)
