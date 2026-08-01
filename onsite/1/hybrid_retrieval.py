"""
hybrid_retrieval.py — combines BM25 (sparse) + BGE-M3 (dense) retrieval
over the same ChromaDB-indexed corpus, fused with Reciprocal Rank Fusion.

Why this helps latency (not just quality):
    BM25 scoring is pure term-frequency math over an in-memory index —
    no model, no GPU, effectively free (single-digit ms even over a few
    thousand chunks). The BGE-M3 embedding call is the actual latency
    cost in retrieval.py's existing retrieve().

    So this module does two things:
      1. Fuses BM25 + dense results via RRF for BETTER RANKING QUALITY
         when both run (roughly same latency as dense-only, since BM25
         finishes essentially instantly before/alongside the embedding
         call).
      2. Adds an optional SHORT-CIRCUIT: if BM25's top hit is a strong
         near-exact match (e.g. the query basically contains a chunk's
         own key terms, like a course code or office name), skip the
         dense embedding call ENTIRELY and return the BM25-only result.
         This is the actual latency win — it skips model inference
         rather than just reranking after the fact.

Uses the same chunk_id scheme embedder.py already writes into ChromaDB,
so BM25 hits and dense hits fuse on the identical chunk, not a fuzzy
text match.

Requires: pip install rank_bm25 --break-system-packages
"""

import json
import os
import re
import time

from rank_bm25 import BM25Okapi

from retrival import load_model_and_collection

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CHUNKS_PATH = os.path.join(SCRIPT_DIR, "chunked_corpus.json")

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def build_bm25_index(chunks_path: str = DEFAULT_CHUNKS_PATH):
    """
    Loads the same chunked_corpus.json used at embed time and builds an
    in-memory BM25 index over it. Call ONCE at startup, alongside
    load_model_and_collection() — indexing is cheap but no reason to
    redo it per query.

    Returns:
        (bm25, chunks) — chunks is the raw list of dicts (chunk_id, text,
        section, source_url) in the SAME ORDER bm25 was built with; BM25
        result indices map 1:1 back into this list.
    """
    with open(chunks_path) as f:
        chunks = json.load(f)

    tokenized = [_tokenize(c["text"]) for c in chunks]
    bm25 = BM25Okapi(tokenized)
    return bm25, chunks


def _bm25_search(
    query: str,
    bm25: BM25Okapi,
    chunks: list[dict],
    k: int,
    section_filter: str | None,
) -> list[tuple[dict, float]]:
    scores = bm25.get_scores(_tokenize(query))
    ranked_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

    results = []
    for i in ranked_idx:
        if section_filter and chunks[i]["section"] != section_filter:
            continue
        if scores[i] <= 0:
            break  # remaining ranked scores are 0 too, nothing left worth returning
        results.append((chunks[i], scores[i]))
        if len(results) >= k:
            break
    return results


# A BM25 top-hit score at or above this means the query's terms overlap
# that one chunk almost completely (e.g. an exact course code or a phrase
# lifted straight from the page). Tune against YOUR corpus: run a few
# known exact-match queries and a few vague ones through _bm25_search
# directly, print the top score for each, and set the threshold between
# the two clusters you observe. 12.0 is a reasonable starting point for
# BM25Okapi defaults on short-ish chunks, not a universal constant.
BM25_SHORT_CIRCUIT_THRESHOLD = 12.0


def retrieve_hybrid(
    query: str,
    model,
    collection,
    bm25: BM25Okapi,
    chunks: list[dict],
    k: int = 5,
    section_filter: str | None = None,
    allow_short_circuit: bool = True,
) -> list[dict]:
    """
    Drop-in replacement for retrieval.retrieve() — same return shape:
        [{"text", "section", "source_url", "distance"}, ...]
    ("distance" is None on fused/short-circuit results since it's no
    longer a single cosine distance — keep that in mind if any caller
    reads distance downstream.)
    """
    bm25_results = _bm25_search(
        query, bm25, chunks, k=max(k * 3, 10), section_filter=section_filter
    )

    if allow_short_circuit and bm25_results and bm25_results[0][1] >= BM25_SHORT_CIRCUIT_THRESHOLD:
        return [
            {
                "text": c["text"],
                "section": c["section"],
                "source_url": c["source_url"],
                "distance": None,
            }
            for c, _score in bm25_results[:k]
        ]

    # Lexical match wasn't confident enough alone — run dense and fuse.
    query_embedding = model.encode([query], normalize_embeddings=True).tolist()
    where_clause = {"section": section_filter} if section_filter else None
    dense_raw = collection.query(
        query_embeddings=query_embedding,
        n_results=max(k * 3, 10),
        where=where_clause,
    )

    dense_ids = dense_raw["ids"][0]
    dense_texts = dense_raw["documents"][0]
    dense_metas = dense_raw["metadatas"][0]

    # Reciprocal Rank Fusion: score = 1 / (RRF_K + rank). RRF_K=60 is the
    # standard constant from the original RRF paper — it dampens the
    # impact of any single extreme rank without needing to normalize
    # BM25 scores against cosine distances, which live on different
    # scales and aren't directly comparable.
    RRF_K = 60
    fused_scores: dict[str, float] = {}
    chunk_lookup: dict[str, dict] = {}

    for rank, (c, _score) in enumerate(bm25_results):
        fused_scores[c["chunk_id"]] = fused_scores.get(c["chunk_id"], 0.0) + 1 / (RRF_K + rank)
        chunk_lookup[c["chunk_id"]] = c

    for rank, (cid, text, meta) in enumerate(zip(dense_ids, dense_texts, dense_metas)):
        fused_scores[cid] = fused_scores.get(cid, 0.0) + 1 / (RRF_K + rank)
        if cid not in chunk_lookup:
            chunk_lookup[cid] = {
                "chunk_id": cid,
                "text": text,
                "section": meta.get("section"),
                "source_url": meta.get("source_url"),
            }

    ranked = sorted(fused_scores.items(), key=lambda kv: kv[1], reverse=True)[:k]

    return [
        {
            "text": chunk_lookup[cid]["text"],
            "section": chunk_lookup[cid]["section"],
            "source_url": chunk_lookup[cid]["source_url"],
            "distance": None,
        }
        for cid, _ in ranked
    ]


if __name__ == "__main__":
    model, collection = load_model_and_collection()
    bm25, chunks = build_bm25_index()

    test_queries = [
        "How do I apply for admission at IGNOU?",  # vague -> expect fused/dense path
        "BCS-01",                                    # exact -> expect short-circuit
    ]

    for q in test_queries:
        t0 = time.time()
        results = retrieve_hybrid(q, model, collection, bm25, chunks, k=5)
        elapsed_ms = (time.time() - t0) * 1000
        print(f"\nQuery: {q}  ({elapsed_ms:.0f}ms)")
        for r in results:
            print(f"  [{r['section']}] {r['text'][:80]}...")