"""
retrieval.py — queries the ChromaDB collection built by embedder.py.

Matches the README spec:
    retrieve(query, model, collection, k, section_filter)
        - embeds query with the same BGE-M3 model/settings used at index time
        - queries ChromaDB
        - returns top-k chunks with metadata and distance scores

Critical finding from your README: unfiltered retrieval lets the media
section (93% of the corpus) drown out smaller, more relevant sections.
section_filter is not optional in practice — always pass the category
that classifier.py returned, don't call this unfiltered in the real pipeline.
"""

from sentence_transformers import SentenceTransformer
import chromadb
import os

# Resolve relative to THIS script's location, not whatever directory the
# shell happens to be in when you run it. Fixes the "collection does not
# exist" error that happens when you cd into a different folder first.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_PATH = os.path.join(SCRIPT_DIR, "chroma_db")
COLLECTION_NAME = "ignou_corpus"
EMBEDDING_MODEL_NAME = "BAAI/bge-m3"


def load_model_and_collection():
    """
    Loads the BGE-M3 model and connects to the existing persistent ChromaDB
    collection. Call this ONCE at startup, not per-query, model loading is
    the expensive part.

    Returns:
        (model, collection)
    """
    # MPS with automatic CPU fallback, matches embedder.py's setup
    try:
        model = SentenceTransformer(EMBEDDING_MODEL_NAME, device="mps")
    except Exception:
        print("MPS load failed, falling back to CPU.")
        model = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")

    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_collection(name=COLLECTION_NAME)

    return model, collection


def retrieve(
    query: str,
    model: SentenceTransformer,
    collection,
    k: int = 5,
    section_filter: str | None = None,
) -> list[dict]:
    """
    Embeds the query and searches ChromaDB, optionally restricted to one
    section (e.g. "student_services") to avoid the media-section
    drowning problem.

    Returns a list of dicts:
        {"text": ..., "section": ..., "source_url": ..., "distance": ...}
    """
    # normalize_embeddings=True — MUST match how embedder.py indexed the
    # corpus, otherwise cosine similarity scores are meaningless.
    query_embedding = model.encode(
        [query],
        normalize_embeddings=True,
    ).tolist()

    where_clause = {"section": section_filter} if section_filter else None

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=k,
        where=where_clause,
    )

    # ChromaDB returns parallel lists nested one level for batch queries;
    # we only sent one query, so index [0] throughout.
    chunks = []
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    for text, meta, dist in zip(documents, metadatas, distances):
        chunks.append({
            "text": text,
            "section": meta.get("section"),
            "source_url": meta.get("source_url"),
            "distance": dist,
        })

    return chunks


if __name__ == "__main__":
    # Standalone test — confirms the section-filter fix your README already
    # validated manually. Run this before wiring into the LangGraph node.
    model, collection = load_model_and_collection()

    query = "How do I apply for admission at IGNOU?"

    print("Unfiltered (expect media chunks to dominate, this is the known bug):")
    for chunk in retrieve(query, model, collection, k=5):
        print(f"  [{chunk['section']}] {chunk['text'][:80]}...")

    print("\nFiltered to student_services (expect real admissions content):")
    for chunk in retrieve(query, model, collection, k=5, section_filter="student_services"):
        print(f"  [{chunk['section']}] {chunk['text'][:80]}...")