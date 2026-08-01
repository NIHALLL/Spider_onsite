import json
from sentence_transformers import SentenceTransformer
import chromadb

MODEL_NAME = "BAAI/bge-m3"


def load_chunks(path: str = "chunked_corpus.json") -> list[dict]:
    with open(path) as f:
        return json.load(f)


def embed_and_store(chunks: list[dict], collection_name: str = "ignou_corpus", db_path: str = "./chroma_db"):
    """
    Encodes every chunk's text into a vector using BGE-M3, then stores
    vector + text + metadata together in a persistent ChromaDB collection.
    """
    print(f"Loading model: {MODEL_NAME}")
    try:
        model = SentenceTransformer(MODEL_NAME, device="mps", model_kwargs={"use_safetensors": True})
    except Exception as e:
        print(f"MPS load failed ({e}), falling back to CPU")
        model = SentenceTransformer(MODEL_NAME, device="cpu", model_kwargs={"use_safetensors": True})

    client = chromadb.PersistentClient(path=db_path)
    collection = client.get_or_create_collection(name=collection_name)

    texts = [chunk["text"] for chunk in chunks]
    ids = [chunk["chunk_id"] for chunk in chunks]
    metadatas = [{"section": chunk["section"], "source_url": chunk["source_url"]} for chunk in chunks]

    print(f"Encoding {len(texts)} chunks...")
    embeddings = model.encode(texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True)

    collection.add(
        ids=ids,
        embeddings=embeddings.tolist(),
        documents=texts,
        metadatas=metadatas,
    )

    print(f"Done. {collection.count()} vectors stored in '{collection_name}'.")

# from sentence_transformers import SentenceTransformer
# model = SentenceTransformer("BAAI/bge-m3", device="mps")
# print(model.device)

if __name__ == "__main__":
    chunks = load_chunks()
    embed_and_store(chunks)