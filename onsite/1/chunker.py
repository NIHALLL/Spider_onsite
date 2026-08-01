import json
from collections import Counter

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Splits one long string into overlapping fixed-size windows."""
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap

    return chunks


def build_chunked_corpus(raw_corpus: dict) -> list[dict]:
    """Takes the section-keyed raw corpus and produces a flat list of chunk records."""
    chunked_corpus = []

    for section, page_list in raw_corpus.items():
        for page in page_list:
            url = page["url"]
            text = page["text"]

            if len(text) == 0:
                continue

            for i, chunk_str in enumerate(chunk_text(text)):
                chunked_corpus.append({
                    "chunk_id": f"{section}_{i:03d}_{hash(url) % 10000}",
                    "section": section,
                    "source_url": url,
                    "text": chunk_str,
                })

    return chunked_corpus


if __name__ == "__main__":
    with open("website_content.json") as f:
        raw_corpus = json.load(f)

    chunked = build_chunked_corpus(raw_corpus)

    with open("chunked_corpus.json", "w") as f:
        json.dump(chunked, f, indent=2)

    print(f"Done. {len(chunked)} chunks produced from {sum(len(v) for v in raw_corpus.values())} source pages.")

    section_counts = Counter(c["section"] for c in chunked)
    for section, count in section_counts.items():
        print(f"  {section}: {count} chunks")