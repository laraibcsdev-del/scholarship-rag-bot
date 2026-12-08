import json
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

from loader import load_documents

MODEL_NAME = "all-MiniLM-L6-v2"


def chunk_text(text: str, chunk_size: int = 700, overlap: int = 120) -> list[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(cleaned):
        end = start + chunk_size
        part = cleaned[start:end].strip()
        if part:
            chunks.append(part)
        if end >= len(cleaned):
            break
        start += step
    return chunks


def build_index(
    docs_dir: Path = Path("docs"),
    chunks_path: Path = Path("chunks.json"),
    embeddings_path: Path = Path("index_cache.npz"),
    model_name: str = MODEL_NAME,
) -> tuple[list[dict], np.ndarray]:
    pages = load_documents(docs_dir)
    chunks: list[dict] = []

    for page in pages:
        pieces = chunk_text(page["text"])
        for idx, piece in enumerate(pieces, start=1):
            chunks.append(
                {
                    "chunk_id": f"{page['source_file']}:p{page['page']}:c{idx}",
                    "source_file": page["source_file"],
                    "page": page["page"],
                    "url": page["url"],
                    "saved_date": page["saved_date"],
                    "text": piece,
                }
            )

    model = SentenceTransformer(model_name)
    texts = [item["text"] for item in chunks]
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    ).astype(np.float32)

    chunks_path.write_text(json.dumps(chunks, indent=2), encoding="utf-8")
    np.savez_compressed(embeddings_path, embeddings=embeddings)
    return chunks, embeddings


if __name__ == "__main__":
    chunks, embeddings = build_index()
    print(f"Created {len(chunks)} chunks with embedding shape {embeddings.shape}")
