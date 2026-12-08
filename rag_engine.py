import streamlit as st
import json
import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai
import numpy as np
from sentence_transformers import SentenceTransformer

load_dotenv()

MODEL_NAME = "all-MiniLM-L6-v2"
GEMINI_MODEL = "gemini-3.5-flash-lite"


class ScholarshipRAGEngine:
    def __init__(
        self,
        chunks_path: Path = Path("chunks.json"),
        embeddings_path: Path = Path("index_cache.npz"),
        model_name: str = MODEL_NAME,
    ) -> None:
        self.chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        data = np.load(embeddings_path)
        self.embeddings = data["embeddings"].astype(np.float32)
        self.embedder = SentenceTransformer(model_name)

        import streamlit as st
api_key = st.secrets.get("GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing. Add it to your .env file.")
        self.client = genai.Client(api_key=api_key)

    def retrieve(self, question: str, top_k: int = 5) -> list[dict]:
        query_vec = self.embedder.encode(
            [question],
            normalize_embeddings=True,
        )[0].astype(np.float32)

        scores = self.embeddings @ query_vec
        top_indices = np.argsort(scores)[::-1][:top_k]

        results: list[dict] = []
        for idx in top_indices:
            item = dict(self.chunks[int(idx)])
            item["score"] = float(scores[int(idx)])
            results.append(item)
        return results

    def answer(self, question: str, top_k: int = 5) -> tuple[str, list[dict]]:
        matches = self.retrieve(question, top_k=top_k)
        context_blocks: list[str] = []
        for i, m in enumerate(matches, start=1):
            context_blocks.append(
                f"[{i}] File: {m['source_file']} | Page: {m['page']} | "
                f"Source URL: {m['url']} | Saved: {m['saved_date']}\n"
                f"Content: {m['text']}"
            )
        context_str = "\n\n---\n\n".join(context_blocks)

        prompt = (
            "You are a helpful scholarship and HEC HAT exam assistant. "
            "Answer clearly and concisely using ONLY the provided context passages. "
            "If the provided documents do not contain enough information, state clearly "
            "that the provided documents do not cover that detail instead of guessing. "
            "Include bracketed citations like [1] where helpful.\n\n"
            f"Context:\n{context_str}\n\n"
            f"Question: {question}"
        )

        response = self.client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
        )
        return (response.text or "No response returned."), matches


if __name__ == "__main__":
    engine = ScholarshipRAGEngine()
    test_q = "What are the eligibility requirements for Stipendium Hungaricum?"
    reply, sources = engine.answer(test_q, top_k=4)
    print("ANSWER:\n", reply)
    print("\nTOP SOURCES:")
    for s in sources:
        print(
            f"  - {s['source_file']} (p.{s['page']}, score={s['score']:.3f}) -> {s['url']}"
        )
