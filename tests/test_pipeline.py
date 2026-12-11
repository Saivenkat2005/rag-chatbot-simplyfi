"""Focused tests for chunking and vector retrieval."""

from __future__ import annotations

import numpy as np

from src.ingest import TextChunk, clean_text, split_text
from src.retriever import VectorStore


class TinyEmbeddings:
    """Deterministic two-dimensional embeddings for tests without model downloads."""

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            lowered = text.lower()
            if "cat" in lowered or "feline" in lowered:
                vectors.append([1.0, 0.0])
            elif "dog" in lowered or "canine" in lowered:
                vectors.append([0.0, 1.0])
            else:
                vectors.append([0.5, 0.5])
        return np.asarray(vectors, dtype=np.float32)


def test_split_text_respects_size_overlap_and_preserves_content() -> None:
    text = "First paragraph has several words.\n\nSecond paragraph has several more words."
    chunks = split_text(text, chunk_size=32, chunk_overlap=5)

    assert len(chunks) > 1
    assert all(0 < len(chunk) <= 32 for chunk in chunks)
    assert all(current[:5] == previous[-5:] for previous, current in zip(chunks, chunks[1:]))
    rebuilt = chunks[0] + "".join(chunk[5:] for chunk in chunks[1:])
    assert rebuilt == clean_text(text)


def test_vector_store_returns_most_similar_chunk() -> None:
    store = VectorStore(TinyEmbeddings())
    store.add_documents(
        [
            TextChunk("A cat is a small feline.", "pets.txt", 0),
            TextChunk("A dog is a friendly canine.", "pets.txt", 1),
        ]
    )

    results = store.search("Tell me about a cat", top_k=2, score_threshold=0.5)

    assert results
    assert results[0].chunk.chunk_index == 0
    assert results[0].score > 0.99
    assert len(results) == 1
