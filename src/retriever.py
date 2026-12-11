"""FAISS-backed vector indexing and similarity search."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import faiss
import numpy as np

from src.ingest import EmbeddingModel, TextChunk


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved source chunk and its cosine similarity score."""

    chunk: TextChunk
    score: float


class VectorStore:
    """In-memory FAISS index using normalized inner product as cosine similarity."""

    def __init__(self, embedding_model: EmbeddingModel) -> None:
        self.embedding_model = embedding_model
        self._index: faiss.Index | None = None
        self._chunks: list[TextChunk] = []

    @property
    def size(self) -> int:
        """Number of indexed chunks."""
        return len(self._chunks)

    def add_documents(self, chunks: Sequence[TextChunk]) -> None:
        """Embed and index chunks, appending to any existing index."""
        if not chunks:
            raise ValueError("No document chunks were provided for indexing.")
        vectors = np.asarray(self.embedding_model.encode([chunk.text for chunk in chunks]), dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks) or vectors.shape[1] == 0:
            raise ValueError("Embedding model returned an invalid embedding matrix.")
        faiss.normalize_L2(vectors)

        if self._index is None:
            self._index = faiss.IndexFlatIP(vectors.shape[1])
        elif self._index.d != vectors.shape[1]:
            raise ValueError("Embedding dimensions do not match the existing vector index.")
        self._index.add(vectors)
        self._chunks.extend(chunks)

    def search(
        self, query: str, top_k: int = 4, score_threshold: float = 0.15
    ) -> list[RetrievedChunk]:
        """Return up to top_k chunks at or above the cosine-similarity threshold."""
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        if not -1.0 <= score_threshold <= 1.0:
            raise ValueError("score_threshold must be between -1 and 1")
        if self._index is None or not self._chunks:
            return []
        if not query.strip():
            return []

        query_vector = np.asarray(self.embedding_model.encode([query]), dtype=np.float32)
        if query_vector.ndim != 2 or query_vector.shape != (1, self._index.d):
            raise ValueError("Embedding model returned a query vector with an incompatible shape.")
        faiss.normalize_L2(query_vector)
        scores, indices = self._index.search(query_vector, min(top_k, self.size))

        results: list[RetrievedChunk] = []
        for score, index in zip(scores[0], indices[0]):
            if index < 0:
                continue
            if float(score) < score_threshold:
                continue
            results.append(RetrievedChunk(chunk=self._chunks[int(index)], score=float(score)))
        return results

    def save(self, directory: str | Path) -> None:
        """Persist the FAISS index and its source metadata to a local directory."""
        if self._index is None:
            raise ValueError("Cannot save an empty vector index.")
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(target / "faiss.index"))
        metadata = [asdict(chunk) for chunk in self._chunks]
        (target / "chunks.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path, embedding_model: EmbeddingModel) -> "VectorStore":
        """Restore a saved index using the caller-provided compatible embedder."""
        target = Path(directory)
        index_path = target / "faiss.index"
        metadata_path = target / "chunks.json"
        if not index_path.is_file() or not metadata_path.is_file():
            raise FileNotFoundError(f"No complete vector index found in '{target}'.")
        store = cls(embedding_model)
        store._index = faiss.read_index(str(index_path))
        raw_chunks = json.loads(metadata_path.read_text(encoding="utf-8"))
        store._chunks = [TextChunk(**item) for item in raw_chunks]
        if store._index.ntotal != len(store._chunks):
            raise ValueError("Saved FAISS index and chunk metadata have different lengths.")
        return store
