from __future__ import annotations

import os
import time
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


DEFAULT_EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)


class FaissDatasetIndex:
    """Cosine-similarity FAISS index over the uploaded dataset's actual records."""

    def __init__(
        self,
        documents: list[dict[str, Any]],
        model_name: str = DEFAULT_EMBEDDING_MODEL,
    ) -> None:
        if not documents:
            raise ValueError("There are no valid dataset records to index.")
        self.model_name = model_name
        self.documents = documents
        try:
            self.model = SentenceTransformer(model_name)
            vectors = self.model.encode(
                [document["text"] for document in documents],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        except Exception as error:
            raise RuntimeError(
                f"Could not load the embedding model or encode dataset records "
                f"({type(error).__name__}). Check the model name and network access."
            ) from error
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(documents):
            raise RuntimeError("The embedding model returned an invalid vector shape.")
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search(
        self, question: str, top_k: int = 5, threshold: float = 0.25
    ) -> tuple[list[dict[str, Any]], float]:
        if not question.strip():
            return [], 0.0
        if not 1 <= top_k <= 20:
            raise ValueError("Top-K must be between 1 and 20.")
        if not -1.0 <= threshold <= 1.0:
            raise ValueError("Similarity threshold must be between -1 and 1.")

        started = time.perf_counter()
        try:
            vector = self.model.encode(
                [question],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        except Exception as error:
            raise RuntimeError(
                f"Could not embed the question ({type(error).__name__})."
            ) from error
        vector = np.ascontiguousarray(vector, dtype=np.float32)
        scores, indexes = self.index.search(vector, min(top_k, len(self.documents)))
        results = []
        for score, index in zip(scores[0], indexes[0]):
            if index < 0 or float(score) < threshold:
                continue
            document = self.documents[int(index)]
            results.append(
                {
                    **document,
                    "similarity": float(score),
                }
            )
        return results, time.perf_counter() - started
