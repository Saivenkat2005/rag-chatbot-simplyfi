import numpy as np
import pytest

import rag_assistant.vector_store as vs
from rag_assistant.vector_store import FaissDatasetIndex


class _FakeSentenceTransformer:
    """Deterministic unit-norm embedder for offline FAISS index tests."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def encode(
        self,
        texts: list[str],
        convert_to_numpy: bool = True,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        vectors = []
        for text in texts:
            lowered = text.lower()
            if "tent" in lowered or "shelter" in lowered:
                vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            elif "stove" in lowered or "cooking" in lowered:
                vec = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            else:
                vec = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            vectors.append(vec)
        return np.vstack(vectors)


def test_faiss_index_returns_matching_records_and_applies_threshold(monkeypatch):
    monkeypatch.setattr(vs, "SentenceTransformer", _FakeSentenceTransformer)
    documents = [
        {"source_id": "row-2", "text": "product: Orion 2P Tent\ncategory: Shelter"},
        {"source_id": "row-8", "text": "product: Pioneer Stove\ncategory: Cooking"},
    ]
    index = FaissDatasetIndex(documents, model_name="fake-model")

    results, elapsed = index.search("What shelter tent is available?", top_k=2, threshold=0.5)
    assert elapsed >= 0.0
    assert len(results) == 1
    assert results[0]["source_id"] == "row-2"
    assert results[0]["similarity"] == pytest.approx(1.0, abs=1e-5)


def test_faiss_index_blank_question_returns_empty(monkeypatch):
    monkeypatch.setattr(vs, "SentenceTransformer", _FakeSentenceTransformer)
    index = FaissDatasetIndex([{"source_id": "row-2", "text": "product: Tent"}])
    results, elapsed = index.search("   ")
    assert results == []
    assert elapsed == 0.0


def test_faiss_index_validates_inputs(monkeypatch):
    monkeypatch.setattr(vs, "SentenceTransformer", _FakeSentenceTransformer)
    with pytest.raises(ValueError, match="no valid dataset records"):
        FaissDatasetIndex([])

    index = FaissDatasetIndex([{"source_id": "row-2", "text": "product: Tent"}])
    with pytest.raises(ValueError, match="Top-K"):
        index.search("tent", top_k=0)
    with pytest.raises(ValueError, match="Top-K"):
        index.search("tent", top_k=21)
    with pytest.raises(ValueError, match="Similarity threshold"):
        index.search("tent", threshold=1.5)
    with pytest.raises(ValueError, match="Similarity threshold"):
        index.search("tent", threshold=-1.5)


def test_faiss_index_rejects_invalid_embedding_shape(monkeypatch):
    class _BadEmbedder:
        def __init__(self, model_name: str) -> None:
            pass

        def encode(self, texts, **_kwargs):
            return np.zeros((1, 2, 3), dtype=np.float32)

    monkeypatch.setattr(vs, "SentenceTransformer", _BadEmbedder)
    with pytest.raises(RuntimeError, match="invalid vector shape"):
        FaissDatasetIndex([{"source_id": "row-2", "text": "product: Tent"}])
