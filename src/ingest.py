"""Document loading, text normalization, chunking, and embedding support."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np


@dataclass(frozen=True)
class TextChunk:
    """A text segment with document and optional page attribution."""

    text: str
    source: str
    chunk_index: int
    page: int | None = None


class EmbeddingModel(Protocol):
    """Minimal interface required by the vector store."""

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return one embedding vector per input text."""
        ...


def clean_text(text: str) -> str:
    """Normalize whitespace while preserving paragraph boundaries."""
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _recursive_split(text: str, separators: Sequence[str], chunk_size: int) -> list[str]:
    """Split long text using progressively finer natural-language boundaries."""
    if len(text) <= chunk_size:
        return [text] if text else []

    separator_index = next(
        (index for index, separator in enumerate(separators) if separator in text),
        len(separators),
    )
    if separator_index == len(separators):
        return [text[start : start + chunk_size] for start in range(0, len(text), chunk_size)]

    separator = separators[separator_index]
    pieces: list[str] = []
    for piece in text.split(separator):
        if not piece:
            continue
        if len(piece) > chunk_size:
            pieces.extend(_recursive_split(piece, separators[separator_index + 1 :], chunk_size))
        else:
            pieces.append(piece)

    merged: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current}{separator if current else ''}{piece}"
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                merged.append(current)
            current = piece
    if current:
        merged.append(current)
    return merged


def split_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 150) -> list[str]:
    """Recursively split text into bounded chunks with character overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be between zero and chunk_size - 1")

    normalized = clean_text(text)
    if not normalized:
        return []

    chunks = _recursive_split(normalized, ("\n\n", "\n", ". ", " "), chunk_size)
    if chunk_overlap == 0 or len(chunks) < 2:
        return chunks

    overlapped = [chunks[0]]
    for chunk in chunks[1:]:
        previous_tail = overlapped[-1][-chunk_overlap:]
        available = chunk_size - len(previous_tail)
        overlapped.append(f"{previous_tail}{chunk[:available]}")
    return overlapped


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    page: int | None = None,
) -> list[TextChunk]:
    """Create attributed chunks from one extracted document's text."""
    return [
        TextChunk(text=part, source=source, chunk_index=index, page=page)
        for index, part in enumerate(split_text(text, chunk_size, chunk_overlap))
    ]


def load_documents(
    paths: Sequence[str | Path], chunk_size: int = 1000, chunk_overlap: int = 150
) -> list[TextChunk]:
    """Load supported PDF/TXT files and return attributed text chunks.

    Empty or unreadable documents raise a ValueError that names the file, rather
    than silently producing an unusable index.
    """
    from pypdf import PdfReader

    documents: list[TextChunk] = []
    for raw_path in paths:
        path = Path(raw_path)
        suffix = path.suffix.lower()
        if suffix == ".txt":
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeError) as exc:
                raise ValueError(f"Could not read text document '{path}': {exc}") from exc
            chunks = chunk_text(text, path.name, chunk_size, chunk_overlap)
        elif suffix == ".pdf":
            try:
                reader = PdfReader(str(path))
                chunks = []
                for page_number, pdf_page in enumerate(reader.pages, start=1):
                    page_text = clean_text(pdf_page.extract_text() or "")
                    if page_text:
                        chunks.extend(
                            chunk_text(page_text, path.name, chunk_size, chunk_overlap, page_number)
                        )
            except Exception as exc:
                if isinstance(exc, ValueError):
                    raise
                raise ValueError(f"Could not extract PDF '{path}': {exc}") from exc
        else:
            raise ValueError(f"Unsupported file type '{suffix or '(none)'}' for '{path}'. Use PDF or TXT.")

        if not chunks:
            raise ValueError(f"No extractable text found in '{path}'. Empty and scanned PDFs need OCR.")
        documents.extend(chunks)

    return documents


class SentenceTransformerEmbeddings:
    """Local sentence-transformer embedder; downloads the model on first use."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. Run 'pip install -r requirements.txt'."
            ) from exc
        self._model = SentenceTransformer(model_name)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode input text and return normalized float32 vectors."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        vectors = self._model.encode(
            list(texts), convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vectors, dtype=np.float32)
