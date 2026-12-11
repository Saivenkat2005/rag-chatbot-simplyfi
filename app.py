"""Streamlit interface for document upload, indexing, and grounded Q&A."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.generator import NoRelevantContextError, generate_answer
from src.ingest import SentenceTransformerEmbeddings, load_documents
from src.retriever import RetrievedChunk, VectorStore

load_dotenv()
st.set_page_config(page_title="SimplyFI RAG Chatbot", page_icon="📚", layout="wide")
st.title("📚 SimplyFI RAG Chatbot")
st.caption("Upload reference documents and ask questions grounded in their contents.")

with st.sidebar:
    st.header("1. Add documents")
    uploaded_files = st.file_uploader(
        "Choose PDF or TXT files", type=["pdf", "txt"], accept_multiple_files=True
    )
    chunk_size = st.number_input("Chunk size (characters)", min_value=100, max_value=5000, value=1000, step=100)
    chunk_overlap = st.number_input(
        "Chunk overlap (characters)", min_value=0, max_value=999, value=150, step=25
    )
    if chunk_overlap >= chunk_size:
        st.warning("Chunk overlap must be smaller than chunk size.")
        can_index = False
    else:
        can_index = True

    if st.button("Index documents", type="primary", disabled=not uploaded_files or not can_index):
        try:
            with tempfile.TemporaryDirectory(prefix="rag_uploads_") as temporary_directory:
                paths: list[Path] = []
                for uploaded_file in uploaded_files or []:
                    file_path = Path(temporary_directory) / Path(uploaded_file.name).name
                    file_path.write_bytes(uploaded_file.getvalue())
                    paths.append(file_path)
                with st.spinner("Extracting text and creating embeddings..."):
                    chunks = load_documents(paths, int(chunk_size), int(chunk_overlap))
                    model_name = os.getenv(
                        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
                    )
                    store = VectorStore(SentenceTransformerEmbeddings(model_name))
                    store.add_documents(chunks)
            st.session_state.vector_store = store
            st.session_state.chat_history = []
            st.success(f"Indexed {store.size} text chunks from {len(paths)} document(s).")
        except (ValueError, RuntimeError, OSError) as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Indexing failed: {exc}")

    if st.session_state.get("vector_store"):
        st.success(f"{st.session_state.vector_store.size} chunks are ready for questions.")
    if not os.getenv("OPENAI_API_KEY", "").strip():
        st.info("Add OPENAI_API_KEY to .env to enable answers. Retrieval and source inspection remain available.")

st.header("2. Ask a question")
for entry in st.session_state.get("chat_history", []):
    with st.chat_message(entry["role"]):
        st.markdown(entry["content"])
        if entry.get("sources"):
            with st.expander("Retrieved source chunks"):
                _show_sources(entry["sources"])

question = st.chat_input("Ask something about your indexed documents")
if question:
    store: VectorStore | None = st.session_state.get("vector_store")
    if store is None:
        st.warning("Upload and index at least one PDF or TXT document first.")
    else:
        with st.chat_message("user"):
            st.markdown(question)
        st.session_state.setdefault("chat_history", []).append({"role": "user", "content": question})

        try:
            top_k = int(os.getenv("TOP_K", "4"))
            threshold = float(os.getenv("SIMILARITY_THRESHOLD", "0.15"))
            sources = store.search(question, top_k=top_k, score_threshold=threshold)
            if not sources:
                answer = "I couldn't find relevant information in the indexed documents to answer that question."
            else:
                answer = generate_answer(question, sources)
            with st.chat_message("assistant"):
                st.markdown(answer)
                if sources:
                    with st.expander("Retrieved source chunks"):
                        _show_sources(sources)
            st.session_state.chat_history.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
        except (RuntimeError, ValueError) as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Question answering failed: {exc}")


def _show_sources(sources: list[RetrievedChunk]) -> None:
    """Render retrieval evidence with source attribution and similarity."""
    for index, result in enumerate(sources, start=1):
        chunk = result.chunk
        page = f", page {chunk.page}" if chunk.page is not None else ""
        st.markdown(
            f"**[{index}] {chunk.source}{page}, chunk {chunk.chunk_index}** "
            f"(similarity {result.score:.3f})"
        )
        st.write(chunk.text)
