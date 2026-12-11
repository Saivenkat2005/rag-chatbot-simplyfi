# Changelog

All notable changes to **RAG Chatbot – SimplyFi (Lattice — Dataset AI)** are documented in this file.

## [1.1.0] - 2026-12-11

### Added
- `LICENSE` (MIT), `CONTRIBUTING.md`, `CHANGELOG.md`, and technical documentation under `docs/` (`ARCHITECTURE.md`, `SETUP.md`, `PROJECT_OVERVIEW.md`).
- Offline unit test coverage for `FaissDatasetIndex` in `tests/test_vector_store.py` and expanded error/provider coverage in `tests/test_llm.py` (`18 passed` with `pytest`).
- Verified application UI screenshots under `screenshots/` (`welcome-dark.png`, `dataset-explorer.png`, `lattice-chat.png`, `analytics.png`).

### Changed
- Updated `.gitignore` with comprehensive Python, IDE, Streamlit, and cache exclusions.
- Updated `README.md` with badges, Mermaid architecture diagram, screenshots, setup steps, troubleshooting, and project documentation links.

## [1.0.0] - 2026-12-11

### Added
- Completed Streamlit RAG application (`app.py`, `styles.css`, `.streamlit/config.toml`) with Chat, Dataset Explorer, Analytics, Model Settings, Evaluation, and Documentation pages.
- Tabular ingestion and cleaning pipeline (`rag_assistant/data.py`) supporting CSV and JSON files while preserving `row-N` / `record-N` source IDs.
- Local Sentence Transformer embedding and FAISS `IndexFlatIP` cosine-similarity index (`rag_assistant/vector_store.py`).
- Multi-provider LLM answer generation (`rag_assistant/llm.py`) supporting Groq, Ollama, and Hugging Face Inference API with explicit fallback abstention.
- Bundled sample catalog (`data/sample_dataset.csv`), 10-case evaluation suite (`tests/evaluation_cases.json`), and unit tests (`tests/test_data.py`, `tests/test_llm.py`).
