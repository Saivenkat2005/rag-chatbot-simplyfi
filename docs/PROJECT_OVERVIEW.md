# Project Overview

**RAG Chatbot – SimplyFi (Lattice — Dataset AI)** is a Retrieval-Augmented Generation application built for grounded question answering over structured CSV and JSON datasets.

## Problem Statement

General-purpose LLMs frequently hallucinate facts, mix outside knowledge with private records, or fail to cite which record produced a given answer when asked about tabular business data. Manually scanning spreadsheets or JSON exports does not scale for ad-hoc natural-language queries.

## Objectives

1. **Deterministic Data Cleaning:** Parse CSV and JSON datasets while stripping blank/duplicate rows and preserving original row/record provenance (`row-N`, `record-N`).
2. **Local Semantic Retrieval:** Embed every valid record locally with Sentence Transformers and search via FAISS cosine similarity (`IndexFlatIP`).
3. **Strict Grounded Generation:** Supply only records that meet a configurable similarity threshold (`top_k`, `similarity_threshold`) to the LLM and enforce explicit abstention when no record meets the threshold.
4. **Provider Flexibility & Security:** Support Groq, local Ollama, and Hugging Face Inference API while keeping credentials strictly in `.env`/environment variables.
5. **Observability & Evaluation:** Surface retrieved source cards, similarity scores, retrieval latency analytics, and a 10-case live evaluation dashboard.

## Implemented Capabilities

| Area | Implemented Behavior | Source Module |
| --- | --- | --- |
| Dataset parsing & cleaning | CSV and JSON (object, array, or `records`/`data`/`items` wrapper); drops empty & duplicate rows | `rag_assistant/data.py` |
| Provenance tracking | Original 1-based `record-N` (JSON) and `row-N` starting at `row-2` (CSV) | `rag_assistant/data.py` |
| Embeddings & vector store | Local Sentence Transformers + normalized `faiss.IndexFlatIP` cosine search | `rag_assistant/vector_store.py` |
| Threshold gating & abstention | Empty retrieval returns `"I could not find this information in the provided dataset."` | `rag_assistant/llm.py` |
| LLM providers | Groq (`llama-3.3-70b-versatile`), Ollama (`llama3.2`), Hugging Face (`Qwen/Qwen2.5-72B-Instruct`) | `rag_assistant/llm.py` |
| Interactive workspace | Chat, Dataset Explorer, Analytics, Model Settings, Evaluation, Documentation, Dark/Light mode | `app.py`, `styles.css` |
| Automated testing | 18 offline unit tests (`pytest`) + 10-case `evaluation_cases.json` | `tests/` |

## Known Scope & Limitations

- **Session-scoped state:** Uploaded datasets, FAISS indexes, chat history, and analytics reside in Streamlit `st.session_state` and reset when the server restarts.
- **Supported input formats:** Currently supports `.csv` and `.json` files (unstructured PDF/DOCX extraction is not part of this implementation).
- **LLM instruction adherence:** The system prompt instructs the model to cite record IDs and abstain when evidence is missing, though external LLM behavior should always be verified against the displayed source cards for high-stakes decisions.
