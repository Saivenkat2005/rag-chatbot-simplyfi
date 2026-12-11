# RAG Chatbot – SimplyFi

> **Lattice — Dataset AI**: An AI-powered Retrieval-Augmented Generation (RAG) workspace for grounded question answering over CSV and JSON datasets with source provenance, cosine-similarity retrieval, and multi-provider LLM support.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B?logo=streamlit&logoColor=white)
![FAISS](https://img.shields.io/badge/Vector%20DB-FAISS%20CPU-0467DF)
![Sentence Transformers](https://img.shields.io/badge/Embeddings-Sentence%20Transformers-FFD21E)
![LLM Providers](https://img.shields.io/badge/LLM-Groq%20%7C%20Ollama%20%7C%20Hugging%20Face-6E56CF)
![Tests](https://img.shields.io/badge/Tests-18%20passing-2EA043)
![License](https://img.shields.io/badge/License-MIT-blue)

**Repository:** [Saivenkat2005/rag-chatbot-simplyfi](https://github.com/Saivenkat2005/rag-chatbot-simplyfi) · **Branch:** `main` · **Assignment:** SimplyFI AI/ML Portfolio Project

---

## Table of Contents

- [Project Overview](#project-overview)
- [Application Screenshots](#application-screenshots)
- [Key Features](#key-features)
- [Technology Stack](#technology-stack)
- [Architecture](#architecture)
- [Installation and Setup](#installation-and-setup)
- [Configuration](#configuration)
- [Testing and Live Evaluation](#testing-and-live-evaluation)
- [Project Structure](#project-structure)
- [Troubleshooting](#troubleshooting)
- [Future Improvements](#future-improvements)
- [License and Academic Information](#license-and-academic-information)

---

## Project Overview

**RAG Chatbot – SimplyFi** (`Lattice — Dataset AI`) enables users to upload structured `.csv` or `.json` datasets, inspect data quality, build an in-memory semantic vector index locally, and ask natural-language questions backed by verifiable record citations.

### Problem Solved
Standard LLM chat interfaces hallucinate values or blend outside knowledge when queried about private tabular records. This application grounds every answer strictly in retrieved dataset rows that exceed a configurable cosine-similarity threshold—and abstains cleanly when evidence is absent.

### How RAG Works Here
1. Uploaded CSV/JSON files are parsed with Pandas, cleaned of blank and duplicate rows, and assigned original source IDs (`row-N` for CSV, `record-N` for JSON).
2. Valid records are embedded locally with Sentence Transformers (`sentence-transformers/all-MiniLM-L6-v2` by default) and indexed in FAISS `IndexFlatIP` using L2-normalized vectors.
3. Each user question is embedded with the same model and matched against the FAISS index (`top_k` and `similarity_threshold`).
4. Only retrieved records above the threshold are sent to the configured LLM provider (**Groq**, **Ollama**, or **Hugging Face**). If zero records qualify, generation is skipped and the app returns:
   `I could not find this information in the provided dataset.`

For deeper background and design rationale, see [`docs/PROJECT_OVERVIEW.md`](docs/PROJECT_OVERVIEW.md).

---

## Application Screenshots

| Welcome Workspace (Dark Mode) | Dataset Explorer & FAISS Indexing |
| :---: | :---: |
| ![Welcome Workspace](screenshots/welcome-dark.png) | ![Dataset Explorer](screenshots/dataset-explorer.png) |

| Grounded Chat & Source Provenance | Retrieval Analytics Dashboard |
| :---: | :---: |
| ![Chat and Sources](screenshots/lattice-chat.png) | ![Retrieval Analytics](screenshots/analytics.png) |

---

## Key Features

- **Structured Document Upload & Cleaning:** Supports `.csv` and `.json` (single objects, arrays of objects, or `records`/`data`/`items` wrappers); removes whitespace-only and duplicate rows while reporting missing values per column.
- **Source ID Provenance:** Preserves original positions (`row-2`, `row-3`, … for CSV; `record-1`, `record-2`, … for JSON) across indexing, prompting, and source cards.
- **Local Semantic Embeddings & Vector Search:** Generates normalized embeddings locally via `SentenceTransformer` and queries `faiss.IndexFlatIP` for cosine similarity.
- **Threshold-Gated Grounded Answering:** Passes only retrieved records above `similarity_threshold` to the LLM, treats records as untrusted data, and enforces explicit fallback abstention when no records match.
- **Multi-Provider LLM Support:** Switch between **Groq** (`llama-3.3-70b-versatile`), local **Ollama** (`llama3.2`), and **Hugging Face** (`Qwen/Qwen2.5-72B-Instruct`) with configurable model names, `Top-K` (1–20), similarity threshold (-0.10–0.90), and temperature (0.0–1.0).
- **Interactive Multi-Page Streamlit UI:** Includes **Chat** (multi-conversation history, starter prompts, copy/regenerate/feedback controls), **Dataset Explorer** (live search preview & column stats), **Analytics** (retrieval latency chart & query log), **Model Settings**, **Evaluation**, and **Documentation**, plus dark/light appearance toggle.
- **Credential Isolation:** Secrets (`GROQ_API_KEY`, `HUGGINGFACEHUB_API_TOKEN`) are read solely from `.env`/environment variables and are never rendered in the UI.

---

## Technology Stack

| Layer | Technology |
| --- | --- |
| **Language** | Python 3.10+ (tested on Python 3.12.10) |
| **Frontend & App Runtime** | Streamlit (`>=1.40,<2`) + custom CSS (`styles.css`, `.streamlit/config.toml`) |
| **Data Processing** | Pandas (`>=2.2,<3`), NumPy |
| **Embeddings** | Sentence Transformers (`>=3.3,<6`, default `sentence-transformers/all-MiniLM-L6-v2`) |
| **Vector Database** | FAISS CPU (`>=1.9,<2`, `IndexFlatIP` with normalized vectors) |
| **LLM Integrations** | Groq (`>=0.15,<2`), Hugging Face Hub (`>=0.27,<2`), Ollama local REST API |
| **Configuration** | `python-dotenv` (`>=1.0,<2`) |
| **Testing** | `pytest` (`>=8,<9`) |

---

## Architecture

```text
User Question
  → Query Embedding (SentenceTransformer, normalized vector)
  → Vector Similarity Search (FAISS IndexFlatIP, top_k & threshold filter)
  → Retrieved Dataset Records ([row-N] / [record-N])
  → Grounded System Prompt + Context
  → LLM Provider (Groq / Ollama / Hugging Face) OR Exact Fallback Abstention
  → Final Answer + Expandable Source Cards & Cosine Similarity Scores
```

```mermaid
flowchart TD
    Upload["CSV / JSON Dataset Upload"] --> Clean["Pandas Ingestion and Cleaning (rag_assistant/data.py)"]
    Clean --> Embed["SentenceTransformer Embeddings"]
    Embed --> Index["FAISS IndexFlatIP (rag_assistant/vector_store.py)"]

    Question["User Question"] --> QEmbed["Encode Query Vector"]
    QEmbed --> Search["Cosine Similarity Search (top_k, threshold)"]
    Index --> Search

    Search -->|"0 records >= threshold"| Fallback["Exact Abstention: I could not find this information in the provided dataset."]
    Search -->|"Matched records"| Context["Build Grounded Prompt (rag_assistant/llm.py)"]
    Context --> Provider["Groq / Ollama / Hugging Face"]
    Provider --> Answer["Cited Answer + Source IDs + Similarity Scores"]
```

For detailed module internals and sequence diagrams, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Saivenkat2005/rag-chatbot-simplyfi.git
cd rag-chatbot-simplyfi
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

- **Windows (PowerShell / CMD):**
  ```powershell
  .venv\Scripts\activate
  ```
- **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  ```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy `.env.example` to `.env` and enter the required credentials locally:

- **Windows:** `copy .env.example .env`
- **Linux / macOS:** `cp .env.example .env`

### 5. Run the application

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit (by default `http://localhost:8501`), upload a CSV or JSON file (such as `data/sample_dataset.csv`) in **Dataset Explorer**, wait for FAISS indexing, and ask questions in **Chat**.

For complete provider setup (including local Ollama), see [`docs/SETUP.md`](docs/SETUP.md).

---

## Configuration

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `GROQ_API_KEY` | Yes (for Groq) | `""` | Groq Cloud API key stored in `.env` |
| `HUGGINGFACEHUB_API_TOKEN` | Yes (for Hugging Face) | `""` | Hugging Face Inference API token stored in `.env` |
| `OLLAMA_BASE_URL` | Yes (for Ollama) | `http://localhost:11434` | Local Ollama API endpoint |
| `EMBEDDING_MODEL` | No | `sentence-transformers/all-MiniLM-L6-v2` | Sentence Transformer model identifier |

> Never commit `.env` or enter secrets into the web UI.

---

## Testing and Live Evaluation

### Offline Unit Tests (`pytest`)

Run the unit test suite (all tests run offline without external API keys or model downloads):

```bash
python -m pytest -v
```

**Latest verified run:** `18 passed` (`python -m pytest -v`) across:
- `tests/test_data.py` — CSV/JSON parsing, nested JSON normalization, `row-N`/`record-N` ID preservation, blank/duplicate filtering, missing value counts, invalid input errors (7 tests)
- `tests/test_llm.py` — Empty-retrieval fallback abstention, context isolation, invalid provider error, missing `GROQ_API_KEY` / `HUGGINGFACEHUB_API_TOKEN` errors, mocked Ollama response parsing, empty response guard (7 tests)
- `tests/test_vector_store.py` — FAISS cosine search & threshold filtering, blank query handling, parameter validation, invalid vector shape error (4 tests)

### 10-Case Live Evaluation Dashboard

`tests/evaluation_cases.json` provides 10 ground-truth prompts (9 answerable + 1 out-of-dataset abstention case) paired with `data/sample_dataset.csv`. Once a dataset is indexed and an LLM provider is configured, open **Evaluation → Run 10 live evaluations** in the app to execute real retrieval and generation checks and download `evaluation-results.json`.

---

## Project Structure

```text
rag-chatbot-simplyfi/
├── .env.example                  # Environment variable template (safe placeholders)
├── .gitignore                    # Python, venv, cache, IDE, and secret exclusions
├── .streamlit/
│   └── config.toml               # Streamlit dark theme configuration
├── CHANGELOG.md                  # Release history
├── CONTRIBUTING.md               # Contribution and testing guidelines
├── LICENSE                       # MIT License
├── README.md                     # Main project documentation
├── app.py                        # Streamlit multi-page application entry point
├── requirements.txt              # Runtime and test dependencies
├── styles.css                    # Custom dark/light UI styling
├── data/
│   └── sample_dataset.csv        # Sample 10-row outdoor gear catalog dataset
├── docs/
│   ├── ARCHITECTURE.md           # Pipeline design, module internals, sequence diagram
│   ├── PROJECT_OVERVIEW.md       # Problem statement, capabilities, and limitations
│   └── SETUP.md                  # Detailed Windows/Linux/macOS setup & provider guide
├── rag_assistant/
│   ├── __init__.py               # Package marker
│   ├── data.py                   # CSV/JSON ingestion, cleaning, and provenance IDs
│   ├── llm.py                    # Prompt builder, abstention fallback, LLM dispatch
│   └── vector_store.py           # Sentence Transformer embeddings & FAISS IndexFlatIP
├── screenshots/
│   ├── analytics.png             # Retrieval analytics view
│   ├── dataset-explorer.png      # Dataset Explorer metrics and preview table
│   ├── lattice-chat.png          # Chat answer with expanded FAISS source cards
│   └── welcome-dark.png          # Initial dark-mode Chat workspace
└── tests/
    ├── evaluation_cases.json     # 10-case sample evaluation prompts & expected sources
    ├── test_data.py              # Ingestion and cleaning unit tests
    ├── test_llm.py               # Grounding, fallback, and provider unit tests
    └── test_vector_store.py      # Offline FAISS retrieval and validation unit tests
```

---

## Troubleshooting

- **`GROQ_API_KEY is not configured` / `HUGGINGFACEHUB_API_TOKEN is not configured`:** Ensure `.env` exists in the project root with the corresponding key set, then restart `streamlit run app.py`.
- **`The Ollama service did not respond`:** Start the Ollama service locally, confirm `OLLAMA_BASE_URL` (default `http://localhost:11434`), and ensure the selected model is pulled (`ollama pull llama3.2`).
- **`Could not load the embedding model`:** Verify internet access on first run so Hugging Face can cache `sentence-transformers/all-MiniLM-L6-v2` locally.
- **`The embedding model changed. Re-index the dataset in Model Settings first.`:** After switching the Sentence Transformer model in **Model Settings**, click **Re-index dataset with selected model** so query and document vector spaces match.
- **`Unsupported file format` or `Column names must be unique`:** Upload a valid `.csv` or `.json` file with non-empty, uniquely named columns.

---

## Future Improvements

- Optional persistent FAISS index storage across server restarts (datasets and indexes currently live in Streamlit session memory).
- Support for additional document formats such as PDF and Markdown alongside tabular CSV/JSON datasets.
- Streaming token output for Groq, Ollama, and Hugging Face chat completions.
- Automated GitHub Actions workflow to run `pytest` on pull requests.

---

## License and Academic Information

- **License:** Distributed under the [MIT License](LICENSE).
- **Academic Context:** Developed as a Retrieval-Augmented Generation AI/ML portfolio and assignment project for **SimplyFI**.
