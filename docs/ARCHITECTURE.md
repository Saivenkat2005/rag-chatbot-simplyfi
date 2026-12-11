# System Architecture

This document describes the implemented Retrieval-Augmented Generation (RAG) pipeline, module responsibilities, and runtime data flow in **RAG Chatbot – SimplyFi (Lattice — Dataset AI)**.

## End-to-End RAG Workflow

```mermaid
flowchart TD
    Upload["CSV or JSON Upload in Dataset Explorer"] --> Parse["rag_assistant.data.load_dataset"]
    Parse --> Clean["Normalize whitespace, drop empty and duplicate rows"]
    Clean --> SourceID["Assign source IDs (row-N / record-N)"]
    SourceID --> Embed["SentenceTransformer encode (normalized embeddings)"]
    Embed --> Faiss["FAISS IndexFlatIP (cosine similarity)"]

    Question["User Question in Chat"] --> QEmbed["Encode question vector"]
    QEmbed --> Search["FaissDatasetIndex.search (top_k, threshold)"]
    Faiss --> Search

    Search -->|"No records >= threshold"| Abstain["Return exact FALLBACK_ANSWER"]
    Search -->|"Matched records"| Prompt["build_messages (system grounding + retrieved records)"]
    Prompt --> Provider{"Selected LLM Provider"}
    Provider -->|"Groq"| Groq["Groq Chat Completions"]
    Provider -->|"Ollama"| Ollama["Ollama /api/chat"]
    Provider -->|"Hugging Face"| HF["Hugging Face InferenceClient"]
    Groq --> Answer["Cited Answer + Expandable Source Cards"]
    Ollama --> Answer
    HF --> Answer
```

## Module Breakdown

### 1. Presentation & Session Orchestration (`app.py`, `styles.css`, `.streamlit/config.toml`)
- **Framework:** Streamlit multi-page workspace (`Chat`, `Dataset Explorer`, `Analytics`, `Model Settings`, `Evaluation`, `Documentation`).
- **State management:** Dataset metadata, SHA-256 upload digest, `FaissDatasetIndex` instance, conversation list, query latency log, feedback, and evaluation results live in `st.session_state` (in-memory for the active server session).
- **Theme:** Custom dark theme configured via `.streamlit/config.toml` and `styles.css`, with a runtime light appearance toggle injected via CSS variables.
- **Security boundary:** `provider_ready()` checks `os.getenv("GROQ_API_KEY")`, `os.getenv("HUGGINGFACEHUB_API_TOKEN")`, or `${OLLAMA_BASE_URL}/api/version` without ever rendering credential values in the UI.

### 2. Dataset Ingestion & Normalization (`rag_assistant/data.py`)
- **`_read_frame(contents, filename)`**:
  - `.csv`: Parsed via `pandas.read_csv(..., skip_blank_lines=False)`.
  - `.json`: Decoded as UTF-8 (`utf-8-sig`), supporting a single JSON object, a list of objects, or a wrapper dict containing `"records"`, `"data"`, or `"items"`, flattened with `pandas.json_normalize`.
- **`load_dataset(contents, filename)`**:
  - Validates non-empty frames, non-empty column names, and unique column names.
  - Replaces whitespace-only cells (`^\s*$`) with `pd.NA`.
  - Assigns 1-based `record-N` IDs for JSON and header-aware `row-N` IDs (starting at `row-2`) for CSV.
  - Removes fully empty rows and duplicate rows while tracking `records_read`, `valid_records`, `empty_records`, `duplicate_records`, and `missing_by_column`.
  - Formats each valid row as `"key: value"` lines omitting missing fields.

### 3. Vector Indexing & Retrieval (`rag_assistant/vector_store.py`)
- **`FaissDatasetIndex`**:
  - Encodes every document's text with `SentenceTransformer(model_name)` using `normalize_embeddings=True`.
  - Converts embeddings to contiguous `float32` arrays and validates 2D shape `(N, D)`.
  - Stores vectors in `faiss.IndexFlatIP(D)`, where inner product over L2-normalized vectors equals cosine similarity.
- **`search(question, top_k=5, threshold=0.25)`**:
  - Validates `1 <= top_k <= 20` and `-1.0 <= threshold <= 1.0`.
  - Returns `([], 0.0)` immediately for blank questions.
  - Embeds the query with the same model and filters FAISS results to entries with `index >= 0` and `score >= threshold`, recording elapsed retrieval latency.

### 4. Grounded Prompting & LLM Dispatch (`rag_assistant/llm.py`)
- **`FALLBACK_ANSWER`**: `"I could not find this information in the provided dataset."`
- **`build_messages(question, sources)`**:
  - Formats only the retrieved records as `[source_id]\ntext`.
  - Instructs the model via the system prompt to treat retrieved records as untrusted data, avoid outside knowledge, cite supporting record IDs in square brackets, and reply with `FALLBACK_ANSWER` when evidence is insufficient.
- **`answer_question(...)`**:
  - Short-circuits to `FALLBACK_ANSWER` when `sources` is empty (no LLM API call is made).
  - Dispatches to `_groq_answer`, `_ollama_answer`, or `_huggingface_answer` and enforces non-empty string responses via `_response_text`.

## Request Sequence

```mermaid
sequenceDiagram
    participant U as User
    participant UI as Streamlit UI (app.py)
    participant VS as FaissDatasetIndex
    participant LLM as llm.py / Provider

    U->>UI: Ask question
    UI->>VS: search(question, top_k, threshold)
    VS-->>UI: matched records + retrieval_seconds
    alt No records meet threshold
        UI-->>U: FALLBACK_ANSWER + empty sources expander
    else One or more records retrieved
        UI->>LLM: answer_question(question, sources, provider, model, temperature)
        LLM-->>UI: Grounded response with [row-N] / [record-N] citations
        UI-->>U: Assistant message + expandable source cards + similarity scores
    end
```
