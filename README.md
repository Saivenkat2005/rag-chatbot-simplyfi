# RAG Chatbot — SimplyFI Softech India Pvt. Ltd.

A modular Retrieval-Augmented Generation (RAG) chatbot starter for the **AI/ML Trainee assignment**. Upload PDF or TXT documents, index their chunks, ask questions, and inspect the retrieved source passages used to ground each answer.

## Architecture

```text
PDF / TXT files
      │
      ▼
Load & clean text (pypdf / UTF-8)
      │
      ▼
Recursive chunking ──► Sentence-Transformers embeddings
                              │
                              ▼
                    FAISS cosine-similarity index
                              │
Question ──► embed ──► top-k relevant chunks
                              │
                              ▼
           Grounded prompt ──► OpenAI chat completion
                              │
                              ▼
     Answer with source citations + visible source chunks
```

## Tech stack

- Python 3.10+
- Streamlit for the interactive web application
- pypdf for PDF text extraction; built-in UTF-8 handling for TXT
- `sentence-transformers/all-MiniLM-L6-v2` for local embeddings
- FAISS CPU for in-memory vector search, with optional local persistence
- OpenAI Chat Completions for answer generation
- pytest for focused pipeline tests

## Repository layout

```text
rag-chatbot-simplyfi/
├── .env.example
├── .gitignore
├── README.md
├── requirements.txt
├── app.py
├── data/
│   └── sample_docs/
│       └── README.md
├── src/
│   ├── __init__.py
│   ├── generator.py
│   ├── ingest.py
│   └── retriever.py
└── tests/
    └── test_pipeline.py
```

## Setup

Python 3.10 or later is required. From a terminal, run:

```bash
git clone https://github.com/Saivenkat2005/rag-chatbot-simplyfi.git && cd rag-chatbot-simplyfi
python -m venv .venv
# Activate the environment: source .venv/bin/activate (macOS/Linux)
# or .venv\Scripts\activate (Windows)
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

On Windows, copy the environment template with `copy .env.example .env`. The embedding model is downloaded by Sentence-Transformers the first time documents are indexed. Add a valid OpenAI API key to `.env` to generate answers; document upload and retrieval can still be explored without it.

## Environment variables

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `OPENAI_API_KEY` | For answer generation | — | OpenAI API key; never commit this value. |
| `OPENAI_MODEL` | No | `gpt-4o-mini` | Chat completion model name. |
| `EMBEDDING_MODEL` | No | `sentence-transformers/all-MiniLM-L6-v2` | Hugging Face sentence-transformer model. |
| `CHUNK_SIZE` | No | `1000` | Maximum chunk size in characters. |
| `CHUNK_OVERLAP` | No | `150` | Character overlap between adjacent chunks. |
| `TOP_K` | No | `4` | Maximum number of passages retrieved per question. |
| `SIMILARITY_THRESHOLD` | No | `0.15` | Minimum cosine similarity for a passage to be used. |

## Usage

1. Start the app with `streamlit run app.py`.
2. Upload one or more `.pdf` or `.txt` files in the sidebar and select **Index documents**.
3. Ask a question in the chat box. The app retrieves relevant passages and asks the configured OpenAI model to answer only from those passages.
4. Expand **Retrieved source chunks** below an answer to inspect the evidence and its document/page attribution.

For direct use in Python, `src.ingest.load_documents()` loads and chunks files, `src.retriever.VectorStore` indexes and searches them, and `src.generator.generate_answer()` produces a cited answer.

## Evaluation notes and limitations

- The answer prompt explicitly instructs the model to treat retrieved text as untrusted evidence, avoid unsupported claims, and cite evidence using `[1]`, `[2]`, etc. If retrieval finds no passage above the configured threshold, generation is skipped and the user is told that the indexed documents do not contain a relevant answer.
- Citations identify the source file and chunk (and PDF page where available); they are not a guarantee of factual correctness. Evaluate retrieval separately from generation using representative questions, expected source passages, and a held-out set of documents. Track retrieval precision/recall, answer faithfulness, citation correctness, and latency.
- Embeddings are generated locally. Prompts and retrieved text are sent to the configured OpenAI API when a question is answered. Do not upload sensitive documents unless permitted by your data-handling policy.
- The starter keeps its index in memory in the Streamlit session. `VectorStore.save()` and `VectorStore.load()` are provided for optional local FAISS persistence; local index files are ignored by git.
- Scanned/image-only PDFs need OCR, which is intentionally outside this starter's scope. PDF extraction reports empty documents rather than silently indexing them.
- This project is an educational assignment starter, not a production deployment. Add authentication, upload limits, observability, rate limiting, and durable storage before exposing it to untrusted users.

## Run tests

```bash
pytest -q
```

## Assignment

**SimplyFI Softech India Pvt. Ltd. | Bangalore | AI/ML Trainee**