# Lattice — Dataset AI

A Streamlit workspace for asking questions about CSV and JSON datasets. It cleans uploaded
records, embeds each valid record with Sentence Transformers, indexes the vectors in FAISS,
retrieves the actual closest rows, and sends only those rows and the user's question to a
configured LLM provider. Answers expose source IDs and measured cosine similarity scores.

## Requirements

- Python 3.10 or newer
- A Groq API key, a Hugging Face Inference API token, or a running local Ollama service
- Internet access on first run to install dependencies and download the embedding model

## Install and run

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` to configure the provider you plan to use. For Ollama, install and start Ollama
separately, pull the model you select in Model Settings, and keep `OLLAMA_BASE_URL` pointed
at its API. Do not commit `.env` or paste credentials into the UI.

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit, upload a CSV or JSON dataset in **Dataset Explorer**,
wait for the Sentence Transformer embeddings and FAISS index to finish, then ask questions in
**Chat**. `data/sample_dataset.csv` can be used to try the workflow. Uploaded files are not
silently preloaded.

## RAG and data handling

- CSV files and JSON objects/arrays of records are parsed with Pandas.
- Whitespace-only cells count as missing values; fully empty rows (including blank CSV rows) and duplicate rows are
  excluded. Partial rows remain, and missing fields are omitted from their searchable text.
- Source IDs preserve original positions (`row-N` for CSV, `record-N` for JSON).
- Each remaining row is embedded locally with the configured Sentence Transformer and
  indexed in FAISS `IndexFlatIP` using normalized vectors (cosine similarity).
- The configured Top-K records above the similarity threshold, and no other dataset rows,
  form the LLM context. If no rows meet the threshold, the app returns exactly:
  `I could not find this information in the provided dataset.`
- Provider secrets are read from `.env`/environment variables and are not rendered in the UI.
- Dataset, index, conversations, and query analytics live in Streamlit session memory.
  They are not persisted across server restarts.

The prompt requires abstention and citations, but LLMs can fail to follow instructions.
For high-stakes use, review the retrieved source cards and independently validate outputs.

## Providers

| Provider | Credential / service | Default model |
|---|---|---|
| Groq | `GROQ_API_KEY` | `llama-3.3-70b-versatile` |
| Ollama | Local API at `OLLAMA_BASE_URL` | `llama3.2` |
| Hugging Face | `HUGGINGFACEHUB_API_TOKEN` | `Qwen/Qwen2.5-72B-Instruct` |

Model names can be changed in Model Settings. Hugging Face model access and provider model
availability depend on your account and service configuration.

## Tests and live evaluation

Run the local unit tests:

```powershell
python -m pytest -q
```

`tests/evaluation_cases.json` contains ten expected-answer/source cases, including an
out-of-dataset question. To record **actual** answers and grounding checks, upload
`data/sample_dataset.csv`, configure a working LLM provider, then run **Evaluation →
Run 10 live evaluations**. The app creates and downloads `evaluation-results.json` from
real retrieval scores and provider responses; it does not claim answers or scores before
the evaluation has run. The embedding model and Python packages are downloaded/installed
at runtime and may require additional disk space.
