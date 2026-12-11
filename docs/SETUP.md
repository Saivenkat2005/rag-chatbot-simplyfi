# Setup and Usage Guide

This guide covers local installation, environment variable configuration, running the Streamlit application, and executing tests.

## Prerequisites

- **Python:** 3.10 or newer (verified with Python 3.12.10).
- **LLM Provider:** At least one of:
  - A **Groq** API key (`GROQ_API_KEY`)
  - A **Hugging Face** Inference API token (`HUGGINGFACEHUB_API_TOKEN`)
  - A running local **Ollama** instance (`OLLAMA_BASE_URL`, default `http://localhost:11434`)
- **Network / Disk:** Required on first run to install Python packages and download the Sentence Transformer embedding model (default `sentence-transformers/all-MiniLM-L6-v2`).

## 1. Clone and Create a Virtual Environment

```bash
git clone https://github.com/Saivenkat2005/rag-chatbot-simplyfi.git
cd rag-chatbot-simplyfi
python -m venv .venv
```

Activate the virtual environment:

- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **Windows (Command Prompt):**
  ```cmd
  .venv\Scripts\activate
  ```
- **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  ```

## 2. Install Dependencies

```bash
pip install -r requirements.txt
```

## 3. Configure Environment Variables

Copy `.env.example` to `.env`:

- **Windows (PowerShell):**
  ```powershell
  Copy-Item .env.example .env
  ```
- **Linux / macOS:**
  ```bash
  cp .env.example .env
  ```

Edit `.env` and populate only the provider you plan to use:

| Variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `GROQ_API_KEY` | When using Groq | — | Groq Cloud API credential read from environment |
| `HUGGINGFACEHUB_API_TOKEN` | When using Hugging Face | — | Hugging Face Inference API token |
| `OLLAMA_BASE_URL` | When using Ollama | `http://localhost:11434` | Local Ollama server base URL |
| `EMBEDDING_MODEL` | No | `sentence-transformers/all-MiniLM-L6-v2` | Default Sentence Transformer model |

> Leave unused API keys blank in `.env`. Never commit `.env` or paste API keys into the Streamlit UI.

### Using Ollama Locally

1. Install and start Ollama on your machine.
2. Pull the model configured in **Model Settings** (default `llama3.2`):
   ```bash
   ollama pull llama3.2
   ```
3. In the app's **Model Settings** page, select **Ollama** as the LLM provider.

## 4. Run the Application

```bash
streamlit run app.py
```

Open the local URL printed in the terminal (typically `http://localhost:8501`):

1. Open **Dataset Explorer** in the sidebar.
2. Upload a `.csv` or `.json` file (you can test with `data/sample_dataset.csv`).
3. Wait for Sentence Transformer embeddings and FAISS indexing to finish.
4. Switch to **Chat** and ask questions about the dataset; expand **Sources** under each answer to inspect retrieved row/record IDs and cosine similarity scores.

## 5. Run Unit Tests and Live Evaluation

### Offline Unit Tests

```bash
python -m pytest -v
```

### Live 10-Case Evaluation

1. Upload `data/sample_dataset.csv` in **Dataset Explorer**.
2. Ensure your chosen provider is configured and marked **available** in **Model Settings**.
3. Open **Evaluation** and click **Run 10 live evaluations**.
4. Review the grounding check results and optionally download `evaluation-results.json`.
