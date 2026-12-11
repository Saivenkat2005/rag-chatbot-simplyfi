# Contributing

Contributions, bug reports, and documentation improvements are welcome.

## Local Development Setup

1. Clone the repository and create a virtual environment:
   ```bash
   git clone https://github.com/Saivenkat2005/rag-chatbot-simplyfi.git
   cd rag-chatbot-simplyfi
   python -m venv .venv
   ```
2. Activate the virtual environment and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` if testing live LLM calls locally. Never commit `.env` or any API keys.

## Running Tests

Before opening a pull request, verify that all offline unit tests pass:

```bash
python -m pytest -v
```

New features or bug fixes should include focused unit tests under `tests/`. Keep unit tests deterministic and independent of live network calls or paid API keys by mocking external provider clients where appropriate.

## Guidelines

- Keep retrieval grounding and abstention behavior explicit (`FALLBACK_ANSWER` when no retrieved record meets the similarity threshold).
- Never render, log, or commit secrets (`GROQ_API_KEY`, `HUGGINGFACEHUB_API_TOKEN`, or local credential files).
- Keep documentation (`README.md` and `docs/`) synchronized with any configuration or pipeline changes.
