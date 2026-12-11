import json
from io import BytesIO

import pytest

import rag_assistant.llm as llm_module
from rag_assistant.llm import (
    FALLBACK_ANSWER,
    _response_text,
    answer_question,
    build_messages,
)


def test_empty_retrieval_returns_exact_fallback_without_calling_a_provider():
    assert answer_question("Unknown question", [], "Groq", "model") == FALLBACK_ANSWER


def test_only_retrieved_records_are_included_in_model_context():
    messages = build_messages(
        "What is the price?",
        [{"source_id": "row-2", "text": "product: Tent\nprice_usd: 249"}],
    )
    assert "row-2" in messages[1]["content"]
    assert "249" in messages[1]["content"]
    assert "outside knowledge" in messages[0]["content"]
    assert "not-retrieved" not in messages[1]["content"]


def test_unrecognized_provider_fails_explicitly():
    with pytest.raises(ValueError, match="Choose Groq"):
        answer_question(
            "Question",
            [{"source_id": "row-1", "text": "name: Tent"}],
            "Unknown",
            "model",
        )


def test_missing_groq_api_key_raises_runtime_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY is not configured"):
        answer_question(
            "Question",
            [{"source_id": "row-2", "text": "name: Tent"}],
            "Groq",
            "llama-3.3-70b-versatile",
        )


def test_missing_huggingface_token_raises_runtime_error(monkeypatch):
    monkeypatch.delenv("HUGGINGFACEHUB_API_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="HUGGINGFACEHUB_API_TOKEN is not configured"):
        answer_question(
            "Question",
            [{"source_id": "row-2", "text": "name: Tent"}],
            "Hugging Face",
            "Qwen/Qwen2.5-72B-Instruct",
        )


def test_ollama_answer_parses_mocked_response(monkeypatch):
    class _FakeResponse(BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    payload = json.dumps({"message": {"content": "  The price is 249 [row-2].  "}}).encode("utf-8")
    monkeypatch.setattr(llm_module, "urlopen", lambda *_args, **_kwargs: _FakeResponse(payload))
    answer = answer_question(
        "What is the price?",
        [{"source_id": "row-2", "text": "price_usd: 249"}],
        "Ollama",
        "llama3.2",
    )
    assert answer == "The price is 249 [row-2]."


def test_empty_model_response_raises_runtime_error():
    with pytest.raises(RuntimeError, match="empty response"):
        _response_text("   ")
    with pytest.raises(RuntimeError, match="empty response"):
        _response_text(None)
