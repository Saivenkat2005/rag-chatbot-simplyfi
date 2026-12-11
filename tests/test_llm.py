import pytest

from rag_assistant.llm import FALLBACK_ANSWER, answer_question, build_messages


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
