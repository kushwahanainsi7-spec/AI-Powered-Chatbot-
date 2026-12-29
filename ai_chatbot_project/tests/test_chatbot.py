"""
Tests for My AI Buddy:
- NLTK preprocessing
- 20+ intents & coverage-weighted TF-IDF cosine similarity matching
- Regression tests ensuring partial keyword overlaps (like "what diff between ai , ml")
  do NOT falsely match built-in intents
- Groq LLM fallback error reporting (does not hide real errors)
- Groq LLM fallback context handling (mocked)
- FastAPI endpoints, empty/long input validation, SQLite logging, and rate limiting
Run with: pytest tests/ -v
"""
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import chatbot, database, main


def test_intent_count_at_least_20():
    assert len(chatbot.matcher.faqs) >= 20


def test_preprocess_lowercases_and_cleans():
    result = chatbot.preprocess("Where IS my Order??")
    assert result == result.lower()
    assert "?" not in result


def test_who_are_you_matches_bot_identity_as_my_ai_buddy():
    result = chatbot.get_bot_result("who are you?")
    assert result["intent"] == "bot_identity"
    assert result["source"] == "intent_matcher"
    assert "My AI Buddy" in result["response"]
    assert result["confidence"] >= chatbot.CONFIDENCE_THRESHOLD


def test_ai_ml_diff_does_not_match_bot_identity(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    for query in ("what diff between ai , ml", "tell me about ai", "who is narendra modi"):
        result = chatbot.get_bot_result(query)
        assert result["intent"] != "bot_identity", f"False match for {query}: {result}"
        assert result["source"] == "fallback_error"


def test_five_builtin_intents():
    cases = [
        ("hello there", "greeting"),
        ("where is my order", "order_status"),
        ("how do I return an item", "return_policy"),
        ("what payment methods do you accept", "payment_methods"),
        ("i forgot my password", "account_issue"),
    ]
    for query, expected_intent in cases:
        result = chatbot.get_bot_result(query)
        assert result["intent"] == expected_intent, f"{query} -> {result}"
        assert result["source"] == "intent_matcher"


def test_missing_groq_key_reports_real_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    result = chatbot.get_bot_result("did you aware of satyagrah?")
    assert result["source"] == "fallback_error"
    assert result["intent"] == "llm_error"
    assert "GROQ_API_KEY" in result["error"]


def test_groq_fallback_passes_history_context(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test_key")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")

    mock_completion = MagicMock()
    mock_completion.choices = [MagicMock(message=MagicMock(content="Mocked Groq reply"))]

    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = mock_completion

    history = [{"user_message": "I like Python", "bot_response": "Python is great!"}]

    with patch("groq.Groq", return_value=mock_client):
        result = chatbot.get_bot_result("give me a follow-up tip about it", history=history)

    assert result["source"] == "groq_llm"
    assert result["intent"] == "groq_fallback"
    assert result["response"] == "Mocked Groq reply"
    sent_messages = mock_client.chat.completions.create.call_args.kwargs["messages"]
    assert any(m["content"] == "I like Python" for m in sent_messages)


def test_api_health_chat_history_and_validation(tmp_path, monkeypatch):
    test_db = tmp_path / "test_logs.db"
    monkeypatch.setattr(database, "DB_PATH", test_db)
    main._request_timestamps.clear()
    database.init_db()

    with TestClient(main.app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["intent_count"] >= 20

        r = client.post("/api/chat", json={"session_id": "s1", "message": "who are you?"})
        assert r.status_code == 200
        data = r.json()
        assert data["intent"] == "bot_identity"
        assert data["source"] == "intent_matcher"

        hist = client.get("/api/history/s1")
        assert hist.status_code == 200
        assert len(hist.json()["history"]) == 1
        assert hist.json()["history"][0]["intent"] == "bot_identity"

        assert client.post("/api/chat", json={"session_id": "s1", "message": ""}).status_code == 422
        assert client.post("/api/chat", json={"session_id": "s1", "message": "   "}).status_code == 400
        assert client.post("/api/chat", json={"session_id": "s1", "message": "a" * 2500}).status_code == 422


def test_rate_limit_enforced(tmp_path, monkeypatch):
    test_db = tmp_path / "rate_logs.db"
    monkeypatch.setattr(database, "DB_PATH", test_db)
    monkeypatch.setattr(main, "RATE_LIMIT_MAX_REQUESTS", 3)
    main._request_timestamps.clear()
    database.init_db()

    with TestClient(main.app) as client:
        for _ in range(3):
            assert client.post("/api/chat", json={"session_id": "rl", "message": "hello"}).status_code == 200
        blocked = client.post("/api/chat", json={"session_id": "rl", "message": "hello"})
        assert blocked.status_code == 429
        assert "Retry-After" in blocked.headers
