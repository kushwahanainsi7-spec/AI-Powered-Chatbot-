"""
Simple tests for the chatbot's intent matching.
Run with: pytest tests/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.chatbot import get_bot_response, preprocess


def test_preprocess_lowercases_and_cleans():
    result = preprocess("Where IS my Order??")
    assert result == result.lower()
    assert "?" not in result


def test_greeting_intent():
    response, intent, confidence = get_bot_response("hello there")
    assert intent == "greeting"
    assert confidence > 0


def test_order_status_intent():
    response, intent, confidence = get_bot_response("where is my order")
    assert intent == "order_status"


def test_return_policy_intent():
    response, intent, confidence = get_bot_response("how do I return an item")
    assert intent == "return_policy"


def test_unknown_intent_fallback():
    response, intent, confidence = get_bot_response("asdkjaslkdj qweoiqwe zzz")
    assert intent in ("unknown", "generated_fallback", "llm_fallback")


def test_no_false_positive_on_unrelated_long_query():
    """Regression test: a long, mostly out-of-vocabulary query that happens to
    share ONE word with an intent pattern (e.g. 'name') should NOT be
    confidently matched to that intent."""
    response, intent, confidence = get_bot_response(
        "suggest me some best shopping platform name"
    )
    assert intent != "bot_identity"


def test_short_genuine_query_still_matches():
    """A short query whose entire meaningful content matches a pattern should
    still be confidently matched (coverage check shouldn't over-block)."""
    response, intent, confidence = get_bot_response("what is your name")
    assert intent == "bot_identity"
