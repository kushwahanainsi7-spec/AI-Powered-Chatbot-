"""
Core chatbot engine.

Pipeline:
1. Preprocess user text (lowercase, tokenize, remove stopwords, lemmatize) using NLTK.
   Logs the real reason and falls back to a built-in tokenizer/stopword list if NLTK
   corpora are unavailable.
2. Match the cleaned text against a bank of FAQ patterns using TF-IDF + cosine
   similarity (scikit-learn).
3. If confidence is below CONFIDENCE_THRESHOLD, fall back to the Groq LLM API
   (configurable via .env: GROQ_API_KEY, GROQ_MODEL) with recent conversation
   history for follow-up context. Real LLM errors are logged instead of swallowed.
"""

import json
import logging
import os
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DATA_PATH = BASE_DIR / "data" / "faqs.json"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.55"))

SYSTEM_PROMPT = (
    "You are My AI Buddy, an AI-powered chatbot assistant built to answer user questions and "
    "help with both general topics and customer support. Be clear, concise, and helpful. "
    "Use Markdown formatting where appropriate: fenced code blocks with language tags "
    "for code, Markdown tables for comparisons, and bullet/numbered lists for steps. "
    "Use the conversation history to answer follow-up questions accurately."
)

FALLBACK_STOPWORDS = {
    "a", "an", "the", "is", "are", "am", "do", "does", "did", "i", "you",
    "he", "she", "it", "we", "they", "my", "your", "his", "her", "its",
    "our", "their", "to", "of", "in", "on", "at", "for", "with", "about",
    "this", "that", "these", "those", "and", "or", "but", "if", "please",
    "can", "could", "would", "will", "shall", "me", "us", "be", "been",
    "up", "down", "out", "over", "under", "again", "then", "once", "here",
}

# ---------------------------------------------------------------------------
# NLTK setup (logs real errors if corpora are unavailable)
# ---------------------------------------------------------------------------
_NLTK_READY = False
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import word_tokenize

    for pkg in ("punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"):
        resource_path = f"tokenizers/{pkg}" if "punkt" in pkg else f"corpora/{pkg}"
        try:
            nltk.data.find(resource_path)
        except LookupError:
            logger.info("NLTK resource '%s' not found locally; attempting download...", pkg)
            nltk.download(pkg, quiet=True)

    _lemmatizer = WordNetLemmatizer()
    _stop_words = set(stopwords.words("english"))

    def _tokenize(text: str) -> List[str]:
        return word_tokenize(text)

    def _lemmatize(word: str) -> str:
        return _lemmatizer.lemmatize(word)

    # Smoke-test that the resources actually work
    _tokenize("test sentence")
    _lemmatize("running")
    _NLTK_READY = True
    logger.info("NLTK preprocessing initialized successfully.")
except Exception as exc:
    _NLTK_READY = False
    logger.warning(
        "NLTK unavailable (%s: %s). Falling back to built-in regex tokenizer/stopwords.",
        type(exc).__name__,
        exc,
    )


def preprocess(text: str) -> str:
    """Clean, tokenize, remove stopwords and lemmatize/normalize the input text."""
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    if _NLTK_READY:
        tokens = _tokenize(text)
        tokens = [_lemmatize(t) for t in tokens if t not in _stop_words and t.strip()]
    else:
        tokens = [t for t in text.split() if t not in FALLBACK_STOPWORDS and t.strip()]

    return " ".join(tokens) if tokens else text


# ---------------------------------------------------------------------------
# Groq LLM fallback (with explicit error logging)
# ---------------------------------------------------------------------------
def get_groq_config() -> Tuple[str, str]:
    """Read Groq config dynamically so .env changes take effect cleanly."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    model = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
    return api_key, model


def _build_messages(user_message: str, history: Optional[List[Dict]] = None) -> List[Dict[str, str]]:
    messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        for item in history[-6:]:
            user_msg = item.get("user_message")
            bot_msg = item.get("bot_response")
            if user_msg:
                messages.append({"role": "user", "content": str(user_msg)})
            if bot_msg:
                messages.append({"role": "assistant", "content": str(bot_msg)})
    messages.append({"role": "user", "content": user_message})
    return messages


def _groq_fallback_reply(
    user_message: str,
    history: Optional[List[Dict]] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Call Groq chat completions API. Returns (reply_text, error_message)."""
    api_key, model = get_groq_config()
    if not api_key:
        err = "GROQ_API_KEY is not configured. Add it to your .env file to enable Groq LLM fallback."
        logger.error("Groq fallback skipped: %s", err)
        return None, err

    try:
        from groq import Groq

        client = Groq(api_key=api_key)
        messages = _build_messages(user_message, history=history)
        completion = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.5,
            max_tokens=1024,
        )
        content = completion.choices[0].message.content
        if not content or not content.strip():
            err = f"Groq model '{model}' returned an empty response."
            logger.error("Groq fallback error: %s", err)
            return None, err
        logger.info("Groq fallback succeeded using model '%s'.", model)
        return content.strip(), None
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        logger.error("Groq API call failed for model '%s': %s", model, err)
        return None, err


# ---------------------------------------------------------------------------
# Intent matcher
# ---------------------------------------------------------------------------
class IntentMatcher:
    def __init__(self, faq_path: Path = DATA_PATH):
        with open(faq_path, "r", encoding="utf-8") as f:
            self.faqs = json.load(f)

        self.pattern_texts: List[str] = []
        self.pattern_intents: List[int] = []  # index into self.faqs

        for idx, faq in enumerate(self.faqs):
            for pattern in faq["patterns"]:
                self.pattern_texts.append(preprocess(pattern))
                self.pattern_intents.append(idx)

        self.vectorizer = TfidfVectorizer()
        self.pattern_matrix = self.vectorizer.fit_transform(self.pattern_texts)

    def match(
        self,
        user_message: str,
        history: Optional[List[Dict]] = None,
    ) -> Dict:
        """Return structured match dict: response, intent, confidence, source, error."""
        cleaned = preprocess(user_message)
        user_vec = self.vectorizer.transform([cleaned])
        similarities = cosine_similarity(user_vec, self.pattern_matrix)[0]

        best_idx = similarities.argmax()
        raw_score = float(similarities[best_idx])

        # Penalize queries where most words are outside the intent vocabulary so
        # a single overlapping keyword (e.g. "ai" in "what diff between ai , ml")
        # cannot falsely score 1.0 and skip the Groq LLM fallback.
        user_tokens = [t for t in cleaned.split() if t]
        if user_tokens:
            in_vocab_count = sum(1 for t in user_tokens if t in self.vectorizer.vocabulary_)
            coverage = in_vocab_count / len(user_tokens)
        else:
            coverage = 0.0
        best_score = raw_score * coverage

        if best_score >= CONFIDENCE_THRESHOLD:
            faq_idx = self.pattern_intents[best_idx]
            faq = self.faqs[faq_idx]
            response = random.choice(faq["responses"])
            return {
                "response": response,
                "intent": faq["intent"],
                "confidence": round(best_score, 3),
                "source": "intent_matcher",
                "error": None,
            }

        # Low confidence: fall back to Groq LLM API with session context.
        groq_reply, groq_error = _groq_fallback_reply(user_message, history=history)
        if groq_reply:
            return {
                "response": groq_reply,
                "intent": "groq_fallback",
                "confidence": round(best_score, 3),
                "source": "groq_llm",
                "error": None,
            }

        # Do NOT hide LLM errors behind a misleading generic reply.
        error_reply = (
            "I could not match this to a built-in intent, and the Groq LLM fallback "
            f"failed: {groq_error}"
        )
        return {
            "response": error_reply,
            "intent": "llm_error",
            "confidence": round(best_score, 3),
            "source": "fallback_error",
            "error": groq_error,
        }


# Singleton instance used by the API layer
matcher = IntentMatcher()


def get_bot_response(
    user_message: str,
    history: Optional[List[Dict]] = None,
) -> Tuple[str, str, float]:
    """Backward-compatible tuple helper returning (response, intent, confidence)."""
    result = matcher.match(user_message, history=history)
    return result["response"], result["intent"], result["confidence"]


def get_bot_result(
    user_message: str,
    history: Optional[List[Dict]] = None,
) -> Dict:
    """Return full response dict including source ('intent_matcher' | 'groq_llm' | 'fallback_error')."""
    return matcher.match(user_message, history=history)
