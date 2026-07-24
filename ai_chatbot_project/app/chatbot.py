"""
Core chatbot engine.

Pipeline:
1. Preprocess user text (lowercase, tokenize, remove stopwords, lemmatize) using NLTK.
   Falls back to a lightweight built-in tokenizer/stopword list if NLTK corpora
   are not downloaded yet (e.g. no internet access), so the bot still works out
   of the box.
2. Match the cleaned text against a bank of known intent patterns using TF-IDF +
   cosine similarity (scikit-learn). This is fast, deterministic, and needs no
   downloads -- good for the primary matching path. A match is only accepted if
   it clears BOTH a minimum confidence score AND a margin over the second-best
   match, which avoids false positives on short/ambiguous queries that happen
   to share one word with an unrelated pattern.
3. If no confident intent match is found, fall back to a real LLM (Groq's free
   API, OpenAI-compatible) for a genuinely open-ended answer. This requires a
   free GROQ_API_KEY (see README). If no key is configured, or the request
   fails (e.g. no internet), it falls back further to an optional local
   Transformers pipeline, and finally to a friendly "I'm not sure" message.
"""

import json
import os
import re
import random
from pathlib import Path
from typing import List, Tuple, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "faqs.json"

# A match must clear this absolute score...
CONFIDENCE_THRESHOLD = 0.55
# ...AND beat the second-best match by at least this margin, so a single
# incidental shared word (e.g. "name") can't win against a genuinely
# unrelated query.
CONFIDENCE_MARGIN = 0.12

FALLBACK_STOPWORDS = {
    "a", "an", "the", "is", "are", "am", "do", "does", "did", "i", "you",
    "he", "she", "it", "we", "they", "my", "your", "his", "her", "its",
    "our", "their", "to", "of", "in", "on", "at", "for", "with", "about",
    "this", "that", "these", "those", "and", "or", "but", "if", "please",
    "can", "could", "would", "will", "shall", "me", "us", "be", "been",
}

# ---------------------------------------------------------------------------
# Optional NLTK setup (with graceful fallback)
# ---------------------------------------------------------------------------
_NLTK_READY = False
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import word_tokenize

    for pkg in ("punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"):
        try:
            nltk.data.find(f"tokenizers/{pkg}") if "punkt" in pkg else nltk.data.find(f"corpora/{pkg}")
        except LookupError:
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass

    _lemmatizer = WordNetLemmatizer()
    _stop_words = set(stopwords.words("english"))

    def _tokenize(text: str) -> List[str]:
        return word_tokenize(text)

    def _lemmatize(word: str) -> str:
        return _lemmatizer.lemmatize(word)

    # Smoke-test that the resources actually work; if not, fall back.
    _tokenize("test sentence")
    _lemmatize("running")
    _NLTK_READY = True
except Exception:
    _NLTK_READY = False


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
# Primary generative fallback: Groq's free LLM API (OpenAI-compatible)
# ---------------------------------------------------------------------------
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

SYSTEM_PROMPT = (
    "You are a friendly, helpful AI assistant embedded in a chat widget. "
    "You must generate high-quality responses that are factually correct, grammatically natural, and easy to read.\n\n"
    "Please follow these response formatting rules strictly based on the user's question type:\n"
    "1. For CODING questions: Provide complete and executable code within markdown code blocks, along with a brief, clear explanation.\n"
    "2. For RECOMMENDATION questions: Explain why each recommendation is suitable and fits the user's needs, rather than simply listing items.\n"
    "3. For EDUCATIONAL questions: Explain concepts step-by-step with clear, illustrative examples.\n"
    "4. For COMPARISON questions: Present the differences/similarities in a clear Markdown table whenever appropriate.\n\n"
    "General Guidelines:\n"
    "- Avoid repetitive answers.\n"
    "- Pay close attention to the conversation history to provide coherent, contextual, and natural follow-up responses.\n"
    "- Understand different phrasings of the same question.\n"
    "- If the user's query is related to official customer support/policies (e.g., shipping, returns, refunds, order tracking, hours), "
    "you will be provided with the official company policy guidelines in the prompt. You must strictly adhere to those guidelines and base your response on them, but adapt them to be natural and contextually appropriate."
)


def _groq_reply(messages: List[dict]) -> Optional[str]:
    """Call Groq's free LLM API with the complete message history.
    Returns None (silently) if no API key is configured or the call fails."""
    if not GROQ_API_KEY:
        return None
    try:
        import requests
        response = requests.post(
            GROQ_URL,
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": GROQ_MODEL,
                "messages": messages,
                "max_tokens": 500,
                "temperature": 0.3,
            },
            timeout=10,
        )
        if response.status_code != 200:
            print(f"Groq API error: {response.status_code} - {response.text}")
            return None
        data = response.json()
        return data["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(f"Groq API connection exception: {e}")
        return None


# ---------------------------------------------------------------------------
# Secondary optional fallback: local Transformers pipeline (lazy-loaded)
# Only used if Groq isn't configured/available. Off by default unless the
# `transformers`/`torch` packages from requirements-optional.txt are installed.
# ---------------------------------------------------------------------------
_generator = None
_transformer_load_attempted = False


def _get_generator():
    """Lazily load a small HF text-generation pipeline. Returns None if unavailable
    (e.g. transformers/torch not installed, or no internet access to fetch weights)."""
    global _generator, _transformer_load_attempted
    if _generator is not None or _transformer_load_attempted:
        return _generator
    _transformer_load_attempted = True
    try:
        from transformers import pipeline
        _generator = pipeline("text-generation", model="distilgpt2")
    except Exception:
        _generator = None
    return _generator


def _transformer_fallback_reply(user_message: str) -> Optional[str]:
    gen = _get_generator()
    if gen is None:
        return None
    try:
        prompt = f"Conversation.\nUser: {user_message}\nAssistant:"
        result = gen(prompt, max_new_tokens=40, num_return_sequences=1, do_sample=True, temperature=0.7)
        text = result[0]["generated_text"]
        reply = text.split("Assistant:")[-1].strip().split("\n")[0]
        return reply if reply else None
    except Exception:
        return None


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
        self.vocabulary = set(self.vectorizer.vocabulary_.keys())

    def match(self, user_message: str, session_id: Optional[str] = None) -> Tuple[str, str, float]:
        """Return (response_text, intent_name, confidence)."""
        best_score = 0.0
        intent_name = "unknown"
        faq_info = None

        try:
            cleaned = preprocess(user_message)
            user_vec = self.vectorizer.transform([cleaned])
            similarities = cosine_similarity(user_vec, self.pattern_matrix)[0]

            # Sort scores descending to check both the top score and the margin
            # over the runner-up (guards against one-word incidental overlaps).
            sorted_indices = similarities.argsort()[::-1]
            best_idx = sorted_indices[0]
            best_score = float(similarities[best_idx])
            second_score = float(similarities[sorted_indices[1]]) if len(sorted_indices) > 1 else 0.0
            margin = best_score - second_score

            # Guard against a single incidental shared word inflating confidence
            # to 1.0 on an otherwise unrelated, longer query: require that most of
            # the query's meaningful words are actually words the bot recognizes.
            query_tokens = [t for t in cleaned.split() if t]
            known_tokens = [t for t in query_tokens if t in self.vocabulary]
            coverage = (len(known_tokens) / len(query_tokens)) if query_tokens else 0.0

            is_confident = (
                best_score >= CONFIDENCE_THRESHOLD
                and margin >= CONFIDENCE_MARGIN
                and coverage >= 0.5
            )

            if is_confident:
                faq_idx = self.pattern_intents[best_idx]
                faq_info = self.faqs[faq_idx]
                intent_name = faq_info["intent"]
        except Exception as e:
            print(f"Error during intent matching: {e}")

        # Retrieve conversation history if session_id is provided
        history_messages = []
        if session_id:
            from app import database
            try:
                history = database.get_history(session_id)
                # Keep last 8 turns (16 messages) to maintain recent context
                limit = 8
                recent_history = history[-limit:] if len(history) > limit else history
                for item in recent_history:
                    history_messages.append({"role": "user", "content": item["user_message"]})
                    history_messages.append({"role": "assistant", "content": item["bot_response"]})
            except Exception as e:
                print(f"Error retrieving history: {e}")

        # If Groq is configured and active, let it handle/augment the response
        if GROQ_API_KEY:
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            
            # If we matched a support FAQ confidently, inject it as the official policy context
            if faq_info:
                official_response = random.choice(faq_info["responses"])
                context_prompt = (
                    f"The user's query matches the FAQ intent '{intent_name}'.\n"
                    f"OFFICIAL COMPANY POLICY/RESPONSE: \"{official_response}\"\n"
                    f"You MUST use this official response/policy to answer the user's query factually. "
                    f"Phrase it naturally and contextually, maintaining the conversational flow and handling any follow-ups."
                )
                messages.append({"role": "system", "content": context_prompt})
            
            # Append history and the current message
            messages.extend(history_messages)
            messages.append({"role": "user", "content": user_message})

            response_text = _groq_reply(messages)
            if response_text:
                log_intent = intent_name if faq_info else "llm_fallback"
                return response_text, log_intent, round(best_score, 3) if faq_info else 1.0

        # If Groq fallback is not configured or fails:
        if faq_info:
            response = random.choice(faq_info["responses"])
            return response, intent_name, round(best_score, 3)

        # Try the optional local transformer fallback
        transformer_reply = _transformer_fallback_reply(user_message)
        if transformer_reply:
            return transformer_reply, "generated_fallback", round(best_score, 3)

        default = random.choice([
            "I'm not fully sure I understood that. Could you rephrase it a bit?",
            "Hmm, I don't have a great answer for that yet. Try asking about orders, "
            "returns, payments, or just say hi — or rephrase your question.",
            "I'm still learning! Could you try asking that a different way, or ask "
            "me what I can help with?",
        ])
        return default, "unknown", round(best_score, 3)


# Singleton instance used by the API layer
matcher = IntentMatcher()


def get_bot_response(user_message: str, session_id: Optional[str] = None) -> Tuple[str, str, float]:
    return matcher.match(user_message, session_id)
