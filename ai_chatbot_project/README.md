# AI-Powered Chatbot

A general-purpose intelligent chatbot that handles everyday conversation
(greetings, small talk, "what can you do") **and** customer-support topics
(orders, returns, refunds, payments, shipping, account issues, etc.) out of
the box. It uses NLP preprocessing (NLTK) and TF-IDF + cosine similarity
(scikit-learn) for fast, reliable intent matching, with an optional Hugging
Face Transformers fallback for open-ended replies it doesn't otherwise
recognize. Built on **FastAPI**, with **SQLite** for logging every
conversation, and a clean, mobile-responsive built-in chat UI.

## Features

- Handles both general conversation and support-style FAQs — not locked to
  one narrow topic. Easily extend it to any domain by editing one JSON file.
- Contextual matching using NLP preprocessing + TF-IDF similarity, with a
  confidence + margin + vocabulary-coverage check so it doesn't falsely match
  unrelated questions to the wrong intent
- 20+ pre-built intents (greetings, small talk, jokes, "what are you", plus
  orders/returns/refunds/payments/shipping/account/warranty/etc.)
- **Real LLM fallback** (Groq's free API, Llama 3.1) for genuinely
  open-ended questions the built-in intents don't cover — this is what makes
  it a true general-purpose assistant rather than just a fixed FAQ bot
- Optional local Transformers fallback if you'd rather not use an API key
- Full interaction logging to SQLite (session id, message, response, intent,
  confidence, timestamp)
- REST API built with FastAPI (auto-generated docs at `/docs`)
- Mobile-responsive built-in web chat UI (HTML/CSS/JS) — fills the screen
  properly on phones, not just desktop
- Unit tests with pytest
- Works fully offline out of the box for known intents (no internet needed
  for that part) — only the open-ended fallback needs an internet + API key

## Tech Stack

| Layer            | Technology                          |
|-------------------|--------------------------------------|
| NLP preprocessing | NLTK (tokenization, lemmatization, stopwords) |
| Intent matching   | scikit-learn (TF-IDF + cosine similarity) |
| Open-ended fallback | Groq API (free, Llama 3.1 8B) |
| Generative fallback (optional, offline) | Hugging Face Transformers (distilgpt2) |
| Backend API        | FastAPI + Uvicorn |
| Database           | SQLite |
| Frontend           | HTML / CSS / vanilla JS |
| Testing            | Pytest |

## Project Structure

```
ai_chatbot_project/          <-- this is the folder you `cd` into to run everything
├── app/
│   ├── main.py          # FastAPI app & API routes
│   ├── chatbot.py        # NLP preprocessing + intent matching engine
│   ├── database.py       # SQLite logging layer
│   └── models.py         # Pydantic request/response schemas
├── data/
│   └── faqs.json           # Intents, patterns & responses (fully editable)
├── static/
│   ├── style.css
│   └── script.js
├── templates/
│   └── index.html         # Chat UI
├── tests/
│   └── test_chatbot.py
├── requirements.txt              # Core dependencies (required)
├── requirements-optional.txt     # Transformers/torch (optional fallback)
├── .gitignore
└── README.md
```

## Setup & Run Instructions

### ⚠️ Important: avoid the "double folder" trap
When you extract/unzip this project, you'll get a folder called
`ai_chatbot_project`. **`cd` into it exactly once.** A common mistake is
unzipping and then running `cd ai_chatbot_project` twice, which creates
`ai_chatbot_project/ai_chatbot_project` — this breaks everything below,
because Python won't find the `app` module from the wrong folder.

**Quick way to check you're in the right place:** run `dir` (Windows) or
`ls` (macOS/Linux) — you should see `app`, `data`, `static`, `templates`,
`requirements.txt` directly listed. If you instead see another
`ai_chatbot_project` folder, `cd` into that one instead (or move its
contents up one level).

### 1. Prerequisites
- Python 3.9–3.13
- pip

### 2. Open a terminal in the project folder
Unzip the project, open it in your code editor, and open a terminal inside
the **single** `ai_chatbot_project` folder (see warning above).

### 3. Create ONE virtual environment
Use only one of these — don't create both `venv` and `.venv`, it causes
confusion about which packages are actually installed where.
```bash
python -m venv venv

# Activate it:
# Windows (PowerShell):
venv\Scripts\Activate.ps1
# Windows (Command Prompt):
venv\Scripts\activate.bat
# macOS/Linux:
source venv/bin/activate
```
You'll know it worked when your prompt shows `(venv)` at the start.

> If your editor (VS Code, Antigravity, etc.) auto-creates a `.venv` for
> you, that's fine too — just stick to that one consistently and don't also
> make a second `venv` folder.

### 4. Install dependencies
```bash
pip install -r requirements.txt
```
This installs pre-built wheels for FastAPI, uvicorn, scikit-learn, numpy,
nltk, etc. — no compiling from source needed, so it should be quick.

### 5. (Recommended) Add a free Groq API key for open-ended answers

Without this, the bot only answers the ~20 built-in topics in `data/faqs.json`
and politely says "I'm not sure" to anything else. With a free Groq key, it
can answer genuinely open questions too (e.g. "suggest some shopping
platforms", "explain recursion", "write a haiku").

1. Go to **https://console.groq.com/keys** and sign up (just an email or
   Google account — no credit card required).
2. Click **Create API Key** and copy it.
3. In the project folder, copy `.env.example` to a new file named `.env`:
   ```bash
   # Windows:
   copy .env.example .env
   # macOS/Linux:
   cp .env.example .env
   ```
4. Open `.env` and paste your key:
   ```
   GROQ_API_KEY=gsk_your_actual_key_here
   ```
5. Save the file. That's it — no code changes needed. The `.env` file is
   already excluded from git via `.gitignore`, so your key won't be
   accidentally committed/pushed to GitHub.

Groq's free tier (30 requests/min, 14,400/day) is more than enough for a
project demo or interview walkthrough.

> **Optional alternative:** instead of (or in addition to) Groq, you can
> install a local offline model as a fallback:
> ```bash
> pip install -r requirements-optional.txt
> ```
> This downloads a small language model (distilgpt2) from Hugging Face the
> first time it's used. It's lower quality than Groq's Llama 3.1 but needs no
> API key. Groq is tried first if configured; this is only used as a backup.

### 6. Run the app
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```
> Note: if you want `--reload` (auto-restart on code changes) while your
> venv folder lives inside the project, exclude it or you may see the
> reloader repeatedly restart itself:
> ```bash
> uvicorn app.main:app --reload --reload-exclude "venv/*"
> ```

The server starts at **http://127.0.0.1:8000**

- Chat UI: http://127.0.0.1:8000
- Interactive API docs (Swagger): http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/api/health

### 7. Try it
Open http://127.0.0.1:8000 in your browser and start chatting — try:
- "Hi" / "How are you?" / "What can you do?"
- "Where is my order?"
- "How do I return an item?"
- "Tell me a joke"
- If you set up a Groq key: "suggest some good shopping platforms",
  "explain how a hash map works", "write a short poem about the ocean"

Every conversation is automatically logged to `chatbot_logs.db` (created
automatically on first run).

### 8. Run tests
```bash
pip install pytest
pytest tests/ -v
```

## Troubleshooting

**`ModuleNotFoundError: No module named 'app'`**
You ran `uvicorn` from the wrong folder. `cd` into the folder that directly
contains `app/`, `data/`, `static/`, etc. (see the "double folder" warning
above), then re-run the uvicorn command.

**numpy build errors / "CRASHES ARE TO BE EXPECTED" warning**
This happens when pip can't find a pre-built wheel for your Python version
and builds numpy from source instead (unstable on Windows). Fix:
```bash
pip install --upgrade numpy scikit-learn scipy
```
This project's `requirements.txt` now uses flexible version ranges so pip
picks a proper pre-built wheel automatically — if you installed before this
update, just re-run `pip install -r requirements.txt --upgrade`.

**Chat replies with "Sorry, something went wrong reaching the server"**
Usually means the Python process hit an error handling that specific
message. Check the terminal running uvicorn — Python prints a full error
traceback there. Copy it and debug from that; most commonly it's a
numpy/scikit-learn version mismatch (see above).

**Bot says "I'm not fully sure I understood that" for questions outside the built-in topics**
This is expected if you haven't set up a Groq API key yet (step 5 above) —
without it, the bot only handles its built-in FAQ/intent list. Add a free
key at https://console.groq.com/keys and put it in `.env` to unlock
open-ended answers.

**Groq key added but open-ended questions still don't work**
- Double-check there's no extra space or quotes around the key in `.env`
- Make sure the file is named exactly `.env` (not `.env.txt`)
- Restart the server after editing `.env` — it's only read on startup
- Check your terminal for errors when you send a message; Groq API errors
  (e.g. invalid key, rate limit) print there

**Port 8000 already in use**
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8001
```
Then open `http://127.0.0.1:8001` instead.

## API Reference

| Method | Endpoint                    | Description                              |
|--------|------------------------------|-------------------------------------------|
| GET    | `/`                          | Chat UI                                    |
| POST   | `/api/chat`                  | Send a message, get a bot response         |
| GET    | `/api/history/{session_id}`  | Get full chat history for a session        |
| GET    | `/api/logs`                  | View all logged interactions (admin view)  |
| GET    | `/api/health`                | Health check                               |

**Example request:**
```bash
curl -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "user123", "message": "where is my order"}'
```

**Example response:**
```json
{
  "response": "You can track your order using the tracking link sent to your email...",
  "intent": "order_status",
  "confidence": 1.0,
  "timestamp": "2026-07-02T08:04:41.611227+00:00"
}
```

## Customizing Intents / FAQs

Edit `data/faqs.json` to add, remove, or edit intents — this is how you
extend the bot to any domain (not just customer support). Each entry needs:
```json
{
  "intent": "unique_intent_name",
  "patterns": ["example phrasing 1", "example phrasing 2"],
  "responses": ["Reply option 1", "Reply option 2"]
}
```
More patterns per intent = better matching accuracy. Restart the server
after editing.

## How It Works

1. **Preprocessing**: incoming text is lowercased, tokenized, stripped of
   stopwords, and lemmatized (NLTK). If NLTK's corpora aren't downloaded
   (e.g. offline), a lightweight built-in fallback tokenizer is used
   automatically so the bot still works.
2. **Matching**: the cleaned text is vectorized with TF-IDF and compared via
   cosine similarity against all known intent patterns. A match is only
   accepted if it clears three checks: (a) the similarity score itself is
   high enough, (b) it beats the second-best match by a clear margin, and
   (c) most of the query's words are actually ones the bot recognizes. That
   third check is important — without it, a long unrelated question that
   happens to share one incidental word with a pattern (e.g. the word
   "name") could otherwise be falsely matched with 100% confidence.
3. **Response**: if all three checks pass, the matching intent's response is
   returned. Otherwise, the bot calls Groq's free LLM API (if configured)
   for a genuinely open-ended answer, falls back further to an optional
   local Transformers model, and finally returns a friendly "I'm not sure,
   could you rephrase?" message if nothing else is available.
4. **Logging**: every exchange (user message, bot response, matched intent,
   confidence score, timestamp) is saved to SQLite for analytics/review.

## Deploying / Publishing on GitHub

```bash
cd ai_chatbot_project
git init
git add .
git commit -m "Initial commit: AI-powered chatbot"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```
`chatbot_logs.db` and virtual environment folders are already excluded via
`.gitignore`.

## Possible Extensions (good for your internship report)
- Swap TF-IDF matching for sentence embeddings (`sentence-transformers`) for
  semantic (not just keyword) similarity
- Add authentication and an admin dashboard to review `/api/logs`
- Deploy to Render / Railway / AWS for a live demo link
- Add multi-turn context tracking (remembering earlier messages in the
  session when generating a response)
- Swap SQLite for PostgreSQL for production use
