# My AI Buddy

A portfolio-ready AI chatbot built with **FastAPI**, **NLTK**, **scikit-learn (TF-IDF + cosine similarity)**, **Groq LLM API fallback**, **SQLite** conversation logging, and a **mobile-responsive chat UI** with Markdown table & code block rendering.

## Features

- **22 pre-built intents** (general conversation + customer support) in `data/faqs.json`
- **NLP preprocessing with NLTK** (tokenization, stopword removal, lemmatization)
- **Coverage-weighted TF-IDF + cosine similarity** intent matcher with configurable confidence threshold (`CONFIDENCE_THRESHOLD`, default `0.45`) so single stray keywords don't hijack general questions
- **Groq LLM API fallback** for open-ended queries, typos, coding help, comparisons, and follow-up questions with recent session context
- **Per-IP rate limiting** (`20` requests/minute on `POST /api/chat`)
- **Real error logging** — LLM errors are logged and surfaced honestly rather than hidden behind a generic reply
- **SQLite conversation logging** (session ID, user message, bot response, intent, confidence, timestamp)
- **REST API with FastAPI** (auto-generated Swagger docs at `/docs`)
- **Mobile-responsive web UI** with dark code blocks, Markdown table rendering, and source badges
- **Unit & API tests** with `pytest`

## Tech Stack

| Layer | Technology |
|---|---|
| NLP preprocessing | NLTK (`punkt`, `punkt_tab`, `stopwords`, `wordnet`, `omw-1.4`) |
| Intent matching | scikit-learn (`TfidfVectorizer` + `cosine_similarity`) |
| LLM fallback | Groq API (`openai/gpt-oss-20b`, configurable via `.env`) |
| Backend API | FastAPI + Uvicorn |
| Database | SQLite |
| Frontend | HTML / CSS / vanilla JS (XSS-safe Markdown renderer) |
| Testing | Pytest + HTTPX |

## Windows Setup & Run Instructions

### 1. Prerequisites
- Python **3.10–3.13** installed and on `PATH`
- A free Groq API key from https://console.groq.com/keys

### 2. Open the project folder
Open PowerShell inside the inner project folder:
```powershell
cd C:\Users\CC\Downloads\ai_chatbot_project\ai_chatbot_project
```

### 3. Create & activate a virtual environment
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies
```powershell
pip install -r requirements.txt
```

### 5. Download NLTK data (one-time)
```powershell
python -c "import nltk; [nltk.download(p) for p in ('punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4')]"
```

### 6. Configure `.env`
Copy `.env.example` to `.env` and add your Groq API key:
```powershell
Copy-Item .env.example .env
notepad .env
```
Set:
```env
GROQ_API_KEY=gsk_your_real_key_here
GROQ_MODEL=openai/gpt-oss-20b
CONFIDENCE_THRESHOLD=0.45
```
> **Note on Groq models:** `llama3-8b-8192` / `llama3-70b-8192` were shut down in August 2025, and `llama-3.1-8b-instant` / `llama-3.3-70b-versatile` were retired on August 16, 2026 for free/developer tiers. Check https://console.groq.com/docs/deprecations for the latest supported models and update `GROQ_MODEL` in `.env` anytime without editing code.

### 7. Run the server
```powershell
python -m uvicorn app.main:app --reload
```
Open:
- Chat UI: http://127.0.0.1:8000
- Swagger API Docs: http://127.0.0.1:8000/docs
- Health Check: http://127.0.0.1:8000/api/health

### 8. Run tests
```powershell
pytest tests/ -v
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Web chat UI |
| GET | `/api/health` | Status, NLTK readiness, intent count, Groq config |
| POST | `/api/chat` | Send `{ "session_id", "message" }`, get response + source + intent + confidence |
| GET | `/api/history/{session_id}` | Full chat history for a session |
| GET | `/api/logs` | Recent logged interactions across all sessions |

## Deploy on Render (Free Web Service)

This project includes a [render.yaml](render.yaml) Blueprint:
- **Build Command:** `pip install -r requirements.txt && python -c "import nltk; [nltk.download(p) for p in ('punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4')]"`
- **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
- **Health Check:** `/api/health`
- **Environment Variable:** Add `GROQ_API_KEY` in Render → Environment (never commit `.env` to GitHub).

## Troubleshooting
- **LLM Error: `GROQ_API_KEY is not configured`**: Make sure `.env` exists in the same folder as `app/` and contains a valid `GROQ_API_KEY`.
- **Groq model deprecated / not found**: Check https://console.groq.com/docs/deprecations and change `GROQ_MODEL` in `.env`.
- **NLTK warning on startup**: Re-run step 5 above. If offline, the bot logs a warning and falls back to a built-in tokenizer/stopword list.
