import logging
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Deque, Dict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.requests import Request

from app import chatbot, database
from app.models import ChatRequest, ChatResponse, HistoryResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent

# Basic in-memory sliding-window rate limiter (requests per minute per client IP)
RATE_LIMIT_MAX_REQUESTS = 20
RATE_LIMIT_WINDOW_SECONDS = 60
_request_timestamps: Dict[str, Deque[float]] = defaultdict(deque)


def check_rate_limit(client_ip: str) -> None:
    now = time.monotonic()
    bucket = _request_timestamps[client_ip]
    cutoff = now - RATE_LIMIT_WINDOW_SECONDS
    while bucket and bucket[0] <= cutoff:
        bucket.popleft()
    if len(bucket) >= RATE_LIMIT_MAX_REQUESTS:
        retry_after = max(1, int(RATE_LIMIT_WINDOW_SECONDS - (now - bucket[0])))
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded. Please wait {retry_after} seconds before sending another message.",
            headers={"Retry-After": str(retry_after)},
        )
    bucket.append(now)


@asynccontextmanager
async def lifespan(app: FastAPI):
    database.init_db()
    api_key, model = chatbot.get_groq_config()
    logger.info(
        "Startup complete: %d intents loaded, NLTK ready=%s, Groq configured=%s (model=%s)",
        len(chatbot.matcher.faqs),
        chatbot._NLTK_READY,
        bool(api_key),
        model,
    )
    yield


app = FastAPI(
    title="My AI Buddy",
    description="NLP-based FAQ chatbot with TF-IDF intent matching, Groq LLM fallback, and SQLite logging.",
    version="1.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/api/health")
def health_check():
    api_key, model = chatbot.get_groq_config()
    return {
        "status": "ok",
        "time": datetime.now(timezone.utc).isoformat(),
        "nltk_ready": chatbot._NLTK_READY,
        "intent_count": len(chatbot.matcher.faqs),
        "confidence_threshold": chatbot.CONFIDENCE_THRESHOLD,
        "groq_configured": bool(api_key),
        "groq_model": model,
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, request: Request):
    if not payload.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    client_ip = request.client.host if request.client else "unknown"
    check_rate_limit(client_ip)

    # Load recent conversation history for follow-up context before logging this turn.
    recent_history = database.get_history(payload.session_id)[-6:]
    result = chatbot.get_bot_result(payload.message, history=recent_history)
    timestamp = datetime.now(timezone.utc).isoformat()

    database.log_interaction(
        session_id=payload.session_id,
        user_message=payload.message,
        bot_response=result["response"],
        intent=result["intent"],
        confidence=result["confidence"],
    )

    return ChatResponse(
        response=result["response"],
        intent=result["intent"],
        confidence=result["confidence"],
        timestamp=timestamp,
        source=result["source"],
        error=result["error"],
    )


@app.get("/api/history/{session_id}", response_model=HistoryResponse)
def history(session_id: str):
    records = database.get_history(session_id)
    return HistoryResponse(session_id=session_id, history=records)


@app.get("/api/logs")
def all_logs(limit: int = 200):
    """Admin-style endpoint to view all logged interactions across sessions."""
    return database.get_all_logs(limit=limit)
