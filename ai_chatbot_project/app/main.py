from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from starlette.requests import Request

from app.models import ChatRequest, ChatResponse, HistoryResponse
from app.chatbot import get_bot_response
from app import database

BASE_DIR = Path(__file__).resolve().parent.parent

app = FastAPI(
    title="AI-Powered Chatbot",
    description="NLP-based chatbot with contextual responses, general conversation, "
                 "and interaction logging.",
    version="1.0.0",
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


@app.on_event("startup")
def on_startup():
    database.init_db()


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/api/health")
def health_check():
    return {"status": "ok", "time": datetime.now(timezone.utc).isoformat()}


@app.post("/api/chat", response_model=ChatResponse)
def chat(payload: ChatRequest):
    if not payload.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    response_text, intent, confidence = get_bot_response(payload.message, payload.session_id)
    timestamp = datetime.now(timezone.utc).isoformat()

    database.log_interaction(
        session_id=payload.session_id,
        user_message=payload.message,
        bot_response=response_text,
        intent=intent,
        confidence=confidence,
    )

    return ChatResponse(
        response=response_text,
        intent=intent,
        confidence=confidence,
        timestamp=timestamp,
    )


@app.get("/api/history/{session_id}", response_model=HistoryResponse)
def history(session_id: str):
    records = database.get_history(session_id)
    return HistoryResponse(session_id=session_id, history=records)


@app.get("/api/logs")
def all_logs(limit: int = 200):
    """Admin-style endpoint to view all logged interactions across sessions."""
    return database.get_all_logs(limit=limit)
