from pydantic import BaseModel, Field
from typing import List, Optional


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128, description="Unique ID identifying the user's chat session")
    message: str = Field(..., min_length=1, max_length=2000, description="The user's message text")


class ChatResponse(BaseModel):
    response: str
    intent: str
    confidence: float
    timestamp: str
    source: str = "intent_matcher"
    error: Optional[str] = None


class HistoryItem(BaseModel):
    id: int
    session_id: str
    user_message: str
    bot_response: str
    intent: str
    confidence: float
    timestamp: str


class HistoryResponse(BaseModel):
    session_id: str
    history: List[HistoryItem]
