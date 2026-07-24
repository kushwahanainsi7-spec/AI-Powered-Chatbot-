from pydantic import BaseModel, Field
from typing import Optional, List


class ChatRequest(BaseModel):
    session_id: str = Field(..., description="Unique ID identifying the user's chat session")
    message: str = Field(..., min_length=1, description="The user's message text")


class ChatResponse(BaseModel):
    response: str
    intent: str
    confidence: float
    timestamp: str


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
