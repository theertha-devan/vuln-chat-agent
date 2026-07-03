from pydantic import BaseModel
from typing import Optional


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


class RemoteChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    conversation_history: Optional[list] = None


class ChatResponse(BaseModel):
    reply: str
    session_id: str


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None


class DocumentIngestRequest(BaseModel):
    content: str
    metadata: Optional[dict] = None


class DocumentIngestResponse(BaseModel):
    doc_id: str
    message: str
