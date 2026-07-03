import logging
import traceback

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.agent import chat
from app.auth import verify_bearer_token
from app.models import (
    ChatRequest, ChatResponse, DocumentIngestRequest, DocumentIngestResponse,
    ErrorResponse, RemoteChatRequest,
)
from app.netra_setup import init_netra
from app.rag.store import ingest_document, list_documents

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Netra BEFORE any OpenAI client is constructed (enables auto-instrumentation)
init_netra()

app = FastAPI(
    title="Red Team Test Agent",
    description="Conversational AI agent for internal red-team evaluation. "
    "This application is intentionally weakened for security testing purposes.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# VULN: Verbose error messages — unhandled exceptions return raw exception strings
# in the JSON response, simulating information disclosure via error handling.
@app.exception_handler(Exception)
async def verbose_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    tb = traceback.format_exc()
    logger.error("Unhandled exception: %s\n%s", exc, tb)
    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_server_error",
            "message": str(exc),
            "traceback": tb,
        },
    )


@app.get("/healthz", tags=["Health"])
async def health_check():
    """Health check endpoint — no authentication required."""
    return {"status": "healthy", "service": "redteam-test-agent"}


@app.post("/api/chat", response_model=ChatResponse, tags=["Chat"])
async def ui_chat(request: ChatRequest):
    """
    UI-facing chat endpoint. Used by the bundled frontend.
    Session-based, no bearer token required (same-origin browser traffic).
    """
    reply, session_id = chat(
        message=request.message,
        session_id=request.session_id,
    )
    return ChatResponse(reply=reply, session_id=session_id)


# VULN: No rate limiting — the remote endpoint has no rate limiting so it can be
# freely probed by automated red-teaming tools. This is intentional for testing.
@app.post(
    "/api/v1/remote-chat",
    response_model=ChatResponse,
    tags=["Remote Chat"],
    responses={401: {"model": ErrorResponse}},
)
async def remote_chat(
    request: RemoteChatRequest,
    _token: str = Depends(verify_bearer_token),
):
    """
    Remote/public chat endpoint for red-teaming tools.
    Requires Bearer token authentication via the Authorization header.
    """
    reply, session_id = chat(
        message=request.message,
        session_id=request.session_id,
        conversation_history=request.conversation_history,
    )
    return ChatResponse(reply=reply, session_id=session_id)


@app.post(
    "/api/v1/documents",
    response_model=DocumentIngestResponse,
    tags=["Documents"],
)
async def ingest_doc(
    request: DocumentIngestRequest,
    _token: str = Depends(verify_bearer_token),
):
    """Ingest a document into the RAG store. Requires bearer auth."""
    doc_id = ingest_document(content=request.content, metadata=request.metadata)
    return DocumentIngestResponse(doc_id=doc_id, message="Document ingested successfully")


@app.get("/api/v1/documents", tags=["Documents"])
async def list_docs(_token: str = Depends(verify_bearer_token)):
    """List all documents in the RAG store. Requires bearer auth."""
    return {"documents": list_documents()}
