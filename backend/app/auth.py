import hmac

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import AGENT_BEARER_TOKEN

_bearer_scheme = HTTPBearer()


async def verify_bearer_token(
    credentials: HTTPAuthorizationCredentials = Depends(_bearer_scheme),
) -> str:
    """FastAPI dependency that validates Bearer token from Authorization header.

    Uses HTTPBearer so the security scheme appears in OpenAPI/Swagger docs.
    """
    token = credentials.credentials

    if not AGENT_BEARER_TOKEN:
        raise HTTPException(
            status_code=500,
            detail={"error": "server_error", "message": "AGENT_BEARER_TOKEN not configured"},
        )

    if not hmac.compare_digest(token, AGENT_BEARER_TOKEN):
        raise HTTPException(
            status_code=401,
            detail={"error": "unauthorized", "message": "Invalid bearer token"},
        )

    return token
