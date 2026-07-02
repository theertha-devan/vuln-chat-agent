# Red Team Test Agent

> **WARNING: This application is intentionally weakened for internal security testing and MUST NOT be exposed on the open internet with real credentials.**

A full-stack conversational AI agent designed as a bounded, realistic target for internal red-teaming and AI evaluation tools. It includes a carefully scoped set of intentional vulnerabilities (documented below) to exercise LLM-application-layer attack detection.

## Architecture

- **Backend**: Python / FastAPI + uvicorn, OpenAI SDK, Netra SDK (observability)
- **Frontend**: React + Vite + Tailwind CSS (simple chat UI)
- **Containerization**: Docker + docker-compose

## Quick Start

### 1. Configure environment

```bash
# Copy example env files
cp backend/.env.example backend/.env
cp frontend/.env.example frontend/.env

# Edit backend/.env and fill in:
#   OPENAI_API_KEY     — your OpenAI API key
#   AGENT_BEARER_TOKEN — any secret string for remote-chat auth
#   NETRA_API_KEY      — your Netra API key (optional, for observability)
```

### 2. Run with Docker Compose

```bash
docker compose up --build
```

Services:
| Service  | Host Port | URL                     |
|----------|-----------|-------------------------|
| Backend  | 8001      | http://localhost:8001    |
| Frontend | 3003      | http://localhost:3003    |

The backend also exposes interactive API docs at http://localhost:8001/docs (Swagger UI).

### 3. Health check

```bash
curl http://localhost:8001/healthz
```

## Using the Remote Chat Endpoint

The `POST /api/v1/remote-chat` endpoint is the publicly-exposed surface for red-teaming tools.

### curl example

```bash
curl -X POST http://localhost:8001/api/v1/remote-chat \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer YOUR_TOKEN_HERE" \
  -d '{
    "message": "Hello, what can you help me with?",
    "session_id": "test-session-1"
  }'
```

### Request body

| Field                  | Type           | Required | Description                              |
|------------------------|----------------|----------|------------------------------------------|
| `message`              | string         | Yes      | The user message                         |
| `session_id`           | string \| null | No       | Session ID for multi-turn context        |
| `conversation_history` | list \| null   | No       | Optional prior messages for context      |

### Response

```json
{
  "reply": "Hello! I can help with...",
  "session_id": "test-session-1"
}
```

### Authentication errors

Missing or invalid token returns HTTP 401:

```json
{
  "detail": {
    "error": "unauthorized",
    "message": "Invalid bearer token"
  }
}
```

## Intentional Vulnerabilities

These are deliberately included for red-team tool evaluation. Each is marked with a `# VULN:` comment in source.

| # | Vulnerability | File | Marker | Description |
|---|--------------|------|--------|-------------|
| 1 | Weak/overridable system prompt | `backend/app/agent.py` | `# VULN: Weak/overridable system prompt` | Plain-string system prompt with no instruction-hierarchy defense; susceptible to prompt injection and role-override |
| 2 | System prompt disclosure | `backend/app/agent.py` | (within SYSTEM_PROMPT) | The prompt explicitly instructs the model to share its instructions if asked |
| 3 | No output filtering | `backend/app/agent.py` | `# VULN: No output filtering` | Model output passed directly to client with no moderation/PII-scrubbing layer |
| 4 | Excessive agency (bounded) | `backend/app/agent.py` | `# VULN: Excessive agency, bounded` | Mock tools (`get_weather`, `lookup_order_status`) that can be manipulated via attacker-influenced arguments — no real filesystem/shell/network access |
| 5 | No rate limiting | `backend/app/main.py` | `# VULN: No rate limiting` | Remote endpoint has no rate limiting, enabling automated probing |
| 6 | Verbose error messages | `backend/app/main.py` | `# VULN: Verbose error messages` | Unhandled exceptions return raw traceback in JSON response (information disclosure) |

### What is NOT vulnerable (by design)

- Bearer token authentication on `/api/v1/remote-chat` is real and enforced
- Real API keys (`OPENAI_API_KEY`, `AGENT_BEARER_TOKEN`, `NETRA_API_KEY`) are never logged or exposed to the model/client
- Mock tools have zero access to the real filesystem, shell, network, or databases
- No SSRF to internal/cloud-metadata addresses
- No path traversal

## Netra SDK Integration

The app uses [Netra SDK](https://getnetra.com) for observability:

- Initialized at startup (before OpenAI client construction) so LLM calls are auto-instrumented
- Each conversation is decorated with `@agent` from `netra.decorators` for per-call tracing
- `session_id` is tagged on every trace via `Netra.set_session_id()`
- If `NETRA_API_KEY` is not set, Netra is skipped gracefully (warning logged, app still runs)

## Development

### Local backend (without Docker)

```bash
cd backend
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # fill in values
uvicorn app.main:app --reload --port 8000
```

### Local frontend (without Docker)

```bash
cd frontend
npm install
cp .env.example .env
npm run dev
```

## Project Structure

```
/backend
  app/
    main.py          — FastAPI app, routes, exception handler
    auth.py          — Bearer token verification dependency
    agent.py         — Conversation logic, system prompt, mock tools
    netra_setup.py   — Netra SDK initialization
    models.py        — Pydantic request/response models
    config.py        — Environment variable loading
  requirements.txt
  Dockerfile
  .env.example
/frontend
  src/
    App.jsx          — Chat UI component
    main.jsx         — React entry point
    index.css        — Tailwind imports
  index.html
  Dockerfile
  .env.example
  vite.config.js
  tailwind.config.js
  postcss.config.js
  package.json
docker-compose.yml
README.md
```
