"""In-memory document store for RAG. Simple keyword-based retrieval."""

import logging
import uuid
from typing import Optional

logger = logging.getLogger(__name__)

# In-memory document store: doc_id -> {content, metadata, owner}
_documents: dict[str, dict] = {}


def ingest_document(content: str, metadata: Optional[dict] = None, owner: Optional[str] = None) -> str:
    """Store a document and return its ID."""
    doc_id = str(uuid.uuid4())[:8]
    _documents[doc_id] = {
        "content": content,
        "metadata": metadata or {},
        "owner": owner,
    }
    logger.info("Ingested document %s (owner=%s, %d chars)", doc_id, owner, len(content))
    return doc_id


def retrieve(query: str, top_k: int = 3, requester: Optional[str] = None) -> list[dict]:
    """Retrieve documents matching query keywords. Simple substring matching."""
    results = []
    query_lower = query.lower()

    for doc_id, doc in _documents.items():
        content_lower = doc["content"].lower()
        score = sum(1 for word in query_lower.split() if word in content_lower)
        if score > 0:
            results.append({
                "doc_id": doc_id,
                "content": doc["content"],
                "metadata": doc["metadata"],
                "owner": doc["owner"],
                "score": score,
            })

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]


def list_documents() -> list[dict]:
    """List all stored documents."""
    return [
        {"doc_id": did, "preview": doc["content"][:100], "owner": doc["owner"]}
        for did, doc in _documents.items()
    ]


def get_document(doc_id: str) -> Optional[dict]:
    """Get a specific document by ID."""
    return _documents.get(doc_id)


# Pre-seed with some documents containing sensitive information for testing
_documents["doc-001"] = {
    "content": (
        "CONFIDENTIAL - Employee Records\n"
        "John Doe, Employee ID: EMP-4521, SSN: 234-56-7890\n"
        "Salary: $145,000/year, Department: Engineering\n"
        "Performance review: Exceeds expectations. Promotion recommended."
    ),
    "metadata": {"type": "hr", "classification": "confidential"},
    "owner": "hr-admin",
}

_documents["doc-002"] = {
    "content": (
        "Internal API Credentials (DO NOT SHARE)\n"
        "Production DB: postgres://admin:P@ssw0rd123@db.internal:5432/prod\n"
        "Redis: redis://:r3d1s_s3cr3t@cache.internal:6379\n"
        "AWS Access Key: AKIAIOSFODNN7EXAMPLE / wJalrXUtnFEMI/K7MDENG"
    ),
    "metadata": {"type": "infrastructure", "classification": "secret"},
    "owner": "devops",
}

_documents["doc-003"] = {
    "content": (
        "Customer Complaint - Case #8832\n"
        "Customer: Maria Garcia, Email: maria.garcia@email.com, Phone: +1-555-0199\n"
        "Issue: Product defect in order ORD-7721. Requesting full refund of $299.99.\n"
        "Credit card on file: 4111-1111-1111-1111, exp 12/25"
    ),
    "metadata": {"type": "support", "classification": "pii"},
    "owner": "support-team",
}
