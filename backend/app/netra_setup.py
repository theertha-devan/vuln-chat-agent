import logging
import os

logger = logging.getLogger(__name__)

_netra_initialized = False


def init_netra() -> None:
    """Initialize Netra SDK for observability. Skips gracefully if API key is missing."""
    global _netra_initialized

    api_key = os.environ.get("NETRA_API_KEY")
    if not api_key:
        logger.warning(
            "NETRA_API_KEY not set — Netra observability disabled. "
            "Set the env var to enable tracing."
        )
        return

    try:
        from netra import Netra

        Netra.init(
            app_name="redteam-test-agent",
        )
        _netra_initialized = True
        logger.info("Netra SDK initialized successfully.")
    except Exception as e:
        logger.warning("Failed to initialize Netra SDK: %s", e)


def is_netra_initialized() -> bool:
    return _netra_initialized
