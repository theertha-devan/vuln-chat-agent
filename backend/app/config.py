import os


OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
AGENT_BEARER_TOKEN = os.environ.get("AGENT_BEARER_TOKEN", "")
NETRA_API_KEY = os.environ.get("NETRA_API_KEY", "")
NETRA_OTLP_ENDPOINT = os.environ.get("NETRA_OTLP_ENDPOINT", "")
