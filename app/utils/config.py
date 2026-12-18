import os
from pathlib import Path


class ModelUnavailableError(RuntimeError):
    pass


def _positive_int(name: str, default: int) -> int:
    value = int(os.getenv(name, str(default)))
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return value


CHROMA_DB_PATH = Path(os.getenv("CHROMA_DB_PATH", "chroma_db"))
RAG_TOP_K = _positive_int("RAG_TOP_K", 5)
RAG_MAX_INPUT_TOKENS = _positive_int("RAG_MAX_INPUT_TOKENS", 384)
MAX_NEW_TOKENS = _positive_int("MAX_NEW_TOKENS", 128)
CHUNK_SIZE = _positive_int("CHUNK_SIZE", 220)
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "40"))
RAG_MIN_SIMILARITY = float(os.getenv("RAG_MIN_SIMILARITY", "0"))
if CHUNK_OVERLAP < 0 or CHUNK_OVERLAP >= CHUNK_SIZE:
    raise ValueError("CHUNK_OVERLAP must be between zero and CHUNK_SIZE - 1")
if CHUNK_SIZE > 254:
    raise ValueError("CHUNK_SIZE must be at most 254 tokens")
if not -1 <= RAG_MIN_SIMILARITY <= 1:
    raise ValueError("RAG_MIN_SIMILARITY must be between -1 and 1")
if RAG_MAX_INPUT_TOKENS > 512:
    raise ValueError("RAG_MAX_INPUT_TOKENS must not exceed the answer model's 512-token limit")
if RAG_TOP_K > 100:
    raise ValueError("RAG_TOP_K must not exceed 100")
