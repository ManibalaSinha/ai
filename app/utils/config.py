#centralizes runtime configuration for the AI application. It reads environment variables, sets RAG, chunking, model, and database defaults, and validates configuration values at startup.
import os#Imports Python’s operating-system module.Where:** Used by `_positive_int()` and all environment-variable definitions.Why:** It provides `os.getenv()`, which reads configuration from process environment variables.
from pathlib import Path#Imports the `Path` class.Where:** Used for `CHROMA_DB_PATH`.Why:** It represents filesystem paths consistently across operating systems

class ModelUnavailableError(RuntimeError):#Defines a custom exception for unavailable AI models.Where:** Used by model-loading code in `embeddings.py` and `llm_service.py`.Why:** It allows the application to distinguish model dependency or download failures from unrelated exceptions.
    pass


def _positive_int(name: str, default: int) -> int:#Defines a helper that reads and validates a positive integer environment variable.Where:** Used for RAG and model configuration constants.Why:** It prevents invalid zero or negative values for count, size, and token settings.
    value = int(os.getenv(name, str(default)))#Reads an environment variable or uses the supplied default, then converts it to an integer.Where:** Inside `_positive_int()`.Why:** Environment variables are strings, but configuration values must be integer values.
    if value <= 0:#Checks whether the configured integer is positive.Where:** Immediately after converting the environment value.Why:** Zero or negative values are invalid for limits and result counts.
        raise ValueError(f"{name} must be greater than zero")#Raises an error containing the invalid variable name.Where:** When `_positive_int()` detects a non-positive value.Why:** It fails startup quickly and explains which setting is invalid.
    return value#Returns the validated integer.Where:** At the end of `_positive_int()`.Why:** Callers receive a positive integer ready for configuration use.

CHROMA_DB_PATH = Path(os.getenv("CHROMA_DB_PATH", "chroma_db"))# Creates a `Path` for the persistent ChromaDB database directory.
Where:** Used by `app/services/vector_store.py`.Why:** It allows callers to override the storage location through `CHROMA_DB_PATH` or use `chroma_db` by default.
RAG_TOP_K = _positive_int("RAG_TOP_K", 5)#Reads the number of document chunks to retrieve.Where:** Used by `vector_store.search_vector()` and `rag.query_documents()`.Why:** It defaults to five chunks and rejects non-positive values.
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
