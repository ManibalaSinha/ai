#handles text extraction, word-based chunking, and generating local sentence embeddings.
import os#Imports Python’s operating-system utilities.**Where:** Used later by `extract_text` to inspect file extensions.**Why:** `os.path.splitext()` needs this module.
from threading import Lock#Imports a thread lock class. **Where:** Used for `_model_lock`.**Why:** Prevents multiple threads from loading the embedding model simultaneously

from typing import List#Imports the `List` type used in type annotations.**Where:** Used by `chunk_text()` and `embed_text()`.**Why:** Makes it clear that these functions return lists.


from app.utils.config import ModelUnavailableError#Imports a project-specific configuration exception.**Where:** From `app/utils/config.py`.*Why:** Provides a consistent application error when the model cannot be loaded.


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"#Defines the Hugging Face model identifier.*Why:** Centralizes the model name so loading and error messages use one value.

_model = None#
_model_lock = Lock()#


def _load_model():#
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                try:
                    import torch
                    from transformers import AutoModel, AutoTokenizer

                    tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
                    model = AutoModel.from_pretrained(EMBEDDING_MODEL)
                    model.eval()
                    _model = (torch, tokenizer, model)
                except (ImportError, OSError, RuntimeError) as exc:
                    raise ModelUnavailableError(
                        f"Could not load local embedding model {EMBEDDING_MODEL}. "
                        "Install the project requirements and check your internet connection "
                        "for the initial model download."
                    ) from exc
    return _model


def extract_text(file_path: str) -> str:
    """Extract text from a supported plain-text or PDF document."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".txt":
        try:
            with open(file_path, "r", encoding="utf-8") as file:
                return file.read()
        except UnicodeDecodeError as exc:
            raise ValueError("Text files must be encoded as UTF-8") from exc
    if ext == ".pdf":
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError

        try:
            reader = PdfReader(file_path)
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except PdfReadError as exc:
            raise ValueError("The uploaded PDF could not be read") from exc
    raise ValueError(f"Unsupported file type: {ext}")


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """Split text into word-based chunks with overlap to preserve boundary context."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between zero and chunk_size - 1")

    words = text.split()
    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + chunk_size]))
        if start + chunk_size >= len(words):
            break
    return chunks


def embed_text(text: str) -> List[float]:
    """Generate a local embedding with a Hugging Face Transformers model."""
    torch, tokenizer, model = _load_model()
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
    with torch.inference_mode():
        token_embeddings = model(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).to(token_embeddings.dtype)
        embedding = (token_embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        embedding = torch.nn.functional.normalize(embedding, p=2, dim=1)
    return embedding[0].tolist()
