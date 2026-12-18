import os
from threading import Lock
from typing import List

from app.utils.config import CHUNK_OVERLAP, CHUNK_SIZE
from app.utils.config import ModelUnavailableError

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_MAX_TOKENS = 256
_model = None
_model_lock = Lock()


class EmbeddingInputTooLongError(ValueError):
    pass


def _load_model():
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


def chunk_text(
    text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> List[str]:
    """Split text into model-token chunks with overlap to preserve boundary context."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between zero and chunk_size - 1")

    _, tokenizer, _ = _load_model()
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if not tokens:
        return []
    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(tokens), step):
        chunks.append(
            tokenizer.decode(
                tokens[start : start + chunk_size],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )
        )
        if start + chunk_size >= len(tokens):
            break
    return chunks


def embed_texts(texts: List[str], batch_size: int = 32) -> List[List[float]]:
    """Generate normalized local embeddings in bounded batches."""
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")
    if not texts:
        return []

    torch, tokenizer, model = _load_model()
    vectors = []
    for start in range(0, len(texts), batch_size):
        inputs = tokenizer(
            texts[start : start + batch_size],
            return_tensors="pt",
            padding=True,
            truncation=False,
        )
        if inputs["input_ids"].shape[1] > EMBEDDING_MAX_TOKENS:
            raise EmbeddingInputTooLongError(
                f"Embedding input exceeds the {EMBEDDING_MAX_TOKENS}-token model limit"
            )
        with torch.inference_mode():
            token_embeddings = model(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1).to(token_embeddings.dtype)
            embedding = (token_embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            embedding = torch.nn.functional.normalize(embedding, p=2, dim=1)
        vectors.extend(embedding.tolist())
    return vectors


def embed_text(text: str) -> List[float]:
    """Generate a local embedding with a Hugging Face Transformers model."""
    return embed_texts([text])[0]
