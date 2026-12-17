from threading import RLock
from typing import List, Tuple

import numpy as np

from app.services import embeddings

_normalized_vectors = np.empty((0, 0), dtype=np.float32)
_metadata: List[str] = []
_lock = RLock()


def add_chunks(chunks: List[str]) -> List[int]:
    global _normalized_vectors
    if not chunks:
        return []

    new_vectors = np.asarray([embeddings.embed_text(chunk) for chunk in chunks], dtype=np.float32)
    if new_vectors.ndim != 2 or new_vectors.shape[1] == 0:
        raise ValueError("Embeddings must be non-empty vectors")
    if not np.all(np.isfinite(new_vectors)):
        raise ValueError("Embeddings must contain only finite values")
    norms = np.linalg.norm(new_vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Embeddings must have a non-zero norm")
    normalized = new_vectors / norms

    with _lock:
        if _normalized_vectors.size and new_vectors.shape[1] != _normalized_vectors.shape[1]:
            raise ValueError("Embedding dimensions do not match the existing vector store")
        first_id = len(_metadata)
        _normalized_vectors = (
            normalized
            if not _normalized_vectors.size
            else np.vstack((_normalized_vectors, normalized))
        )
        _metadata.extend(chunks)
        return list(range(first_id, first_id + len(chunks)))


def search_vector(query: str, top_k: int = 3) -> List[Tuple[str, float]]:
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")
    with _lock:
        if not _metadata:
            return []
        matrix = _normalized_vectors
        metadata = tuple(_metadata)

    query_vector = np.asarray(embeddings.embed_text(query), dtype=np.float32)
    if query_vector.ndim != 1 or query_vector.shape[0] != matrix.shape[1]:
        raise ValueError("Query embedding dimensions do not match the vector store")
    if not np.all(np.isfinite(query_vector)):
        raise ValueError("Query embedding must contain only finite values")
    norm = np.linalg.norm(query_vector)
    if norm == 0:
        raise ValueError("Query embedding must have a non-zero norm")

    scores = matrix @ (query_vector / norm)
    count = min(top_k, len(metadata))
    if count == len(metadata):
        top_indices = np.argsort(scores)[::-1]
    else:
        candidates = np.argpartition(scores, -count)[-count:]
        top_indices = candidates[np.argsort(scores[candidates])[::-1]]
    return [(metadata[i], float(scores[i])) for i in top_indices]