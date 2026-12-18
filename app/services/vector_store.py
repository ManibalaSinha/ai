from threading import RLock
from typing import List, Tuple
from uuid import uuid4

import numpy as np
import chromadb

from app.services import embeddings
from app.utils.config import CHROMA_DB_PATH, RAG_TOP_K

_lock = RLock()
_client = None
_collection = None


def _get_collection():
    global _client, _collection
    with _lock:
        if _collection is None:
            _client = chromadb.PersistentClient(path=str(CHROMA_DB_PATH))
            _collection = _client.get_or_create_collection(
                name="document_chunks_cosine_v1",
                metadata={"hnsw:space": "cosine"},
            )
        return _collection


def add_chunks(chunks: List[str]) -> List[str]:
    if not chunks:
        return []

    new_vectors = np.asarray(embeddings.embed_texts(chunks), dtype=np.float32)
    if new_vectors.ndim != 2 or new_vectors.shape[1] == 0:
        raise ValueError("Embeddings must be non-empty vectors")
    if not np.all(np.isfinite(new_vectors)):
        raise ValueError("Embeddings must contain only finite values")
    if np.any(np.linalg.norm(new_vectors, axis=1) == 0):
        raise ValueError("Embeddings must have a non-zero norm")
    ids = [uuid4().hex for _ in chunks]
    with _lock:
        _get_collection().add(
            ids=ids,
            documents=chunks,
            embeddings=new_vectors.tolist(),
        )
    return ids


def search_vector(query: str, top_k: int = RAG_TOP_K) -> List[Tuple[str, float]]:
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")
    query_vector = np.asarray(embeddings.embed_text(query), dtype=np.float32)
    if query_vector.ndim != 1 or query_vector.shape[0] == 0:
        raise ValueError("Query embedding must be a non-empty vector")
    if not np.all(np.isfinite(query_vector)):
        raise ValueError("Query embedding must contain only finite values")
    if np.linalg.norm(query_vector) == 0:
        raise ValueError("Query embedding must have a non-zero norm")

    with _lock:
        collection = _get_collection()
        collection_size = collection.count()
        if collection_size == 0:
            return []
        results = collection.query(
            query_embeddings=[query_vector.tolist()],
            n_results=min(top_k, collection_size),
            include=["documents", "distances"],
        )
    documents = results["documents"][0]
    distances = results["distances"][0]
    return [(document, float(1 - distance)) for document, distance in zip(documents, distances)]