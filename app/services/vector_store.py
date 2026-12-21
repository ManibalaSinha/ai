#stores document chunks and their embeddings in persistent ChromaDB storage. It also validates embeddings and searches for document chunks most similar to a query.
from threading import RLock#Imports Python’s reentrant thread lock.Where:** Used for `_lock`.Why:** It prevents concurrent access to the shared ChromaDB client and collection
from typing import List, Tuple#Imports `List` and `Tuple` type annotations.Where:** Used in `add_chunks()` and `search_vector()`.Why:** It declares that chunk lists contain strings and search results contain string/score pairs.
from uuid import uuid4#Imports UUID generation.Where:** Used inside `add_chunks()`.Why:** It creates unique identifiers for stored document chunks.

import numpy as np#Imports NumPy.Where:** Used to validate and convert embeddings.Why:** NumPy provides numerical array operations for embedding validation and ChromaDB compatibility.
import chromadb#Imports the ChromaDB client library.Where:** Used in `_get_collection()` and document operations.Why:** It provides persistent vector-storage and similarity-search functionality.

from app.services import embeddings#Imports the local embedding service.Where:** Used to convert document chunks and queries into vectors.Why:** ChromaDB stores and searches numerical embeddings rather than raw text.
from app.utils.config import CHROMA_DB_PATH, RAG_TOP_K#Imports the database location and default search result count.Where:** Used in `_get_collection()` and `search_vector()`.Why:** It centralizes persistent-storage and retrieval configuration.
_lock = RLock()#Creates a reentrant thread lock.Where:** At module level.Why:** It protects shared ChromaDB objects while allowing nested lock acquisition.
_client = None#Initializes the module-level ChromaDB client cache.Where:** At module level.Why:** It avoids creating multiple persistent clients.
_collection = None#Initializes the module-level collection cache.Where:** At module level.Why:** It keeps the document collection available for subsequent operations.

def _get_collection():#Defines a function that returns the ChromaDB collection.Where:** Called by `add_chunks()` and `search_vector()`.Why:** It initializes the persistent database and collection lazily when first needed
    global _client, _collection#Allows the function to update the module-level client and collection variables.Where:** Inside `_get_collection()`.Why:** The initialized objects must be reused across function calls.
    with _lock:#Acquires the thread lock.Where:** Around collection initialization.Why:** It prevents simultaneous threads from creating duplicate clients or collections.
        if _collection is None:#Checks whether the collection has already been initialized.Where:** Inside `_get_collection()`.Why:** It avoids reopening ChromaDB and recreating the collection.
            _client = chromadb.PersistentClient(path=str(CHROMA_DB_PATH))#Creates a persistent ChromaDB client.
Where:** Inside the collection initialization block.Why:** It loads or creates database files at `CHROMA_DB_PATH`.
            _collection = _client.get_or_create_collection(#Begins getting or creating the document collection.
Where:** Inside `_get_collection()`.Why:** It ensures the same named collection is reused between application runs.
                name="document_chunks_cosine_v1",#Specifies the collection name.Where:** In `get_or_create_collection()`.Why:** The fixed name identifies the stored document-chunk collection.
                metadata={"hnsw:space": "cosine"},#Configures cosine similarity for collection vectors.Where:** In `get_or_create_collection()`.Why:** Cosine. similarity ranks document chunks by vector direction.
            )
        return _collection#Returns the initialized collection.Where:** At the end of `_get_collection()`.Why:** Callers receive the collection for insert or search operations.


def add_chunks(chunks: List[str]) ->List[str]:#Defines the function that embeds and stores document chunks.Where:** Called by the document upload pipeline.Why:** It makes text searchable by converting chunks into vectors 
    if not chunks:#Checks whether the chunk list is empty.Where:** At the start of `add_chunks()`.Why:** Empty input should not create embeddings or database records.
        return []#Returns an empty list of IDs.Where:** When `chunks` is empty.Why:** It indicates that no document chunks were added.
    new_vectors = np.asarray(embeddings.embed_texts(chunks), dtype=np.float32)#Generates chunk embeddings and converts them into a NumPy float32 array.Where:** At the start of storage processing.Why:** ChromaDB requires numerical vectors in a consistent float format.
    if new_vectors.ndim != 2 or new_vectors.shape[1] == 0:#Checks that embeddings form a non-empty two-dimensional matrix.Where:** Immediately after embedding generation.Why:** A valid embedding batch must contain rows and at least one column.
        raise ValueError("Embeddings must be non-empty vectors")#Raises an error for invalid embedding shape.Where:** Inside the embedding-shape validation.Why:** It prevents malformed vectors from being stored.
    if not np.all(np.isfinite(new_vectors)):#Checks that every embedding value is finite.Where:** After shape validation.Why:** NaN or infinite values cannot reliably support vector search.
        raise ValueError("Embeddings must contain only finite values")#Raises an error for non-finite embedding values.Where:** When the finite-value check fails.Why:** It prevents corrupt numerical vectors from entering the database.
    if np.any(np.linalg.norm(new_vectors, axis=1) == 0):#Calculates each embedding’s norm and checks for zero vectors.Where:** After finite-value validation.Why:** Zero vectors cannot represent meaningful similarity.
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