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
        raise ValueError("Embeddings must have a non-zero norm")#Raises an error for zero-vector embeddings.Where:** When a zero norm is found.Why:** Cosine search requires vectors with measurable magnitude.
    ids = [uuid4().hex for _ in chunks]#Generates one hexadecimal UUID for each document chunk.Where:** Before database insertion.Why:** ChromaDB requires unique IDs for stored records.
    with _lock:#Acquires the thread lock.Where:** Around collection retrieval and insertion.Why:** It protects the shared collection during concurrent writes.
        _get_collection().add(#Retrieves the collection and begins adding records.Where:** Inside the lock.Why:** It inserts the document text and vectors into persistent storage.
            ids=ids,#Supplies the generated UUID values.Where:** In the ChromaDB `add()` call.Why:** They uniquely identify each inserted chunk.
            documents=chunks,#Supplies the original chunk text.Where:** In the ChromaDB `add()` call.Why:** ChromaDB returns this text during search results.
            embeddings=new_vectors.tolist(),#Supplies vector values in Python-list format.Where:** In the ChromaDB `add()` call.Why:** ChromaDB accepts embeddings as nested lists.
        )
    return ids#Returns the UUIDs assigned to inserted chunks.Where:** At the end of `add_chunks()`.Why:** Upload responses can report which vector records were added.

def search_vector(query: str, top_k: int = RAG_TOP_K) -> List[Tuple[str, float]]:#Defines the function that finds document chunks similar to a query.Where:** Called by `rag.query_documents()`.Why:** It converts the query to a vector and retrieves relevant document text.
    if top_k <= 0:#Validates that the requested result count is positive.Where:** At the start of `search_vector()`.Why:** ChromaDB cannot perform a valid search with zero or negative results.
        raise ValueError("top_k must be greater than zero")#Raises an error for invalid `top_k`.Where:** When the validation check fails.Why:** It provides a clear configuration or caller error.
    query_vector = np.asarray(embeddings.embed_text(query), dtype=np.float32)#Embeds the query and converts it to a NumPy float32 array.Where:** Before collection search.Why:** ChromaDB requires the query vector in its expected numerical format
    if query_vector.ndim != 1 or query_vector.shape[0] == 0:#Checks that the query embedding is a non-empty one-dimensional vector.Where:** Immediately after embedding generation.Why:** ChromaDB expects a single query vector, not a matrix or empty vector.
        raise ValueError("Query embedding must be a non-empty vector")#Raises an error for malformed query embeddings.Where:** Inside query-vector validation.Why:** It prevents an invalid query vector from reaching ChromaDB.
    if not np.all(np.isfinite(query_vector)):#Checks that all query-vector values are finite.Where:** After shape validation.Why:** Search cannot safely use NaN or infinite values.
        raise ValueError("Query embedding must contain only finite values")#Raises an error for non-finite query values.Where:** When the finite-value check fails.Why:** It prevents invalid numerical input.
    if np.linalg.norm(query_vector) == 0:#Checks whether the query vector has zero magnitude.Where:** After finite-value validation.Why:** A zero vector cannot represent a meaningful search query.
        raise ValueError("Query embedding must have a non-zero norm")# Raises an error for a zero query vector.Where:** When the zero-norm check fails.Why:** It prevents invalid cosine similarity behavior.
    with _lock:#Acquires the thread lock.Where:** Around collection retrieval and querying.Why:** It protects the shared collection during concurrent reads.
        collection = _get_collection()#Retrieves or initializes the ChromaDB collection.Where:** Inside the search lock.Why:** It ensures a valid collection exists before searching.
        collection_size = collection.count()#Gets the number of stored document chunks.Where:** Before constructing the ChromaDB query.Why:** ChromaDB should not be asked for more results than the collection contains.
        if collection_size == 0:#Checks whether the collection contains any documents.Where:** Immediately after `count()`.Why:** Searching an empty collection would add no useful result.
            return []#Returns an empty search-result list.Where:** When no document chunks are stored.Why:** It tells the RAG service that no documents are available.
        results = collection.query(#Starts a nearest-neighbor query against the collection.Where:** When the collection contains records.Why:** It finds document chunks whose vectors are closest to the query vector.
            query_embeddings=[query_vector.tolist()],#Supplies the query vector in list format.Where:** In`collection.query()`.Why:** ChromaDB expects embedded query vectors as a list of vectors. n_results=min(top_k,collection_size),#Requests at most `top_k` results without exceeding the collection size.Where:** In `collection.query()`.Why:** It prevents ChromaDB from failing due to an oversized result count.
            include=["documents", "distances"],#Requests document text and similarity distance values.Where:** In `collection.query()`.Why:** The RAG service needs both the chunk text and relevance score.
        )
    documents = results["documents"][0]#Extracts the matching document texts for the query.Where:** After the ChromaDB query.Why:** ChromaDB returns document lists grouped by query.
    distances = results["distances"][0]#Extracts the corresponding distance values.Where:** After the ChromaDB query.Why:** These values are converted into similarity scores.
    return [(document, float(1 - distance)) for document, distance in zip(documents, distances)]#**What:** Converts cosine distances into approximate similarity scores and pairs them with documents.Where:** At the end of `search_vector()`.Why:** ChromaDB cosine distance is `1 - similarity`, so subtracting it from `1` provides a similarity score.