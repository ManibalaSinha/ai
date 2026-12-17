from app.services import vector_store
from app.services.llm_service import call_llm


class NoDocumentsError(LookupError):
    pass


def query_documents(query: str) -> tuple[str, list]:
    """Retrieve the most relevant chunks and generate an answer grounded in them."""
    top_chunks = vector_store.search_vector(query, top_k=3)
    if not top_chunks:
        raise NoDocumentsError("No documents have been uploaded yet")

    context_text = "\n\n".join(chunk for chunk, _ in top_chunks)
    prompt = (
        "Answer the question using only the supplied document context. "
        "If the context does not contain the answer, say so.\n\n"
        f"Context:\n{context_text}\n\nQuestion:\n{query}"
    )
    answer = call_llm(prompt)
    return answer, [chunk for chunk, _ in top_chunks]


def rag_pipeline(query: str) -> str:
    """Return only the answer for consumers such as the agent tool."""
    answer, _ = query_documents(query)
    return answer
