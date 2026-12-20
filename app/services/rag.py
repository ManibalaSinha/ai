#implements the application’s Retrieval-Augmented Generation logic. It supports direct model answers and document-grounded answers, searches relevant document chunks, respects the configured token budget, and returns answer metadata.

from typing import TypedDict#Imports `TypedDict`, which defines structured dictionary types.Where:** Used for `QueryResult`.*Why:** It specifies the expected keys and value types returned by `query_documents()`.
from app.services import vector_store
from app.services.llm_service import (
    PromptTooLongError,
    call_llm_with_usage,
    count_tokens,
)
from app.utils.config import RAG_MAX_INPUT_TOKENS, RAG_MIN_SIMILARITY, RAG_TOP_K


class QueryResult(TypedDict):
    answer: str
    sources: list[str]
    prompt_tokens: int
    completion_tokens: int
    retrieved_chunks: int


class NoDocumentsError(LookupError):
    pass


def query_documents(query: str, mode: str = "rag") -> QueryResult:
    """Run a direct completion or answer with a token-budgeted retrieved context."""
    instruction = "Answer the question clearly and concisely."
    if mode == "direct":
        answer, prompt_tokens, completion_tokens = call_llm_with_usage(
            f"{instruction}\n\nQuestion:\n{query}"
        )
        return {
            "answer": answer,
            "sources": [],
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "retrieved_chunks": 0,
        }
    if mode != "rag":
        raise ValueError(f"Unsupported query mode: {mode}")

    top_chunks = vector_store.search_vector(query, top_k=RAG_TOP_K)
    if not top_chunks:
        raise NoDocumentsError("No documents have been uploaded yet")
    top_chunks = [
        (chunk, score)
        for chunk, score in top_chunks
        if score >= RAG_MIN_SIMILARITY
    ]
    if not top_chunks:
        raise NoDocumentsError("No documents were relevant enough to answer this query")

    base_prompt = (
        "Answer the question using only the supplied document context. "
        "If the context does not contain the answer, say so.\n\n"
        "Context:\n\nQuestion:\n"
        f"{query}"
    )
    used_chunks = []
    for chunk, _ in top_chunks:
        candidate = "\n\n".join([*used_chunks, chunk])
        prompt = base_prompt.replace("Context:\n\n", f"Context:\n{candidate}\n\n")
        if count_tokens(prompt) > RAG_MAX_INPUT_TOKENS:
            continue
        used_chunks.append(chunk)

    if not used_chunks:
        raise PromptTooLongError(
            "The question and retrieved context exceed the configured model input budget"
        )
    context_text = "\n\n".join(used_chunks)
    prompt = base_prompt.replace("Context:\n\n", f"Context:\n{context_text}\n\n")
    answer, prompt_tokens, completion_tokens = call_llm_with_usage(prompt)
    return {
        "answer": answer,
        "sources": used_chunks,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "retrieved_chunks": len(used_chunks),
    }


def rag_pipeline(query: str) -> str:
    """Return only the answer for consumers such as the agent tool."""
    return query_documents(query)["answer"]
