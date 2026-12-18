from time import perf_counter

from fastapi import APIRouter, HTTPException, Query

from app.model.schemas import QueryRequest, QueryResponse, SearchResponse
from app.services import embeddings, rag
from app.utils.config import ModelUnavailableError

router = APIRouter()


def _run_query(query: str, mode: str) -> rag.QueryResult:
    try:
        return rag.query_documents(query, mode)
    except rag.NoDocumentsError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (rag.PromptTooLongError, embeddings.EmbeddingInputTooLongError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/", response_model=SearchResponse)
def search(
    query: str = Query(..., min_length=1),
    mode: str = Query("rag", pattern="^(rag|direct)$"),
):
    result = _run_query(query, mode)
    return SearchResponse(
        query=query,
        answer=result["answer"],
        sources=result["sources"],
    )


def ask(request: QueryRequest) -> QueryResponse:
    started_at = perf_counter()
    result = _run_query(request.query, request.mode)
    return QueryResponse(
        query=request.query,
        answer=result["answer"],
        sources=result["sources"],
        latency=perf_counter() - started_at,
        mode=request.mode,
        retrieved_chunks=result["retrieved_chunks"],
        prompt_tokens=result["prompt_tokens"],
        completion_tokens=result["completion_tokens"],
    )
