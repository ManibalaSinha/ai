from time import perf_counter

from fastapi import APIRouter, HTTPException, Query

from app.model.schemas import QueryRequest, QueryResponse, SearchResponse
from app.services import rag
from app.utils.config import ModelUnavailableError

router = APIRouter()


@router.get("/")
def search(query: str = Query(..., min_length=1)):
    try:
        answer, sources = rag.query_documents(query)
    except rag.NoDocumentsError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return SearchResponse(query=query, answer=answer, sources=sources)


def ask(request: QueryRequest) -> QueryResponse:
    started_at = perf_counter()
    try:
        answer, sources = rag.query_documents(request.query)
    except rag.NoDocumentsError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return QueryResponse(
        query=request.query,
        answer=answer,
        sources=sources,
        latency=perf_counter() - started_at,
    )
