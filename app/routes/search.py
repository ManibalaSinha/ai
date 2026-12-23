#provides FastAPI endpoints for searching uploaded documents and asking RAG-based questions. It returns generated answers, source text, and request latency.defines the FastAPI search and question-answering handlers. It validates query modes, calls the RAG service, measures `/ask` latency, and converts service errors into HTTP responses.

from time import perf_counter#Imports Python’s high-resolution timing function.**Where:** Used by `ask()` to measure request execution time.**Why:** It calculates elapsed seconds for the `latency` response field.

from fastapi import APIRouter, HTTPException, Query#Imports FastAPI routing, HTTP error, and query-validation utilities.*Where:** Used throughout this route module.Why:** They support route registration, required query parameters, and meaningful API errors.

from app.model.schemas import QueryRequest, QueryResponse, SearchResponse#Imports the request and response Pydantic models.*Where:** Defined in `app/model/schemas.py` and used by `search()` and `ask()`.*Why:** They validate request data and standardize API response structures
from app.services import embeddings, rag#Imports the embedding and RAG service modules.Where:** `embeddings` handles vector input validation, while `rag` performs document retrieval and answer generation.Why:** The route needs both services to handle long-input errors and execute queries.
from app.utils.config import ModelUnavailableError#Imports the exception raised when the configured AI model is unavailable.Where:** Used by `_run_query()` inside this file.Why:** It allows the API to return a specific `503` response.

router = APIRouter()#Creates a FastAPI router object.*Where:** At module level in `app/routes/search.py`.Why:** It collects route handlers that can later be registered with the main FastAPI application.


def _run_query(query: str, mode: str) -> rag.QueryResult:#Defines an internal helper that executes a RAG or direct query.*Where:** Before the public route handlers in this file.Why:** It avoids duplicating RAG calls and error handling across `search()` and `ask()`.
    try:#Begins exception-handling protection around the RAG call.Where:** Inside `_run_query()`.*Why:** It converts domain-specific RAG exceptions into HTTP exceptions.
        return rag.query_documents(query, mode)#Calls the RAG service with the submitted query and selected mode.*Where:** The call is made inside `_run_query()`.*Why:** It retrieves relevant documents or a direct answer and returns the complete query result.
    except rag.NoDocumentsError as exc:#Handles the exception raised when no documents exist or no relevant documents are found.Where:** Immediately after the RAG call inside `_run_query()`.Why:** It distinguishes missing document data from a general server failure
        raise HTTPException(status_code=404, detail=str(exc)) from exc# Raises an HTTP `404` response containing the original error message.Where:** Returned to the caller of `search()` or `ask()`.Why:** `404` communicates that required document data could not be found
    except (rag.PromptTooLongError, embeddings.EmbeddingInputTooLongError) as exc:#Handles prompt and embedding input-length exceptions together.*Where:** Inside `_run_query()`.*Why:** Both cases mean that the caller supplied an invalidly long query or prompt
        raise HTTPException(status_code=422, detail=str(exc)) from exc#Raises an HTTP `422` response with the input-length error.Where:** Returned to the API caller.*Why:** `422` indicates that the request was well formed but semantically invalid or too large.
    except ModelUnavailableError as exc:#Handles failures caused by an unavailable AI model.*Where:** Inside `_run_query()`.*Why:** It prevents model-unavailability errors from appearing as generic internal failures.
        raise HTTPException(status_code=503, detail=str(exc)) from exc#Raises an HTTP `503` response containing the model error.Where:** Returned to the caller.Why:** `503` indicates that the service is temporarily unable to process the request


@router.get("/", response_model=SearchResponse)#Registers `search()` as a `GET` route and defines its response model.*Where:** On the `router` created in this module.*Why:** When included under `/search`, it produces `GET /search/` and validates the JSON response.
def search(#Begins the `search()` function definition.*Where:** The handler is connected to `GET /search/` when the router is included.*Why:** It accepts HTTP search parameters and delegates processing to `_run_query()`.
    query: str = Query(..., min_length=1),#Defines a required, non-empty query string parameter.Where:** In the `search()` function signature.*Why:** `...` makes the parameter required, while `min_length=1` rejects empty queries.
    mode: str = Query("rag", pattern="^(rag|direct)$"),#Defines an optional query mode.Where:** In the `search()` function signature.Why:** It defaults to `rag` but rejects every value except `rag` or `direct`.
):
    result = _run_query(query, mode)#Runs the selected RAG or direct query.*Where:** At the beginning of `search()`.*Why:** It delegates retrieval, answer generation, and HTTP error conversion to `_run_query()`
    return SearchResponse(#Begins construction of the search response model.*Where:** The return statement in `search()`.*Why:** It ensures the response follows the `SearchResponse` Pydantic schema
        query=query,#Copies the submitted query into the response.Where:** Inside the `SearchResponse` constructor.*Why:** It allows callers to verify which query produced the returned answer
        answer=result["answer"],#Extracts the generated answer from the RAG result.Where:** Inside the `SearchResponse` constructor.*Why:** It supplies the answer field in the API response.
        sources=result["sources"],#Extracts source references from the RAG result.Where:** Inside the `SearchResponse` constructor.*Why:** It identifies or includes the document sources used for the answer
    )


def ask(request: QueryRequest) -> QueryResponse:#Defines the POST question handler.Where:** Registered directly as `POST /ask` in `app/main.py`.Why:** It accepts a validated `QueryRequest` and returns a detailed `QueryResponse`.
    started_at = perf_counter()#Records the request start time.Where:** At the beginning of `ask()`.*Why:** It provides the baseline for calculating response latency
    result = _run_query(request.query, request.mode)#Executes the query using the request’s query and mode.*Where:** Inside `ask()`.**Why:** It retrieves the answer and associated usage metadata.
    return #construction of the detailed query response.*Where:** The return statement in `ask()`.*Why:** It packages the answer, sources, latency, mode, and usage fields
        query=request.query,#Adds the submitted query to the response.*Where:** Inside `QueryResponse`.*Why:** It preserves the original question in the response.
        answer=result["answer"],#Adds the generated answer.Where:** Inside `QueryResponse`.*Why:** It provides the model-generated response to the caller.
        sources=result["sources"],#Adds source references.*Where:** Inside `QueryResponse`.**Why:** It shows which document content was used.
        latency=perf_counter() - started_at,#Measures elapsed request time by subtracting the start time from the current timer.*Where:** Inside `QueryResponse`.*Why:** It reports request latency in seconds.
        mode=request.mode,#Includes the selected query mode.*Where:** Inside `QueryResponse`.**Why:** It confirms whether the request used `rag` or `direct` processing
        retrieved_chunks=result["retrieved_chunks"],#Adds the number of retrieved document chunks.*Where:** Inside `QueryResponse`.*Why:** It exposes retrieval behavior for monitoring and debugging      
        prompt_tokens=result["prompt_tokens"],#Adds the number of prompt tokens consumed.**Where:** Inside `QueryResponse`.**Why:** It supports usage monitoring and cost estimation.
        completion_tokens=result["completion_tokens"],
    )#Adds the number of generated completion tokens.*Where:** Inside `QueryResponse`.*Why:** It supports usage monitoring and cost estimation

