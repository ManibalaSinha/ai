#provides the FastAPI endpoints for searching uploaded documents and asking questions. It receives a query, calls the RAG service, and returns an answer with its source document text.
from time import perf_counter#Imports Python’s high-resolution timer.Where: Used locally in ask().Why: Measures how long the /ask request takes.

from fastapi import APIRouter, HTTPException, Query#Imports FastAPI tools.Where: APIRouter creates this file’s route collection. HTTPException returns API errors. Query validates query parameters.Why: These classes define, validate, and control the search API.

from app.model.schemas import QueryRequest, QueryResponse, SearchResponse#Imports Pydantic response and request models.Where: app/model/schemas.py.Why: SearchResponse formats GET search results, while QueryRequest and QueryResponse format POST request and response data.
from app.services import rag#Imports the RAG service module.Where: app/services/rag.py.Why: It performs document retrieval and generates answers.
from app.utils.config import ModelUnavailableError#Imports the model-unavailability exception.Where: app/utils/config.py.Why: Allows this route to return HTTP 503 when the AI model cannot be used.

router = APIRouter()#Creates a FastAPI router object.Where: This route module.Why: app/main.py includes this router under the /search prefix.

@router.get("/")#Registers search() as a GET endpoint.Where: The router created by this file.Why: When included with /search, the final endpoint is GET /search/.
def search(query: str = Query(..., min_length=1)):#Defines the search function and requires a nonempty string query.Where: It is the GET /search/ request handler.Why: ... means the query parameter is required, and min_length=1 rejects empty queries.
    try:#Starts exception handling.Where: Surrounds the RAG operation.Why: Converts service-level errors into meaningful HTTP responses.
        answer, sources = rag.query_documents(query)#Sends the query to the RAG system.Where: Calls query_documents() in app/services/rag.py.Why: It retrieves relevant document chunks and generates a grounded answer.
    except rag.NoDocumentsError as exc:#Catches the no-uploaded-document error.Where: Raised by rag.query_documents().Why: Prevents returning a generic server error when no documents exist.
        raise HTTPException(status_code=404, detail=str(exc)) from exc#Raises an HTTP 404 response.Where: Returned to the API caller.Why: It communicates that document search data is unavailable. from exc preserves the original exception for debugging.
    except ModelUnavailableError as exc:#Catches an unavailable AI model error.Where: Can occur while generating or accessing the model.Why: Distinguishes model availability failures from missing documents.
        raise HTTPException(status_code=503, detail=str(exc)) from exc#Raises an HTTP 503 response.Where: Returned to the API caller.Why: 503 indicates that the service is temporarily unavailable.
    return SearchResponse(query=query, answer=answer, sources=sources)#Builds and returns a SearchResponse.Where: The model is defined in app/model/schemas.py.Why: It provides a consistent JSON structure containing the query, answer, and source text.

def ask(request: QueryRequest) -> QueryResponse:#Defines the internal /ask handler.Where: Registered later in app/main.py as POST /ask.Why: It accepts a validated QueryRequest and promises a QueryResponse.
    started_at = perf_counter()#Records the request’s starting time.Where: Beginning of ask().Why: Allows the function to calculate final latency.
    try:#Begins RAG and error handling.Where: Surrounds the ask() document-query operation.Why: Converts RAG exceptions into appropriate HTTP errors.
        answer, sources = rag.query_documents(request.query)#Executes the RAG search.Where: Calls app/services/rag.py.Why: Uses the validated query from the POST request body.
    except rag.NoDocumentsError as exc:#Handles missing document data.Where: Around query_documents().Why: Returns a clear 404 response rather than crashing.
        raise HTTPException(status_code=404, detail=str(exc)) from exc#Creates the HTTP 404 response.Where: Returned to the POST caller.Why: States that no uploaded documents are available for retrieval.
    except ModelUnavailableError as exc:#Handles unavailable-model failures.Where: Around the RAG call.Why: Separates an external model issue from missing-document data.
        raise HTTPException(status_code=503, detail=str(exc)) from exc#Creates the HTTP 503 response.Where: Returned to the POST caller.Why: Signals that the AI model or related service is temporarily unavailable.
    return QueryResponse(
        query=request.query,
        answer=answer,
        sources=sources,
        latency=perf_counter() - started_at,
    )#Creates the final QueryResponse.Where: app/model/schemas.py defines the response model.Why: It returns the original query, generated answer, source chunks, and measured execution latency. perf_counter() - started_at calculates elapsed seconds.
