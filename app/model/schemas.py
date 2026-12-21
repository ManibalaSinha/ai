#Defines Pydantic data models for the API’s request and response formats. These schemas validate incoming query data and standardize responses for search, query latency, and document uploads.
from typing import Literal#Imports the `Literal` type |where schemas.py`, line 1 |why Restricts a value to a fixed set of strings
from pydantic import BaseModel, Field#Imports Pydantic model and validation primitives | where schemas.py`, line 3 | why Enables typed API request/response models with validation
class QueryRequest(BaseModel):#Defines the query request model | `app/model/schemas.py`, lines 6–8 | Validates and structures incoming query requests
    query: str = Field(min_length=1, max_length=4000)#Declares a required query string |where `QueryRequest.query` |why Ensures the query is non-empty and no longer than 4,000 characters
    mode: Literal["rag", "direct"] = "rag"# Declares the query mode |where `QueryRequest.mode` | why Allows only `rag` or `direct`; defaults to `rag`
class SearchResponse(BaseModel):#Defines the shared search response model |where/schemas.py`, lines |why Provides a common response structure for search results
    query: str#Declares the original query | `SearchResponse.query` | Returns the submitted query in the response
    answer: str#Declares the generated answer | where `SearchResponse.answer` |why Carries the response produced by the system
    sources: list[str]#Declares a list of source references | where `SearchResponse.sources` |why Returns source identifiers or locations used for the answer
class QueryResponse(SearchResponse):#Defines a detailed query response |where/schemas.py`, lines| why Extends `SearchResponse` with query performance and token metadata
    latency: float = Field(ge=0)#Declares non-negative response latency | `QueryResponse.latency` | Records processing time while preventing negative values
    mode: Literal["rag", "direct"] = "rag"#Declares the selected query mode |where `QueryResponse.mode` | why Confirms whether RAG or direct retrieval was used
    retrieved_chunks: int = Field(ge=0)#Declares the retrieved chunk count | where `QueryResponse.retrieved_chunks` | why Reports how many document chunks were retrieved, without negatives
    prompt_tokens: int = Field(ge=0)#Declares the prompt token count |where `QueryResponse.prompt_tokens` |why Reports prompt usage for monitoring and cost estimation
    completion_tokens: int = Field(ge=0)#Declares the completion token count | where `QueryResponse.completion_tokens` | why Reports generated token usage for monitoring and cost estimation
class UploadResponse(BaseModel):#Defines the document upload response model |where/schemas.py`, lines| why Structures metadata returned after adding uploaded content
    filename: str#Declares the uploaded filename | where `UploadResponse.filename` |why Identifies the processed file
    chunks_added: int = Field(ge=0)#Declares the number of added chunks |where `UploadResponse.chunks_added` | why Reports successful chunk creation and prevents negative counts
    vector_ids: list[str]#Declares the created vector identifiers |where `UploadResponse.vector_ids` | why Returns IDs for the stored vector embeddings
