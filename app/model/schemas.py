#Defines Pydantic data models for the API’s request and response formats. These schemas validate incoming query data and standardize responses for search, query latency, and document uploads.
from pydantic import BaseModel, Field# Imports Pydantic’s BaseModel and Field classes.Where: At the start of the module, before all definitions.Why: BaseModel creates validated request/response models; Field adds constraints and metadata to model fields.

class QueryRequest(BaseModel):#Defines the QueryRequest Pydantic model.Where: In this app/model/schemas.py module.Why: Represents the expected data sent when a caller submits a query.
    query: str = Field(min_length=1, max_length=4000)#Defines a required string field named query.Where: Inside QueryRequest.Why: It ensures the query is a string containing between 1 and 4,000 characters.

class SearchResponse(BaseModel):#Defines the SearchResponse Pydantic model.Where: In this module after QueryRequest.Why: Defines the common structure of a search answer.

    query: str#Declares a required string field named query.Where: Inside SearchResponse.Why: Returns the original or normalized search query.
    answer: str#Declares a required string field named answer.Where: Inside SearchResponse.Why: Stores the generated response returned to the caller.
    sources: list[str]#Declares a required list of strings named sources.Where: Inside SearchResponse.Why: Contains source references, such as filenames or URLs, used to produce the answer.

class QueryResponse(SearchResponse):#Defines QueryResponse as a subclass of SearchResponse.Where: In this module after SearchResponse.Why: Reuses query, answer, and sources while extending the response with latency information.
    latency: float = Field(ge=0)#Defines a required floating-point field named latency.Where: Inside QueryResponse.Why: Records request latency and rejects negative values because latency cannot be negative.

class UploadResponse(BaseModel):#Defines the UploadResponse Pydantic model.Where: In this module after QueryResponse.Why: Represents the result of uploading or indexing a file.

    filename: str#Declares a required string field named filename.Where: Inside UploadResponse.Why: Returns the name of the uploaded file.
    chunks_added: int = Field(ge=0)#Defines a required integer field named chunks_added.Where: Inside UploadResponse.Why: Reports how many document chunks were added and prevents negative counts.
    vector_ids: list[int]#Declares a required list of integers named vector_ids.Where: Inside UploadResponse.Why: Returns the IDs assigned to the uploaded file’s stored vectors.
