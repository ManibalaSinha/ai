from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)


class SearchResponse(BaseModel):
    query: str
    answer: str
    sources: list[str]


class QueryResponse(SearchResponse):
    latency: float = Field(ge=0)


class UploadResponse(BaseModel):
    filename: str
    chunks_added: int = Field(ge=0)
    vector_ids: list[int]