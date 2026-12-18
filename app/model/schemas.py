from typing import Literal

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    mode: Literal["rag", "direct"] = "rag"


class SearchResponse(BaseModel):
    query: str
    answer: str
    sources: list[str]


class QueryResponse(SearchResponse):
    latency: float = Field(ge=0)
    mode: Literal["rag", "direct"] = "rag"
    retrieved_chunks: int = Field(ge=0)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)


class UploadResponse(BaseModel):
    filename: str
    chunks_added: int = Field(ge=0)
    vector_ids: list[str]
