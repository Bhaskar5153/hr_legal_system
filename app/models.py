from typing import Any

from pydantic import BaseModel, Field

class Chunk(BaseModel):
    id: str
    text: str
    act: str
    section_number: str
    section_title: str
    keywords: list[str] = Field(default_factory=list)
    document_types_applicable: list[str] = Field(default_factory=list)
    source_file: str
    part: int = 1



class RetrievedChunk(Chunk):
    score: float
    distance: float | None = None


class Source(BaseModel):
    label: str
    act: str
    section_number: str
    section_title: str
    source_file: str
    score: float


class ChatRequest(BaseModel):
    question: str = Field(min_length=3, max_length=5000)
    history: list[dict[str, Any]] = Field(default_factory=list, max_length=12)
    top_k: int | None = Field(default=None, ge=1, le=20)


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    retrieval_ms: float
    generation_ms: float
    disclaimer: str

    

