
from pydantic import BaseModel, ConfigDict, Field


class RetrievedChunk(BaseModel):
    """A ranked knowledge-base chunk returned by semantic search."""

    model_config = ConfigDict(extra="forbid")

    document_id: str
    chunk_id: int
    source_filename: str
    chunk_index: int = Field(ge=0)
    content: str = Field(min_length=1)
    page_number: int | None = Field(default=None, ge=1)

    cosine_distance: float
    similarity_score: float

    metadata: dict = Field(default_factory=dict)
