
from pydantic import BaseModel, ConfigDict, Field


class DocumentChunk(BaseModel):
    """Validated representation of an ingested document chunk."""

    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(min_length=1)
    source_filename: str = Field(min_length=1)
    file_type: str = Field(min_length=1)

    content: str = Field(min_length=1)

    chunk_index: int = Field(ge=0)
    page_number: int | None = Field(default=None, ge=1)

    metadata: dict = Field(default_factory=dict)
