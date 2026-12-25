from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field, field_validator

from backend.app.api.dependencies import get_llm_provider
from backend.app.db.dependencies import get_db
from backend.app.llm import LLMProvider
from backend.app.rag.generation.answer_service import (
    generate_grounded_answer,
)


router = APIRouter(
    prefix="/answers",
    tags=["AI Answers"],
)


class AnswerRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=4000,
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
    )

    document_id: str | None = None

    max_distance: float | None = Field(
        default=None,
        ge=0,
        le=2,
    )
    @field_validator("question")
    @classmethod
    def validate_question_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Question cannot contain only whitespace.")

        return value


class AnswerSource(BaseModel):
    source_id: str
    document_id: str
    chunk_id: int
    filename: str
    chunk_index: int
    page_number: int | None
    similarity_score: float


class AnswerResponse(BaseModel):
    answer: str
    sources: list[AnswerSource]
    evidence_found: bool
    provider: str | None
    model: str | None


@router.post(
    "/ask",
    response_model=AnswerResponse,
)
async def ask_question(
    payload: AnswerRequest,
    db=Depends(get_db),
    llm: LLMProvider = Depends(get_llm_provider),
):
    result = await generate_grounded_answer(
        db=db,
        question=payload.question,
        llm=llm,
        top_k=payload.top_k,
        document_id=payload.document_id,
        max_distance=payload.max_distance,
    )

    return AnswerResponse(**result)