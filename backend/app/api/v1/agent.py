from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field, field_validator

from backend.app.agents.workflow import support_agent
from backend.app.api.dependencies import get_llm_provider
from backend.app.db.dependencies import get_db
from backend.app.llm import LLMProvider
from fastapi import APIRouter, Depends, Request


router = APIRouter(
    prefix="/agent",
    tags=["AI Support Agent"],
)


class AgentRequest(BaseModel):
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
    def validate_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError(
                "Question cannot contain only whitespace."
            )
        return value


class AgentSource(BaseModel):
    source_id: str
    document_id: str
    chunk_id: int
    filename: str
    chunk_index: int
    page_number: int | None
    similarity_score: float


class AgentResponse(BaseModel):
    request_category: str
    answer: str
    sources: list[AgentSource]
    evidence_found: bool
    status: Literal["answered", "escalated"]
    escalation_reason: str | None
    provider: str | None
    model: str | None


@router.post(
    "/run",
    response_model=AgentResponse,
)
async def run_support_agent(
    payload: AgentRequest,
    request: Request,
    db=Depends(get_db),
    llm: LLMProvider = Depends(get_llm_provider),
):
    mcp_manager = request.app.state.mcp_client_manager

    result = await support_agent.ainvoke(
        {
            "question": payload.question.strip(),
            "top_k": payload.top_k,
            "document_id": payload.document_id,
            "max_distance": payload.max_distance,
            "db": db,
            "llm": llm,
            "mcp_manager": mcp_manager,
        }
    )

    return AgentResponse(
        request_category=result["request_category"],
        answer=result["answer"],
        sources=result["sources"],
        evidence_found=result["evidence_found"],
        status=result["status"],
        escalation_reason=result.get("escalation_reason"),
        provider=result.get("provider"),
        model=result.get("model"),
    )