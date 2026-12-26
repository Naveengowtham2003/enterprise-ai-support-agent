
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field, field_validator

from backend.app.api.dependencies import get_llm_provider
from backend.app.db.dependencies import get_db
from backend.app.llm import LLMProvider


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

    # Reuse this ID to continue the same workflow thread.
    # Omit it to start a new thread.
    thread_id: str = Field(
        default_factory=lambda: str(uuid4()),
        min_length=1,
        max_length=128,
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError(
                "Question cannot contain only whitespace."
            )
        return value

    @field_validator("thread_id")
    @classmethod
    def validate_thread_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError(
                "Thread ID cannot contain only whitespace."
            )
        return value.strip()


class AgentSource(BaseModel):
    source_id: str
    document_id: str
    chunk_id: int
    filename: str
    chunk_index: int
    page_number: int | None
    similarity_score: float


class AgentResponse(BaseModel):
    thread_id: str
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
    agent = request.app.state.support_agent

    result = await agent.ainvoke(
        {
            "question": payload.question.strip(),
            "top_k": payload.top_k,
            "document_id": payload.document_id,
            "max_distance": payload.max_distance,
        },
        config={
            "configurable": {
                "thread_id": payload.thread_id,
            },
        },
        context={
            "db": db,
            "llm": llm,
            "mcp_manager": mcp_manager,
        },
    )

    return AgentResponse(
        thread_id=payload.thread_id,
        request_category=result["request_category"],
        answer=result["answer"],
        sources=result.get("sources", []),
        evidence_found=result["evidence_found"],
        status=result["status"],
        escalation_reason=result.get("escalation_reason"),
        provider=result.get("provider"),
        model=result.get("model"),
    )
