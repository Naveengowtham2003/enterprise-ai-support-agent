
from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from backend.app.api.dependencies import get_llm_provider
from backend.app.llm import LLMProvider

router = APIRouter(
    prefix="/llm",
    tags=["LLM"],
)


class LLMGenerateRequest(BaseModel):
    prompt: str = Field(
        min_length=1,
        max_length=10000,
    )

    system_instruction: str | None = Field(
        default=None,
        max_length=3000,
    )

    temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
    )

    max_output_tokens: int = Field(
        default=1024,
        gt=0,
        le=4096,
    )


class LLMGenerateResponse(BaseModel):
    response: str
    provider: str
    model: str


class APIErrorDetail(BaseModel):
    code: str
    message: str
    details: dict | list | str | None = None


class APIErrorResponse(BaseModel):
    error: APIErrorDetail


@router.post(
    "/generate",
    response_model=LLMGenerateResponse,
    responses={
        429: {
            "model": APIErrorResponse,
            "description": "LLM provider rate limit exceeded.",
        },
        503: {
            "model": APIErrorResponse,
            "description": "LLM provider temporarily unavailable.",
        },
        500: {
            "model": APIErrorResponse,
            "description": "Unexpected internal server error.",
        },
    },
)
async def generate_text(
    payload: LLMGenerateRequest,
    llm: LLMProvider = Depends(get_llm_provider),
):
    result = await llm.generate(
        prompt=payload.prompt,
        system_instruction=payload.system_instruction,
        temperature=payload.temperature,
        max_output_tokens=payload.max_output_tokens,
    )

    provider_name = getattr(llm, "last_provider", None)

    if not isinstance(provider_name, str):
        provider_name = llm.__class__.__name__

        provider_name = getattr(llm, "last_provider", None)

    if not isinstance(provider_name, str):
        provider_name = llm.__class__.__name__

    return LLMGenerateResponse(
        response=result,
        provider=provider_name,
        model=llm.model,
    )