from typing import Any, TypedDict


class SupportAgentState(TypedDict, total=False):
    question: str
    top_k: int
    document_id: str | None
    max_distance: float | None

    # Runtime dependencies. This first workflow is in-memory;
    # these objects must not be persisted in a checkpoint.
    db: Any
    llm: Any

    request_category: str
    answer: str
    sources: list[dict[str, Any]]
    evidence_found: bool

    status: str
    escalation_reason: str | None

    provider: str | None
    model: str | None