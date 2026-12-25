from typing import Any, TypedDict


class SupportAgentState(TypedDict, total=False):
    question: str
    top_k: int
    document_id: str | None
    max_distance: float | None

    # Runtime dependencies; do not persist these in checkpoints.
    db: Any
    llm: Any
    mcp_manager: Any

    # Classification and routing.
    request_category: str
    next_step: str
    mcp_tool: str
    mcp_arguments: dict[str, Any]

    # MCP investigation result.
    mcp_result: dict[str, Any]

    # Final response.
    answer: str
    sources: list[dict[str, Any]]
    evidence_found: bool

    status: str
    escalation_reason: str | None

    provider: str | None
    model: str | None