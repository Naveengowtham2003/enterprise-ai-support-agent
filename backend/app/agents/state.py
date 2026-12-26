
from typing import Any, TypedDict


class SupportAgentState(TypedDict, total=False):
    """
    Serializable workflow state.

    Only values that are safe to persist in PostgreSQL checkpoints
    belong here. Do not add database sessions or service clients.
    """

    question: str
    top_k: int
    document_id: str | None
    max_distance: float | None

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


class SupportAgentContext(TypedDict):
    """
    Runtime-only dependencies.

    These are supplied for each invocation and are not checkpointed.
    """

    db: Any
    llm: Any
    mcp_manager: Any
