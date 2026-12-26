
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from backend.app.agents.nodes import (
    classify_request,
    complete_request,
    escalate_request,
    generate_answer_node,
    investigate_ticket_node,
    route_after_answer,
    route_after_classification,
)
from backend.app.agents.state import (
    SupportAgentContext,
    SupportAgentState,
)


def build_support_agent(
    checkpointer: BaseCheckpointSaver | None = None,
):
    """
    Build the support workflow.

    Runtime dependencies are provided through context.
    Only serializable workflow state is checkpointed.
    """

    builder = StateGraph(
        SupportAgentState,
        context_schema=SupportAgentContext,
    )

    builder.add_node(
        "classify_request",
        classify_request,
    )

    builder.add_node(
        "generate_answer",
        generate_answer_node,
    )

    builder.add_node(
        "investigate_ticket",
        investigate_ticket_node,
    )

    builder.add_node(
        "complete_request",
        complete_request,
    )

    builder.add_node(
        "escalate_request",
        escalate_request,
    )

    builder.add_edge(
        START,
        "classify_request",
    )

    builder.add_conditional_edges(
        "classify_request",
        route_after_classification,
        {
            "rag": "generate_answer",
            "mcp": "investigate_ticket",
        },
    )

    builder.add_conditional_edges(
        "generate_answer",
        route_after_answer,
        {
            "complete": "complete_request",
            "escalate": "escalate_request",
        },
    )

    builder.add_edge(
        "investigate_ticket",
        END,
    )

    builder.add_edge(
        "complete_request",
        END,
    )

    builder.add_edge(
        "escalate_request",
        END,
    )

    return builder.compile(
        checkpointer=checkpointer,
    )


# Uncheckpointed graph retained for isolated workflow tests.
# The running FastAPI application will build its own graph
# with the PostgreSQL checkpointer.
support_agent = build_support_agent()
