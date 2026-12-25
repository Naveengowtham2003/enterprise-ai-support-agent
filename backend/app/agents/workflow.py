from langgraph.graph import END, START, StateGraph

from backend.app.agents.nodes import (
    classify_request,
    complete_request,
    escalate_request,
    generate_answer_node,
    route_after_answer,
)
from backend.app.agents.state import SupportAgentState


def build_support_agent():
    """
    Build and compile the enterprise support agent workflow.
    """

    builder = StateGraph(SupportAgentState)

    builder.add_node(
        "classify_request",
        classify_request,
    )

    builder.add_node(
        "generate_answer",
        generate_answer_node,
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

    builder.add_edge(
        "classify_request",
        "generate_answer",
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
        "complete_request",
        END,
    )

    builder.add_edge(
        "escalate_request",
        END,
    )

    return builder.compile()


support_agent = build_support_agent()