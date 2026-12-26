import re
from typing import Any

from backend.app.mcp.client_manager import (
    MCPConnectionError,
    MCPToolExecutionError,
)
from backend.app.rag.generation.answer_service import (
    generate_grounded_answer,
)
from langgraph.runtime import Runtime

from backend.app.agents.state import (
    SupportAgentContext,
    SupportAgentState,
)


TICKET_ID_PATTERN = re.compile(
    r"\bINC-\d+\b",
    re.IGNORECASE,
)


def classify_request(
    state: SupportAgentState,
) -> dict[str, Any]:
    """
    Classify the request and determine whether it requires
    an MCP ticket investigation or RAG knowledge retrieval.
    """

    question = state["question"].strip()
    normalized_question = question.lower()

    categories = {
        "network": (
            "vpn",
            "wifi",
            "internet",
            "network",
            "connection",
        ),
        "account_access": (
            "password",
            "login",
            "account",
            "access",
            "authentication",
        ),
        "hardware": (
            "laptop",
            "keyboard",
            "monitor",
            "printer",
            "hardware",
        ),
        "software": (
            "software",
            "application",
            "install",
            "installation",
            "crash",
        ),
        "email": (
            "email",
            "outlook",
            "mailbox",
            "inbox",
        ),
    }

    category = "general"

    for name, keywords in categories.items():
        if any(
            keyword in normalized_question
            for keyword in keywords
        ):
            category = name
            break

    ticket_match = TICKET_ID_PATTERN.search(question)

    # Exact ticket ID: retrieve its status or full details.
    if ticket_match:
        ticket_id = ticket_match.group(0).upper()

        if any(
            keyword in normalized_question
            for keyword in ("status", "state")
        ):
            return {
                "request_category": category,
                "next_step": "mcp",
                "mcp_tool": "get_ticket_status",
                "mcp_arguments": {
                    "ticket_id": ticket_id,
                },
            }

        return {
            "request_category": category,
            "next_step": "mcp",
            "mcp_tool": "get_ticket",
            "mcp_arguments": {
                "ticket_id": ticket_id,
            },
        }

    # Ticket search: only route to MCP when the user
    # explicitly asks to find, search, list, or show tickets.
    search_match = re.search(
        r"\b(?:find|search|list|show)\b"
        r".*\b(?:tickets?|incidents?)\b",
        normalized_question,
    )

    if search_match:
        query = re.sub(
            r"^\s*(?:find|search|list|show)\s+"
            r"(?:me\s+)?"
            r"(?:all\s+)?"
            r"(?:tickets?|incidents?)\s*"
            r"(?:(?:about|for|related\s+to|matching)\s+)?",
            "",
            question,
            flags=re.IGNORECASE,
        ).strip(" ?.!")

        if not query:
            query = question

        return {
            "request_category": category,
            "next_step": "mcp",
            "mcp_tool": "search_tickets",
            "mcp_arguments": {
                "query": query,
                "limit": 10,
            },
        }

    # All other requests continue through RAG.
    return {
        "request_category": category,
        "next_step": "rag",
    }


def route_after_classification(
    state: SupportAgentState,
) -> str:
    """Choose the MCP or RAG branch."""

    if state.get("next_step") == "mcp":
        return "mcp"

    return "rag"



async def generate_answer_node(
    state: SupportAgentState,
    runtime: Runtime[SupportAgentContext],
) -> dict[str, Any]:
    """Generate a grounded answer using runtime dependencies."""

    result = await generate_grounded_answer(
        db=runtime.context["db"],
        question=state["question"],
        llm=runtime.context["llm"],
        top_k=state.get("top_k", 5),
        document_id=state.get("document_id"),
        max_distance=state.get("max_distance"),
    )

    return {
        "answer": result["answer"],
        "sources": result["sources"],
        "evidence_found": result["evidence_found"],
        "provider": result["provider"],
        "model": result["model"],
    }



def format_ticket_result(
    tool_name: str,
    result: dict[str, Any],
) -> str:
    """Format MCP ticket data without generating unsupported claims."""

    if tool_name == "get_ticket_status":
        return (
            f"Ticket ID: {result['ticket_id']}\n"
            f"Current status: {result['status']}"
        )

    if tool_name == "get_ticket":
        ticket = result["ticket"]

        return (
            f"Ticket ID: {ticket['ticket_id']}\n"
            f"Title: {ticket['title']}\n"
            f"Description: {ticket['description']}\n"
            f"Status: {ticket['status']}\n"
            f"Priority: {ticket['priority']}\n"
            f"Category: {ticket['category']}"
        )

    if tool_name == "search_tickets":
        tickets = result.get("tickets", [])

        if not tickets:
            return "No matching tickets were found."

        lines = [
            f"Found {result.get('total', len(tickets))} matching ticket(s):"
        ]

        for ticket in tickets:
            lines.append(
                f"- {ticket['ticket_id']}: "
                f"{ticket['title']} "
                f"(Status: {ticket['status']}, "
                f"Priority: {ticket['priority']})"
            )

        return "\n".join(lines)

    raise ValueError("Unsupported ticket tool.")



async def investigate_ticket_node(
    state: SupportAgentState,
    runtime: Runtime[SupportAgentContext],
) -> dict[str, Any]:
    """Execute an approved read-only MCP ticket operation."""

    tool_name = state["mcp_tool"]
    arguments = state["mcp_arguments"]
    manager = runtime.context["mcp_manager"]

    try:
        result = await manager.call_tool(
            tool_name,
            arguments,
        )

        if not result.get("success", False):
            return {
                "mcp_result": result,
                "answer": result.get(
                    "error",
                    "The ticket investigation did not return a result.",
                ),
                "sources": [],
                "evidence_found": False,
                "status": "escalated",
                "escalation_reason": (
                    "The requested ticket information was not found."
                ),
                "provider": None,
                "model": None,
            }

        answer = format_ticket_result(
            tool_name,
            result,
        )

        return {
            "mcp_result": result,
            "answer": answer,
            "sources": [],
            "evidence_found": True,
            "status": "answered",
            "escalation_reason": None,
            "provider": None,
            "model": None,
        }

    except (MCPConnectionError, MCPToolExecutionError):
        return {
            "answer": (
                "I could not complete the ticket investigation "
                "because the ticket service is currently unavailable."
            ),
            "sources": [],
            "evidence_found": False,
            "status": "escalated",
            "escalation_reason": (
                "The MCP ticket investigation failed."
            ),
            "provider": None,
            "model": None,
        }


def escalate_request(
    state: SupportAgentState,
) -> dict[str, Any]:
    """Escalate a RAG request without usable evidence."""

    return {
        "status": "escalated",
        "escalation_reason": (
            "The knowledge base did not return usable evidence "
            "for this support request."
        ),
    }


def complete_request(
    state: SupportAgentState,
) -> dict[str, Any]:
    """Mark a RAG request with evidence as answered."""

    return {
        "status": "answered",
        "escalation_reason": None,
    }


def route_after_answer(
    state: SupportAgentState,
) -> str:
    """Route RAG results based on evidence presence."""

    if state.get("evidence_found", False):
        return "complete"

    return "escalate"