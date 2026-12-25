from backend.app.rag.generation.answer_service import (
    generate_grounded_answer,
)

from backend.app.agents.state import SupportAgentState


def classify_request(
    state: SupportAgentState,
) -> dict:
    """
    Classify a support request using transparent,
    deterministic keyword rules.

    This is an initial baseline, not an LLM classifier.
    """

    question = state["question"].lower()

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
        if any(keyword in question for keyword in keywords):
            category = name
            break

    return {
        "request_category": category,
    }


async def generate_answer_node(
    state: SupportAgentState,
) -> dict:
    """
    Reuse the existing grounded RAG answer service.
    """

    result = await generate_grounded_answer(
        db=state["db"],
        question=state["question"],
        llm=state["llm"],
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


def escalate_request(
    state: SupportAgentState,
) -> dict:
    """
    Mark requests without retrieved evidence for escalation.
    """

    return {
        "status": "escalated",
        "escalation_reason": (
            "The knowledge base did not return usable evidence "
            "for this support request."
        ),
    }


def complete_request(
    state: SupportAgentState,
) -> dict:
    """
    Mark a request with retrieved evidence as answered.
    """

    return {
        "status": "answered",
        "escalation_reason": None,
    }


def route_after_answer(
    state: SupportAgentState,
) -> str:
    """
    Select the next graph node based on evidence presence.
    """

    if state.get("evidence_found", False):
        return "complete"

    return "escalate"