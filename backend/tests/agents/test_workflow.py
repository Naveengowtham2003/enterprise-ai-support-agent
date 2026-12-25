import pytest

from backend.app.agents import nodes
from backend.app.agents.workflow import build_support_agent


@pytest.mark.anyio
async def test_agent_routes_to_answer_when_evidence_exists(
    monkeypatch,
):
    async def fake_generate_grounded_answer(**kwargs):
        return {
            "answer": "Restart the approved VPN client. [S1]",
            "sources": [
                {
                    "source_id": "S1",
                    "filename": "vpn_troubleshooting.md",
                }
            ],
            "evidence_found": True,
            "provider": "TestProvider",
            "model": "test-model",
        }

    monkeypatch.setattr(
        nodes,
        "generate_grounded_answer",
        fake_generate_grounded_answer,
    )

    agent = build_support_agent()

    result = await agent.ainvoke(
        {
            "question": "How do I troubleshoot my VPN?",
            "top_k": 5,
            "db": object(),
            "llm": object(),
        }
    )

    assert result["request_category"] == "network"
    assert result["status"] == "answered"
    assert result["evidence_found"] is True
    assert "[S1]" in result["answer"]
    assert result["escalation_reason"] is None


@pytest.mark.anyio
async def test_agent_routes_to_escalation_without_evidence(
    monkeypatch,
):
    async def fake_generate_grounded_answer(**kwargs):
        return {
            "answer": (
                "I could not find relevant information "
                "in the available knowledge base."
            ),
            "sources": [],
            "evidence_found": False,
            "provider": None,
            "model": None,
        }

    monkeypatch.setattr(
        nodes,
        "generate_grounded_answer",
        fake_generate_grounded_answer,
    )

    agent = build_support_agent()

    result = await agent.ainvoke(
        {
            "question": "How do I configure an undocumented system?",
            "top_k": 5,
            "db": object(),
            "llm": object(),
        }
    )

    assert result["status"] == "escalated"
    assert result["evidence_found"] is False
    assert result["sources"] == []
    assert result["escalation_reason"] is not None


def test_agent_classifies_support_request():
    result = nodes.classify_request(
        {
            "question": "I cannot log in to my account.",
        }
    )

    assert result["request_category"] == "account_access"


def test_agent_classifies_general_request():
    result = nodes.classify_request(
        {
            "question": "I need help with something unusual.",
        }
    )

    assert result["request_category"] == "general"