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
        },
        context={
            "db": object(),
            "llm": object(),
            "mcp_manager": None,
        },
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
        },
        context={
            "db": object(),
            "llm": object(),
            "mcp_manager": None,
        },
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

@pytest.mark.parametrize(
    ("question", "expected_tool", "expected_arguments"),
    [
        (
            "Show me ticket INC-1001",
            "get_ticket",
            {"ticket_id": "INC-1001"},
        ),
        (
            "What is the status of INC-1002?",
            "get_ticket_status",
            {"ticket_id": "INC-1002"},
        ),
        (
            "Find tickets about VPN",
            "search_tickets",
            {"query": "VPN", "limit": 10},
        ),
    ],
)
def test_ticket_requests_route_to_mcp(
    question,
    expected_tool,
    expected_arguments,
):
    result = nodes.classify_request(
        {"question": question}
    )

    assert result["next_step"] == "mcp"
    assert result["mcp_tool"] == expected_tool
    assert result["mcp_arguments"] == expected_arguments


@pytest.mark.anyio
async def test_agent_routes_ticket_request_to_mcp():
    class FakeMCPManager:
        async def call_tool(self, tool_name, arguments):
            assert tool_name == "get_ticket"
            assert arguments == {"ticket_id": "INC-1001"}

            return {
                "success": True,
                "ticket": {
                    "ticket_id": "INC-1001",
                    "title": "VPN connection failure",
                    "description": (
                        "User cannot connect to the corporate VPN."
                    ),
                    "status": "open",
                    "priority": "high",
                    "category": "network",
                },
            }

    agent = build_support_agent()

    result = await agent.ainvoke(
        {
            "question": "Show me ticket INC-1001",
        },
        context={
            "db": None,
            "llm": None,
            "mcp_manager": FakeMCPManager(),
        },
    )

    assert result["next_step"] == "mcp"
    assert result["status"] == "answered"
    assert result["evidence_found"] is True
    assert "INC-1001" in result["answer"]
    assert "VPN connection failure" in result["answer"]
    assert result["sources"] == []


@pytest.mark.anyio
async def test_agent_escalates_when_ticket_is_not_found():
    class FakeMCPManager:
        async def call_tool(self, tool_name, arguments):
            return {
                "success": False,
                "error": "Ticket INC-9999 was not found.",
            }

    agent = build_support_agent()

    result = await agent.ainvoke(
        {
            "question": "Show me ticket INC-9999",
        },
        context={
            "db": None,
            "llm": None,
            "mcp_manager": FakeMCPManager(),
        },
    )

    assert result["status"] == "escalated"
    assert result["evidence_found"] is False
    assert result["escalation_reason"] is not None
    assert "not found" in result["answer"].lower()


@pytest.mark.anyio
async def test_agent_escalates_when_mcp_service_fails():
    from backend.app.mcp.client_manager import MCPToolExecutionError

    class FakeMCPManager:
        async def call_tool(self, tool_name, arguments):
            raise MCPToolExecutionError("Simulated failure")

    agent = build_support_agent()

    result = await agent.ainvoke(
        {
            "question": "Show me ticket INC-1001",
        },
        context={
            "db": None,
            "llm": None,
            "mcp_manager": FakeMCPManager(),
        },
    )

    assert result["status"] == "escalated"
    assert result["evidence_found"] is False
    assert "service is currently unavailable" in result["answer"]