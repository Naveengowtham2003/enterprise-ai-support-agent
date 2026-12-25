
import pytest

from mcp import Client

from backend.app.mcp.server import mcp_server


@pytest.mark.anyio
async def test_mcp_server_discovers_three_tools():
    async with Client(mcp_server) as client:
        result = await client.list_tools()

    tool_names = {
        tool.name
        for tool in result.tools
    }

    assert tool_names == {
        "get_ticket",
        "search_tickets",
        "get_ticket_status",
    }


@pytest.mark.anyio
async def test_get_ticket_returns_existing_ticket():
    async with Client(mcp_server) as client:
        result = await client.call_tool(
            "get_ticket",
            {"ticket_id": "INC-1001"},
        )

    assert result.structured_content["success"] is True

    ticket = result.structured_content["ticket"]

    assert ticket["ticket_id"] == "INC-1001"
    assert ticket["status"] == "open"


@pytest.mark.anyio
async def test_get_ticket_handles_missing_ticket():
    async with Client(mcp_server) as client:
        result = await client.call_tool(
            "get_ticket",
            {"ticket_id": "INC-9999"},
        )

    assert result.structured_content["success"] is False


@pytest.mark.anyio
async def test_search_tickets_by_query():
    async with Client(mcp_server) as client:
        result = await client.call_tool(
            "search_tickets",
            {"query": "VPN"},
        )

    data = result.structured_content

    assert data["success"] is True
    assert data["total"] == 1
    assert data["tickets"][0]["ticket_id"] == "INC-1001"


@pytest.mark.anyio
async def test_search_tickets_by_status():
    async with Client(mcp_server) as client:
        result = await client.call_tool(
            "search_tickets",
            {
                "query": "user",
                "status": "resolved",
            },
        )

    data = result.structured_content

    assert data["success"] is True

    assert all(
        ticket["status"] == "resolved"
        for ticket in data["tickets"]
    )


@pytest.mark.anyio
async def test_search_tickets_rejects_empty_query():
    async with Client(mcp_server) as client:
        result = await client.call_tool(
            "search_tickets",
            {"query": "   "},
        )

    assert result.structured_content["success"] is False


@pytest.mark.anyio
async def test_get_ticket_status():
    async with Client(mcp_server) as client:
        result = await client.call_tool(
            "get_ticket_status",
            {"ticket_id": "INC-1002"},
        )

    data = result.structured_content

    assert data["success"] is True
    assert data["status"] == "in_progress"
