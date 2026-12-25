
import sys
from pathlib import Path

import pytest

from mcp import Client, StdioServerParameters


# Project root:
# enterprise-ai-support-agent/
PROJECT_ROOT = Path(__file__).resolve().parents[3]


def create_server_parameters() -> StdioServerParameters:
    """Configure the MCP server as a separate Python process."""

    return StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "backend.app.mcp.run_server",
        ],
        cwd=PROJECT_ROOT,
    )


@pytest.mark.anyio
async def test_stdio_client_discovers_ticket_tools():
    """Verify tool discovery across a real process boundary."""

    server_parameters = create_server_parameters()

    async with Client(server_parameters) as client:
        result = await client.list_tools()

    discovered_tools = {
        tool.name
        for tool in result.tools
    }

    assert discovered_tools == {
        "get_ticket",
        "search_tickets",
        "get_ticket_status",
    }


@pytest.mark.anyio
async def test_stdio_client_calls_get_ticket():
    """Verify ticket retrieval through stdio transport."""

    server_parameters = create_server_parameters()

    async with Client(server_parameters) as client:
        result = await client.call_tool(
            "get_ticket",
            {
                "ticket_id": "INC-1001",
            },
        )

    data = result.structured_content

    assert data["success"] is True
    assert data["ticket"]["ticket_id"] == "INC-1001"
    assert data["ticket"]["title"] == "VPN connection failure"


@pytest.mark.anyio
async def test_stdio_client_calls_search_tickets():
    """Verify ticket search through stdio transport."""

    server_parameters = create_server_parameters()

    async with Client(server_parameters) as client:
        result = await client.call_tool(
            "search_tickets",
            {
                "query": "VPN",
            },
        )

    data = result.structured_content

    assert data["success"] is True
    assert data["total"] == 1
    assert data["tickets"][0]["ticket_id"] == "INC-1001"
