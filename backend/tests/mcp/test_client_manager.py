
import pytest

from backend.app.mcp.client_manager import (
    MCPClientManager,
    MCPToolExecutionError,
)


@pytest.mark.anyio
async def test_manager_discovers_permitted_tools():
    manager = MCPClientManager()

    try:
        tools = await manager.list_tools()

        assert tools == [
            "get_ticket",
            "get_ticket_status",
            "search_tickets",
        ]
    finally:
        await manager.close()


@pytest.mark.anyio
async def test_manager_executes_get_ticket():
    manager = MCPClientManager()

    try:
        result = await manager.call_tool(
            "get_ticket",
            {"ticket_id": "INC-1001"},
        )

        assert result["success"] is True
        assert result["ticket"]["ticket_id"] == "INC-1001"
    finally:
        await manager.close()


@pytest.mark.anyio
async def test_manager_executes_ticket_search():
    manager = MCPClientManager()

    try:
        result = await manager.call_tool(
            "search_tickets",
            {"query": "VPN"},
        )

        assert result["success"] is True
        assert result["total"] == 1
    finally:
        await manager.close()


@pytest.mark.anyio
async def test_manager_rejects_unapproved_tool():
    manager = MCPClientManager()

    try:
        with pytest.raises(MCPToolExecutionError):
            await manager.call_tool(
                "delete_ticket",
                {"ticket_id": "INC-1001"},
            )
    finally:
        await manager.close()


@pytest.mark.anyio
async def test_manager_can_close_without_an_open_connection():
    manager = MCPClientManager()

    await manager.close()


@pytest.mark.anyio
async def test_manager_can_close_after_tool_execution():
    manager = MCPClientManager()

    result = await manager.call_tool(
        "get_ticket",
        {"ticket_id": "INC-1001"},
    )

    assert result["success"] is True

    await manager.close()
