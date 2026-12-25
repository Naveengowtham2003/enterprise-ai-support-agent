
import asyncio
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from mcp import Client, StdioServerParameters


PROJECT_ROOT = Path(__file__).resolve().parents[3]


class MCPConnectionError(RuntimeError):
    """Raised when the MCP server connection cannot be established."""


class MCPToolExecutionError(RuntimeError):
    """Raised when an MCP tool fails or returns an invalid result."""


class MCPClientManager:
    """
    Manages a persistent connection to the enterprise ticket MCP server.

    Connections are established lazily and closed explicitly
    during application shutdown.
    """

    ALLOWED_TOOLS = frozenset(
        {
            "get_ticket",
            "search_tickets",
            "get_ticket_status",
        }
    )

    def __init__(self) -> None:
        self._client: Any | None = None
        self._exit_stack: AsyncExitStack | None = None
        self._connection_lock = asyncio.Lock()
        self._available_tools: set[str] = set()

    def _server_parameters(self) -> StdioServerParameters:
        return StdioServerParameters(
            command=sys.executable,
            args=[
                "-m",
                "backend.app.mcp.run_server",
            ],
            cwd=PROJECT_ROOT,
        )

    async def connect(self) -> None:
        """Start the MCP subprocess and discover its tools."""

        if self._client is not None:
            return

        async with self._connection_lock:
            if self._client is not None:
                return

            exit_stack = AsyncExitStack()

            try:
                client = await exit_stack.enter_async_context(
                    Client(self._server_parameters())
                )

                result = await client.list_tools()

                discovered_tools = {
                    tool.name
                    for tool in result.tools
                }

                available_tools = (
                    discovered_tools & self.ALLOWED_TOOLS
                )

                if not available_tools:
                    raise MCPConnectionError(
                        "The MCP server exposed no permitted tools."
                    )

                self._client = client
                self._exit_stack = exit_stack
                self._available_tools = available_tools

            except Exception as exc:
                await exit_stack.aclose()

                if isinstance(exc, MCPConnectionError):
                    raise

                raise MCPConnectionError(
                    "Unable to initialize the ticket MCP server."
                ) from exc

    async def list_tools(self) -> list[str]:
        """Return discovered and permitted tool names."""

        await self.connect()

        return sorted(self._available_tools)

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        """Execute an approved read-only MCP tool."""

        await self.connect()

        if tool_name not in self._available_tools:
            raise MCPToolExecutionError(
                f"Tool '{tool_name}' is not permitted."
            )

        if not isinstance(arguments, dict):
            raise MCPToolExecutionError(
                "Tool arguments must be a dictionary."
            )

        try:
            result = await self._client.call_tool(
                tool_name,
                arguments,
            )

            if result.is_error:
              raise MCPToolExecutionError(
                  f"MCP tool '{tool_name}' returned an error."
            )            
            structured_content = result.structured_content

            if not isinstance(structured_content, dict):
                raise MCPToolExecutionError(
                    f"MCP tool '{tool_name}' returned "
                    "an invalid structured response."
            )

            return structured_content

        except MCPToolExecutionError:
            raise

        except Exception as exc:
            raise MCPToolExecutionError(
                f"Execution of MCP tool '{tool_name}' failed."
            ) from exc

    async def close(self) -> None:
        """Close the MCP connection and terminate its subprocess."""

        async with self._connection_lock:
            if self._exit_stack is not None:
                await self._exit_stack.aclose()

            self._client = None
            self._exit_stack = None
            self._available_tools.clear()
