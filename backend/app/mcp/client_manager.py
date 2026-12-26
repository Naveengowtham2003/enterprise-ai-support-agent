import sys
from pathlib import Path
from typing import Any

from mcp import Client, StdioServerParameters


PROJECT_ROOT = Path(__file__).resolve().parents[3]


class MCPConnectionError(RuntimeError):
    """Raised when the MCP server cannot be reached or initialized."""


class MCPToolExecutionError(RuntimeError):
    """Raised when an MCP tool cannot be executed safely."""


class MCPClientManager:
    """
    Manages short-lived MCP client connections.

    Each operation owns its client context from entry to exit.
    This ensures AnyIO resources are closed in the same task
    that created them.
    """

    ALLOWED_TOOLS = frozenset(
        {
            "get_ticket",
            "search_tickets",
            "get_ticket_status",
        }
    )

    def _server_parameters(self) -> StdioServerParameters:
        return StdioServerParameters(
            command=sys.executable,
            args=["-m", "backend.app.mcp.run_server"],
            cwd=PROJECT_ROOT,
        )

    async def list_tools(self) -> list[str]:
        """Discover and return the permitted tools exposed by the server."""

        try:
            async with Client(self._server_parameters()) as client:
                result = await client.list_tools()

                discovered_tools = {
                    tool.name for tool in result.tools
                }

                available_tools = (
                    discovered_tools & self.ALLOWED_TOOLS
                )

                if not available_tools:
                    raise MCPConnectionError(
                        "The MCP server exposed no permitted tools."
                    )

                return sorted(available_tools)

        except MCPConnectionError:
            raise
        except Exception as exc:
            raise MCPConnectionError(
                "Unable to initialize the ticket MCP server."
            ) from exc

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        """Execute an allowlisted tool using a task-local MCP connection."""

        if tool_name not in self.ALLOWED_TOOLS:
            raise MCPToolExecutionError(
                f"Tool '{tool_name}' is not permitted."
            )

        if not isinstance(arguments, dict):
            raise MCPToolExecutionError(
                "Tool arguments must be provided as a dictionary."
            )

        try:
            async with Client(self._server_parameters()) as client:
                # Verify that the requested tool is actually exposed
                # by this MCP server before attempting execution.
                tool_result = await client.list_tools()

                discovered_tools = {
                    tool.name for tool in tool_result.tools
                }

                if tool_name not in discovered_tools:
                    raise MCPToolExecutionError(
                        f"Tool '{tool_name}' is not available on the MCP server."
                    )

                result = await client.call_tool(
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
                        f"MCP tool '{tool_name}' returned an invalid response."
                    )

                return structured_content

        except (MCPConnectionError, MCPToolExecutionError):
            raise
        except Exception as exc:
            raise MCPToolExecutionError(
                f"Unable to execute MCP tool '{tool_name}'."
            ) from exc

    async def close(self) -> None:
        """
        Compatibility hook for FastAPI lifespan cleanup.

        No persistent client resources are retained by this manager.
        Every operation closes its own client before returning.
        """
        return None