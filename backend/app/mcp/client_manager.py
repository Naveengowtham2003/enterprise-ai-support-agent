
from typing import Any

from mcp import Client

from backend.app.core.config import settings


class MCPConnectionError(RuntimeError):
    """Raised when the MCP server cannot be reached or initialized."""


class MCPToolExecutionError(RuntimeError):
    """Raised when an MCP tool cannot be executed safely."""


class MCPClientManager:
    """
    Communicates with the standalone ticket MCP server over HTTP.

    Each operation owns its client context from entry to exit.
    This avoids retaining AnyIO resources across different tasks.
    """

    ALLOWED_TOOLS = frozenset(
        {
            "get_ticket",
            "search_tickets",
            "get_ticket_status",
        }
    )

    def __init__(self, server_url: str | None = None):
        self.server_url = (
            server_url or settings.MCP_SERVER_URL
        )

    async def list_tools(self) -> list[str]:
        """Discover permitted tools exposed by the MCP server."""

        try:
            async with Client(self.server_url) as client:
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
                "Unable to connect to the ticket MCP server."
            ) from exc

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        """Execute an allowlisted MCP tool over HTTP."""

        if tool_name not in self.ALLOWED_TOOLS:
            raise MCPToolExecutionError(
                f"Tool '{tool_name}' is not permitted."
            )

        if not isinstance(arguments, dict):
            raise MCPToolExecutionError(
                "Tool arguments must be provided as a dictionary."
            )

        try:
            async with Client(self.server_url) as client:

                tool_result = await client.list_tools()

                discovered_tools = {
                    tool.name for tool in tool_result.tools
                }

                if tool_name not in discovered_tools:
                    raise MCPToolExecutionError(
                        f"Tool '{tool_name}' is not available "
                        "on the MCP server."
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
                        f"MCP tool '{tool_name}' returned "
                        "an invalid response."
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
        No persistent client resources are retained.

        Every operation closes its own HTTP client context.
        """
        return None
