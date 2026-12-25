
import asyncio
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from mcp import Client, StdioServerParameters


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]


# --------------------------------------------------
# CUSTOM EXCEPTIONS
# --------------------------------------------------

class MCPConnectionError(RuntimeError):
    """Raised when the MCP server connection cannot be established."""


class MCPToolExecutionError(RuntimeError):
    """Raised when an MCP tool fails or returns an invalid result."""


# --------------------------------------------------
# MCP CLIENT MANAGER
# --------------------------------------------------

class MCPClientManager:
    """
    Manages a persistent connection to the enterprise ticket MCP server.

    Features:
    - Lazy MCP server connection.
    - Persistent stdio client connection.
    - Automatic tool discovery.
    - Read-only tool allowlist.
    - Safe connection cleanup.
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

    # --------------------------------------------------
    # SERVER CONFIGURATION
    # --------------------------------------------------

    def _server_parameters(self) -> StdioServerParameters:
        """
        Configure the local MCP server subprocess.
        """

        return StdioServerParameters(
            command=sys.executable,
            args=[
                "-m",
                "backend.app.mcp.run_server",
            ],
            cwd=PROJECT_ROOT,
        )

    # --------------------------------------------------
    # CONNECTION MANAGEMENT
    # --------------------------------------------------

    async def connect(self) -> None:
        """
        Start the MCP subprocess and discover permitted tools.

        The connection is initialized only once and reused
        for subsequent tool calls.
        """

        if self._client is not None:
            return

        async with self._connection_lock:

            # Double-check after acquiring the lock.
            if self._client is not None:
                return

            exit_stack = AsyncExitStack()

            try:
                client = await exit_stack.enter_async_context(
                    Client(
                        self._server_parameters()
                    )
                )

                # Discover tools exposed by the MCP server.
                result = await client.list_tools()

                discovered_tools = {
                    tool.name
                    for tool in result.tools
                }

                # Enforce the application-level allowlist.
                available_tools = (
                    discovered_tools & self.ALLOWED_TOOLS
                )

                if not available_tools:
                    raise MCPConnectionError(
                        "The MCP server exposed no permitted tools."
                    )

                # Store initialized resources.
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

    # --------------------------------------------------
    # TOOL DISCOVERY
    # --------------------------------------------------

    async def list_tools(self) -> list[str]:
        """
        Return discovered and permitted MCP tool names.
        """

        await self.connect()

        return sorted(
            self._available_tools
        )

    # --------------------------------------------------
    # TOOL EXECUTION
    # --------------------------------------------------

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Execute an approved read-only MCP tool.

        Only tools discovered on the server and present
        in the application allowlist can be executed.
        """

        await self.connect()

        # Validate tool permissions.
        if tool_name not in self._available_tools:
            raise MCPToolExecutionError(
                f"Tool '{tool_name}' is not permitted."
            )

        # Validate arguments.
        if not isinstance(arguments, dict):
            raise MCPToolExecutionError(
                "Tool arguments must be a dictionary."
            )

        try:

            result = await self._client.call_tool(
                tool_name,
                arguments,
            )

            # Detect MCP tool execution errors.
            if result.is_error:
                raise MCPToolExecutionError(
                    f"MCP tool '{tool_name}' returned an error."
                )

            structured_content = result.structured_content

            # Validate the structured response.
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

    # --------------------------------------------------
    # RESOURCE CLEANUP
    # --------------------------------------------------

    async def close(self) -> None:
        """
        Close the MCP client connection and terminate
        the associated subprocess.
        """

        async with self._connection_lock:

            if self._exit_stack is not None:
                await self._exit_stack.aclose()

            self._client = None
            self._exit_stack = None

            self._available_tools.clear()
