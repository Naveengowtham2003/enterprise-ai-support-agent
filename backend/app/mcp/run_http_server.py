"""
Standalone Streamable HTTP entry point for the enterprise ticket MCP server.
"""

from backend.app.mcp.server import mcp_server


def main() -> None:
    """Start the ticket MCP server over Streamable HTTP."""

    mcp_server.run(
        transport="streamable-http",
        host="127.0.0.1",
        port=8001,
        streamable_http_path="/mcp",
        json_response=True,
    )


if __name__ == "__main__":
    main()