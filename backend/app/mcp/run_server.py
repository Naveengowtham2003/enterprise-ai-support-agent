
"""
Entry point for running the enterprise ticket MCP server.

The server communicates over stdio when launched as a subprocess.
"""

from backend.app.mcp.server import mcp_server


def main() -> None:
    """Start the MCP server using stdio transport."""
    mcp_server.run(transport="stdio")


if __name__ == "__main__":
    main()
