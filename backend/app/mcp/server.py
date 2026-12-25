
from typing import Any

from mcp.server import MCPServer


# --------------------------------------------------
# MCP SERVER INITIALIZATION
# --------------------------------------------------

mcp_server = MCPServer(
    name="enterprise-ticket-server",
    instructions=(
        "Provides read-only access to enterprise support tickets. "
        "Use get_ticket to retrieve a ticket, search_tickets "
        "to find matching tickets, and get_ticket_status "
        "to retrieve a ticket's status."
    ),
)


# --------------------------------------------------
# MOCK TICKET DATA
# --------------------------------------------------

# Temporary in-memory data.
# This will later be replaced with PostgreSQL.

TICKETS: dict[str, dict[str, Any]] = {
    "INC-1001": {
        "ticket_id": "INC-1001",
        "title": "VPN connection failure",
        "description": "User cannot connect to the corporate VPN.",
        "status": "open",
        "priority": "high",
        "category": "network",
    },
    "INC-1002": {
        "ticket_id": "INC-1002",
        "title": "Email synchronization issue",
        "description": "Outlook is not synchronizing incoming emails.",
        "status": "in_progress",
        "priority": "medium",
        "category": "email",
    },
    "INC-1003": {
        "ticket_id": "INC-1003",
        "title": "Password reset request",
        "description": "User needs assistance resetting their password.",
        "status": "resolved",
        "priority": "low",
        "category": "identity",
    },
}


# --------------------------------------------------
# MCP TOOL 1: GET TICKET
# --------------------------------------------------

@mcp_server.tool()
def get_ticket(ticket_id: str) -> dict[str, Any]:
    """Retrieve a support ticket using its exact ticket ID."""

    normalized_id = ticket_id.strip().upper()

    if not normalized_id:
        return {
            "success": False,
            "error": "Ticket ID cannot be empty.",
        }

    ticket = TICKETS.get(normalized_id)

    if ticket is None:
        return {
            "success": False,
            "error": f"Ticket {normalized_id} was not found.",
        }

    return {
        "success": True,
        "ticket": ticket,
    }


# --------------------------------------------------
# MCP TOOL 2: SEARCH TICKETS
# --------------------------------------------------

@mcp_server.tool()
def search_tickets(
    query: str,
    status: str | None = None,
    limit: int = 10,
) -> dict[str, Any]:
    """Search support tickets by text and optional status."""

    normalized_query = query.strip().casefold()

    if not normalized_query:
        return {
            "success": False,
            "error": "Search query cannot be empty.",
        }

    if not 1 <= limit <= 50:
        return {
            "success": False,
            "error": "Limit must be between 1 and 50.",
        }

    normalized_status = (
        status.strip().casefold()
        if status
        else None
    )

    valid_statuses = {
        "open",
        "in_progress",
        "resolved",
    }

    if (
        normalized_status is not None
        and normalized_status not in valid_statuses
    ):
        return {
            "success": False,
            "error": "Invalid ticket status.",
        }

    matches = []

    for ticket in TICKETS.values():
        searchable_text = " ".join(
            [
                ticket["ticket_id"],
                ticket["title"],
                ticket["description"],
                ticket["category"],
            ]
        ).casefold()

        query_matches = normalized_query in searchable_text

        status_matches = (
            normalized_status is None
            or ticket["status"] == normalized_status
        )

        if query_matches and status_matches:
            matches.append(ticket)

    return {
        "success": True,
        "total": len(matches),
        "tickets": matches[:limit],
    }


# --------------------------------------------------
# MCP TOOL 3: GET TICKET STATUS
# --------------------------------------------------

@mcp_server.tool()
def get_ticket_status(ticket_id: str) -> dict[str, Any]:
    """Retrieve the current status of a support ticket."""

    normalized_id = ticket_id.strip().upper()

    ticket = TICKETS.get(normalized_id)

    if ticket is None:
        return {
            "success": False,
            "error": f"Ticket {normalized_id} was not found.",
        }

    return {
        "success": True,
        "ticket_id": normalized_id,
        "status": ticket["status"],
    }
