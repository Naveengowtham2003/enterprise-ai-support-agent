
import pytest
from pydantic import ValidationError

from backend.app.schemas.ticket import TicketCreate, TicketPriority


def test_valid_ticket():
    ticket = TicketCreate(
        title="VPN connection failure",
        description="Unable to connect to the company VPN.",
        priority="high",
        email="user@example.com",
    )

    assert ticket.title == "VPN connection failure"
    assert ticket.priority == TicketPriority.HIGH


def test_default_priority():
    ticket = TicketCreate(
        title="VPN connection failure",
        description="Unable to connect to the company VPN.",
        email="user@example.com",
    )

    assert ticket.priority == TicketPriority.MEDIUM


def test_invalid_priority():
    with pytest.raises(ValidationError):
        TicketCreate(
            title="VPN connection failure",
            description="Unable to connect to the company VPN.",
            priority="urgent123",
            email="user@example.com",
        )


def test_invalid_email():
    with pytest.raises(ValidationError):
        TicketCreate(
            title="VPN connection failure",
            description="Unable to connect to the company VPN.",
            email="invalid-email",
        )
