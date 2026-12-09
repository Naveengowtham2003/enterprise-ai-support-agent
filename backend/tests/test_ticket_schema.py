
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

from backend.app.schemas.ticket import TicketUpdate


def test_ticket_update_partial_data():
    ticket = TicketUpdate(priority="low")

    assert ticket.priority == TicketPriority.LOW
    assert ticket.model_dump(exclude_unset=True) == {
        "priority": TicketPriority.LOW
    }


def test_ticket_update_empty_data():
    ticket = TicketUpdate()

    assert ticket.model_dump(exclude_unset=True) == {}


def test_ticket_update_invalid_priority():
    with pytest.raises(ValidationError):
        TicketUpdate(priority="urgent")


def test_ticket_update_rejects_explicit_null():
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        TicketUpdate(priority=None)