
from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)


def test_create_ticket_success():
    response = client.post(
        "/api/v1/tickets/",
        json={
            "title": "VPN connection failure",
            "description": "Unable to connect to company VPN.",
            "priority": "high",
            "email": "user@example.com",
        },
    )

    assert response.status_code == 201
    assert response.json()["title"] == "VPN connection failure"


def test_create_ticket_invalid_priority():
    response = client.post(
        "/api/v1/tickets/",
        json={
            "title": "VPN connection failure",
            "description": "Unable to connect to company VPN.",
            "priority": "urgent123",
            "email": "user@example.com",
        },
    )

    assert response.status_code == 422


def test_create_ticket_invalid_email():
    response = client.post(
        "/api/v1/tickets/",
        json={
            "title": "VPN connection failure",
            "description": "Unable to connect to company VPN.",
            "priority": "high",
            "email": "invalid-email",
        },
    )

    assert response.status_code == 422


def test_create_ticket_missing_title():
    response = client.post(
        "/api/v1/tickets/",
        json={
            "description": "Unable to connect to company VPN.",
            "priority": "high",
            "email": "user@example.com",
        },
    )

    assert response.status_code == 422
