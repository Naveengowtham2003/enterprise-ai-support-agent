def test_create_ticket_success(client):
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
    assert response.json()["id"] is not None


def test_create_ticket_invalid_priority(client):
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


def test_create_ticket_invalid_email(client):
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


def test_create_ticket_missing_title(client):
    response = client.post(
        "/api/v1/tickets/",
        json={
            "description": "Unable to connect to company VPN.",
            "priority": "high",
            "email": "user@example.com",
        },
    )

    assert response.status_code == 422


def test_get_all_tickets(client):
    client.post(
        "/api/v1/tickets/",
        json={
            "title": "VPN connection failure",
            "description": "Unable to connect to company VPN.",
            "priority": "high",
            "email": "user@example.com",
        },
    )

    client.post(
        "/api/v1/tickets/",
        json={
            "title": "Email access problem",
            "description": "Unable to access company email.",
            "priority": "medium",
            "email": "customer@example.com",
        },
    )

    response = client.get("/api/v1/tickets/")

    assert response.status_code == 200
    assert len(response.json()) == 2


def test_get_ticket_by_id(client):
    create_response = client.post(
        "/api/v1/tickets/",
        json={
            "title": "VPN connection failure",
            "description": "Unable to connect to company VPN.",
            "priority": "high",
            "email": "user@example.com",
        },
    )

    ticket_id = create_response.json()["id"]

    response = client.get(f"/api/v1/tickets/{ticket_id}")

    assert response.status_code == 200
    assert response.json()["id"] == ticket_id
    assert response.json()["title"] == "VPN connection failure"


def test_get_nonexistent_ticket(client):
    response = client.get("/api/v1/tickets/9999")

    assert response.status_code == 404
    assert response.json()["detail"] == "Ticket not found"


def test_get_tickets_pagination(client):
    for number in range(3):
        client.post(
            "/api/v1/tickets/",
            json={
                "title": f"Support issue number {number}",
                "description": "This is a test support issue.",
                "priority": "medium",
                "email": "user@example.com",
            },
        )

    response = client.get(
        "/api/v1/tickets/",
        params={"skip": 0, "limit": 2},
    )

    assert response.status_code == 200
    assert len(response.json()) == 2

    second_page = client.get(
        "/api/v1/tickets/",
        params={"skip": 2, "limit": 2},
    )

    assert second_page.status_code == 200
    assert len(second_page.json()) == 1