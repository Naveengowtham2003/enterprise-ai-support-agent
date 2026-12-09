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
    assert create_response.status_code == 201, create_response.text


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


def test_update_ticket_priority(client):
    # Create a ticket first
    create_response = client.post(
        "/api/v1/tickets/",
        json={
            "title": "Internet connection issue",
            "description": "Internet disconnects frequently.",
            "priority": "medium",
            "email": "user@example.com",
        },
    )
    assert create_response.status_code == 201, create_response.text


    ticket_id = create_response.json()["id"]

    # Update its priority
    update_response = client.patch(
        f"/api/v1/tickets/{ticket_id}",
        json={"priority": "high"},
    )

    assert update_response.status_code == 200
    assert update_response.json()["priority"] == "high"
    assert update_response.json()["title"] == "Internet connection issue"


def test_update_ticket_not_found(client):
    response = client.patch(
        "/api/v1/tickets/99999",
        json={"priority": "high"},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Ticket not found"


def test_update_ticket_multiple_fields(client):
    create_response = client.post(
        "/api/v1/tickets/",
        json={
            "title": "Internet connection issue",
            "description": "Internet disconnects frequently.",
            "priority": "medium",
            "email": "user@example.com",
        },
    )
    assert create_response.status_code == 201, create_response.text


    ticket_id = create_response.json()["id"]

    update_response = client.patch(
        f"/api/v1/tickets/{ticket_id}",
        json={
            "title": "Router connectivity issue",
            "priority": "high",
        },
    )

    assert update_response.status_code == 200
    assert update_response.json()["title"] == "Router connectivity issue"
    assert update_response.json()["priority"] == "high"
    assert update_response.json()["description"] == "Internet disconnects frequently."


def test_delete_ticket_success(client):
    create_response = client.post(
        "/api/v1/tickets/",
        json={
            "title": "Internet connection issue",
            "description": "Internet disconnects frequently.",
            "priority": "medium",
            "email": "user@example.com",
        },
    )

    ticket_id = create_response.json()["id"]

    delete_response = client.delete(
        f"/api/v1/tickets/{ticket_id}"
    )

    assert delete_response.status_code == 204
    assert delete_response.content == b""

    # Confirm the ticket no longer exists
    get_response = client.get(
        f"/api/v1/tickets/{ticket_id}"
    )

    assert get_response.status_code == 404


def test_delete_nonexistent_ticket(client):
    response = client.delete("/api/v1/tickets/99999")

    assert response.status_code == 404
    assert response.json()["detail"] == "Ticket not found"


def test_delete_ticket_only_once(client):
    create_response = client.post(
        "/api/v1/tickets/",
        json={
            "title": "Application login issue",
            "description": "Unable to log in to the application.",
            "priority": "high",
            "email": "user@example.com",
        },
    )

    ticket_id = create_response.json()["id"]

    first_delete = client.delete(
        f"/api/v1/tickets/{ticket_id}"
    )

    second_delete = client.delete(
        f"/api/v1/tickets/{ticket_id}"
    )

    assert first_delete.status_code == 204
    assert second_delete.status_code == 404
