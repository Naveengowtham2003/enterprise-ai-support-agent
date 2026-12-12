
from sqlalchemy import update

from backend.app.models.user import User, UserRole



import pytest


@pytest.mark.parametrize(
    "role,email",
    [
        (UserRole.SUPPORT_AGENT, "support-access@example.com"),
        (UserRole.ADMIN, "admin-access@example.com"),
    ],
)
def test_elevated_roles_can_manage_other_customers_tickets(
    client, db, auth_headers, role, email
):
    ticket = create_test_ticket(client, auth_headers)

    elevated_headers = register_user_with_role(
        client,
        db,
        email=email,
        password="ElevatedPassword123!",
        role=role,
    )

    # List tickets
    list_response = client.get(
        "/api/v1/tickets/",
        headers=elevated_headers,
    )
    assert list_response.status_code == 200
    assert any(item["id"] == ticket["id"] for item in list_response.json())

    # Read another customer's ticket
    get_response = client.get(
        f"/api/v1/tickets/{ticket['id']}",
        headers=elevated_headers,
    )
    assert get_response.status_code == 200

    # Update another customer's ticket
    update_response = client.patch(
        f"/api/v1/tickets/{ticket['id']}",
        headers=elevated_headers,
        json={"priority": "high"},
    )
    assert update_response.status_code == 200
    assert update_response.json()["priority"] == "high"

    # Delete another customer's ticket
    delete_response = client.delete(
        f"/api/v1/tickets/{ticket['id']}",
        headers=elevated_headers,
    )
    assert delete_response.status_code == 204


def register_user_with_role(client, db, email, password, role):
    """Create a public account, then assign its role for authorization tests."""
    registration = client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "password": password,
            "full_name": "Authorization Test User",
        },
    )
    assert registration.status_code == 201, registration.text

    db.execute(
        update(User)
        .where(User.email == email)
        .values(role=role.value)
    )
    db.commit()

    login = client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    assert login.status_code == 200, login.text

    return {
        "Authorization": f"Bearer {login.json()['access_token']}"
    }


def create_test_ticket(client, headers):
    response = client.post(
        "/api/v1/tickets/",
        headers=headers,
        json={
            "title": "Authorization test ticket",
            "description": "This ticket is used for access control tests.",
            "priority": "medium",
            "email": "ticket-owner@example.com",
        },
    )
    assert response.status_code == 201, response.text
    return response.json()



def test_customer_cannot_update_another_customers_ticket(
    client, db, auth_headers
):
    ticket = create_test_ticket(client, auth_headers)

    another_customer_headers = register_user_with_role(
        client,
        db,
        email="another-update-customer@example.com",
        password="AnotherPassword123!",
        role=UserRole.CUSTOMER,
    )

    response = client.patch(
        f"/api/v1/tickets/{ticket['id']}",
        headers=another_customer_headers,
        json={"priority": "high"},
    )

    assert response.status_code == 404
    assert response.status_code == 404
    print("Actual error response:", response.json())


def test_customer_cannot_delete_another_customers_ticket(
    client, db, auth_headers
):
    ticket = create_test_ticket(client, auth_headers)

    another_customer_headers = register_user_with_role(
        client,
        db,
        email="another-delete-customer@example.com",
        password="AnotherPassword123!",
        role=UserRole.CUSTOMER,
    )

    response = client.delete(
        f"/api/v1/tickets/{ticket['id']}",
        headers=another_customer_headers,
    )

    assert response.status_code == 404
    assert response.status_code == 404
    print("Actual error response:", response.json())



def test_customer_response_does_not_expose_user_id(
    client, auth_headers
):
    ticket = create_test_ticket(client, auth_headers)

    response = client.get(
        f"/api/v1/tickets/{ticket['id']}",
        headers=auth_headers,
    )

    assert response.status_code == 200
    assert "user_id" not in response.json()


def test_customer_cannot_register_with_elevated_role(client):
    response = client.post(
        "/api/v1/auth/register",
        json={
            "email": "role-escalation@example.com",
            "password": "StrongPassword123!",
            "full_name": "Role Escalation Attempt",
            "role": "admin",
        },
    )

    assert response.status_code == 422

def test_create_ticket_success(client, auth_headers):
    response = client.post(
        "/api/v1/tickets/",
        headers=auth_headers,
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


def test_create_ticket_invalid_priority(client, auth_headers):
    response = client.post(
        "/api/v1/tickets/",
        headers=auth_headers,
        json={
            "title": "VPN connection failure",
            "description": "Unable to connect to company VPN.",
            "priority": "urgent123",
            "email": "user@example.com",
        },
    )

    assert response.status_code == 422


def test_create_ticket_invalid_email(client, auth_headers):
    response = client.post(
        "/api/v1/tickets/",
        headers=auth_headers,
        json={
            "title": "VPN connection failure",
            "description": "Unable to connect to company VPN.",
            "priority": "high",
            "email": "invalid-email",
        },
    )

    assert response.status_code == 422


def test_create_ticket_missing_title(client, auth_headers):
    response = client.post(
        "/api/v1/tickets/",
        headers=auth_headers,
        json={
            "description": "Unable to connect to company VPN.",
            "priority": "high",
            "email": "user@example.com",
        },
    )

    assert response.status_code == 422


def test_get_all_tickets(client, auth_headers):
    for title, email, priority in [
        ("VPN connection failure", "user@example.com", "high"),
        ("Email access problem", "customer@example.com", "medium"),
    ]:
        response = client.post(
            "/api/v1/tickets/",
            headers=auth_headers,
            json={
                "title": title,
                "description": "This is a test support issue.",
                "priority": priority,
                "email": email,
            },
        )
        assert response.status_code == 201

    response = client.get(
        "/api/v1/tickets/",
        headers=auth_headers,
    )

    assert response.status_code == 200
    assert len(response.json()) == 2


def test_get_ticket_by_id(client, auth_headers):
    create_response = client.post(
        "/api/v1/tickets/",
        headers=auth_headers,
        json={
            "title": "VPN connection failure",
            "description": "Unable to connect to company VPN.",
            "priority": "high",
            "email": "user@example.com",
        },
    )
    assert create_response.status_code == 201, create_response.text

    ticket_id = create_response.json()["id"]

    response = client.get(
        f"/api/v1/tickets/{ticket_id}",
        headers=auth_headers,
    )

    assert response.status_code == 200
    assert response.json()["id"] == ticket_id
    assert response.json()["title"] == "VPN connection failure"


def test_get_nonexistent_ticket(client, auth_headers):
    response = client.get(
        "/api/v1/tickets/9999",
        headers=auth_headers,
    )

    assert response.status_code == 404

    error = response.json()["error"]
    assert error["code"] == "TICKET_NOT_FOUND"
    assert error["message"] == "Ticket with ID 9999 was not found."
    assert error["details"] is None


def test_get_tickets_pagination(client, auth_headers):
    for number in range(3):
        response = client.post(
            "/api/v1/tickets/",
            headers=auth_headers,
            json={
                "title": f"Support issue number {number}",
                "description": "This is a test support issue.",
                "priority": "medium",
                "email": "user@example.com",
            },
        )
        assert response.status_code == 201

    response = client.get(
        "/api/v1/tickets/",
        headers=auth_headers,
        params={"skip": 0, "limit": 2},
    )

    assert response.status_code == 200
    assert len(response.json()) == 2

    second_page = client.get(
        "/api/v1/tickets/",
        headers=auth_headers,
        params={"skip": 2, "limit": 2},
    )

    assert second_page.status_code == 200
    assert len(second_page.json()) == 1


def test_update_ticket_priority(client, auth_headers):
    create_response = client.post(
        "/api/v1/tickets/",
        headers=auth_headers,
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
        headers=auth_headers,
        json={"priority": "high"},
    )

    assert update_response.status_code == 200
    assert update_response.json()["priority"] == "high"
    assert update_response.json()["title"] == "Internet connection issue"


def test_update_ticket_not_found(client, auth_headers):
    response = client.patch(
        "/api/v1/tickets/99999",
        headers=auth_headers,
        json={"priority": "high"},
    )

    assert response.status_code == 404

    error = response.json()["error"]
    assert error["code"] == "TICKET_NOT_FOUND"
    assert error["message"] == "Ticket with ID 99999 was not found."
    assert error["details"] is None


def test_update_ticket_multiple_fields(client, auth_headers):
    create_response = client.post(
        "/api/v1/tickets/",
        headers=auth_headers,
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
        headers=auth_headers,
        json={
            "title": "Router connectivity issue",
            "priority": "high",
        },
    )

    assert update_response.status_code == 200
    assert update_response.json()["title"] == "Router connectivity issue"
    assert update_response.json()["priority"] == "high"
    assert update_response.json()["description"] == "Internet disconnects frequently."


def test_delete_nonexistent_ticket(client, auth_headers):
    response = client.delete(
        "/api/v1/tickets/99999",
        headers=auth_headers,
    )

    assert response.status_code == 404

    error = response.json()["error"]
    assert error["code"] == "TICKET_NOT_FOUND"
    assert error["message"] == "Ticket with ID 99999 was not found."
    assert error["details"] is None


def test_delete_ticket_only_once(client, auth_headers):
    create_response = client.post(
        "/api/v1/tickets/",
        headers=auth_headers,
        json={
            "title": "Application login issue",
            "description": "Unable to log in to the application.",
            "priority": "high",
            "email": "user@example.com",
        },
    )
    assert create_response.status_code == 201, create_response.text

    ticket_id = create_response.json()["id"]

    first_delete = client.delete(
        f"/api/v1/tickets/{ticket_id}",
        headers=auth_headers,
    )

    second_delete = client.delete(
        f"/api/v1/tickets/{ticket_id}",
        headers=auth_headers,
    )

    assert first_delete.status_code == 204
    assert second_delete.status_code == 404

    error = second_delete.json()["error"]
    assert error["code"] == "TICKET_NOT_FOUND"
    assert error["message"] == f"Ticket with ID {ticket_id} was not found."
    assert error["details"] is None


def test_ticket_endpoints_require_authentication(client):
    response = client.get("/api/v1/tickets/")
    assert response.status_code == 401

    response = client.post(
        "/api/v1/tickets/",
        json={
            "title": "VPN connection failure",
            "description": "Unable to connect to company VPN.",
            "priority": "high",
            "email": "user@example.com",
        },
    )
    assert response.status_code == 401


def test_customer_cannot_access_another_customers_ticket(
    client,
    auth_headers,
):
    create_response = client.post(
        "/api/v1/tickets/",
        headers=auth_headers,
        json={
            "title": "Private customer ticket",
            "description": "This ticket belongs to the first customer.",
            "priority": "high",
            "email": "first@example.com",
        },
    )
    assert create_response.status_code == 201

    ticket_id = create_response.json()["id"]

    second_customer = {
        "email": "secondcustomer@example.com",
        "password": "AnotherPassword123!",
        "full_name": "Second Customer",
    }

    register_response = client.post(
        "/api/v1/auth/register",
        json=second_customer,
    )
    assert register_response.status_code == 201

    login_response = client.post(
        "/api/v1/auth/login",
        json={
            "email": second_customer["email"],
            "password": second_customer["password"],
        },
    )
    assert login_response.status_code == 200

    second_customer_headers = {
        "Authorization": (
            f"Bearer {login_response.json()['access_token']}"
        )
    }

    response = client.get(
        f"/api/v1/tickets/{ticket_id}",
        headers=second_customer_headers,
    )

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "TICKET_NOT_FOUND"
