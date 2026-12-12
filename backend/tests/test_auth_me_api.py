
from datetime import timedelta

from backend.app.models.user import User
from backend.app.services.token_service import create_access_token


def register_test_user(client, email="me@example.com"):
    response = client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "password": "StrongPassword123!",
            "full_name": "API Test User",
        },
    )

    assert response.status_code == 201
    return response.json()


def login_and_get_token(client, email="me@example.com"):
    response = client.post(
        "/api/v1/auth/login",
        json={
            "email": email,
            "password": "StrongPassword123!",
        },
    )

    assert response.status_code == 200
    return response.json()["access_token"]


def test_get_me_success(client):
    registered_user = register_test_user(client)
    token = login_and_get_token(client)

    response = client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 200
    assert response.json()["id"] == registered_user["id"]
    assert response.json()["email"] == registered_user["email"]
    assert response.json()["role"] == "customer"
    assert "password_hash" not in response.json()


def test_get_me_without_token(client):
    response = client.get("/api/v1/auth/me")

    assert response.status_code == 401


def test_get_me_with_invalid_token(client):
    response = client.get(
        "/api/v1/auth/me",
        headers={"Authorization": "Bearer invalid.token.value"},
    )

    assert response.status_code == 401


def test_get_me_with_expired_token(client):
    register_test_user(client)

    token = create_access_token(
        subject="1",
        expires_delta=timedelta(seconds=-1),
    )

    response = client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 401



def test_get_me_with_inactive_user(client, db):
    # 1. Register the user.
    user_data = register_test_user(client)

    # 2. Authenticate while the account is still active.
    token = login_and_get_token(client)

    # 3. Deactivate the account.
    user = db.get(User, user_data["id"])
    user.is_active = False
    db.commit()

    # 4. Attempt to access the protected endpoint.
    response = client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {token}"},
    )

    # 5. The previously issued token must no longer work.
    assert response.status_code == 401

