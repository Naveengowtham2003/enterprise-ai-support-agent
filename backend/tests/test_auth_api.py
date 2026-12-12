
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.security import verify_password
from backend.app.models.user import User
from backend.app.db.database import Base
from fastapi.testclient import TestClient


def test_register_user_success(client: TestClient, test_engine):
    payload = {
        "email": "newuser@example.com",
        "password": "SecurePassword123!",
        "full_name": "New User",
    }

    response = client.post("/api/v1/auth/register", json=payload)

    assert response.status_code == 201

    data = response.json()

    assert data["email"] == "newuser@example.com"
    assert data["full_name"] == "New User"
    assert data["role"] == "customer"
    assert data["is_active"] is True

    # Sensitive fields must never appear in the API response.
    assert "password" not in data
    assert "password_hash" not in data

    # Verify that the user was actually persisted.
    with Session(test_engine) as db:
        user = db.scalar(
            select(User).where(User.email == "newuser@example.com")
        )

        assert user is not None
        assert user.password_hash != payload["password"]
        assert verify_password(
            payload["password"],
            user.password_hash,
        )


def test_register_duplicate_email_returns_409(client: TestClient):
    payload = {
        "email": "duplicate@example.com",
        "password": "SecurePassword123!",
        "full_name": "Duplicate User",
    }

    first_response = client.post(
        "/api/v1/auth/register",
        json=payload,
    )

    second_response = client.post(
        "/api/v1/auth/register",
        json=payload,
    )

    assert first_response.status_code == 201
    assert second_response.status_code == 409

    error = second_response.json()["error"]

    assert error["code"] == "USER_ALREADY_EXISTS"
    assert error["message"] == (
        "An account with this email already exists."
    )


def test_register_invalid_email_returns_422(client: TestClient):
    payload = {
        "email": "not-an-email",
        "password": "SecurePassword123!",
        "full_name": "Invalid Email",
    }

    response = client.post("/api/v1/auth/register", json=payload)

    assert response.status_code == 422


def test_register_short_password_returns_422(client: TestClient):
    payload = {
        "email": "shortpass@example.com",
        "password": "short",
        "full_name": "Short Password",
    }

    response = client.post("/api/v1/auth/register", json=payload)

    assert response.status_code == 422


def test_register_rejects_client_supplied_role(client: TestClient):
    payload = {
        "email": "roleuser@example.com",
        "password": "SecurePassword123!",
        "full_name": "Role User",
        "role": "admin",
    }

    response = client.post("/api/v1/auth/register", json=payload)

    assert response.status_code == 422


def test_register_returns_request_id(client: TestClient):
    payload = {
        "email": "requestid@example.com",
        "password": "SecurePassword123!",
        "full_name": "Request ID User",
    }

    response = client.post("/api/v1/auth/register", json=payload)

    assert response.status_code == 201
    assert "X-Request-ID" in response.headers

def test_login_success(client):
    # First, register a user.
    registration_response = client.post(
        "/api/v1/auth/register",
        json={
            "email": "login@example.com",
            "password": "StrongPassword123!",
            "full_name": "Login User",
        },
    )
    assert registration_response.status_code == 201

    # Then log in using the same credentials.
    response = client.post(
        "/api/v1/auth/login",
        json={
            "email": "login@example.com",
            "password": "StrongPassword123!",
        },
    )

    assert response.status_code == 200

    data = response.json()
    assert "access_token" in data
    assert len(data["access_token"]) > 0
    assert data["token_type"] == "bearer"


def test_login_wrong_password(client):
    client.post(
        "/api/v1/auth/register",
        json={
            "email": "wrongpass@example.com",
            "password": "StrongPassword123!",
        },
    )

    response = client.post(
        "/api/v1/auth/login",
        json={
            "email": "wrongpass@example.com",
            "password": "WrongPassword123!",
        },
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid email or password"


def test_login_nonexistent_user(client):
    response = client.post(
        "/api/v1/auth/login",
        json={
            "email": "unknown@example.com",
            "password": "StrongPassword123!",
        },
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid email or password"


def test_login_invalid_email(client):
    response = client.post(
        "/api/v1/auth/login",
        json={
            "email": "not-an-email",
            "password": "StrongPassword123!",
        },
    )

    assert response.status_code == 422
