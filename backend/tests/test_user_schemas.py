
import pytest
from pydantic import ValidationError

from backend.app.schemas.user import UserCreate, UserResponse


def test_valid_user_registration():
    user = UserCreate(
        email="NAVEEN@example.com",
        password="StrongPassword@2026",
        full_name="Naveen Gowtham",
    )

    assert user.email == "naveen@example.com"
    assert user.password == "StrongPassword@2026"


def test_reject_short_password():
    with pytest.raises(ValidationError):
        UserCreate(
            email="user@example.com",
            password="short",
        )


def test_reject_invalid_email():
    with pytest.raises(ValidationError):
        UserCreate(
            email="invalid-email",
            password="StrongPassword@2026",
        )


def test_reject_client_supplied_role():
    with pytest.raises(ValidationError):
        UserCreate(
            email="user@example.com",
            password="StrongPassword@2026",
            role="admin",
        )


def test_user_response_does_not_expose_password_hash():
    response_fields = UserResponse.model_fields

    assert "password_hash" not in response_fields
    assert "password" not in response_fields
