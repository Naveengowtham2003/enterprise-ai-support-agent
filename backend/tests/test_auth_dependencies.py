
from datetime import timedelta

import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials

from backend.app.core.dependencies import get_current_user
from backend.app.schemas.user import UserCreate
from backend.app.services.user_service import register_user
from backend.app.services.token_service import create_access_token


def create_test_user(db, email="auth@example.com"):
    return register_user(
        db,
        UserCreate(
            email=email,
            password="StrongPassword123!",
            full_name="Authentication Test",
        ),
    )


def create_credentials(token):
    return HTTPAuthorizationCredentials(
        scheme="Bearer",
        credentials=token,
    )


def test_get_current_user_success(db):
    user = create_test_user(db)
    token = create_access_token(subject=str(user.id))

    authenticated_user = get_current_user(
        credentials=create_credentials(token),
        db=db,
    )

    assert authenticated_user.id == user.id
    assert authenticated_user.email == user.email


def test_get_current_user_missing_token(db):
    with pytest.raises(HTTPException) as exc_info:
        get_current_user(credentials=None, db=db)

    assert exc_info.value.status_code == 401


def test_get_current_user_invalid_token(db):
    with pytest.raises(HTTPException) as exc_info:
        get_current_user(
            credentials=create_credentials("invalid.token.value"),
            db=db,
        )

    assert exc_info.value.status_code == 401


def test_get_current_user_expired_token(db):
    user = create_test_user(db)
    token = create_access_token(
        subject=str(user.id),
        expires_delta=timedelta(seconds=-1),
    )

    with pytest.raises(HTTPException) as exc_info:
        get_current_user(
            credentials=create_credentials(token),
            db=db,
        )

    assert exc_info.value.status_code == 401


def test_get_current_user_nonexistent_user(db):
    token = create_access_token(subject="999999")

    with pytest.raises(HTTPException) as exc_info:
        get_current_user(
            credentials=create_credentials(token),
            db=db,
        )

    assert exc_info.value.status_code == 401


def test_get_current_user_inactive_account(db):
    user = create_test_user(db)
    user.is_active = False
    db.commit()

    token = create_access_token(subject=str(user.id))

    with pytest.raises(HTTPException) as exc_info:
        get_current_user(
            credentials=create_credentials(token),
            db=db,
        )

    assert exc_info.value.status_code == 401

