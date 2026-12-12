
import pytest
from fastapi import HTTPException

from backend.app.core.dependencies import require_roles
from backend.app.models.user import User, UserRole


def create_user(role: UserRole) -> User:
    return User(
        email="rbac@example.com",
        password_hash="test-hash",
        role=role.value,
        is_active=True,
    )


def test_customer_can_access_customer_resource():
    user = create_user(UserRole.CUSTOMER)

    checker = require_roles(UserRole.CUSTOMER)

    result = checker(current_user=user)

    assert result is user


def test_admin_can_access_admin_resource():
    user = create_user(UserRole.ADMIN)

    checker = require_roles(UserRole.ADMIN)

    result = checker(current_user=user)

    assert result is user


def test_support_agent_can_access_shared_resource():
    user = create_user(UserRole.SUPPORT_AGENT)

    checker = require_roles(
        UserRole.ADMIN,
        UserRole.SUPPORT_AGENT,
    )

    result = checker(current_user=user)

    assert result is user


def test_customer_cannot_access_admin_resource():
    user = create_user(UserRole.CUSTOMER)

    checker = require_roles(UserRole.ADMIN)

    with pytest.raises(HTTPException) as exc_info:
        checker(current_user=user)

    assert exc_info.value.status_code == 403


def test_support_agent_cannot_access_admin_only_resource():
    user = create_user(UserRole.SUPPORT_AGENT)

    checker = require_roles(UserRole.ADMIN)

    with pytest.raises(HTTPException) as exc_info:
        checker(current_user=user)

    assert exc_info.value.status_code == 403
