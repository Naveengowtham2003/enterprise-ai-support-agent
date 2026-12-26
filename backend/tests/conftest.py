
import pytest

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.main import app
from backend.app.db.database import Base
from backend.app.db.dependencies import get_db
from backend.app.models.ticket import Ticket  # noqa: F401
from backend.app.models.user import User  # noqa: F401

import asyncio
import sys

if sys.platform == "win32":
    asyncio.set_event_loop_policy(
        asyncio.WindowsSelectorEventLoopPolicy()
    )
@pytest.fixture
def test_engine():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(
        bind=engine,
        tables=[
            User.__table__,
            Ticket.__table__,
        ],
    )

    yield engine

    Base.metadata.drop_all(
            bind=engine,
            tables=[
                User.__table__,
                Ticket.__table__,
            ],
        )
    engine.dispose()


@pytest.fixture
def db(test_engine):
    TestingSessionLocal = sessionmaker(
        bind=test_engine,
        autoflush=False,
        autocommit=False,
    )

    session = TestingSessionLocal()

    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def client(test_engine):
    TestingSessionLocal = sessionmaker(
        bind=test_engine,
        autoflush=False,
        autocommit=False,
    )

    def override_get_db():
        session = TestingSessionLocal()

        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(
        app,
        raise_server_exceptions=False,
    ) as test_client:
        yield test_client

    app.dependency_overrides.clear()


@pytest.fixture
def auth_headers(client):
    """Register and authenticate a customer for API tests."""

    credentials = {
        "email": "testcustomer@example.com",
        "password": "TestPassword123!",
        "full_name": "Test Customer",
    }

    register_response = client.post(
        "/api/v1/auth/register",
        json=credentials,
    )

    assert register_response.status_code == 201, (
        f"Test user registration failed: {register_response.text}"
    )

    login_response = client.post(
        "/api/v1/auth/login",
        json={
            "email": credentials["email"],
            "password": credentials["password"],
        },
    )

    assert login_response.status_code == 200, (
        f"Test user login failed: {login_response.text}"
    )

    token = login_response.json()["access_token"]

    return {
        "Authorization": f"Bearer {token}"
    }
