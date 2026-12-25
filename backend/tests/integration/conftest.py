
import pytest

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from backend.app.db.database import database_url


TEST_DATABASE_NAME = "enterprise_ai_support_test"


@pytest.fixture
def pg_engine():
    """Connect only to the dedicated PostgreSQL test database."""

    test_url = database_url.set(database=TEST_DATABASE_NAME)

    engine = create_engine(
        test_url,
        pool_pre_ping=True,
    )

    try:
        with engine.connect() as connection:
            database_name = connection.scalar(
                text("SELECT current_database()")
            )

            if database_name != TEST_DATABASE_NAME:
                raise RuntimeError(
                    "Integration tests must run only against "
                    f"{TEST_DATABASE_NAME!r}; connected to "
                    f"{database_name!r}."
                )

            extension = connection.scalar(
                text(
                    "SELECT extversion "
                    "FROM pg_extension "
                    "WHERE extname = 'vector'"
                )
            )

            if extension is None:
                raise RuntimeError(
                    "pgvector extension is not installed "
                    "in the integration test database."
                )

        yield engine

    finally:
        engine.dispose()


@pytest.fixture
def pg_db(pg_engine):
    """
    Provide an isolated transaction for each integration test.

    The outer transaction is rolled back after the test,
    including when repository functions call flush().
    """

    connection = pg_engine.connect()
    transaction = connection.begin()

    TestingSessionLocal = sessionmaker(
        bind=connection,
        autoflush=False,
        expire_on_commit=False,
        join_transaction_mode="create_savepoint",
    )

    session = TestingSessionLocal()

    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()
