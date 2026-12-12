
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.exceptions import UserAlreadyExistsError
from backend.app.core.security import verify_password
from backend.app.models.user import User, UserRole
from backend.app.schemas.user import UserCreate
from backend.app.services.user_service import register_user
from backend.app.services.user_service import authenticate_user
from backend.app.models.user import User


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


def test_register_user_success(db: Session):
    user_data = UserCreate(
        email="customer@example.com",
        password="StrongPassword@2026",
        full_name="Test Customer",
    )

    user = register_user(db, user_data)

    assert user.id is not None
    assert user.email == "customer@example.com"
    assert user.full_name == "Test Customer"
    assert user.is_active is True


def test_register_user_hashes_password(db: Session):
    password = "StrongPassword@2026"

    user_data = UserCreate(
        email="hash@example.com",
        password=password,
    )

    user = register_user(db, user_data)

    assert user.password_hash != password
    assert verify_password(password, user.password_hash)


def test_new_user_receives_customer_role(db: Session):
    user_data = UserCreate(
        email="role@example.com",
        password="StrongPassword@2026",
    )

    user = register_user(db, user_data)

    assert user.role == UserRole.CUSTOMER.value


def test_duplicate_email_is_rejected(db: Session):
    user_data = UserCreate(
        email="duplicate@example.com",
        password="StrongPassword@2026",
    )

    register_user(db, user_data)

    with pytest.raises(UserAlreadyExistsError):
        register_user(db, user_data)

    statement = select(User).where(
        User.email == "duplicate@example.com"
    )

    users = db.scalars(statement).all()

    assert len(users) == 1

def test_authenticate_user_success(db):
    user_data = UserCreate(
        email="login@example.com",
        password="StrongPassword123!",
        full_name="Login User",
    )
    registered_user = register_user(db, user_data)

    authenticated_user = authenticate_user(
        db,
        "login@example.com",
        "StrongPassword123!",
    )

    assert authenticated_user is not None
    assert authenticated_user.id == registered_user.id


def test_authenticate_user_incorrect_password(db):
    user_data = UserCreate(
        email="wrongpassword@example.com",
        password="StrongPassword123!",
    )
    register_user(db, user_data)

    result = authenticate_user(
        db,
        "wrongpassword@example.com",
        "WrongPassword123!",
    )

    assert result is None


def test_authenticate_user_nonexistent_email(db):
    result = authenticate_user(
        db,
        "unknown@example.com",
        "StrongPassword123!",
    )

    assert result is None


def test_authenticate_user_inactive_account(db):
    user_data = UserCreate(
        email="inactive@example.com",
        password="StrongPassword123!",
    )
    user = register_user(db, user_data)

    user.is_active = False
    db.commit()

    result = authenticate_user(
        db,
        "inactive@example.com",
        "StrongPassword123!",
    )

    assert result is None