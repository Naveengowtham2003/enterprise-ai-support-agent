
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.core.exceptions import UserAlreadyExistsError
from backend.app.db.transactions import commit_or_rollback
from backend.app.models.user import User, UserRole
from backend.app.repositories.user_repository import (
    add_user,
    get_user_by_email,
)
from backend.app.schemas.user import UserCreate
from backend.app.core.security import hash_password, verify_password

def register_user(
    db: Session,
    user_data: UserCreate,
) -> User:
    """Register a new customer account."""

    # 1. Check whether the email is already registered.
    existing_user = get_user_by_email(
        db,
        str(user_data.email),
    )

    if existing_user is not None:
        raise UserAlreadyExistsError()

    # 2. Hash the password before storing it.
    hashed_password = hash_password(user_data.password)

    # 3. Create the user.
    new_user = User(
        email=str(user_data.email),
        password_hash=hashed_password,
        full_name=user_data.full_name,
        role=UserRole.CUSTOMER.value,
    )

    # 4. Add the user to the database session.
    add_user(db, new_user)

       # 5. Commit the transaction.
    try:
        commit_or_rollback(db)

    except IntegrityError:
        db.rollback()

        existing_user = get_user_by_email(
            db,
            str(user_data.email),
        )

        if existing_user is not None:
            raise UserAlreadyExistsError()

        raise

    # 6. Refresh to retrieve database-generated fields.
    db.refresh(new_user)

    return new_user

def authenticate_user(db: Session, email: str, password: str) -> User | None:
    user = get_user_by_email(db, email)

    if user is None:
        return None

    if not verify_password(password, user.password_hash):
        return None

    if not user.is_active:
        return None

    return user
