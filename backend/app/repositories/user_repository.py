
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.models.user import User


def get_user_by_email(
    db: Session,
    email: str,
) -> User | None:
    """Find a user by email address."""

    statement = select(User).where(
        User.email == email
    )

    return db.scalar(statement)


def add_user(
    db: Session,
    user: User,
) -> User:
    """Add a user to the current database transaction."""

    db.add(user)

    return user

def get_user_by_id(db: Session, user_id: int) -> User | None:
    return db.get(User, user_id)
