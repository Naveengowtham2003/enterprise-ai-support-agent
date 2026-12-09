
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session


def commit_or_rollback(db: Session) -> None:
    """
    Commit the current transaction.

    If commit fails, attempt rollback while preserving
    the original commit exception.
    """
    try:
        db.commit()

    except SQLAlchemyError as commit_error:
        try:
            db.rollback()

        except Exception as rollback_error:
            commit_error.add_note(
                f"Rollback also failed: {rollback_error!r}"
            )

        raise

