
import pytest
from unittest.mock import Mock

from sqlalchemy.exc import SQLAlchemyError

from backend.app.db.transactions import commit_or_rollback


def test_commit_success():
    db = Mock()

    commit_or_rollback(db)

    db.commit.assert_called_once()
    db.rollback.assert_not_called()


def test_commit_failure_triggers_rollback():
    db = Mock()
    db.commit.side_effect = SQLAlchemyError("Database commit failed")

    with pytest.raises(SQLAlchemyError):
        commit_or_rollback(db)

    db.commit.assert_called_once()
    db.rollback.assert_called_once()


def test_rollback_failure_does_not_hide_original_commit_error():
    db = Mock()
    original_error = SQLAlchemyError("Original commit failure")
    db.commit.side_effect = original_error
    db.rollback.side_effect = SQLAlchemyError("Rollback also failed")

    with pytest.raises(SQLAlchemyError) as exc_info:
        commit_or_rollback(db)

    assert exc_info.value is original_error
    db.commit.assert_called_once()
    db.rollback.assert_called_once()
