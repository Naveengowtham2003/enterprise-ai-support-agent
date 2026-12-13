
import pandas as pd
import pytest

from ml.src.curate_queue_dataset import (
    reconcile_audit_with_source,
)


VALID_QUEUE = "Technical Support"


@pytest.fixture
def source_df():
    return pd.DataFrame({
        "source_row_id": [101, 102, 103],
        "text": [
            "Subject: VPN issue\nDescription: Cannot connect.",
            "Subject: Software crash\nDescription: Application stopped.",
            "Subject: Printer issue\nDescription: Printer offline.",
        ],
        "queue": [
            VALID_QUEUE,
            "Product Support",
            "IT Support",
        ],
        "priority": ["high", "medium", "low"],
        "type": ["Incident", "Problem", "Request"],
        "language": ["en", "en", "en"],
    })


@pytest.fixture
def approval_df():
    return pd.DataFrame({
        "source_row_id": [101],
        "target": ["queue"],
        "text": [
            "Subject: VPN issue\nDescription: Cannot connect."
        ],
        "original_label": [VALID_QUEUE],
        "proposed_label": [VALID_QUEUE],
        "approved_label": [""],
        "label_status": ["correct"],
        "approval_status": ["pending"],
        "reason": ["The original label is appropriate."],
        "approval_notes": [""],
    })


def save_approval(df, tmp_path):
    path = tmp_path / "approval.csv"
    df.to_csv(path, index=False)
    return path


def test_reconciliation_preserves_all_source_records(
    source_df, approval_df, tmp_path
):
    path = save_approval(approval_df, tmp_path)

    result = reconcile_audit_with_source(source_df, path)

    assert len(result) == 3
    assert result["source_row_id"].is_unique
    assert result["review_status"].value_counts().to_dict() == {
        "unreviewed": 2,
        "pending": 1,
    }


def test_reconciliation_rejects_unknown_source_id(
    source_df, approval_df, tmp_path
):
    approval_df.loc[0, "source_row_id"] = 999

    path = save_approval(approval_df, tmp_path)

    with pytest.raises(ValueError, match="unknown source IDs"):
        reconcile_audit_with_source(source_df, path)


def test_reconciliation_rejects_duplicate_audit_ids(
    source_df, approval_df, tmp_path
):
    approval_df = pd.concat(
        [approval_df, approval_df],
        ignore_index=True,
    )

    path = save_approval(approval_df, tmp_path)

    with pytest.raises(ValueError, match="Duplicate IDs"):
        reconcile_audit_with_source(source_df, path)


def test_reconciliation_rejects_text_mismatch(
    source_df, approval_df, tmp_path
):
    approval_df.loc[0, "text"] = "Completely different ticket text."

    path = save_approval(approval_df, tmp_path)

    with pytest.raises(ValueError, match="Ticket text mismatch"):
        reconcile_audit_with_source(source_df, path)


def test_reconciliation_rejects_original_label_mismatch(
    source_df, approval_df, tmp_path
):
    approval_df.loc[0, "original_label"] = "IT Support"

    path = save_approval(approval_df, tmp_path)

    with pytest.raises(ValueError, match="Original queue mismatch"):
        reconcile_audit_with_source(source_df, path)


def test_reconciliation_rejects_invalid_approval_status(
    source_df, approval_df, tmp_path
):
    approval_df.loc[0, "approval_status"] = "automatically_approved"

    path = save_approval(approval_df, tmp_path)

    with pytest.raises(ValueError, match="approval_status"):
        reconcile_audit_with_source(source_df, path)


def test_reconciliation_preserves_source_text_and_labels(
    source_df, approval_df, tmp_path
):
    path = save_approval(approval_df, tmp_path)

    result = reconcile_audit_with_source(source_df, path)

    assert result["text"].tolist() == source_df["text"].tolist()
    assert result["queue"].tolist() == source_df["queue"].tolist()
