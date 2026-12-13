
import pandas as pd
import pytest

from ml.src.build_curated_training_dataset import (
    validate_approved_records,
    build_training_dataset,
)



@pytest.fixture
def reconciled_df():
    return pd.DataFrame({
        "source_row_id": [101, 102, 103],
        "text": [
            "VPN connection failure",
            "Application crash",
            "Security alert detected",
        ],
        "queue": [
            "Technical Support",
            "Product Support",
            "Technical Support",
        ],
        "priority": ["high", "medium", "high"],
        "type": ["Incident", "Problem", "Incident"],
        "language": ["en", "en", "en"],
        "approval_status": ["approved", "pending", "approved"],
        "approved_label": [
            "IT Support",
            "",
            "Technical Support",
        ],
        "label_provenance": [
            "human_approved",
            "awaiting_human_review",
            "human_approved",
        ],
        "audit_label_status": [
            "incorrect",
            "correct",
            "correct",
        ],
    })

def test_only_approved_records_are_selected(reconciled_df):
    result = validate_approved_records(reconciled_df)

    assert len(result) == 2
    assert result["source_row_id"].tolist() == [101, 103]


def test_missing_approved_label_is_rejected(reconciled_df):
    reconciled_df.loc[0, "approved_label"] = None

    with pytest.raises(ValueError, match="missing approved labels"):
        validate_approved_records(reconciled_df)


def test_invalid_approved_label_is_rejected(reconciled_df):
    reconciled_df.loc[0, "approved_label"] = "Human Resources"

    with pytest.raises(ValueError, match="Invalid approved queue labels"):
        validate_approved_records(reconciled_df)


def test_unapproved_provenance_is_rejected(reconciled_df):
    reconciled_df.loc[0, "label_provenance"] = "original_unreviewed"

    with pytest.raises(ValueError, match="human_approved provenance"):
        validate_approved_records(reconciled_df)


def test_approved_label_replaces_original_queue(reconciled_df):
    result = build_training_dataset(reconciled_df)

    first_record = result.iloc[0]

    assert first_record["original_label"] == "Technical Support"
    assert first_record["queue"] == "IT Support"
    assert first_record["label_provenance"] == "human_approved"


def test_training_dataset_excludes_pending_records(reconciled_df):
    result = build_training_dataset(reconciled_df)

    assert 102 not in result["source_row_id"].tolist()


def test_training_dataset_rejects_duplicate_ids(reconciled_df):
    duplicate = reconciled_df.iloc[[0]].copy()
    duplicate["source_row_id"] = 103

    reconciled_df = pd.concat(
        [reconciled_df, duplicate],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="Duplicate source IDs"):
        build_training_dataset(reconciled_df)


def test_no_approved_records_raises_error(reconciled_df):
    reconciled_df["approval_status"] = "pending"

    with pytest.raises(
        ValueError,
        match="No human-approved records available",
    ):
        build_training_dataset(reconciled_df)


def test_build_training_dataset_does_not_modify_source(reconciled_df):
    original_df = reconciled_df.copy(deep=True)

    build_training_dataset(reconciled_df)

    pd.testing.assert_frame_equal(
        reconciled_df,
        original_df,
    )

def test_training_dataset_contains_only_permitted_columns(reconciled_df):
    result = build_training_dataset(reconciled_df)

    expected_columns = [
        "source_row_id",
        "text",
        "queue",
        "priority",
        "type",
        "language",
        "original_label",
        "label_provenance",
    ]

    assert result.columns.tolist() == expected_columns

    forbidden_columns = {
        "approved_label",
        "approval_status",
        "approval_notes",
        "review_reason",
        "audit_label_status",
    }

    assert forbidden_columns.isdisjoint(result.columns)

def test_ambiguous_record_cannot_be_approved(reconciled_df):
    reconciled_df.loc[0, "audit_label_status"] = "ambiguous"

    with pytest.raises(
        ValueError,
        match="correct or incorrect audit status",
    ):
        validate_approved_records(reconciled_df)


def test_insufficient_information_cannot_be_approved(reconciled_df):
    reconciled_df.loc[0, "audit_label_status"] = (
        "insufficient_information"
    )

    with pytest.raises(
        ValueError,
        match="correct or incorrect audit status",
    ):
        validate_approved_records(reconciled_df)
