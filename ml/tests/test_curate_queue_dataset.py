import pandas as pd
import pytest

from ml.src.curate_queue_dataset import (
    APPROVAL_COLUMNS,
    VALID_QUEUES,
    build_curated_dataset,
    create_approval_template,
)


def sample_audit():
    return pd.DataFrame([
        {
            "source_row_id": 10,
            "target": "queue",
            "text": "A software application crashes after an update.",
            "actual_label": "Product Support",
            "reviewed_label": "Technical Support",
            "label_status": "incorrect",
            "reason": "A reproducible software crash needs technical troubleshooting.",
        },
        {
            "source_row_id": 11,
            "target": "queue",
            "text": "Please explain how to configure the product.",
            "actual_label": "Product Support",
            "reviewed_label": "Product Support",
            "label_status": "correct",
            "reason": "The requester asks for usage guidance.",
        },
        {
            "source_row_id": 12,
            "target": "queue",
            "text": "The issue scope is unclear.",
            "actual_label": "Technical Support",
            "reviewed_label": "",
            "label_status": "ambiguous",
            "reason": "More information is required.",
        },
    ])


def test_template_keeps_all_rows_pending_and_labels_unapproved(tmp_path):
    output = tmp_path / "approval.csv"
    path = create_approval_template(sample_audit(), output)
    result = pd.read_csv(path, keep_default_na=False)

    assert len(result) == 3
    assert set(result["approval_status"]) == {"pending"}
    assert result["approved_label"].eq("").all()
    assert set(result.columns) == set(APPROVAL_COLUMNS)


def test_curated_dataset_contains_only_explicitly_approved_rows(tmp_path):
    approval = sample_audit().rename(columns={
        "actual_label": "original_label",
        "reviewed_label": "proposed_label",
    })
    approval["approved_label"] = ["Technical Support", "Product Support", ""]
    approval["approval_status"] = ["approved", "approved", "pending"]
    approval["approval_notes"] = ""
    approval = approval[APPROVAL_COLUMNS]
    input_path = tmp_path / "approval.csv"
    output_path = tmp_path / "curated.csv"
    approval.to_csv(input_path, index=False)

    curated, summary = build_curated_dataset(input_path, output_path)

    assert len(curated) == 2
    assert set(curated["queue"]) == {"Technical Support", "Product Support"}
    assert summary["approved_rows"] == 2
    assert summary["pending_rows"] == 1
    assert output_path.exists()


def test_approved_record_requires_approved_label(tmp_path):
    approval = sample_audit().rename(columns={
        "actual_label": "original_label",
        "reviewed_label": "proposed_label",
    })
    approval["approved_label"] = ["", "", ""]
    approval["approval_status"] = ["approved", "pending", "pending"]
    approval["approval_notes"] = ""
    approval = approval[APPROVAL_COLUMNS]
    path = tmp_path / "approval.csv"
    approval.to_csv(path, index=False)

    with pytest.raises(ValueError, match="verified approved_label"):
        build_curated_dataset(path, tmp_path / "out.csv")


def test_insufficient_information_cannot_be_approved(tmp_path):
    approval = sample_audit().rename(columns={
        "actual_label": "original_label",
        "reviewed_label": "proposed_label",
    })
    approval.loc[0, "label_status"] = "insufficient_information"
    approval["approved_label"] = ["Technical Support", "", ""]
    approval["approval_status"] = ["approved", "pending", "pending"]
    approval["approval_notes"] = ""
    approval = approval[APPROVAL_COLUMNS]
    path = tmp_path / "approval.csv"
    approval.to_csv(path, index=False)

    with pytest.raises(ValueError, match="Insufficient-information"):
        build_curated_dataset(path, tmp_path / "out.csv")


def test_invalid_queue_is_rejected(tmp_path):
    approval = sample_audit().rename(columns={
        "actual_label": "original_label",
        "reviewed_label": "proposed_label",
    })
    approval["approved_label"] = ["Security Operations", "", ""]
    approval["approval_status"] = ["approved", "pending", "pending"]
    approval["approval_notes"] = ""
    approval = approval[APPROVAL_COLUMNS]
    path = tmp_path / "approval.csv"
    approval.to_csv(path, index=False)

    with pytest.raises(ValueError, match="Invalid approved_label"):
        build_curated_dataset(path, tmp_path / "out.csv")
