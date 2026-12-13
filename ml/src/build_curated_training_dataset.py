
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ml.src.curate_queue_dataset import (
    load_source_dataset,
    reconcile_audit_with_source,
)


# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

ML_ROOT = Path(__file__).resolve().parents[1]

APPROVAL_PATH = (
    ML_ROOT
    / "data"
    / "curated"
    / "queue_label_approval.csv"
)

OUTPUT_DIR = ML_ROOT / "data" / "curated"

OUTPUT_PATH = OUTPUT_DIR / "queue_training_dataset.csv"


VALID_QUEUES = {
    "Technical Support",
    "Product Support",
    "IT Support",
    "Service Outages and Maintenance",
}

VALID_AUDIT_STATUSES = {
    "correct",
    "incorrect",
}

TRAINING_COLUMNS = [
    "source_row_id",
    "text",
    "queue",
    "priority",
    "type",
    "language",
    "original_label",
    "label_provenance",
]


# --------------------------------------------------
# 2. Validate approved records
# --------------------------------------------------

def validate_approved_records(df: pd.DataFrame) -> pd.DataFrame:
    """
    Select explicitly approved queue labels and validate them.
    """

    required_columns = {
        "source_row_id",
        "text",
        "queue",
        "priority",
        "type",
        "language",
        "approval_status",
        "approved_label",
        "label_provenance",
        "audit_label_status",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    # Select explicitly approved records.
    approved = df.loc[
        df["approval_status"].eq("approved")
    ].copy()

    # No approved records is handled by the calling function.
    if approved.empty:
        return approved

    # Audit status must be correct or incorrect.
    if not approved["audit_label_status"].isin(
        VALID_AUDIT_STATUSES
    ).all():
        raise ValueError(
            "Approved records must have a correct or incorrect audit status."
        )

    # Approved records must have a valid target label.
    if approved["approved_label"].isna().any():
        raise ValueError(
            "Approved records contain missing approved labels."
        )

    approved["approved_label"] = (
        approved["approved_label"].astype("string").str.strip()
    )

    if approved["approved_label"].eq("").any():
        raise ValueError(
            "Approved records contain empty approved labels."
        )

    invalid_labels = (
        set(approved["approved_label"]) - VALID_QUEUES
    )

    if invalid_labels:
        raise ValueError(
            f"Invalid approved queue labels: {sorted(invalid_labels)}"
        )

    if not approved["queue"].isin(VALID_QUEUES).all():
        raise ValueError(
            "Approved records contain invalid original queue labels."
        )

    # Verify human approval provenance.
    if not approved["label_provenance"].eq(
        "human_approved"
    ).all():
        raise ValueError(
            "Approved records must have human_approved provenance."
        )

    return approved


# --------------------------------------------------
# 3. Build trusted training dataset
# --------------------------------------------------

def build_training_dataset(
    reconciled_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build a training dataset using explicitly approved labels.

    The input dataframe remains unchanged.
    """

    approved = validate_approved_records(reconciled_df)

    if approved.empty:
        raise ValueError(
            "No human-approved records available for training."
        )

    # Preserve original labels for auditability.
    approved["original_label"] = approved["queue"].copy()

    # Apply human-approved corrections.
    approved["queue"] = approved["approved_label"]

    # Validate source IDs.
    if approved["source_row_id"].isna().any():
        raise ValueError(
            "Training dataset contains missing source IDs."
        )

    if approved["source_row_id"].duplicated().any():
        raise ValueError(
            "Duplicate source IDs found in training dataset."
        )

    # Validate ticket text.
    if approved["text"].isna().any():
        raise ValueError(
            "Training dataset contains missing ticket text."
        )

    if approved["text"].astype("string").str.strip().eq("").any():
        raise ValueError(
            "Training dataset contains empty ticket text."
        )

    # Ensure final labels are valid.
    if not approved["queue"].isin(VALID_QUEUES).all():
        raise ValueError(
            "Training dataset contains invalid queue labels."
        )

    # Export only explicitly permitted columns.
    training_df = approved[TRAINING_COLUMNS].copy()

    return training_df.reset_index(drop=True)


# --------------------------------------------------
# 4. Execute curation pipeline
# --------------------------------------------------

def run_pipeline() -> pd.DataFrame:
    """Execute the complete curated dataset pipeline."""

    print("Loading source dataset...")

    source_df = load_source_dataset()

    print(f"Source records: {len(source_df)}")

    print("Reconciling human-review decisions...")

    reconciled_df = reconcile_audit_with_source(
        source_df,
        APPROVAL_PATH,
    )

    print(f"Reconciled records: {len(reconciled_df)}")

    print("Building approved training dataset...")

    training_df = build_training_dataset(reconciled_df)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    training_df.to_csv(OUTPUT_PATH, index=False)

    print("\nCURATION COMPLETED")
    print(f"Training records: {len(training_df)}")
    print(f"Output file: {OUTPUT_PATH}")

    print("\nApproved queue distribution:")
    print(
        training_df["queue"]
        .value_counts()
        .to_string()
    )

    return training_df


# --------------------------------------------------
# 5. Module entry point
# --------------------------------------------------

if __name__ == "__main__":
    run_pipeline()
