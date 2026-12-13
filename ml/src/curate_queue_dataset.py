
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ML_ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = (
    ML_ROOT
    / "data"
    / "processed"
    / "model_errors"
    / "label_audit"
    / "queue_label_audit_reviewed.csv"
)

SOURCE_PATH = (
    ML_ROOT
    / "data"
    / "processed"
    / "english_it_tickets.csv"
)
CURATED_DIR = ML_ROOT / "data" / "curated"
APPROVAL_TEMPLATE_PATH = CURATED_DIR / "queue_label_approval_template.csv"
APPROVAL_PATH = CURATED_DIR / "queue_label_approval.csv"
TRAINING_PATH = CURATED_DIR / "queue_training_dataset.csv"

VALID_QUEUES = {
    "Technical Support",
    "Product Support",
    "IT Support",
    "Service Outages and Maintenance",
}
VALID_AUDIT_STATUSES = {
    "correct",
    "incorrect",
    "ambiguous",
    "insufficient_information",
}
VALID_APPROVAL_STATUSES = {"pending", "approved", "rejected"}

AUDIT_REQUIRED_COLUMNS = {
    "source_row_id", "target", "text", "actual_label",
    "reviewed_label", "label_status", "reason",
}

SOURCE_REQUIRED_COLUMNS = {
    "source_row_id",
    "text",
    "queue",
    "priority",
    "type",
    "language",
}
APPROVAL_COLUMNS = [
    "source_row_id",
    "target",
    "text",
    "original_label",
    "proposed_label",
    "approved_label",
    "label_status",
    "approval_status",
    "reason",
    "approval_notes",
]
APPROVAL_REQUIRED_COLUMNS = set(APPROVAL_COLUMNS)

def load_source_dataset(
    path: Path = SOURCE_PATH,
) -> pd.DataFrame:
    """Load and validate the original processed ticket dataset."""

    if not path.exists():
        raise FileNotFoundError(
            f"Source dataset not found: {path}"
        )

    df = pd.read_csv(path)

    # 1. Validate the dataset schema.
    missing = SOURCE_REQUIRED_COLUMNS - set(df.columns)

    if missing:
        raise ValueError(
            f"Source dataset is missing columns: {sorted(missing)}"
        )

    if df.empty:
        raise ValueError("Source dataset contains no records.")

    # 2. Validate source IDs.
    source_ids = pd.to_numeric(
        df["source_row_id"],
        errors="raise",
    )

    if source_ids.isna().any():
        raise ValueError("source_row_id contains missing values.")

    if not source_ids.mod(1).eq(0).all():
        raise ValueError("source_row_id must contain integer values.")

    if source_ids.le(0).any():
        raise ValueError("source_row_id must contain positive values.")

    df["source_row_id"] = source_ids.astype("int64")

    if df["source_row_id"].duplicated().any():
        raise ValueError("Duplicate source_row_id values detected.")

    # 3. Validate ticket text.
    if df["text"].isna().any():
        raise ValueError("Ticket text contains missing values.")

    if df["text"].astype("string").str.strip().eq("").any():
        raise ValueError("Ticket text contains empty values.")

    # 4. Validate queue labels.
    if not df["queue"].isin(VALID_QUEUES).all():
        raise ValueError("Source contains invalid queue labels.")

    # 5. Validate the expected English dataset.
    if not df["language"].eq("en").all():
        raise ValueError("Source dataset must contain English records.")

    # 6. Validate remaining required fields.
    for column in ("priority", "type", "language"):
        if df[column].isna().any():
            raise ValueError(
                f"Source column '{column}' contains missing values."
            )

    return df
def reconcile_audit_with_source(
    source_df: pd.DataFrame,
    approval_path: Path = APPROVAL_PATH,
) -> pd.DataFrame:
    """
    Match human-review records against the complete source dataset.

    This function validates and annotates records.
    It does not approve labels or generate training data.
    """

    if not approval_path.exists():
        raise FileNotFoundError(
            f"Approval file not found: {approval_path}"
        )

    review_df = pd.read_csv(
        approval_path,
        keep_default_na=False,
    )

    # 1. Validate approval-file schema.
    missing = APPROVAL_REQUIRED_COLUMNS - set(review_df.columns)

    if missing:
        raise ValueError(
            f"Approval file is missing columns: {sorted(missing)}"
        )

    if review_df.empty:
        raise ValueError("Approval file contains no records.")

    # 2. Validate source and review identifiers.
    review_ids = pd.to_numeric(
        review_df["source_row_id"],
        errors="raise",
    )

    if review_ids.isna().any():
        raise ValueError("Review source_row_id contains missing values.")

    if not review_ids.mod(1).eq(0).all():
        raise ValueError("Review source_row_id must contain integers.")

    if review_ids.le(0).any():
        raise ValueError("Review source_row_id must be positive.")

    review_df["source_row_id"] = review_ids.astype("int64")

    if review_df["source_row_id"].duplicated().any():
        raise ValueError("Duplicate IDs found in approval file.")

    source_ids = set(source_df["source_row_id"])
    review_ids = set(review_df["source_row_id"])

    unknown_ids = review_ids - source_ids

    if unknown_ids:
        raise ValueError(
            f"Approval records reference unknown source IDs: "
            f"{sorted(unknown_ids)[:10]}"
        )

    # 3. Validate review metadata.
    if not review_df["target"].eq("queue").all():
        raise ValueError("Only queue-target records are supported.")

    if not review_df["label_status"].isin(
        VALID_AUDIT_STATUSES
    ).all():
        raise ValueError("Unknown audit label_status found.")

    if not review_df["approval_status"].isin(
        VALID_APPROVAL_STATUSES
    ).all():
        raise ValueError("Unknown approval_status found.")

    # 4. Match source text and original labels.
    matched = review_df.merge(
        source_df[
            ["source_row_id", "text", "queue"]
        ],
        on="source_row_id",
        how="left",
        validate="one_to_one",
        suffixes=("_audit", "_source"),
        indicator=True,
    )

    if not matched["_merge"].eq("both").all():
        raise ValueError("Some approval records could not be matched.")

    text_mismatch = (
        matched["text_audit"] != matched["text_source"]
    )

    if text_mismatch.any():
        bad_ids = matched.loc[
            text_mismatch, "source_row_id"
        ].tolist()

        raise ValueError(
            f"Ticket text mismatch for source IDs: {bad_ids[:10]}"
        )

    label_mismatch = (
        matched["original_label"] != matched["queue"]
    )

    if label_mismatch.any():
        bad_ids = matched.loc[
            label_mismatch, "source_row_id"
        ].tolist()

        raise ValueError(
            f"Original queue mismatch for source IDs: {bad_ids[:10]}"
        )

    # 5. Prepare review metadata for the complete dataset.
    review_metadata = review_df[
        [
            "source_row_id",
            "label_status",
            "approval_status",
            "approved_label",
            "proposed_label",
            "reason",
            "approval_notes",
        ]
    ].rename(
        columns={
            "label_status": "audit_label_status",
            "reason": "review_reason",
        }
    )

    # 6. Merge without losing any source records.
    reconciled = source_df.merge(
        review_metadata,
        on="source_row_id",
        how="left",
        validate="one_to_one",
        indicator="_review_match",
    )

    # 7. Explicitly identify records without an audit decision.
    reconciled["review_status"] = reconciled[
        "approval_status"
    ].fillna("unreviewed")

    reconciled["label_provenance"] = reconciled[
        "approval_status"
    ].map(
        {
            "approved": "human_approved",
            "rejected": "human_rejected",
            "pending": "awaiting_human_review",
        }
    ).fillna("original_unreviewed")

    # 8. Verify that the full source dataset was preserved.
    if len(reconciled) != len(source_df):
        raise ValueError(
            "Reconciliation changed the source record count."
        )

    if reconciled["source_row_id"].duplicated().any():
        raise ValueError(
            "Reconciliation introduced duplicate source IDs."
        )

    return reconciled.drop(columns="_review_match")


def load_audit(path: Path = AUDIT_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Audit file not found: {path}\n"
            "Copy queue_label_audit_reviewed.csv into "
            "ml/data/processed/model_errors/."
        )
    df = pd.read_csv(path)
    missing = AUDIT_REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Audit file is missing columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("The audit file contains no records.")
    if df["source_row_id"].isna().any():
        raise ValueError("source_row_id contains missing values.")
    if df["source_row_id"].duplicated().any():
        raise ValueError("source_row_id must be unique in the audit file.")
    if not df["target"].astype("string").eq("queue").all():
        raise ValueError("This pipeline accepts queue-target audit rows only.")
    if not df["label_status"].isin(VALID_AUDIT_STATUSES).all():
        raise ValueError("The audit file contains an unknown label_status.")
    return df


def create_approval_template(
    audit_df: pd.DataFrame,
    output_path: Path = APPROVAL_TEMPLATE_PATH,
    force: bool = False,
) -> Path:
    """Create a separate human-approval file; proposed labels remain unapproved."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not force:
        raise FileExistsError(
            f"{output_path} already exists. It was not overwritten. "
            "Use --force only if you intentionally want a fresh template."
        )

    template = pd.DataFrame({
        "source_row_id": audit_df["source_row_id"],
        "target": audit_df["target"],
        "text": audit_df["text"],
        "original_label": audit_df["actual_label"],
        "proposed_label": audit_df["reviewed_label"],
        # Deliberately blank: a reviewer must verify and enter this value.
        "approved_label": pd.Series(pd.NA, index=audit_df.index, dtype="string"),
        "label_status": audit_df["label_status"],
        "approval_status": "pending",
        "reason": audit_df["reason"],
        "approval_notes": "",
    })
    template = template[APPROVAL_COLUMNS]
    template.to_csv(output_path, index=False)
    return output_path


def build_curated_dataset(
    approval_path: Path = APPROVAL_PATH,
    output_path: Path = TRAINING_PATH,
) -> tuple[pd.DataFrame, dict[str, int]]:
    if not approval_path.exists():
        raise FileNotFoundError(
            f"Approval file not found: {approval_path}\n"
            "First create the template, review it, and save it as "
            "queue_label_approval.csv."
        )

    df = pd.read_csv(approval_path, keep_default_na=False)
    missing = set(APPROVAL_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Approval file is missing columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("The approval file contains no records.")
    if df["source_row_id"].duplicated().any():
        raise ValueError("source_row_id must be unique in the approval file.")
    if not df["target"].eq("queue").all():
        raise ValueError("Only target='queue' records are accepted.")
    if not df["label_status"].isin(VALID_AUDIT_STATUSES).all():
        raise ValueError("Unknown label_status found.")
    if not df["approval_status"].isin(VALID_APPROVAL_STATUSES).all():
        raise ValueError("approval_status must be pending, approved, or rejected.")

    approved = df.loc[df["approval_status"].eq("approved")].copy()

    if approved.empty:
        raise ValueError(
            "No approved records found. Verify records, fill approved_label, "
            "and set approval_status to 'approved'."
        )
    if approved["label_status"].eq("insufficient_information").any():
        bad_ids = approved.loc[
            approved["label_status"].eq("insufficient_information"),
            "source_row_id",
        ].tolist()
        raise ValueError(
            "Insufficient-information records cannot enter training. "
            f"Review source_row_id values: {bad_ids[:10]}"
        )

    approved_labels = approved["approved_label"].astype("string").str.strip()
    invalid_labels = sorted(set(approved_labels.dropna()) - VALID_QUEUES)
    missing_labels = approved_labels.isna() | approved_labels.eq("")
    if missing_labels.any():
        ids = approved.loc[missing_labels, "source_row_id"].tolist()
        raise ValueError(
            "Every approved record needs a verified approved_label. "
            f"Missing for source_row_id: {ids[:10]}"
        )
    if invalid_labels:
        raise ValueError(f"Invalid approved_label values: {invalid_labels}")

    text_values = approved["text"].astype("string").str.strip()
    if text_values.isna().any() or text_values.eq("").any():
        raise ValueError("Approved records must have non-empty ticket text.")

    curated = pd.DataFrame({
        "source_row_id": approved["source_row_id"],
        "text": text_values,
        "queue": approved_labels,
        "original_label": approved["original_label"].astype("string"),
        "proposed_label": approved["proposed_label"].astype("string"),
        "label_status": approved["label_status"],
        "review_reason": approved["reason"],
        "approval_notes": approved["approval_notes"],
    })

    curated["source_row_id"] = pd.to_numeric(
        curated["source_row_id"], errors="raise"
    ).astype("int64")
    curated = curated.sort_values("source_row_id").reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    curated.to_csv(output_path, index=False)

    summary = {
        "audit_rows": len(df),
        "approved_rows": len(curated),
        "pending_rows": int(df["approval_status"].eq("pending").sum()),
        "rejected_rows": int(df["approval_status"].eq("rejected").sum()),
        "excluded_rows": len(df) - len(curated),
    }
    return curated, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--create-approval-template",
        action="store_true",
        help="Create a human-review template from the reviewed audit CSV.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting an existing approval template.",
    )
    args = parser.parse_args()

    audit = load_audit()
    if args.create_approval_template:
        path = create_approval_template(audit, force=args.force)
        print(f"Approval template created: {path}")
        print(f"Records requiring a decision: {len(audit)}")
        print("All approval_status values are 'pending'; no rows are training-ready.")
        return

    curated, summary = build_curated_dataset()
    print("CURATION COMPLETED")
    for key, value in summary.items():
        print(f"{key}: {value}")
    print("\nCurated queue distribution:")
    print(curated["queue"].value_counts().to_string())
    print(f"\nOutput: {TRAINING_PATH}")


if __name__ == "__main__":
    main()
