
from __future__ import annotations

import argparse
import os
import tempfile

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ML_ROOT = Path(__file__).resolve().parents[1]

APPROVAL_PATH = (
    ML_ROOT / "data" / "curated" / "queue_label_approval.csv"
)

VALID_QUEUES = {
    "Technical Support",
    "Product Support",
    "IT Support",
    "Service Outages and Maintenance",
}

VALID_DECISIONS = {
    "approve",
    "correct",
    "defer",
    "reject",
}

REQUIRED_COLUMNS = {
    "source_row_id",
    "text",
    "original_label",
    "proposed_label",
    "approved_label",
    "label_status",
    "approval_status",
    "reason",
    "approval_notes",
}


def load_review_file(path: Path = APPROVAL_PATH) -> pd.DataFrame:
    """Load the approval file and validate its structure."""

    if not path.exists():
        raise FileNotFoundError(f"Approval file not found: {path}")

    df = pd.read_csv(path, keep_default_na=False)

    missing = REQUIRED_COLUMNS - set(df.columns)

    if missing:
        raise ValueError(
            f"Approval file missing columns: {sorted(missing)}"
        )

    if df["source_row_id"].duplicated().any():
        raise ValueError("Duplicate source IDs detected.")

    if not df["original_label"].isin(VALID_QUEUES).all():
        raise ValueError("Invalid original queue labels detected.")

    if not df["approval_status"].isin(
        {"pending", "approved", "rejected"}
    ).all():
        raise ValueError("Invalid approval status detected.")

    # Preserve the first-pass audit decision once.
    if "initial_label_status" not in df.columns:
        df["initial_label_status"] = df["label_status"]

    # Add reviewer traceability fields.
    for column in ("reviewer", "reviewed_at"):
        if column not in df.columns:
            df[column] = ""

    return df



def record_review_decision(
    df,
    source_row_id,
    decision,
    reviewer,
    approved_label="",
    notes="",
):
    if decision not in VALID_DECISIONS:
        raise ValueError(f"Invalid decision: {decision}")

    if not reviewer.strip():
        raise ValueError("Reviewer name cannot be empty.")

    matches = df.index[
        df["source_row_id"].astype(str) == str(source_row_id)
    ].tolist()

    if len(matches) != 1:
        raise ValueError("Source ID not found or duplicated.")

    index = matches[0]

    if df.at[index, "approval_status"] != "pending":
        raise ValueError("This record is no longer pending review.")

    updated = df.copy(deep=True)

    initial_status = updated.at[index, "initial_label_status"]

    if decision == "defer":
        return updated

    if decision == "approve":
        if initial_status != "correct":
            raise ValueError(
                "Only records initially classified as correct "
                "can be approved. Ambiguous or insufficient records "
                "require further investigation."
            )

        final_label = updated.at[index, "original_label"]

    elif decision == "correct":
        if initial_status != "incorrect":
            raise ValueError(
                "Only records initially classified as incorrect "
                "can use the correction workflow."
            )

        if approved_label not in VALID_QUEUES:
            raise ValueError("A valid corrected queue is required.")

        if approved_label == updated.at[index, "original_label"]:
            raise ValueError(
                "Corrected queue must differ from the original label."
            )

        if not notes.strip():
            raise ValueError(
                "Evidence or explanation is required for corrections."
            )

        final_label = approved_label

    elif decision == "reject":
        if not notes.strip():
            raise ValueError("A rejection reason is required.")

        updated.at[index, "approval_status"] = "rejected"
        updated.at[index, "approved_label"] = ""

    if decision in {"approve", "correct"}:
        updated.at[index, "approval_status"] = "approved"
        updated.at[index, "approved_label"] = final_label

    updated.at[index, "reviewer"] = reviewer.strip()
    updated.at[index, "reviewed_at"] = datetime.now(
        timezone.utc
    ).isoformat()
    updated.at[index, "approval_notes"] = notes.strip()

    return updated


def save_review_file(
    df: pd.DataFrame,
    path: Path = APPROVAL_PATH,
) -> None:
    """Save review decisions atomically."""

    path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            df.to_csv(temp_file, index=False)

        os.replace(temp_path, path)

    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def display_record(row: pd.Series) -> None:
    """Display the ticket and its existing audit information."""

    print("\n" + "=" * 70)
    print(f"Source ID: {row['source_row_id']}")
    print(f"Original queue: {row['original_label']}")
    print(f"First-pass status: {row['initial_label_status']}")
    print(f"Proposed queue: {row['proposed_label']}")
    print(f"First-pass reason: {row['reason']}")
    print("\nTicket:")
    print(row["text"])
    print("=" * 70)




def run_review() -> None:
    """Run the interactive human-review workflow."""

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--reviewer",
        required=True,
        help="Your reviewer identifier.",
    )

    args = parser.parse_args()

    df = load_review_file()

    print(f"\nLoaded {len(df)} review records.")

    deferred_ids = set()

    while True:
        pending = df[
            (df["approval_status"] == "pending")
            & (~df["source_row_id"].astype(str).isin(deferred_ids))
        ]

        if pending.empty:
            print("\nNo reviewable pending records remain.")
            break

        print(f"\nPending records: {len(pending)}")

        print(
            "Pending source IDs:",
            ", ".join(
                pending["source_row_id"].astype(str).tolist()
            ),
        )

        source_id = input(
            "\nEnter source ID, NEXT for the first pending "
            "record, or Q to quit: "
        ).strip()

        if source_id.lower() in {"q", "quit", "exit"}:
            break

        if source_id.lower() == "next":
            source_id = str(pending.iloc[0]["source_row_id"])

        matches = pending[
            pending["source_row_id"].astype(str) == source_id
        ]

        if len(matches) != 1:
            print("Invalid or non-pending source ID.")
            continue

        row = matches.iloc[0]

        display_record(row)

        decision = input(
            "\nDecision (approve/correct/defer/reject): "
        ).strip().lower()

        if decision in {"q", "quit", "exit"}:
            print("Exiting without changing this record.")
            break

        # Handle defer separately before normal decisions.
        if decision == "defer":
            deferred_ids.add(str(source_id))
            print(
                "\nRecord deferred for this session. "
                "No approval changes saved."
            )
            continue

        if decision not in {"approve", "correct", "reject"}:
            print("Unknown decision.")
            continue

        corrected_label = ""
        notes = ""

        if decision == "correct":
            print("\nAllowed queues:")

            for queue in sorted(VALID_QUEUES):
                print(f"- {queue}")

            corrected_label = input(
                "\nEnter independently determined queue: "
            ).strip()

            notes = input(
                "Explain the correction with evidence: "
            ).strip()

        elif decision == "reject":
            notes = input(
                "Explain the rejection: "
            ).strip()

        try:
            df = record_review_decision(
                df=df,
                source_row_id=source_id,
                decision=decision,
                reviewer=args.reviewer,
                approved_label=corrected_label,
                notes=notes,
            )

            save_review_file(df)

            print(
                f"\nDecision saved for source ID {source_id}: "
                f"{decision}"
            )

        except ValueError as exc:
            print(f"\nDecision not saved: {exc}")

    print("\nReview summary:")
    print(df["approval_status"].value_counts().to_string())

    print(f"\nDeferred during this session: {len(deferred_ids)}")


if __name__ == "__main__":
    run_review()
