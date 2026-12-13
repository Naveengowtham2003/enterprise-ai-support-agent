
from pathlib import Path
import pandas as pd
from pathlib import Path
import pandas as pd


# ML project directory: enterprise-ai-support-agent/ml
ML_ROOT = Path(__file__).resolve().parents[1]

SOURCE_PATH = (
    ML_ROOT
    / "data"
    / "raw"
    / "aa_dataset-tickets-multi-lang-5-2-50-version.csv"
)

OUTPUT_PATH = (
    ML_ROOT
    / "data"
    / "processed"
    / "english_it_tickets.csv"
)

SELECTED_QUEUES = {
    "Technical Support",
    "Product Support",
    "IT Support",
    "Service Outages and Maintenance",
}

REQUIRED_COLUMNS = {
    "subject",
    "body",
    "queue",
    "priority",
    "language",
}


def normalize_text(value: object) -> str:
    """Normalize whitespace without aggressively changing ticket text."""
    if pd.isna(value):
        return ""

    return " ".join(str(value).split())


def preprocess_dataset() -> pd.DataFrame:
    if not SOURCE_PATH.exists():
        raise FileNotFoundError(f"Source dataset not found: {SOURCE_PATH}")

    df = pd.read_csv(SOURCE_PATH, low_memory=False)

    missing_columns = REQUIRED_COLUMNS - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Source dataset is missing columns: {sorted(missing_columns)}"
        )

    # Keep the original row position for traceability.
    df = df.copy()
    df.insert(0, "source_row_id", range(len(df)))

    # Select English tickets.
    df["language"] = df["language"].astype("string").str.strip().str.lower()
    df = df.loc[df["language"] == "en"].copy()

    # Select relevant support queues.
    df["queue"] = df["queue"].astype("string").str.strip()
    df = df.loc[df["queue"].isin(SELECTED_QUEUES)].copy()

    # Normalize text fields.
    df["subject"] = df["subject"].map(normalize_text)
    df["body"] = df["body"].map(normalize_text)

    # A missing subject is allowed, but body is required.
    df = df.loc[df["body"] != ""].copy()

    # Create one text feature from information available at ticket submission.
    df["text"] = (
        "Subject: " + df["subject"] + "\n"
        + "Description: " + df["body"]
    )

    # Retain only fields needed for the initial experiments.
    processed = df[
        [
            "source_row_id",
            "text",
            "queue",
            "priority",
            "type",
            "language",
        ]
    ].copy()

    # Normalize target labels.
    processed["queue"] = processed["queue"].str.strip()
    processed["priority"] = (
        processed["priority"].astype("string").str.strip().str.lower()
    )

    # Reject invalid target values rather than silently training on them.
    if processed[["text", "queue", "priority"]].isna().any().any():
        raise ValueError("Processed dataset contains missing required values.")

    if processed["text"].str.strip().eq("").any():
        raise ValueError("Processed dataset contains empty text.")

    if not processed["queue"].isin(SELECTED_QUEUES).all():
        raise ValueError("Unexpected queue label found.")

    if not processed["priority"].isin({"low", "medium", "high"}).all():
        raise ValueError("Unexpected priority label found.")

    # Save processed data without changing the source.
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(OUTPUT_PATH, index=False)

    return processed


def main():
    processed = preprocess_dataset()

    print("\n========== PREPROCESSING COMPLETE ==========")
    print(f"Processed records: {len(processed):,}")
    print(f"Output file: {OUTPUT_PATH}")

    print("\nQueue distribution:")
    print(processed["queue"].value_counts())

    print("\nPriority distribution:")
    print(processed["priority"].value_counts())

    print("\nMissing values:")
    print(processed.isna().sum())

    print("\nDuplicate text records:")
    print(processed["text"].duplicated().sum())

    print("\nSample processed record:")
    print(processed[["source_row_id", "text", "queue", "priority"]].head(1).to_string(index=False))


if __name__ == "__main__":
    main()
