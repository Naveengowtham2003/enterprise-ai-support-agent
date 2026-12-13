
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = {
    "ticket_id",
    "title",
    "description",
    "category",
    "priority",
    "created_at",
}

VALID_CATEGORIES = {
    "account_access",
    "network_connectivity",
    "software_bug",
    "hardware",
    "email_collaboration",
    "database",
    "security",
    "performance",
}

VALID_PRIORITIES = {"low", "medium", "high"}


def validate_dataset(file_path: str | Path) -> tuple[pd.DataFrame, list[str]]:
    """
    Load a ticket CSV and validate its structure and values.

    Returns:
        A DataFrame and a list of validation errors.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path, dtype=str)

    errors: list[str] = []

    # 1. Validate required columns.
    missing_columns = REQUIRED_COLUMNS - set(df.columns)

    if missing_columns:
        errors.append(
            f"Missing required columns: {sorted(missing_columns)}"
        )
        return df, errors

    # 2. Remove leading/trailing whitespace from text fields.
    text_columns = [
        "ticket_id",
        "title",
        "description",
        "category",
        "priority",
        "created_at",
    ]

    for column in text_columns:
        df[column] = df[column].fillna("").str.strip()

    # 3. Validate empty values.
    for column in REQUIRED_COLUMNS:
        empty_rows = df.index[df[column] == ""].tolist()

        if empty_rows:
            errors.append(
                f"Column '{column}' contains empty values "
                f"at CSV data rows: {[i + 2 for i in empty_rows]}"
            )

    # 4. Validate unique ticket identifiers.
    duplicate_ids = df.loc[
        df["ticket_id"].duplicated(keep=False) & (df["ticket_id"] != ""),
        "ticket_id",
    ].unique().tolist()

    if duplicate_ids:
        errors.append(f"Duplicate ticket IDs: {duplicate_ids}")

    # 5. Validate title and description lengths.
    invalid_titles = df.index[
        (df["title"].str.len() < 5) |
        (df["title"].str.len() > 120)
    ].tolist()

    if invalid_titles:
        errors.append(
            f"Invalid title length at CSV data rows: "
            f"{[i + 2 for i in invalid_titles]}"
        )

    invalid_descriptions = df.index[
        (df["description"].str.len() < 10) |
        (df["description"].str.len() > 2000)
    ].tolist()

    if invalid_descriptions:
        errors.append(
            f"Invalid description length at CSV data rows: "
            f"{[i + 2 for i in invalid_descriptions]}"
        )

    # 6. Validate category labels.
    invalid_categories = sorted(
        set(df["category"]) - VALID_CATEGORIES - {""}
    )

    if invalid_categories:
        errors.append(
            f"Invalid category labels: {invalid_categories}"
        )

    # 7. Validate priority labels.
    invalid_priorities = sorted(
        set(df["priority"]) - VALID_PRIORITIES - {""}
    )

    if invalid_priorities:
        errors.append(
            f"Invalid priority labels: {invalid_priorities}"
        )

    # 8. Validate timestamps.
    parsed_dates = pd.to_datetime(
        df["created_at"],
        errors="coerce",
        utc=True,
    )

    invalid_dates = df.index[parsed_dates.isna()].tolist()

    if invalid_dates:
        errors.append(
            f"Invalid created_at timestamps at CSV data rows: "
            f"{[i + 2 for i in invalid_dates]}"
        )

    return df, errors


if __name__ == "__main__":
    dataset_path = Path(__file__).resolve().parents[1] / "data" / "raw" / "tickets.csv"

    try:
        dataset, validation_errors = validate_dataset(dataset_path)

        print(f"\nDataset rows: {len(dataset)}")
        print(f"Dataset columns: {len(dataset.columns)}")

        if validation_errors:
            print("\nVALIDATION FAILED")

            for error in validation_errors:
                print(f"- {error}")

            raise SystemExit(1)

        print("\nVALIDATION PASSED")

    except FileNotFoundError as error:
        print(error)
        raise SystemExit(1)
