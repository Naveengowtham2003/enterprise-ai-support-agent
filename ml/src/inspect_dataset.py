
from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

EXCLUDED_FILES = {"tickets.csv", "Exoplanets.csv"}


def inspect_file(file_path: Path) -> None:
    print("\n" + "=" * 75)
    print(f"FILE: {file_path.name}")
    print("=" * 75)

    try:
        df = pd.read_csv(file_path, low_memory=False)

        print(f"Rows: {len(df):,}")
        print(f"Columns: {len(df.columns)}")

        print("\nColumn names:")
        print(df.columns.tolist())

        print("\nMissing values:")
        print(df.isna().sum().to_dict())

        print("\nDuplicate rows:", df.duplicated().sum())

        for column in ["language", "queue", "priority", "type"]:
            if column in df.columns:
                print(f"\n{column.upper()} distribution:")
                print(df[column].value_counts(dropna=False).head(15))

    except Exception as error:
        print(f"Could not inspect file: {error}")


def main():
    files = sorted(
        file
        for file in DATA_DIR.glob("*.csv")
        if file.name not in EXCLUDED_FILES
    )

    if not files:
        raise FileNotFoundError("No support-ticket CSV files found.")

    print(f"Found {len(files)} candidate datasets.")

    for file_path in files:
        inspect_file(file_path)


if __name__ == "__main__":
    main()
