
from pathlib import Path

import pandas as pd

ML_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ML_ROOT / "data" / "processed" / "english_it_tickets.csv"


def explore_dataset() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {DATA_PATH}. "
            "Run the preprocessing script first."
        )

    df = pd.read_csv(DATA_PATH)

    # Derive text-length features for analysis only.
    df["text_character_count"] = df["text"].str.len()
    df["text_word_count"] = df["text"].str.split().str.len()

    print("\n========== DATASET OVERVIEW ==========")
    print(f"Total records: {len(df):,}")
    print(f"Total columns: {len(df.columns)}")
    print(f"Duplicate text records: {df['text'].duplicated().sum()}")

    print("\n========== QUEUE DISTRIBUTION ==========")
    queue_counts = df["queue"].value_counts()
    print(queue_counts.to_string())
    print("\nQueue percentages:")
    print((df["queue"].value_counts(normalize=True) * 100).round(2).to_string())

    print("\n========== PRIORITY DISTRIBUTION ==========")
    priority_counts = df["priority"].value_counts()
    print(priority_counts.to_string())
    print("\nPriority percentages:")
    print(
        (df["priority"].value_counts(normalize=True) * 100)
        .round(2)
        .to_string()
    )

    print("\n========== TEXT LENGTH ANALYSIS ==========")
    print(
        df[["text_character_count", "text_word_count"]]
        .describe()
        .round(2)
        .to_string()
    )

    print("\n========== SHORT TICKETS ==========")
    short_tickets = df.loc[df["text_word_count"] < 10]
    print(f"Tickets with fewer than 10 words: {len(short_tickets)}")

    if not short_tickets.empty:
        print(
            short_tickets[["source_row_id", "queue", "priority", "text"]]
            .head(5)
            .to_string(index=False)
        )

    print("\n========== LONG TICKETS ==========")
    print(f"Tickets with more than 500 words: {(df['text_word_count'] > 500).sum()}")

    print("\n========== QUEUE × PRIORITY ==========")
    print(pd.crosstab(df["queue"], df["priority"]).to_string())

    print("\n========== EDA COMPLETE ==========")


if __name__ == "__main__":
    explore_dataset()
