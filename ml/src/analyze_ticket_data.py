
from pathlib import Path

import pandas as pd


DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "raw"
    / "aa_dataset-tickets-multi-lang-5-2-50-version.csv"
)


def main():
    df = pd.read_csv(DATA_PATH, low_memory=False)

    print("\n========== ORIGINAL DATASET ==========")
    print(f"Total records: {len(df):,}")

    # Keep English tickets for our first baseline.
    english_df = df[
        df["language"].astype(str).str.strip().str.lower() == "en"
    ].copy()

    print("\n========== ENGLISH DATASET ==========")
    print(f"English records: {len(english_df):,}")

    print("\n========== ENGLISH QUEUE DISTRIBUTION ==========")
    print(english_df["queue"].value_counts())

    print("\n========== ENGLISH PRIORITY DISTRIBUTION ==========")
    print(english_df["priority"].value_counts())

    print("\n========== ENGLISH TYPE DISTRIBUTION ==========")
    print(english_df["type"].value_counts())

    print("\n========== MISSING VALUES IN ENGLISH DATA ==========")
    print(
        english_df[
            ["subject", "body", "answer", "queue", "priority"]
        ].isna().sum()
    )

    print("\n========== QUEUE VS PRIORITY ==========")
    print(pd.crosstab(english_df["queue"], english_df["priority"]))

    print("\n========== EXAMPLE TICKETS ==========")

    for _, row in english_df.head(5).iterrows():
        print(f"\nQueue: {row['queue']}")
        print(f"Priority: {row['priority']}")
        print(f"Subject: {str(row['subject'])[:150]}")
        print(f"Body: {str(row['body'])[:250]}")

    # Candidate IT-related queues for discussion.
    candidate_queues = [
        "Technical Support",
        "IT Support",
        "Service Outages and Maintenance",
        "Product Support",
    ]

    selected_df = english_df[
        english_df["queue"].isin(candidate_queues)
    ]

    print("\n========== CANDIDATE IT DATASET ==========")
    print(f"Candidate records: {len(selected_df):,}")
    print("\nCandidate queue distribution:")
    print(selected_df["queue"].value_counts())

    print("\nCandidate priority distribution:")
    print(selected_df["priority"].value_counts())

    print("\nCandidate queue vs priority:")
    print(pd.crosstab(selected_df["queue"], selected_df["priority"]))


if __name__ == "__main__":
    main()
