
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split


ML_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ML_ROOT / "data" / "processed" / "english_it_tickets.csv"
MODEL_DIR = ML_ROOT / "models"
ERROR_DIR = ML_ROOT / "data" / "processed" / "model_errors"

RANDOM_STATE = 42
TEST_SIZE = 0.20


def analyze_target(df: pd.DataFrame, target: str, model_filename: str) -> None:
    model_path = MODEL_DIR / model_filename

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    # Recreate the exact stratified test split used during training.
    _, test_indices = train_test_split(
        df.index,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df[target],
    )

    test_df = df.loc[test_indices].copy()
    model = joblib.load(model_path)

    predictions = model.predict(test_df["text"])
    probabilities = model.predict_proba(test_df["text"])

    test_df["actual"] = test_df[target]
    test_df["predicted"] = predictions
    test_df["confidence"] = probabilities.max(axis=1)
    test_df["correct"] = test_df["actual"] == test_df["predicted"]

    errors = test_df.loc[~test_df["correct"]].copy()

    ERROR_DIR.mkdir(parents=True, exist_ok=True)

    output_path = ERROR_DIR / f"{target}_errors.csv"

    errors[
        [
            "source_row_id",
            "actual",
            "predicted",
            "confidence",
            "text",
        ]
    ].sort_values("confidence", ascending=False).to_csv(
        output_path,
        index=False,
    )

    print(f"\n========== {target.upper()} ERROR ANALYSIS ==========")
    print(f"Test records: {len(test_df):,}")
    print(f"Correct predictions: {test_df['correct'].sum():,}")
    print(f"Incorrect predictions: {len(errors):,}")
    print(f"Error rate: {len(errors) / len(test_df):.2%}")

    print("\nMisclassifications by actual class:")
    print(errors["actual"].value_counts().to_string())

    print("\nMost frequent actual → predicted errors:")
    print(
        errors.groupby(["actual", "predicted"])
        .size()
        .sort_values(ascending=False)
        .head(10)
        .to_string()
    )

    print("\nHighest-confidence incorrect predictions:")
    print(
        errors[
            ["source_row_id", "actual", "predicted", "confidence"]
        ]
        .sort_values("confidence", ascending=False)
        .head(10)
        .to_string(index=False)
    )

    print(f"\nSaved error records: {output_path}")


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    analyze_target(
        df,
        target="queue",
        model_filename="queue_classifier.joblib",
    )

    analyze_target(
        df,
        target="priority",
        model_filename="priority_classifier.joblib",
    )

    print("\n========== ERROR ANALYSIS COMPLETE ==========")


if __name__ == "__main__":
    main()
