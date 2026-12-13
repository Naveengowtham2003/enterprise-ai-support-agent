
from pathlib import Path

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split


ML_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ML_ROOT / "data" / "processed" / "english_it_tickets.csv"
MODEL_DIR = ML_ROOT / "models"
OUTPUT_DIR = ML_ROOT / "data" / "processed" / "model_errors" / "label_audit"

RANDOM_STATE = 42
SAMPLES_PER_STATUS = 50

TARGETS = {
    "queue": MODEL_DIR / "queue_classifier.joblib",
    "priority": MODEL_DIR / "priority_classifier.joblib",
}


def stratified_sample(data: pd.DataFrame, sample_size: int) -> pd.DataFrame:
    """Sample records while preserving the distribution of actual labels."""
    if len(data) < sample_size:
        raise ValueError(
            f"Only {len(data)} records available; "
            f"need {sample_size}."
        )

    class_counts = data["actual_label"].value_counts()

    if class_counts.min() >= 2:
        sampled, _ = train_test_split(
            data,
            train_size=sample_size,
            stratify=data["actual_label"],
            random_state=RANDOM_STATE,
        )
        return sampled

    # Fallback if a class is too small for stratified sampling.
    return data.sample(
        n=sample_size,
        random_state=RANDOM_STATE,
    )


def create_audit_sample(
    df: pd.DataFrame,
    target: str,
    model_path: Path,
) -> pd.DataFrame:
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = joblib.load(model_path)

    # Recreate the original stratified 80/20 test split.
    X = df["text"].astype(str)
    y = df[target]

    _, X_test, _, _ = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    test_records = df.loc[X_test.index].copy()
    test_text = test_records["text"].astype(str)

    predictions = model.predict(test_text)
    probabilities = model.predict_proba(test_text)

    test_records["actual_label"] = test_records[target].astype(str)
    test_records["predicted_label"] = predictions.astype(str)
    test_records["confidence"] = probabilities.max(axis=1)
    test_records["prediction_status"] = (
        test_records["actual_label"]
        == test_records["predicted_label"]
    ).map({True: "correct", False: "incorrect"})

    correct = test_records[
        test_records["prediction_status"] == "correct"
    ]

    incorrect = test_records[
        test_records["prediction_status"] == "incorrect"
    ]

    correct_sample = stratified_sample(
        correct, SAMPLES_PER_STATUS
    )

    incorrect_sample = stratified_sample(
        incorrect, SAMPLES_PER_STATUS
    )

    audit = pd.concat(
        [correct_sample, incorrect_sample],
        ignore_index=True,
    )

    audit.insert(1, "target", target)

    # Keep original labels and predictions separate from manual review.
    audit["reviewed_label"] = ""
    audit["label_status"] = ""
    audit["reason"] = ""

    columns = [
        "source_row_id",
        "target",
        "text",
        "actual_label",
        "predicted_label",
        "confidence",
        "prediction_status",
        "reviewed_label",
        "label_status",
        "reason",
    ]

    audit = audit[columns].sample(
        frac=1,
        random_state=RANDOM_STATE,
    ).reset_index(drop=True)

    output_path = OUTPUT_DIR / f"{target}_label_audit.csv"
    audit.to_csv(output_path, index=False)

    print(f"\n{target.upper()} AUDIT SAMPLE")
    print("-" * 45)
    print(f"Total records: {len(audit)}")
    print(audit["prediction_status"].value_counts())
    print("\nActual label distribution:")
    print(audit["actual_label"].value_counts())
    print(f"\nSaved to: {output_path}")

    return audit


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    required_columns = {
        "source_row_id",
        "text",
        "queue",
        "priority",
    }

    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for target, model_path in TARGETS.items():
        create_audit_sample(df, target, model_path)

    print("\nLabel audit files created successfully.")


if __name__ == "__main__":
    main()
