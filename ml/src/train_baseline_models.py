
from pathlib import Path

import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


ML_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ML_ROOT / "data" / "processed" / "english_it_tickets.csv"
MODEL_DIR = ML_ROOT / "models"

RANDOM_STATE = 42
TEST_SIZE = 0.20

TARGETS = {
    "queue": "queue_classifier.joblib",
    "priority": "priority_classifier.joblib",
}


def build_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    max_features=30000,
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def evaluate_model(
    model: Pipeline,
    x_test: pd.Series,
    y_test: pd.Series,
    target_name: str,
) -> None:
    predictions = model.predict(x_test)

    print(f"\n========== {target_name.upper()} RESULTS ==========")

    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print(f"Macro F1: {f1_score(y_test, predictions, average='macro'):.4f}")
    print(f"Weighted F1: {f1_score(y_test, predictions, average='weighted'):.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0,
        )
    )

    labels = model.classes_

    print("Confusion matrix:")
    print(
        pd.DataFrame(
            confusion_matrix(y_test, predictions, labels=labels),
            index=[f"Actual {label}" for label in labels],
            columns=[f"Predicted {label}" for label in labels],
        ).to_string()
    )


def train_model(df: pd.DataFrame, target_name: str) -> None:
    print(f"\nTraining {target_name} classifier...")

    x = df["text"]
    y = df[target_name]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print(f"Training records: {len(x_train):,}")
    print(f"Testing records: {len(x_test):,}")

    model = build_pipeline()
    model.fit(x_train, y_train)

    evaluate_model(model, x_test, y_test, target_name)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / TARGETS[target_name]
    joblib.dump(model, model_path)

    print(f"\nSaved model: {model_path}")


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = {"text", "queue", "priority"}
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if df[list(required_columns)].isna().any().any():
        raise ValueError("Missing values found in training data.")

    for target_name in TARGETS:
        train_model(df, target_name)

    print("\n========== BASELINE TRAINING COMPLETE ==========")


if __name__ == "__main__":
    main()
