
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from ml.src.model_manifest import (
    load_manifest,
    verify_manifest,
)
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import train_test_split


ML_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ML_ROOT / "data" / "processed" / "english_it_tickets.csv"
MODEL_DIR = ML_ROOT / "models"

OUTPUT_DIR = ML_ROOT / "data" / "evaluation"
CONFUSION_DIR = OUTPUT_DIR / "confusion_matrices"

RANDOM_STATE = 42
TEST_SIZE = 0.20

TARGETS = {
    "queue": "queue_classifier.joblib",
    "priority": "priority_classifier.joblib",
}


def load_dataset(data_path: Path) -> pd.DataFrame:
    """Load and validate the processed ticket dataset."""

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}"
        )

    df = pd.read_csv(data_path)

    required = {
        "source_row_id",
        "text",
        "queue",
        "priority",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing dataset columns: {sorted(missing)}"
        )

    if df.empty:
        raise ValueError("Evaluation dataset is empty.")

    if df[list(required)].isna().any().any():
        raise ValueError(
            "Required evaluation columns contain missing values."
        )

    if df["source_row_id"].duplicated().any():
        raise ValueError("Duplicate source row IDs detected.")

    if df["text"].astype(str).str.strip().eq("").any():
        raise ValueError("Empty ticket descriptions detected.")

    return df.copy()


def calculate_dataset_fingerprint(df: pd.DataFrame) -> str:
    """Create a reproducible fingerprint of evaluation input data."""

    relevant = df[
        ["source_row_id", "text", "queue", "priority"]
    ].sort_values("source_row_id")

    payload = relevant.to_csv(
        index=False,
        lineterminator="\n",
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


def recreate_test_split(
    df: pd.DataFrame,
    target_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recreate the original stratified 80/20 split."""

    if target_name not in TARGETS:
        raise ValueError(
            f"Unsupported evaluation target: {target_name}"
        )

    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df[target_name],
    )

    train_ids = set(train_df["source_row_id"])
    test_ids = set(test_df["source_row_id"])

    if train_ids.intersection(test_ids):
        raise ValueError(
            "Training and testing records overlap."
        )

    if len(train_df) + len(test_df) != len(df):
        raise ValueError(
            "Train/test split does not preserve all records."
        )

    return train_df.copy(), test_df.copy()


def load_trained_model(target_name: str):
    """Load an existing trained model without retraining."""

    model_filename = TARGETS[target_name]
    model_path = MODEL_DIR / model_filename

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    model = joblib.load(model_path)

    if not hasattr(model, "predict"):
        raise TypeError(
            f"Invalid model artifact: {model_path}"
        )

    if not hasattr(model, "classes_"):
        raise TypeError(
            f"Model does not expose classes_: {model_path}"
        )

    return model


def evaluate_target(
    df: pd.DataFrame,
    target_name: str,
    model,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Evaluate one model on the complete recreated test split."""

    train_df, test_df = recreate_test_split(
        df,
        target_name,
    )

    x_test = test_df["text"].astype(str)
    y_test = test_df[target_name].astype(str)

    predictions = model.predict(x_test)

    predictions = pd.Series(
        predictions,
        index=test_df.index,
    ).astype(str)

    if len(predictions) != len(y_test):
        raise ValueError(
            "Prediction count does not match test records."
        )

    labels = sorted(
        set(y_test) | set(predictions)
    )

    model_classes = set(
        str(label) for label in model.classes_
    )

    if not set(labels).issubset(model_classes):
        raise ValueError(
            "Evaluation labels do not match model classes."
        )

    metrics = {
        "target": target_name,
        "training_records": len(train_df),
        "testing_records": len(test_df),
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "macro_precision": float(
            precision_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_recall": float(
            recall_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_f1": float(
            f1_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_precision": float(
            precision_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0,
            )
        ),
        "weighted_recall": float(
            recall_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0,
            )
        ),
        "classification_report": classification_report(
            y_test,
            predictions,
            labels=labels,
            output_dict=True,
            zero_division=0,
        ),
    }

    predictions_df = pd.DataFrame({
        "source_row_id": test_df["source_row_id"].values,
        "actual_label": y_test.values,
        "predicted_label": predictions.values,
        "correct": (
            y_test.values == predictions.values
        ),
    })

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels,
    )

    confusion_df = pd.DataFrame(
        matrix,
        index=[f"actual_{label}" for label in labels],
        columns=[f"predicted_{label}" for label in labels],
    )

    return metrics, predictions_df, confusion_df



def run_evaluation(data_path: Path = DATA_PATH) -> dict:
    """Evaluate models only after verifying their provenance."""

    print("Loading evaluation dataset...")

    df = load_dataset(data_path)

    fingerprint = calculate_dataset_fingerprint(df)

    print(f"Dataset records: {len(df):,}")
    print(f"Dataset SHA-256: {fingerprint}")

    all_metrics = {}

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    CONFUSION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for target_name in TARGETS:
        print(f"\nEvaluating {target_name} classifier...")

        train_df, test_df = recreate_test_split(
            df,
            target_name,
        )

        model = load_trained_model(target_name)

        manifest_path = (
            MODEL_DIR
            / "metadata"
            / f"{target_name}_manifest.json"
        )

        print("Verifying model manifest...")

        manifest = load_manifest(manifest_path)

        verify_manifest(
            manifest,
            dataset=df,
            model_path=MODEL_DIR / TARGETS[target_name],
            train_df=train_df,
            test_df=test_df,
        )

        if manifest["target"] != target_name:
            raise ValueError(
                f"Manifest target mismatch for {target_name}."
            )

        print("Manifest verification successful.")

        metrics, predictions, confusion = evaluate_target(
            df,
            target_name,
            model,
        )

        all_metrics[target_name] = metrics

        predictions.to_csv(
            OUTPUT_DIR / f"{target_name}_predictions.csv",
            index=False,
        )

        confusion.to_csv(
            CONFUSION_DIR
            / f"{target_name}_confusion_matrix.csv"
        )

        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Macro F1: {metrics['macro_f1']:.4f}")
        print(f"Weighted F1: {metrics['weighted_f1']:.4f}")

        print("\nConfusion matrix:")
        print(confusion.to_string())

    report = {
        "evaluation_timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "dataset_path": str(data_path),
        "dataset_records": len(df),
        "dataset_fingerprint_sha256": fingerprint,
        "manifest_verification": "passed",
        "split_configuration": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "stratified": True,
        },
        "provenance_warning": (
            "Manifests were generated during the current training run. "
            "They establish provenance for these newly trained artifacts."
        ),
        "label_warning": (
            "Metrics measure agreement with existing dataset labels, "
            "not independently verified ground truth."
        ),
        "models": all_metrics,
    }

    report_path = OUTPUT_DIR / "evaluation_metrics.json"

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
        )

    print("\nEvaluation complete.")
    print("Manifest verification: PASSED")
    print(f"Metrics report: {report_path}")

    return report



def main():
    parser = argparse.ArgumentParser(
        description="Evaluate existing baseline ticket classifiers."
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=DATA_PATH,
        help="Path to the processed evaluation dataset.",
    )

    args = parser.parse_args()

    run_evaluation(args.data)


if __name__ == "__main__":
    main()
