
import json
import os
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from ml.src.compare_baseline_algorithms import (
    RANDOM_STATE,
    TEST_SIZE,
    TARGETS,
    build_vectorizer,
    create_training_partition,
    load_dataset,
)
from ml.src.model_manifest import create_model_manifest, save_manifest


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

ML_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ML_ROOT / "models" / "selected"
MANIFEST_DIR = ML_ROOT / "models" / "metadata"
OUTPUT_DIR = ML_ROOT / "data" / "evaluation" / "selected_models"


# ============================================================
# 2. DIRECTORY MANAGEMENT
# ============================================================

def ensure_output_directories() -> None:
    """Create directories required for saving model artifacts."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. VALID TARGET LABELS
# ============================================================

VALID_TARGET_LABELS = {
    "queue": {
        "IT Support",
        "Product Support",
        "Technical Support",
        "Service Outages and Maintenance",
    },
    "priority": {
        "high",
        "medium",
        "low",
    },
}

# ============================================================
# 3. INPUT VALIDATION
# ============================================================

def validate_training_input(
    dataset: pd.DataFrame,
    target: str,
) -> None:
    """Validate dataset structure, identifiers and target labels."""

    if not isinstance(dataset, pd.DataFrame):
        raise TypeError("Dataset must be a pandas DataFrame.")

    if target not in TARGETS:
        raise ValueError(
            f"Invalid target '{target}'. "
            f"Supported targets: {TARGETS}"
        )

    if dataset.empty:
        raise ValueError("Training dataset cannot be empty.")

    required_columns = {
        "source_row_id",
        "text",
        "queue",
        "priority",
    }

    missing_columns = required_columns - set(dataset.columns)

    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    if dataset.columns.duplicated().any():
        raise ValueError("Dataset contains duplicate column names.")

    source_ids = dataset["source_row_id"]

    if source_ids.isna().any():
        raise ValueError("source_row_id contains missing values.")

    if not pd.api.types.is_integer_dtype(source_ids):
        raise ValueError("source_row_id must contain integer values.")

    if (source_ids <= 0).any():
        raise ValueError("source_row_id must contain positive values.")

    if source_ids.duplicated().any():
        raise ValueError("source_row_id contains duplicate values.")

    if dataset["text"].isna().any():
        raise ValueError("Text column contains missing values.")

    valid_text = dataset["text"].map(
        lambda value: isinstance(value, str) and bool(value.strip())
    )

    if not valid_text.all():
        raise ValueError(
            "Text column must contain non-empty strings."
        )

    if dataset[target].isna().any():
        raise ValueError(
            f"Target column '{target}' contains missing values."
        )

    if not dataset[target].isin(
        VALID_TARGET_LABELS[target]
    ).all():
        invalid_labels = sorted(
            set(dataset[target]) - VALID_TARGET_LABELS[target]
        )
        raise ValueError(
            f"Target '{target}' contains unsupported labels: "
            f"{invalid_labels}"
        )

    class_counts = dataset[target].value_counts()

    if len(class_counts) < 2:
        raise ValueError(
            f"Target '{target}' must contain at least two classes."
        )

    if (class_counts < 2).any():
        raise ValueError(
            f"Every class in target '{target}' must have "
            "at least two records for stratified splitting."
        )


# ============================================================
# 4. MODEL CONSTRUCTION
# ============================================================

def build_selected_model() -> Pipeline:
    """
    Build the selected TF-IDF + Linear SVM classification pipeline.
    """

    return Pipeline(
        steps=[
            ("tfidf", build_vectorizer()),
            (
                "classifier",
                LinearSVC(
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


# ============================================================
# 5. MODEL EVALUATION
# ============================================================

def evaluate_model(
    model: Pipeline,
    test_df: pd.DataFrame,
    target: str,
) -> dict:
    """
    Evaluate a trained model on the holdout partition.
    """

    validate_training_input(test_df, target)

    predictions = model.predict(test_df["text"])
    actual = test_df[target]

    labels = sorted(actual.unique().tolist())

    report = classification_report(
        actual,
        predictions,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        actual,
        predictions,
        labels=labels,
    )

    metrics = {
        "target": target,
        "test_records": int(len(test_df)),
        "accuracy": float(
            accuracy_score(actual, predictions)
        ),
        "macro_precision": float(
            precision_score(
                actual,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_recall": float(
            recall_score(
                actual,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_f1": float(
            f1_score(
                actual,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                actual,
                predictions,
                average="weighted",
                zero_division=0,
            )
        ),
        "class_report": report,
        "confusion_matrix": {
            "labels": labels,
            "values": matrix.tolist(),
        },
    }

    return metrics


# ============================================================
# 6. PREDICTION EXPORT
# ============================================================

def save_predictions(
    model: Pipeline,
    test_df: pd.DataFrame,
    target: str,
) -> Path:
    """
    Save holdout predictions with their original source IDs.
    """

    validate_training_input(test_df, target)

    predictions = model.predict(test_df["text"])

    result = pd.DataFrame(
        {
            "source_row_id": test_df["source_row_id"].values,
            "actual": test_df[target].values,
            "predicted": predictions,
            "correct": test_df[target].values == predictions,
        }
    )

    output_path = (
        OUTPUT_DIR / f"{target}_linear_svm_predictions.csv"
    )

    result.to_csv(output_path, index=False)

    return output_path


# ============================================================
# 7. TRAIN ONE TARGET MODEL
# ============================================================

def train_target(
    dataset: pd.DataFrame,
    target: str,
) -> dict:
    """
    Train, evaluate and save one selected Linear SVM model.
    """

    validate_training_input(dataset, target)
    ensure_output_directories()

    print(f"\n{'=' * 65}")
    print(f"TRAINING SELECTED MODEL: {target.upper()}")
    print(f"{'=' * 65}")

    train_df, test_df = create_training_partition(
        dataset,
        target,
    )

    print(f"Training records: {len(train_df):,}")
    print(f"Holdout records:  {len(test_df):,}")

    model = build_selected_model()

    print("Training Linear SVM...")
    model.fit(
        train_df["text"],
        train_df[target],
    )

    print("Evaluating on reserved holdout data...")
    metrics = evaluate_model(
        model,
        test_df,
        target,
    )

    # --------------------------------------------------------
    # Save model atomically
    # --------------------------------------------------------

    model_filename = f"{target}_linear_svm.joblib"
    model_path = MODEL_DIR / model_filename

    temporary_model_path = model_path.with_suffix(".tmp")

    try:
        joblib.dump(model, temporary_model_path)
        os.replace(temporary_model_path, model_path)
    finally:
        if temporary_model_path.exists():
            temporary_model_path.unlink()

    # --------------------------------------------------------
    # Model configuration and manifest
    # --------------------------------------------------------

    model_config = {
        "algorithm": "LinearSVC",
        "class_weight": "balanced",
        "random_state": RANDOM_STATE,
        "vectorizer": {
            "type": "TfidfVectorizer",
            "ngram_range": [1, 2],
            "max_features": 30000,
            "min_df": 2,
            "sublinear_tf": True,
        },
        "split_strategy": "stratified_train_test_split",
        "test_size": TEST_SIZE,
    }

    manifest = create_model_manifest(
        dataset=dataset,
        train_df=train_df,
        test_df=test_df,
        target=target,
        model_path=model_path,
        model_config=model_config,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    manifest_path = (
        MANIFEST_DIR / f"{target}_linear_svm_manifest.json"
    )

    save_manifest(manifest, manifest_path)

    # --------------------------------------------------------
    # Save predictions
    # --------------------------------------------------------

    prediction_path = save_predictions(
        model,
        test_df,
        target,
    )

    # --------------------------------------------------------
    # Display metrics
    # --------------------------------------------------------

    print("\nHoldout metrics:")
    print(f"Accuracy:      {metrics['accuracy']:.4f}")
    print(f"Macro F1:      {metrics['macro_f1']:.4f}")
    print(f"Weighted F1:   {metrics['weighted_f1']:.4f}")
    print(f"Macro Recall:  {metrics['macro_recall']:.4f}")

    print(f"\nModel saved:       {model_path}")
    print(f"Manifest saved:    {manifest_path}")
    print(f"Predictions saved: {prediction_path}")

    return {
        "metrics": metrics,
        "model_path": str(model_path),
        "manifest_path": str(manifest_path),
        "prediction_path": str(prediction_path),
    }


# ============================================================
# 8. COMPLETE TRAINING WORKFLOW
# ============================================================

def run_training() -> None:
    """
    Train both queue and priority classification models.
    """

    print("Loading processed dataset...")

    dataset = load_dataset()

    print(f"Dataset records: {len(dataset):,}")
    print(f"Scikit-learn version: {sklearn.__version__}")

    results = {}

    for target in TARGETS:
        results[target] = train_target(
            dataset,
            target,
        )

    report = {
        "experiment": "selected_linear_svm_models",
        "algorithm": "LinearSVC",
        "dataset_records": int(len(dataset)),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "selection_metric": "macro_f1",
        "models": {
            target: result["metrics"]
            for target, result in results.items()
        },
    }

    report_path = (
        OUTPUT_DIR / "selected_models_evaluation.json"
    )

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
        )

    print("\n" + "=" * 65)
    print("SELECTED MODEL TRAINING COMPLETED")
    print("=" * 65)

    print(f"Evaluation report: {report_path}")


# ============================================================
# 9. SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":
    run_training()
