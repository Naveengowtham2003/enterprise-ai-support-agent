
import json

import joblib
import pandas as pd
import pytest

from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from ml.src import train_selected_models as training


@pytest.fixture
def sample_dataset():
    """Create a small, balanced dataset for both classification targets."""

    queues = [
        "IT Support",
        "Product Support",
        "Technical Support",
        "Service Outages and Maintenance",
    ]

    priorities = ["high", "medium", "low"]

    records = []

    for index in range(120):
        queue = queues[index % len(queues)]
        priority = priorities[index % len(priorities)]

        records.append(
            {
                "source_row_id": index + 1,
                "text": (
                    f"{queue.lower()} {priority} support issue "
                    f"ticket category {queue.lower()} "
                    f"priority {priority} reference {index}"
                ),
                "queue": queue,
                "priority": priority,
            }
        )

    return pd.DataFrame(records)


def test_build_selected_model_returns_pipeline():
    model = training.build_selected_model()

    assert isinstance(model, Pipeline)
    assert "tfidf" in model.named_steps
    assert "classifier" in model.named_steps
    assert isinstance(
        model.named_steps["classifier"],
        LinearSVC,
    )


def test_selected_model_uses_balanced_class_weights():
    model = training.build_selected_model()
    classifier = model.named_steps["classifier"]

    assert classifier.class_weight == "balanced"
    assert classifier.random_state == training.RANDOM_STATE


def test_evaluate_model_returns_expected_metrics(sample_dataset):
    model = training.build_selected_model()

    model.fit(
        sample_dataset["text"],
        sample_dataset["queue"],
    )

    metrics = training.evaluate_model(
        model,
        sample_dataset,
        target="queue",
    )

    expected_keys = {
        "target",
        "test_records",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "class_report",
        "confusion_matrix",
    }

    assert expected_keys.issubset(metrics.keys())
    assert metrics["target"] == "queue"
    assert metrics["test_records"] == len(sample_dataset)

    for metric in [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
    ]:
        assert 0.0 <= metrics[metric] <= 1.0

    assert metrics["confusion_matrix"]["values"]


def test_evaluate_model_supports_priority_target(sample_dataset):
    model = training.build_selected_model()

    model.fit(
        sample_dataset["text"],
        sample_dataset["priority"],
    )

    metrics = training.evaluate_model(
        model,
        sample_dataset,
        target="priority",
    )

    assert metrics["target"] == "priority"
    assert metrics["test_records"] == len(sample_dataset)
    assert set(
        metrics["confusion_matrix"]["labels"]
    ) == {"high", "medium", "low"}


def test_save_predictions_preserves_source_ids(
    sample_dataset,
    monkeypatch,
    tmp_path,
):
    model = training.build_selected_model()

    model.fit(
        sample_dataset["text"],
        sample_dataset["queue"],
    )

    monkeypatch.setattr(
        training,
        "OUTPUT_DIR",
        tmp_path,
    )

    output_path = training.save_predictions(
        model,
        sample_dataset,
        target="queue",
    )

    assert output_path.exists()

    predictions = pd.read_csv(output_path)

    assert len(predictions) == len(sample_dataset)
    assert predictions["source_row_id"].tolist() == (
        sample_dataset["source_row_id"].tolist()
    )

    assert {
        "source_row_id",
        "actual",
        "predicted",
        "correct",
    }.issubset(predictions.columns)

    expected_correct = (
        predictions["actual"] == predictions["predicted"]
    )

    assert predictions["correct"].equals(expected_correct)


def test_train_target_creates_model_manifest_and_predictions(
    sample_dataset,
    monkeypatch,
    tmp_path,
):
    model_dir = tmp_path / "models"
    manifest_dir = tmp_path / "manifests"
    output_dir = tmp_path / "predictions"

    model_dir.mkdir()
    manifest_dir.mkdir()
    output_dir.mkdir()

    monkeypatch.setattr(training, "MODEL_DIR", model_dir)
    monkeypatch.setattr(training, "MANIFEST_DIR", manifest_dir)
    monkeypatch.setattr(training, "OUTPUT_DIR", output_dir)

    result = training.train_target(
        sample_dataset,
        target="queue",
    )

    model_path = model_dir / "queue_linear_svm.joblib"
    manifest_path = manifest_dir / "queue_linear_svm_manifest.json"
    prediction_path = output_dir / "queue_linear_svm_predictions.csv"

    assert model_path.exists()
    assert manifest_path.exists()
    assert prediction_path.exists()

    assert result["model_path"] == str(model_path)
    assert result["manifest_path"] == str(manifest_path)
    assert result["prediction_path"] == str(prediction_path)

    loaded_model = joblib.load(model_path)

    assert isinstance(loaded_model, Pipeline)

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    assert manifest["target"] == "queue"

    predictions = pd.read_csv(prediction_path)

    assert len(predictions) == result["metrics"]["test_records"]


def test_train_target_supports_priority(
    sample_dataset,
    monkeypatch,
    tmp_path,
):
    model_dir = tmp_path / "models"
    manifest_dir = tmp_path / "manifests"
    output_dir = tmp_path / "predictions"

    model_dir.mkdir()
    manifest_dir.mkdir()
    output_dir.mkdir()

    monkeypatch.setattr(training, "MODEL_DIR", model_dir)
    monkeypatch.setattr(training, "MANIFEST_DIR", manifest_dir)
    monkeypatch.setattr(training, "OUTPUT_DIR", output_dir)

    result = training.train_target(
        sample_dataset,
        target="priority",
    )

    assert (model_dir / "priority_linear_svm.joblib").exists()
    assert (
        manifest_dir / "priority_linear_svm_manifest.json"
    ).exists()
    assert (
        output_dir / "priority_linear_svm_predictions.csv"
    ).exists()

    assert result["metrics"]["target"] == "priority"
