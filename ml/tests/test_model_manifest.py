
import json

import pandas as pd
import pytest

from ml.src.model_manifest import (
    calculate_dataset_fingerprint,
    create_model_manifest,
    load_manifest,
    save_manifest,
    validate_manifest,
    verify_manifest,
)


@pytest.fixture
def sample_dataset():
    return pd.DataFrame({
        "source_row_id": range(1, 21),
        "text": [
            f"Ticket description {i}"
            for i in range(20)
        ],
        "queue": [
            "Technical Support",
            "Product Support",
        ] * 10,
        "priority": [
            "high",
            "medium",
            "low",
            "high",
        ] * 5,
    })


@pytest.fixture
def partitions(sample_dataset):
    train_df = sample_dataset.iloc[:16].copy()
    test_df = sample_dataset.iloc[16:].copy()

    return train_df, test_df


@pytest.fixture
def model_artifact(tmp_path):
    model_path = tmp_path / "queue_classifier.joblib"
    model_path.write_bytes(b"test model artifact")

    return model_path


@pytest.fixture
def manifest(
    sample_dataset,
    partitions,
    model_artifact,
):
    train_df, test_df = partitions

    return create_model_manifest(
        dataset=sample_dataset,
        train_df=train_df,
        test_df=test_df,
        target="queue",
        model_path=model_artifact,
        model_config={
            "algorithm": "LogisticRegression",
            "max_iter": 1000,
            "class_weight": "balanced",
        },
        test_size=0.20,
        random_state=42,
    )


def test_dataset_fingerprint_is_reproducible(sample_dataset):
    first = calculate_dataset_fingerprint(sample_dataset)
    second = calculate_dataset_fingerprint(sample_dataset.copy())

    assert first == second
    assert len(first) == 64


def test_dataset_fingerprint_changes_when_data_changes(sample_dataset):
    original = calculate_dataset_fingerprint(sample_dataset)

    modified = sample_dataset.copy()
    modified.loc[0, "text"] = "Modified ticket"

    updated = calculate_dataset_fingerprint(modified)

    assert original != updated


def test_manifest_contains_expected_metadata(manifest):
    assert manifest["schema_version"] == 1
    assert manifest["target"] == "queue"

    assert manifest["dataset"]["record_count"] == 20
    assert manifest["dataset"]["training_record_count"] == 16
    assert manifest["dataset"]["testing_record_count"] == 4

    assert manifest["split"]["random_state"] == 42
    assert manifest["split"]["test_size"] == 0.20

    assert manifest["model"]["configuration"]["algorithm"] == (
        "LogisticRegression"
    )


def test_manifest_has_no_training_test_overlap(manifest):
    training_ids = set(
        manifest["split"]["training_record_ids"]
    )

    testing_ids = set(
        manifest["split"]["testing_record_ids"]
    )

    assert training_ids.isdisjoint(testing_ids)


def test_manifest_covers_all_dataset_records(manifest):
    training_ids = set(
        manifest["split"]["training_record_ids"]
    )

    testing_ids = set(
        manifest["split"]["testing_record_ids"]
    )

    assert len(training_ids | testing_ids) == 20


def test_manifest_rejects_overlapping_partitions(manifest):
    invalid = json.loads(json.dumps(manifest))

    invalid["split"]["testing_record_ids"][0] = (
        invalid["split"]["training_record_ids"][0]
    )

    with pytest.raises(ValueError):
        validate_manifest(invalid)


def test_manifest_rejects_unsupported_target(
    sample_dataset,
    partitions,
    model_artifact,
):
    train_df, test_df = partitions

    with pytest.raises(ValueError):
        create_model_manifest(
            dataset=sample_dataset,
            train_df=train_df,
            test_df=test_df,
            target="unknown",
            model_path=model_artifact,
            model_config={},
            test_size=0.20,
            random_state=42,
        )


def test_manifest_rejects_incomplete_partitions(
    sample_dataset,
    model_artifact,
):
    train_df = sample_dataset.iloc[:10].copy()
    test_df = sample_dataset.iloc[10:15].copy()

    with pytest.raises(ValueError):
        create_model_manifest(
            dataset=sample_dataset,
            train_df=train_df,
            test_df=test_df,
            target="queue",
            model_path=model_artifact,
            model_config={},
            test_size=0.20,
            random_state=42,
        )


def test_manifest_rejects_overlapping_input_partitions(
    sample_dataset,
    model_artifact,
):
    train_df = sample_dataset.iloc[:16].copy()
    test_df = sample_dataset.iloc[15:].copy()

    with pytest.raises(ValueError):
        create_model_manifest(
            dataset=sample_dataset,
            train_df=train_df,
            test_df=test_df,
            target="queue",
            model_path=model_artifact,
            model_config={},
            test_size=0.20,
            random_state=42,
        )


def test_save_and_load_manifest(manifest, tmp_path):
    path = tmp_path / "metadata" / "queue_manifest.json"

    save_manifest(manifest, path)
    loaded = load_manifest(path)

    assert loaded == manifest
    assert path.exists()


def test_load_manifest_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_manifest(tmp_path / "missing.json")


def test_verify_manifest_accepts_matching_artifacts(
    manifest,
    sample_dataset,
    partitions,
    model_artifact,
):
    train_df, test_df = partitions

    verify_manifest(
        manifest,
        dataset=sample_dataset,
        model_path=model_artifact,
        train_df=train_df,
        test_df=test_df,
    )


def test_verify_manifest_rejects_changed_dataset(
    manifest,
    sample_dataset,
    model_artifact,
):
    modified = sample_dataset.copy()
    modified.loc[0, "text"] = "Changed ticket description"

    with pytest.raises(ValueError, match="Dataset fingerprint mismatch"):
        verify_manifest(
            manifest,
            dataset=modified,
            model_path=model_artifact,
        )


def test_verify_manifest_rejects_changed_model(
    manifest,
    sample_dataset,
    model_artifact,
):
    model_artifact.write_bytes(b"modified model artifact")

    with pytest.raises(ValueError, match="Model artifact fingerprint mismatch"):
        verify_manifest(
            manifest,
            dataset=sample_dataset,
            model_path=model_artifact,
        )


def test_verify_manifest_rejects_changed_training_ids(
    manifest,
    sample_dataset,
    model_artifact,
):
    wrong_train = sample_dataset.iloc[1:17].copy()

    with pytest.raises(ValueError, match="Training record IDs"):
        verify_manifest(
            manifest,
            dataset=sample_dataset,
            model_path=model_artifact,
            train_df=wrong_train,
        )


def test_verify_manifest_rejects_changed_test_ids(
    manifest,
    sample_dataset,
    model_artifact,
):
    wrong_test = sample_dataset.iloc[15:19].copy()

    with pytest.raises(ValueError, match="Testing record IDs"):
        verify_manifest(
            manifest,
            dataset=sample_dataset,
            model_path=model_artifact,
            test_df=wrong_test,
        )


def test_manifest_rejects_non_json_model_config(
    sample_dataset,
    partitions,
    model_artifact,
):
    train_df, test_df = partitions

    with pytest.raises(ValueError, match="JSON-compatible"):
        create_model_manifest(
            dataset=sample_dataset,
            train_df=train_df,
            test_df=test_df,
            target="queue",
            model_path=model_artifact,
            model_config={"invalid": object()},
            test_size=0.20,
            random_state=42,
        )
