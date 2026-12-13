
from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import sklearn


SCHEMA_VERSION = 1

FINGERPRINT_COLUMNS = [
    "source_row_id",
    "text",
    "queue",
    "priority",
]

REQUIRED_MANIFEST_FIELDS = {
    "schema_version",
    "created_at",
    "target",
    "dataset",
    "split",
    "model",
    "environment",
}


def sha256_file(file_path: Path) -> str:
    """Calculate the SHA-256 hash of a file."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    digest = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def calculate_dataset_fingerprint(
    df: pd.DataFrame,
) -> str:
    """Generate a stable fingerprint for the processed dataset."""

    missing = set(FINGERPRINT_COLUMNS) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing fingerprint columns: {sorted(missing)}"
        )

    if df["source_row_id"].duplicated().any():
        raise ValueError(
            "Cannot fingerprint a dataset with duplicate source IDs."
        )

    relevant = (
        df[FINGERPRINT_COLUMNS]
        .sort_values("source_row_id")
        .reset_index(drop=True)
    )

    payload = relevant.to_csv(
        index=False,
        lineterminator="\n",
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


def _normalize_ids(df: pd.DataFrame) -> list[str]:
    """Normalize source IDs for JSON serialization and comparison."""

    if "source_row_id" not in df.columns:
        raise ValueError(
            "Dataframe must contain source_row_id."
        )

    if df["source_row_id"].isna().any():
        raise ValueError(
            "Source IDs cannot contain missing values."
        )

    if df["source_row_id"].duplicated().any():
        raise ValueError(
            "Duplicate source IDs detected."
        )

    return sorted(
        str(value)
        for value in df["source_row_id"].tolist()
    )


def create_model_manifest(
    *,
    dataset: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target: str,
    model_path: Path,
    model_config: dict[str, Any],
    test_size: float,
    random_state: int,
) -> dict:
    """
    Create provenance metadata for a trained model.

    The model artifact must already have been saved.
    """

    if target not in {"queue", "priority"}:
        raise ValueError(
            f"Unsupported model target: {target}"
        )

    if not 0 < test_size < 1:
        raise ValueError(
            "test_size must be between 0 and 1."
        )

    if target not in dataset.columns:
        raise ValueError(
            f"Target column not found: {target}"
        )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {model_path}"
        )

    dataset_ids = set(_normalize_ids(dataset))
    train_ids = set(_normalize_ids(train_df))
    test_ids = set(_normalize_ids(test_df))

    if train_ids.intersection(test_ids):
        raise ValueError(
            "Training and testing IDs overlap."
        )

    if train_ids.union(test_ids) != dataset_ids:
        raise ValueError(
            "Training and testing IDs do not cover the dataset."
        )

    if not train_ids or not test_ids:
        raise ValueError(
            "Training and testing partitions must be non-empty."
        )

    # Ensure the configuration can safely be serialized to JSON.
    try:
        json.dumps(model_config, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Model configuration must contain JSON-compatible values."
        ) from exc

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "target": target,
        "dataset": {
            "fingerprint_sha256": (
                calculate_dataset_fingerprint(dataset)
            ),
            "record_count": len(dataset),
            "training_record_count": len(train_ids),
            "testing_record_count": len(test_ids),
        },
        "split": {
            "strategy": "stratified",
            "test_size": test_size,
            "random_state": random_state,
            "training_record_ids": sorted(train_ids),
            "testing_record_ids": sorted(test_ids),
        },
        "model": {
            "artifact_filename": model_path.name,
            "artifact_sha256": sha256_file(model_path),
            "configuration": model_config,
        },
        "environment": {
            "python_version": platform.python_version(),
            "scikit_learn_version": sklearn.__version__,
        },
    }

    validate_manifest(manifest)

    return manifest


def validate_manifest(manifest: dict) -> None:
    """Validate the structure and internal consistency of a manifest."""

    if not isinstance(manifest, dict):
        raise ValueError("Manifest must be a JSON object.")

    missing = REQUIRED_MANIFEST_FIELDS - set(manifest)

    if missing:
        raise ValueError(
            f"Manifest is missing fields: {sorted(missing)}"
        )

    if manifest["schema_version"] != SCHEMA_VERSION:
        raise ValueError(
            "Unsupported manifest schema version."
        )

    if manifest["target"] not in {"queue", "priority"}:
        raise ValueError(
            "Invalid manifest target."
        )

    for section in ("dataset", "split", "model", "environment"):
        if not isinstance(manifest[section], dict):
            raise ValueError(
                f"Manifest section must be an object: {section}"
            )

    split = manifest["split"]
    dataset = manifest["dataset"]
    model = manifest["model"]

    required_split = {
        "strategy",
        "test_size",
        "random_state",
        "training_record_ids",
        "testing_record_ids",
    }

    if not required_split.issubset(split):
        raise ValueError(
            "Manifest split configuration is incomplete."
        )

    training_ids = split["training_record_ids"]
    testing_ids = split["testing_record_ids"]

    if not isinstance(training_ids, list) or not isinstance(testing_ids, list):
        raise ValueError(
            "Manifest record IDs must be lists."
        )

    if set(training_ids).intersection(testing_ids):
        raise ValueError(
            "Manifest contains overlapping training and testing IDs."
        )

    if len(training_ids) != dataset.get("training_record_count"):
        raise ValueError(
            "Training record count does not match the manifest."
        )

    if len(testing_ids) != dataset.get("testing_record_count"):
        raise ValueError(
            "Testing record count does not match the manifest."
        )

    if (
        len(training_ids) + len(testing_ids)
        != dataset.get("record_count")
    ):
        raise ValueError(
            "Manifest partition counts do not match dataset size."
        )

    if not isinstance(model.get("artifact_sha256"), str):
        raise ValueError(
            "Model artifact hash is missing."
        )

    if len(model["artifact_sha256"]) != 64:
        raise ValueError(
            "Invalid model artifact SHA-256 hash."
        )

    if not isinstance(
        dataset.get("fingerprint_sha256"),
        str,
    ) or len(dataset["fingerprint_sha256"]) != 64:
        raise ValueError(
            "Invalid dataset SHA-256 fingerprint."
        )


def save_manifest(
    manifest: dict,
    output_path: Path,
) -> None:
    """Validate and atomically save a manifest."""

    validate_manifest(manifest)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = output_path.with_suffix(
        output_path.suffix + ".tmp"
    )

    try:
        with temporary_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                manifest,
                file,
                indent=4,
                allow_nan=False,
            )

        temporary_path.replace(output_path)

    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def load_manifest(manifest_path: Path) -> dict:
    """Load and validate a saved manifest."""

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}"
        )

    with manifest_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        manifest = json.load(file)

    validate_manifest(manifest)

    return manifest


def verify_manifest(
    manifest: dict,
    *,
    dataset: pd.DataFrame,
    model_path: Path,
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
) -> None:
    """
    Verify dataset, model artifact and optional split provenance.

    Raises ValueError if a mismatch is detected.
    """

    validate_manifest(manifest)

    expected_dataset_hash = (
        manifest["dataset"]["fingerprint_sha256"]
    )

    actual_dataset_hash = (
        calculate_dataset_fingerprint(dataset)
    )

    if actual_dataset_hash != expected_dataset_hash:
        raise ValueError(
            "Dataset fingerprint mismatch."
        )

    expected_model_hash = (
        manifest["model"]["artifact_sha256"]
    )

    actual_model_hash = sha256_file(model_path)

    if actual_model_hash != expected_model_hash:
        raise ValueError(
            "Model artifact fingerprint mismatch."
        )

    if train_df is not None:
        actual_train_ids = set(_normalize_ids(train_df))
        expected_train_ids = set(
            manifest["split"]["training_record_ids"]
        )

        if actual_train_ids != expected_train_ids:
            raise ValueError(
                "Training record IDs do not match the manifest."
            )

    if test_df is not None:
        actual_test_ids = set(_normalize_ids(test_df))
        expected_test_ids = set(
            manifest["split"]["testing_record_ids"]
        )

        if actual_test_ids != expected_test_ids:
            raise ValueError(
                "Testing record IDs do not match the manifest."
            )
