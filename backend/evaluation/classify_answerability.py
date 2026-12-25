
import json
from pathlib import Path

DATASET_PATH = Path(__file__).resolve().parent / "golden_queries.json"
BACKUP_PATH = DATASET_PATH.with_name(
    "golden_queries.before_answerability.json"
)

OUT_OF_SCOPE_IDS = {
    "OOS-001",
    "OOS-002",
    "OOS-003",
    "OOS-004",
}

IN_SCOPE_UNANSWERABLE_IDS = {
    "PWD-005", "PWD-006", "PWD-007", "PWD-008",
    "VPN-005", "VPN-006", "VPN-007", "VPN-008",
    "PAY-005", "PAY-006", "PAY-007", "PAY-008",
    "OOS-017", "OOS-018", "OOS-019", "OOS-020",
    "OOS-021", "OOS-022", "OOS-023", "OOS-024",
}


def main():
    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    if not isinstance(data, list) or len(data) != 56:
        raise ValueError("Expected exactly 56 golden queries.")

    ids = [item["id"] for item in data]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate query IDs found.")

    if not OUT_OF_SCOPE_IDS.issubset(ids):
        raise ValueError("Some out-of-scope IDs are missing.")

    if not IN_SCOPE_UNANSWERABLE_IDS.issubset(ids):
        raise ValueError("Some in-scope unsupported IDs are missing.")

    if OUT_OF_SCOPE_IDS & IN_SCOPE_UNANSWERABLE_IDS:
        raise ValueError("Answerability groups overlap.")

    if BACKUP_PATH.exists():
        raise FileExistsError(
            f"Backup already exists: {BACKUP_PATH}"
        )

    # Preserve the original dataset before modifying it.
    BACKUP_PATH.write_text(
        DATASET_PATH.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    for item in data:
        query_id = item["id"]

        if item["expected_document"] is not None:
            item["answerability"] = "answerable"

        elif query_id in OUT_OF_SCOPE_IDS:
            item["answerability"] = "out_of_scope"

        elif query_id in IN_SCOPE_UNANSWERABLE_IDS:
            item["answerability"] = "in_scope_unanswerable"

        else:
            raise ValueError(
                f"Unclassified unsupported query: {query_id}"
            )

    counts = {
        label: sum(
            item["answerability"] == label for item in data
        )
        for label in (
            "answerable",
            "in_scope_unanswerable",
            "out_of_scope",
        )
    }

    if counts != {
        "answerable": 32,
        "in_scope_unanswerable": 20,
        "out_of_scope": 4,
    }:
        raise ValueError(f"Unexpected label distribution: {counts}")

    DATASET_PATH.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("Answerability labels added successfully.")
    print(f"Backup: {BACKUP_PATH}")
    print(f"Updated dataset: {DATASET_PATH}")

    for label, count in counts.items():
        print(f"{label}: {count}")


if __name__ == "__main__":
    main()
