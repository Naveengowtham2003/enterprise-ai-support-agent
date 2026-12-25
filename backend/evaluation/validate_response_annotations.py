import json
from pathlib import Path

GOLDEN_FILE = Path(__file__).resolve().parent / "golden_queries.json"

EXPECTED_BEHAVIORS = {
    "answer",
    "answer_with_limitation",
    "abstain",
    "out_of_scope",
}

REQUIRED_FIELDS = {
    "expected_response_behavior",
    "expected_answer_points",
    "must_not_claim",
}


def main():
    with GOLDEN_FILE.open("r", encoding="utf-8") as file:
        records = json.load(file)

    annotated = 0
    errors = []

    for record in records:
        record_id = record.get("id", "<unknown>")
        present_fields = REQUIRED_FIELDS.intersection(record)

        if not present_fields:
            continue

        annotated += 1

        missing = REQUIRED_FIELDS - set(record)
        if missing:
            errors.append(f"{record_id}: missing fields {sorted(missing)}")
            continue

        behavior = record["expected_response_behavior"]

        if behavior not in EXPECTED_BEHAVIORS:
            errors.append(f"{record_id}: invalid behavior '{behavior}'")

        if not isinstance(record["expected_answer_points"], list):
            errors.append(f"{record_id}: expected_answer_points must be a list")

        if not isinstance(record["must_not_claim"], list):
            errors.append(f"{record_id}: must_not_claim must be a list")

        if not all(
            isinstance(item, str) and item.strip()
            for item in record["expected_answer_points"]
        ):
            errors.append(f"{record_id}: invalid expected_answer_points entries")

        if not all(
            isinstance(item, str) and item.strip()
            for item in record["must_not_claim"]
        ):
            errors.append(f"{record_id}: invalid must_not_claim entries")

    print(f"Total golden queries: {len(records)}")
    print(f"Annotated records: {annotated}")
    print(f"Unannotated records: {len(records) - annotated}")

    if errors:
        print("\nVALIDATION FAILED")
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)

    print("\nVALIDATION PASSED")


if __name__ == "__main__":
    main()