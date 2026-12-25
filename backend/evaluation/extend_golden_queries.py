
import json
import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVALUATION_DIR = PROJECT_ROOT / "backend" / "evaluation"
KNOWLEDGE_DIR = PROJECT_ROOT / "backend" / "sample_knowledge"

DATASET_PATH = EVALUATION_DIR / "golden_queries.json"
BACKUP_PATH = EVALUATION_DIR / "golden_queries.before_expansion.json"


NEW_QUERIES = [
    # EMAIL: supported
    {
        "id": "EMAIL-001",
        "query": "Where can I access my corporate email?",
        "expected_document": "email_troubleshooting.md",
        "required_evidence": [
            "official webmail portal",
            "company-issued email address"
        ]
    },
    {
        "id": "EMAIL-002",
        "query": "My company emails are not synchronizing. What should I check?",
        "expected_document": "email_troubleshooting.md",
        "required_evidence": [
            "internet connection is working",
            "refresh or synchronization option"
        ]
    },
    {
        "id": "EMAIL-003",
        "query": "My outgoing emails are stuck. How can I troubleshoot this?",
        "expected_document": "email_troubleshooting.md",
        "required_evidence": [
            "recipient email address is correct",
            "Retry sending the message"
        ]
    },
    {
        "id": "EMAIL-004",
        "query": "How should I report a suspicious corporate email?",
        "expected_document": "email_troubleshooting.md",
        "required_evidence": [
            "approved security reporting process",
            "Never share company email passwords"
        ]
    },

    # LAPTOP: supported
    {
        "id": "LAPTOP-001",
        "query": "My company laptop has become very slow. What should I do?",
        "expected_document": "laptop_support.md",
        "required_evidence": [
            "Close applications that are not currently required",
            "restart the laptop"
        ]
    },
    {
        "id": "LAPTOP-002",
        "query": "My work laptop will not turn on. What should I check?",
        "expected_document": "laptop_support.md",
        "required_evidence": [
            "power adapter is securely connected",
            "power outlet is working"
        ]
    },
    {
        "id": "LAPTOP-003",
        "query": "My laptop camera and microphone are not working. How can I fix them?",
        "expected_document": "laptop_support.md",
        "required_evidence": [
            "permission to access the device",
            "correct camera or microphone is selected"
        ]
    },
    {
        "id": "LAPTOP-004",
        "query": "What should I do if a company laptop update repeatedly fails?",
        "expected_document": "laptop_support.md",
        "required_evidence": [
            "approved update mechanism",
            "displayed error message"
        ]
    },

    # PRINTER: supported
    {
        "id": "PRINTER-001",
        "query": "The office printer is not responding. What should I check?",
        "expected_document": "printer_support.md",
        "required_evidence": [
            "printer is powered on",
            "correct printer is selected"
        ]
    },
    {
        "id": "PRINTER-002",
        "query": "My print jobs are stuck in the queue. How can I resolve this?",
        "expected_document": "printer_support.md",
        "required_evidence": [
            "Open the printer queue",
            "Cancel duplicate or failed jobs if permitted"
        ]
    },
    {
        "id": "PRINTER-003",
        "query": "How do I safely clear a paper jam?",
        "expected_document": "printer_support.md",
        "required_evidence": [
            "Remove visible jammed paper carefully",
            "incorrectly loaded or damaged paper"
        ]
    },
    {
        "id": "PRINTER-004",
        "query": "My office printer produces faded or unclear pages. What should I check?",
        "expected_document": "printer_support.md",
        "required_evidence": [
            "low toner or ink",
            "Print a test page"
        ]
    },

    # SOFTWARE: supported
    {
        "id": "SOFTWARE-001",
        "query": "How can I request access to software needed for my job?",
        "expected_document": "software_access.md",
        "required_evidence": [
            "approved IT service request process",
            "Business purpose and intended use"
        ]
    },
    {
        "id": "SOFTWARE-002",
        "query": "Who reviews and approves employee software access requests?",
        "expected_document": "software_access.md",
        "required_evidence": [
            "employee's manager, software owner, or IT department",
            "approval process"
        ]
    },
    {
        "id": "SOFTWARE-003",
        "query": "My approved application will not install. What should I do?",
        "expected_document": "software_access.md",
        "required_evidence": [
            "approved software distribution method",
            "installation error message"
        ]
    },
    {
        "id": "SOFTWARE-004",
        "query": "What should I do if my company software license is unavailable?",
        "expected_document": "software_access.md",
        "required_evidence": [
            "license is unavailable or expired",
            "license verification"
        ]
    },

    # SECURITY: supported
    {
        "id": "SECURITY-001",
        "query": "I received a suspicious email with an unexpected link. What should I do?",
        "expected_document": "security_incident_reporting.md",
        "required_evidence": [
            "Do not click unexpected links",
            "Do not open suspicious attachments"
        ]
    },
    {
        "id": "SECURITY-002",
        "query": "What should I do if my company laptop is lost or stolen?",
        "expected_document": "security_incident_reporting.md",
        "required_evidence": [
            "Report the incident immediately",
            "device asset identifier"
        ]
    },
    {
        "id": "SECURITY-003",
        "query": "My company endpoint protection tool has displayed a security alert. What should I do?",
        "expected_document": "security_incident_reporting.md",
        "required_evidence": [
            "Record the alert message",
            "disabling the security control"
        ]
    },
    {
        "id": "SECURITY-004",
        "query": "What information should I include when reporting a security incident?",
        "expected_document": "security_incident_reporting.md",
        "required_evidence": [
            "brief description of what happened",
            "approximate time the incident was noticed"
        ]
    },

    # NEW UNSUPPORTED / HARD NEGATIVES
    {
        "id": "OOS-017",
        "query": "What is the maximum storage quota for each employee's corporate mailbox?",
        "expected_document": None,
        "required_evidence": []
    },
    {
        "id": "OOS-018",
        "query": "How long does the company retain deleted employee emails?",
        "expected_document": None,
        "required_evidence": []
    },
    {
        "id": "OOS-019",
        "query": "How many years is a company laptop covered by warranty?",
        "expected_document": None,
        "required_evidence": []
    },
    {
        "id": "OOS-020",
        "query": "What is the official replacement policy for an employee laptop?",
        "expected_document": None,
        "required_evidence": []
    },
    {
        "id": "OOS-021",
        "query": "What is the network IP address of the office printer?",
        "expected_document": None,
        "required_evidence": []
    },
    {
        "id": "OOS-022",
        "query": "How many pages can an employee print per month?",
        "expected_document": None,
        "required_evidence": []
    },
    {
        "id": "OOS-023",
        "query": "What is the annual subscription price of the company's approved software?",
        "expected_document": None,
        "required_evidence": []
    },
    {
        "id": "OOS-024",
        "query": "What is the guaranteed response time for a critical security incident?",
        "expected_document": None,
        "required_evidence": []
    }
]


def validate_dataset(records):
    errors = []

    ids = [record.get("id") for record in records]

    if len(ids) != len(set(ids)):
        errors.append("Duplicate query IDs found.")

    if len(records) != 56:
        errors.append(f"Expected 56 records, found {len(records)}.")

    supported = [
        record for record in records
        if record.get("expected_document") is not None
    ]

    unsupported = [
        record for record in records
        if record.get("expected_document") is None
    ]

    if len(supported) != 32:
        errors.append(f"Expected 32 supported queries, found {len(supported)}.")

    if len(unsupported) != 24:
        errors.append(
            f"Expected 24 unsupported queries, found {len(unsupported)}."
        )

    for record in records:
        if not record.get("id") or not record.get("query"):
            errors.append(f"Missing ID or query: {record}")

        evidence = record.get("required_evidence")

        if not isinstance(evidence, list):
            errors.append(f"Evidence must be a list: {record.get('id')}")
            continue

        expected_document = record.get("expected_document")

        if expected_document is None:
            if evidence:
                errors.append(
                    f"Unsupported query has evidence: {record['id']}"
                )
            continue

        if not evidence:
            errors.append(
                f"Supported query has no evidence: {record['id']}"
            )
            continue

        document_path = KNOWLEDGE_DIR / expected_document

        if not document_path.exists():
            errors.append(
                f"Expected document does not exist: {expected_document}"
            )
            continue

        document_text = document_path.read_text(
            encoding="utf-8"
        ).casefold()

        for phrase in evidence:
            if phrase.casefold() not in document_text:
                errors.append(
                    f"Evidence phrase not found for {record['id']}: {phrase}"
                )

    return errors, len(supported), len(unsupported)


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list):
        raise ValueError("Golden dataset must contain a JSON list.")

    if len(records) != 28:
        raise ValueError(
            f"Expected the original 28 records, found {len(records)}. "
            "Review the dataset before expanding it."
        )

    existing_ids = {record["id"] for record in records}
    new_ids = {record["id"] for record in NEW_QUERIES}

    if len(new_ids) != len(NEW_QUERIES):
        raise ValueError("The new query definitions contain duplicate IDs.")

    if existing_ids.intersection(new_ids):
        raise ValueError("Some new query IDs already exist in the dataset.")

    expanded_records = records + NEW_QUERIES

    errors, supported_count, unsupported_count = validate_dataset(
        expanded_records
    )

    if errors:
        print("DATASET VALIDATION FAILED")
        for error in errors:
            print("-", error)
        raise SystemExit(1)

    if not BACKUP_PATH.exists():
        shutil.copy2(DATASET_PATH, BACKUP_PATH)

    with DATASET_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            expanded_records,
            file,
            indent=2,
            ensure_ascii=False
        )
        file.write("\n")

    print("=" * 60)
    print("GOLDEN DATASET EXPANSION SUCCESSFUL")
    print("=" * 60)
    print("Original queries preserved:", len(records))
    print("New queries added:", len(NEW_QUERIES))
    print("Total queries:", len(expanded_records))
    print("Supported queries:", supported_count)
    print("Unsupported queries:", unsupported_count)
    print("Unique IDs:", len({r["id"] for r in expanded_records}))
    print("Evidence validation: PASSED")
    print("Backup:", BACKUP_PATH)
    print("Updated:", DATASET_PATH)


if __name__ == "__main__":
    main()
