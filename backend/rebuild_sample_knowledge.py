
from pathlib import Path

from sqlalchemy import func, select, text

from backend.app.db.database import SessionLocal
from backend.app.models.document import Document, DocumentChunk
from backend.app.db.database import SessionLocal
from backend.app.models.user import User
from backend.app.models.document import Document, DocumentChunk
from backend.app.repositories.document_repository import delete_document
from backend.app.rag.embeddings.embedding_service import EmbeddingService
from backend.app.rag.ingestion.ingestion_service import ingest_document


SAMPLE_DIR = Path(__file__).resolve().parent / "sample_knowledge"
EXPECTED_DATABASE = "enterprise_ai_support"
EXPECTED_CHUNK_COUNT = 20


def main() -> None:
    files = sorted(SAMPLE_DIR.glob("*.md"))

    if not files:
        raise RuntimeError(f"No Markdown documents found in {SAMPLE_DIR}")

    filenames = [file.name for file in files]

    if len(filenames) != len(set(filenames)):
        raise RuntimeError("Duplicate source filenames detected.")

    db = SessionLocal()

    try:
        database_name = db.scalar(text("SELECT current_database()"))

        print(f"Connected database: {database_name}")

        if database_name != EXPECTED_DATABASE:
            raise RuntimeError(
                f"Wrong database. Expected '{EXPECTED_DATABASE}', "
                f"but connected to '{database_name}'."
            )

        # Identify existing sample documents without modifying anything.
        existing_documents = list(
            db.scalars(
                select(Document).where(
                    Document.source_filename.in_(filenames)
                )
            ).all()
        )

        existing_by_name = {}

        for document in existing_documents:
            existing_by_name.setdefault(
                document.source_filename, []
            ).append(document)

        # Refuse to rebuild if any expected source has duplicates
        # or is missing from the existing sample knowledge base.
        for filename in filenames:
            matches = existing_by_name.get(filename, [])

            if len(matches) != 1:
                raise RuntimeError(
                    f"Expected exactly one existing document for "
                    f"'{filename}', found {len(matches)}. "
                    "No changes were made."
                )

        # End the read-only preflight transaction.
        db.rollback()

        print(f"Sample documents to rebuild: {len(files)}")
        print("Preparing embedding model...")

        embedding_service = EmbeddingService(device="cpu")

        rebuilt_documents = []
        rebuilt_chunks = 0

        print("\nStarting atomic rebuild...")

        # All deletions and insertions are committed together.
        with db.begin():
            for filename in filenames:
                old_document = existing_by_name[filename][0]

                if not delete_document(db, old_document.id):
                    raise RuntimeError(
                        f"Could not delete existing document: {filename}"
                    )

            for file_path in files:
                with file_path.open("rb") as file:
                    document = ingest_document(
                        db=db,
                        filename=file_path.name,
                        file=file,
                        embedding_service=embedding_service,
                        commit_transaction=False,
                    )

                chunk_count = db.scalar(
                    select(func.count(DocumentChunk.id)).where(
                        DocumentChunk.document_id == document.id
                    )
                )

                rebuilt_documents.append(document)
                rebuilt_chunks += chunk_count

                print(
                    f"REBUILT: {file_path.name} | "
                    f"Chunks: {chunk_count}"
                )

            if len(rebuilt_documents) != len(files):
                raise RuntimeError(
                    "Rebuilt document count does not match source count."
                )

            if rebuilt_chunks != EXPECTED_CHUNK_COUNT:
                raise RuntimeError(
                    f"Expected {EXPECTED_CHUNK_COUNT} chunks, "
                    f"but generated {rebuilt_chunks}. "
                    "Rolling back rebuild."
                )

            total_documents = db.scalar(
                select(func.count(Document.id))
            )

            total_chunks = db.scalar(
                select(func.count(DocumentChunk.id))
            )

            # This sample database currently contains only these
            # eight documents, so verify the complete inventory.
            if total_documents != len(files):
                raise RuntimeError(
                    f"Expected {len(files)} total documents, "
                    f"found {total_documents}."
                )

            if total_chunks != EXPECTED_CHUNK_COUNT:
                raise RuntimeError(
                    f"Expected {EXPECTED_CHUNK_COUNT} total chunks, "
                    f"found {total_chunks}."
                )

        print("\nAtomic rebuild committed successfully.")

        print("\nRebuild summary")
        print("----------------")
        print(f"Documents rebuilt: {len(rebuilt_documents)}")
        print(f"Chunks generated: {rebuilt_chunks}")
        print(f"Database documents: {total_documents}")
        print(f"Database chunks: {total_chunks}")

    except Exception:
        db.rollback()
        print("\nREBUILD FAILED: transaction rolled back.")
        raise

    finally:
        db.close()


if __name__ == "__main__":
    main()
