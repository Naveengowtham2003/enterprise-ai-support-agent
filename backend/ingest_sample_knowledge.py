
import hashlib
from io import BytesIO
from pathlib import Path

from sqlalchemy import func, select, text

from backend.app.db.database import SessionLocal
from backend.app.models.user import User
from backend.app.models.document import Document, DocumentChunk
from backend.app.rag.embeddings.embedding_service import EmbeddingService
from backend.app.rag.ingestion.document_loader import load_document
from backend.app.rag.ingestion.ingestion_service import ingest_document
from backend.app.rag.ingestion.text_cleaner import clean_text


SAMPLE_DIR = Path(__file__).resolve().parent / "sample_knowledge"
EXPECTED_DATABASE = "enterprise_ai_support"


def main() -> None:
    files = sorted(SAMPLE_DIR.glob("*.md"))

    if not files:
        raise RuntimeError(f"No Markdown documents found in {SAMPLE_DIR}")

    db = SessionLocal()

    try:
        database_name = db.scalar(text("SELECT current_database()"))

        print(f"Connected database: {database_name}")

        if database_name != EXPECTED_DATABASE:
            raise RuntimeError(
                f"Wrong database. Expected '{EXPECTED_DATABASE}', "
                f"but connected to '{database_name}'."
            )

        # Load the embedding model once and reuse it for every document.
        embedding_service = EmbeddingService(device="cpu")

        for file_path in files:
            file_bytes = file_path.read_bytes()

            # Calculate the hash after applying the same cleaning process
            # used by the ingestion service.
            loaded = load_document(
                file_path.name,
                BytesIO(file_bytes),
            )
            cleaned_content = clean_text(loaded["content"])
            content_hash = hashlib.sha256(
                cleaned_content.encode("utf-8")
            ).hexdigest()

            existing = db.scalar(
                select(Document).where(
                    Document.content_hash == content_hash
                )
            )

            if existing:
                print(
                    f"SKIPPED: {file_path.name} "
                    f"(already ingested as {existing.id})"
                )
                continue

            document = ingest_document(
                db=db,
                filename=file_path.name,
                file=BytesIO(file_bytes),
                embedding_service=embedding_service,
            )

            chunk_count = db.scalar(
                select(func.count(DocumentChunk.id)).where(
                    DocumentChunk.document_id == document.id
                )
            )

            print(
                f"INGESTED: {file_path.name} | "
                f"Document ID: {document.id} | "
                f"Chunks: {chunk_count}"
            )

        total_documents = db.scalar(
            select(func.count(Document.id))
        )
        total_chunks = db.scalar(
            select(func.count(DocumentChunk.id))
        )

        print("\nIngestion summary")
        print("-----------------")
        print(f"Total documents in database: {total_documents}")
        print(f"Total chunks in database: {total_chunks}")
        print("Ingestion process completed.")

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()


if __name__ == "__main__":
    main()
