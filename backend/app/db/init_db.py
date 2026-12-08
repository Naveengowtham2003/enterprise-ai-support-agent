from backend.app.db.database import Base, engine
from backend.app.models.ticket import Ticket  # noqa: F401


def create_tables():
    Base.metadata.create_all(bind=engine)
    print("Database tables created successfully.")


if __name__ == "__main__":
    create_tables()