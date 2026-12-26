
from psycopg.conninfo import make_conninfo
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from backend.app.core.config import settings


def build_checkpoint_connection_string() -> str:
    """
    Build a PostgreSQL connection string for LangGraph checkpoints.

    Uses the existing application database configuration.
    Password is read from SecretStr and is never logged.
    """

    return make_conninfo(
        host=settings.DATABASE_HOST,
        port=settings.DATABASE_PORT,
        dbname=settings.DATABASE_NAME,
        user=settings.DATABASE_USER,
        password=settings.DATABASE_PASSWORD.get_secret_value(),
    )


async def create_checkpoint_resources() -> tuple[
    AsyncConnectionPool,
    AsyncPostgresSaver,
]:
    """
    Create and initialise PostgreSQL checkpoint resources.

    The connection pool is opened during application startup.
    The checkpointer creates its required database tables.
    """

    connection_string = build_checkpoint_connection_string()

    pool = AsyncConnectionPool(
        conninfo=connection_string,
        min_size=1,
        max_size=10,
        open=False,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
        },
    )

    try:
        await pool.open(wait=True)

        checkpointer = AsyncPostgresSaver(pool)

        # Creates the checkpoint tables if they do not exist.
        await checkpointer.setup()

        return pool, checkpointer

    except Exception:
        await pool.close()
        raise
