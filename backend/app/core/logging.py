
import logging
import sys

from backend.app.core.config import settings
from backend.app.core.request_context import request_id_var


class RequestIDFilter(logging.Filter):
    """Attach the current request ID to every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


def setup_logging() -> None:
    log_level = logging.DEBUG if settings.DEBUG else logging.INFO

    handler = logging.StreamHandler(sys.stdout)
    handler.addFilter(RequestIDFilter())

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | "
        "%(name)s | request_id=%(request_id)s | %(message)s"
    )

    handler.setFormatter(formatter)

    logging.basicConfig(
        level=log_level,
        handlers=[handler],
        force=True,
    )
