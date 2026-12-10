
import logging

from backend.app.core.logging import RequestIDFilter
from backend.app.core.request_context import request_id_var


def test_request_id_filter_attaches_request_id():
    request_id = "test-request-123"

    token = request_id_var.set(request_id)

    try:
        record = logging.LogRecord(
            name="test_logger",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="Test message",
            args=(),
            exc_info=None,
        )

        request_filter = RequestIDFilter()

        assert request_filter.filter(record) is True
        assert record.request_id == request_id

    finally:
        request_id_var.reset(token)


def test_request_id_filter_uses_default_value():
    token = request_id_var.set("-")

    try:
        record = logging.LogRecord(
            name="test_logger",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="Test message",
            args=(),
            exc_info=None,
        )

        request_filter = RequestIDFilter()

        assert request_filter.filter(record) is True
        assert record.request_id == "-"

    finally:
        request_id_var.reset(token)
