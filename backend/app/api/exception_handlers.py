
from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from backend.app.core.exceptions import ApplicationError

import logging

from backend.app.core.request_context import request_id_var

logger = logging.getLogger(__name__)
async def application_exception_handler(
    request: Request,
    exc: ApplicationError,
) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "code": exc.code,
                "message": exc.message,
                "details": None,
            }
        },
    )


async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:

    validation_details = []

    for error in exc.errors():
        location = error.get("loc", ())

        # Remove the request source, such as body or query.
        field_parts = [
            str(part)
            for part in location
            if part not in {"body", "query", "path", "header", "cookie"}
        ]

        field_name = ".".join(field_parts) or "request"

        validation_details.append(
            {
                "field": field_name,
                "message": error["msg"],
            }
        )

    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "code": "VALIDATION_ERROR",
                "message": "Request validation failed.",
                "details": validation_details,
            }
        },
    )
async def global_exception_handler(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    request_id = getattr(request.state, "request_id", "-")

    # Restore the request ID context for structured logging.
    token = request_id_var.set(request_id)

    try:
        logger.error(
            "Unhandled request exception | method=%s | path=%s",
            request.method,
            request.url.path,
            exc_info=(type(exc), exc, exc.__traceback__),
        )

        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "INTERNAL_SERVER_ERROR",
                    "message": "An unexpected error occurred.",
                    "details": None,
                }
            },
            headers={
                "X-Request-ID": request_id,
            },
        )

    finally:
        request_id_var.reset(token)