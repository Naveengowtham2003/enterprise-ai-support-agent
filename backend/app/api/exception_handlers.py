
from fastapi import Request
from fastapi.responses import JSONResponse

from backend.app.core.exceptions import ApplicationError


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
