import logging
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from backend.app.core.config import settings
from backend.app.core.logging import setup_logging
from backend.app.core.exceptions import ApplicationError
#from backend.app.api.exception_handlers import application_exception_handler
from backend.app.api.exception_handlers import (
    application_exception_handler,
    validation_exception_handler,
)
from fastapi.exceptions import RequestValidationError
from backend.app.api.v1.tickets import router as tickets_router
from backend.app.core.request_context import request_id_var


# Initialize application logging
setup_logging()

logger = logging.getLogger(__name__)

# Initialize FastAPI application
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    debug=settings.DEBUG,
)

app.add_exception_handler(
    ApplicationError,
    application_exception_handler,
)

app.add_exception_handler(
    RequestValidationError,
    validation_exception_handler,
)

app.include_router(
    tickets_router,
    prefix="/api/v1",
)


# Log every incoming HTTP request

@app.middleware("http")
async def log_requests(request: Request, call_next):
    # Generate a unique ID for this HTTP request.
    request_id = str(uuid.uuid4())

    # Store it in the current execution context.
    token = request_id_var.set(request_id)

    start_time = time.perf_counter()

    try:
        response = await call_next(request)

        duration = (time.perf_counter() - start_time) * 1000

        # Return the request ID to the API consumer.
        response.headers["X-Request-ID"] = request_id

        logger.info(
            "HTTP request completed | method=%s | path=%s | "
            "status_code=%s | duration_ms=%.2f",
            request.method,
            request.url.path,
            response.status_code,
            duration,
        )

        return response

    except Exception:
        logger.exception(
            "Unhandled request exception | method=%s | path=%s",
            request.method,
            request.url.path,
        )

        response = JSONResponse(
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

        return response
    finally:
        # Restore the previous execution context.
        request_id_var.reset(token)


@app.get("/")
def root():
    logger.info("Root endpoint accessed")

    return {
        "application": settings.APP_NAME,
        "status": "running",
        "version": settings.APP_VERSION,
        "environment": settings.APP_ENV,
    }


@app.get("/health")
def health_check():
    logger.info("Health endpoint accessed")

    return {
        "status": "healthy",
        "service": "backend",
    }
