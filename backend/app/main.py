
import logging
import time

from fastapi import FastAPI, Request

from backend.app.core.config import settings
from backend.app.core.logging import setup_logging
from backend.app.core.exceptions import ApplicationError
from backend.app.api.exception_handlers import application_exception_handler
from backend.app.api.v1.tickets import router as tickets_router


# Initialize application logging
setup_logging()

logger = logging.getLogger(__name__)

# Initialize FastAPI application
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    debug=settings.DEBUG,
)


# Log every incoming HTTP request
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.perf_counter()

    try:
        response = await call_next(request)

    except Exception:
        logger.exception(
            "Unhandled request exception | method=%s | path=%s",
            request.method,
            request.url.path,
        )
        raise

    duration = (time.perf_counter() - start_time) * 1000

    logger.info(
        "HTTP request completed | method=%s | path=%s | "
        "status_code=%s | duration_ms=%.2f",
        request.method,
        request.url.path,
        response.status_code,
        duration,
    )

    return response


# Register application exception handler
app.add_exception_handler(
    ApplicationError,
    application_exception_handler,
)

# Register API routes
app.include_router(
    tickets_router,
    prefix="/api/v1",
)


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
