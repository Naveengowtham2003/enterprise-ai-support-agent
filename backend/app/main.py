
from fastapi import FastAPI

from backend.app.core.config import settings
from backend.app.api.v1.tickets import router as tickets_router

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    debug=settings.DEBUG,
)

app.include_router(
    tickets_router,
    prefix="/api/v1",
)


@app.get("/")
def root():
    return {
        "application": settings.APP_NAME,
        "status": "running",
        "version": settings.APP_VERSION,
        "environment": settings.APP_ENV,
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "backend",
    }
