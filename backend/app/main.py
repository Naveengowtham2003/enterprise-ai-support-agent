import logging
import time
import uuid

from backend.app.api.v1.agent import router as agent_router

from contextlib import asynccontextmanager
from backend.app.api.v1.answers import router as answers_router
from backend.app.mcp.client_manager import MCPClientManager

from backend.app.llm import create_llm_provider

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError

from backend.app.api.exception_handlers import (
    application_exception_handler,
    global_exception_handler,
    validation_exception_handler,
)
from backend.app.api.v1.llm import router as llm_router
from backend.app.api.v1.tickets import router as tickets_router
from backend.app.core.config import settings
from backend.app.core.exceptions import ApplicationError
from backend.app.core.logging import setup_logging
from backend.app.core.request_context import request_id_var
from backend.app.api.v1.auth import router as auth_router
from backend.app.db.checkpointer import create_checkpoint_resources
from backend.app.agents.workflow import build_support_agent
# Initialize application logging
setup_logging()

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application-wide resources."""

    provider = None
    mcp_manager = None
    checkpoint_pool = None

    try:
        provider = create_llm_provider()
        mcp_manager = MCPClientManager()

        app.state.llm_provider = provider
        app.state.mcp_client_manager = mcp_manager

        logger.info(
            "LLM provider initialized | provider=%s",
            settings.LLM_PROVIDER,
        )

        logger.info("MCP client manager initialized.")

        checkpoint_pool, checkpointer = (
            await create_checkpoint_resources()
        )

        app.state.checkpoint_pool = checkpoint_pool
        app.state.checkpointer = checkpointer

        logger.info(
            "PostgreSQL LangGraph checkpointer initialized."
        )

        app.state.support_agent = build_support_agent(
            checkpointer=checkpointer,
        )

        logger.info("Checkpoint-enabled support agent initialized.")

        yield

    finally:
        # Close resources in reverse order of initialization.
        try:
            if checkpoint_pool is not None:
                await checkpoint_pool.close()
                logger.info(
                    "PostgreSQL checkpoint pool closed."
                )
        finally:
            try:
                if mcp_manager is not None:
                    await mcp_manager.close()
                    logger.info(
                        "MCP client resources closed."
                    )
            finally:
                if provider is not None:
                    await provider.close()
                    logger.info(
                        "LLM provider resources closed."
                    )

# Initialize FastAPI application
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    debug=False,
    lifespan=lifespan,
)

app.include_router(
    answers_router,
    prefix="/api/v1",
)

app.add_exception_handler(
    ApplicationError,
    application_exception_handler,
)

app.add_exception_handler(
    RequestValidationError,
    validation_exception_handler,
)

app.add_exception_handler(
    Exception,
    global_exception_handler,
)

app.include_router(
    tickets_router,
    prefix="/api/v1",
)

app.include_router(
    auth_router,
    prefix="/api/v1",
)

app.include_router(
    llm_router,
    prefix="/api/v1",
)

app.include_router(
    agent_router,
    prefix="/api/v1",
)

# Log every incoming HTTP request

@app.middleware("http")
async def log_requests(request: Request, call_next):
    request_id = str(uuid.uuid4())

    # Store the ID in both locations.
    request.state.request_id = request_id
    token = request_id_var.set(request_id)

    start_time = time.perf_counter()

    try:
        response = await call_next(request)

        duration = (time.perf_counter() - start_time) * 1000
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
    finally:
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
