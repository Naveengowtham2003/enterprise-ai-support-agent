
from fastapi import FastAPI

app = FastAPI(
    title="Enterprise AI Support & Operations Agent",
    description=(
        "AI-powered enterprise incident investigation "
        "and support automation platform."
    ),
    version="0.1.0",
)

@app.get("/")
async def root():
    return {
        "application": "Enterprise AI Support Agent",
        "status": "running",
        "version": "0.1.0",
    }

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "backend",
    }