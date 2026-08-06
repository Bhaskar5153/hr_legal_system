import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api import router

logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="LegalHR Indian Labour Law Assistant",
    version="1.0.0",
    description="Citation-first RAG API backed by Vertex AI.",
)
app.include_router(router)

static_dir = Path(__file__).parent / "static"
app.mount("/", StaticFiles(directory=static_dir, html=True), name="frontend")
