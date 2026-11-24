"""
FastAPI Face Recognition API
=============================
REST API endpoints for SCRFD face detection and ArcFace face recognition.
Integrated with Hugging Face Hub for real-time model cataloging & on-demand downloads.
Designed as a microservice backend for an attendance system.

Endpoints:
  POST /embed            — Extract 512-d face embedding from an image
  POST /register         — Register a student with up to 6 face templates (enrollment)
  GET  /models           — List available models from Hugging Face Hub and local status
  POST /models/download  — Download a model from Hugging Face Hub
  POST /models/switch    — Dynamically switch active detection / recognition models
  GET  /health           — Health check / readiness probe
"""

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src import get_pipeline, settings

from . import deps
from .routers import embed, models, register, system

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lifespan: load models at startup
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    if not settings.api_token:
        logger.warning(
            "API_TOKEN is not configured or empty. All protected endpoints will fail-closed and reject requests."
        )
    logger.info("Initializing Face Recognition Pipeline models...")
    deps.start_time = time.time()
    try:
        get_pipeline(
            det_model_path=settings.det_model_path,
            rec_model_path=settings.rec_model_path,
            conf_threshold=settings.conf_threshold,
            iou_threshold=settings.iou_threshold,
        )
        logger.info(f"Models successfully loaded in {deps.uptime_seconds():.2f}s")
    except Exception as exc:
        logger.exception("Failed to load models during startup")
        raise exc

    yield
    logger.info("Shutting down Face Recognition API...")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Face Recognition API",
    description=(
        "Production-ready REST API for face detection and face recognition with "
        "Hugging Face Hub model auto-downloading and runtime model switching."
    ),
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------
app.include_router(system.router)
app.include_router(models.router)
app.include_router(embed.router)
app.include_router(register.router)
