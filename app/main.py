"""
FastAPI Face Recognition API
=============================
REST API endpoints for SCRFD face detection and ArcFace face recognition.
Integrated with Hugging Face Hub for real-time model cataloging & on-demand downloads.
Designed as a microservice backend for an attendance system.

Endpoints:
  POST /scans            — Attendance scan from an IoT camera (HMAC-signed, accepted/retake)
  POST /devices/ping     — IoT connectivity check (HMAC-signed), stores last_seen
  POST /identify         — Identify the student in an attendance photo (1:N, returns NIM + status)
  POST /register         — Enroll a NIM from a short video into the service DB
  POST /register-image   — Enroll a NIM from 1-6 photos into the service DB (fail-fast)
  GET  /subjects/{nim}   — Enrollment info of a NIM (twins, embedding count per model)
  DELETE /subjects/{nim} — Delete a NIM and its embeddings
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
from src.db import close_pool, init_pool
from src.enrollment import EnrollmentConfig
from src.scan import start_worker, stop_worker

from . import deps
from .routers import devices, identify, models, register, scans, subjects, system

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
    if not settings.device_secret:
        logger.warning("DEVICE_SECRET is not configured. POST /scans will reject every request.")
    # Fail fast on invalid enrollment settings (e.g. ENROLL_CAMERA_RESOLUTION).
    camera = EnrollmentConfig.from_settings().camera
    logger.info(
        "Enrollment camera profile: %s",
        f"{camera.width}x{camera.height}, jpeg={camera.jpeg_quality or 'off'}"
        if camera.enabled else "off",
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

    # Fail fast if the database is unreachable (restart policy / depends_on handle retries).
    init_pool()
    # Sends stored scan results to the web service (no-op if FACE_RESULTS_URL is empty).
    start_worker()

    yield
    logger.info("Shutting down Face Recognition API...")
    stop_worker()
    close_pool()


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
app.include_router(scans.router)
app.include_router(devices.router)
app.include_router(identify.router)
app.include_router(register.router)
app.include_router(subjects.router)
