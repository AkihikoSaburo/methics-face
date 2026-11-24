"""System endpoints: health / readiness probe (public)."""

from fastapi import APIRouter

from src import get_loaded_pipeline, get_model_manager, settings

from ..deps import uptime_seconds
from ..schemas import HealthResponse

router = APIRouter(tags=["System"])


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check / readiness probe."""
    pipeline = get_loaded_pipeline()
    is_ready = pipeline is not None
    mgr = get_model_manager()
    default_det = settings.det_model_path or mgr.get_default_model("face_detection")
    default_rec = settings.rec_model_path or mgr.get_default_model("face_recognition")
    return HealthResponse(
        status="ok" if is_ready else "initializing",
        uptime_seconds=round(uptime_seconds(), 2),
        model_loaded=is_ready,
        det_model=pipeline.det_model_path if pipeline else default_det,
        rec_model=pipeline.rec_model_path if pipeline else default_rec,
        runtime=pipeline.runtime if pipeline else None,
    )
