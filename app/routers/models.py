"""Model management endpoints: catalog, download, hot-switch (protected)."""

from fastapi import APIRouter, Depends, HTTPException, Query

from src import get_loaded_pipeline, get_model_manager, get_pipeline, settings

from ..deps import verify_token
from ..schemas import DownloadModelRequest, SwitchModelRequest

router = APIRouter(tags=["Model Management"], dependencies=[Depends(verify_token)])


@router.get("/models")
async def list_models(refresh_remote: bool = Query(True, description="Query Hugging Face Hub live")):
    """
    List available face detection and recognition models from Hugging Face Hub.
    Returns download status, file sizes, configurations, and defaults.
    """
    mgr = get_model_manager()
    return mgr.list_available_models(refresh_remote=refresh_remote)


@router.post("/models/download")
async def download_model(req: DownloadModelRequest):
    """
    Explicitly download a model from Hugging Face Hub to local disk.
    """
    mgr = get_model_manager()
    try:
        path = mgr.ensure_model(req.model_id, force_download=req.force)
        return {
            "status": "success",
            "model_id": req.model_id,
            "path": path,
            "message": "Model downloaded and ready."
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))



@router.post("/models/switch")
async def switch_pipeline_models(req: SwitchModelRequest):
    """
    Dynamically reload the active detection / recognition models in memory.
    """
    try:
        mgr = get_model_manager()
        current = get_loaded_pipeline()
        current_det = current.det_model_path if current else (settings.det_model_path or mgr.get_default_model("face_detection"))
        current_rec = current.rec_model_path if current else (settings.rec_model_path or mgr.get_default_model("face_recognition"))

        pipeline = get_pipeline(
            det_model_path=req.det_model or current_det,
            rec_model_path=req.rec_model or current_rec,
            conf_threshold=req.conf_threshold,
            iou_threshold=req.iou_threshold,
            force_reload=True
        )
        return {
            "status": "success",
            "active_det_model": pipeline.det_model_path,
            "active_rec_model": pipeline.rec_model_path,
            "message": "Pipeline successfully switched to new models."
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
