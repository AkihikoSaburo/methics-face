"""Pydantic request/response schemas for all endpoints."""

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class EmbedResponse(BaseModel):
    embedding: List[float]
    confidence: float
    processing_time_ms: float


class HealthResponse(BaseModel):
    status: str
    uptime_seconds: float
    model_loaded: bool
    det_model: str
    rec_model: str
    runtime: Optional[Dict[str, str]] = None  # e.g. {"face_detection": "openvino:CPU", ...}; null while initializing


class DownloadModelRequest(BaseModel):
    model_id: str = Field(..., description="Model ID to download from Hugging Face (e.g. face_detection/scrfd_10g.onnx)")
    force: bool = Field(False, description="Force re-download even if already downloaded")


class SwitchModelRequest(BaseModel):
    det_model: Optional[str] = Field(None, description="Detection model ID or relative path")
    rec_model: Optional[str] = Field(None, description="Recognition model ID or relative path")
    conf_threshold: Optional[float] = None
    iou_threshold: Optional[float] = None



class TemplateEmbedding(BaseModel):
    """Embedding (and optional aligned crop) for a single registration photo."""
    embedding: List[float] = Field(
        ..., description="512-dim L2-normalized face vector"
    )
    confidence: float = Field(
        ..., description="Detection confidence of the chosen face"
    )
    aligned_face_b64: Optional[str] = Field(
        None, description="Base64 JPEG of the aligned face crop (if requested)"
    )


class RegisterResponse(BaseModel):
    """Response returned after uploading 1-6 registration photos."""
    student_id: str = Field(
        ..., description="Unique identifier of the student"
    )
    num_templates: int = Field(
        ..., description="Number of templates successfully extracted"
    )
    templates: List[TemplateEmbedding] = Field(
        ..., description="One entry per uploaded image (max 6)"
    )
    processing_time_ms: float = Field(
        ..., description="Total time taken for all images"
    )
