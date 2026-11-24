"""
methics-face core package.
Face Detection (SCRFD) & Face Recognition (ArcFace), runtime-agnostic.

Re-exports the public API so callers can keep using `from src import ...`.
"""

from .config import settings, Settings
from .inference import (
    ModelManager,
    get_model_manager,
    SCRFDDetector,
    FaceRecognizer,
    ArcFaceRecognizer,
    create_backend,
)
from .face import ARCFACE_DST_112, nms, FaceAligner
from .face.pipeline import FacePipeline, get_pipeline, get_loaded_pipeline

__all__ = [
    "settings",
    "Settings",
    "SCRFDDetector",
    "FaceAligner",
    "FaceRecognizer",
    "ArcFaceRecognizer",
    "FacePipeline",
    "get_pipeline",
    "get_loaded_pipeline",
    "ModelManager",
    "get_model_manager",
    "create_backend",
    "ARCFACE_DST_112",
    "nms",
]
