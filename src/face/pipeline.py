"""
Integrated Face Detection and Recognition Pipeline.
Uses SCRFD face detector (with 5-point landmarks) and ArcFace recognizer.
"""

import logging
import threading
from typing import List, Dict, Any, Optional
import numpy as np

from .aligner import FaceAligner
from ..config import settings
from ..inference import (
    Detector,
    Recognizer,
    get_detector_class,
    get_model_manager,
    get_recognizer_class,
)

logger = logging.getLogger(__name__)


class FacePipeline:
    """
    High-level orchestrator connecting SCRFD Face Detection,
    Face Alignment (5-point landmark similarity transform),
    and ArcFace Feature Recognition.

    SCRFD outputs 5-point facial landmarks which are used for precise
    similarity-transform alignment into ArcFace 112x112 canonical space.
    Auto-downloads models from Hugging Face if not available locally.
    """

    def __init__(
        self,
        det_model_path: Optional[str] = None,
        rec_model_path: Optional[str] = None,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None
    ):
        model_mgr = get_model_manager()

        # Resolve detection model (priority: param -> env settings -> models_config.json default)
        det_id = det_model_path or settings.det_model_path or model_mgr.get_default_model("face_detection")
        self.det_model_path = model_mgr.ensure_model(det_id, category="face_detection")
        det_cfg = model_mgr.get_model_config(self.det_model_path, category="face_detection")

        self.conf_threshold = conf_threshold if conf_threshold is not None else det_cfg.get("conf_threshold", settings.conf_threshold)
        self.iou_threshold = iou_threshold if iou_threshold is not None else det_cfg.get("iou_threshold", settings.iou_threshold)
        input_size = int(det_cfg.get("input_size", 640))

        det_cls = get_detector_class(det_cfg.get("architecture", "scrfd"))
        logger.info(f"Initializing {det_cls.__name__} from: {self.det_model_path}")
        self.detector: Detector = det_cls(
            self.det_model_path,
            input_size=input_size,
            conf_threshold=self.conf_threshold,
            iou_threshold=self.iou_threshold
        )

        # Resolve recognition model (priority: param -> env settings -> models_config.json default)
        rec_id = rec_model_path or settings.rec_model_path or model_mgr.get_default_model("face_recognition")
        self.rec_model_path = model_mgr.ensure_model(rec_id, category="face_recognition")
        rec_cfg = model_mgr.get_model_config(self.rec_model_path, category="face_recognition")

        raw_size = rec_cfg.get("input_size", (settings.aligned_face_size, settings.aligned_face_size))
        if isinstance(raw_size, list):
            self.rec_input_size = (int(raw_size[0]), int(raw_size[1]))
        elif isinstance(raw_size, (int, float)):
            self.rec_input_size = (int(raw_size), int(raw_size))
        else:
            self.rec_input_size = tuple(raw_size)

        self.norm_type = rec_cfg.get("norm_type", "insightface")

        logger.info(f"Initializing Face Aligner (target size: {self.rec_input_size})")
        self.aligner = FaceAligner(output_size=self.rec_input_size)

        rec_cls = get_recognizer_class(rec_cfg.get("architecture", "insightface"))
        logger.info(f"Initializing {rec_cls.__name__} ({self.rec_input_size}, norm={self.norm_type}) from: {self.rec_model_path}")
        self.recognizer: Recognizer = rec_cls(
            self.rec_model_path,
            input_size=self.rec_input_size,
            norm_type=self.norm_type
        )

    @property
    def runtime(self) -> Dict[str, str]:
        """Active inference runtime per model, e.g. {'face_detection': 'openvino:CPU', ...}."""
        return {
            "face_detection": self.detector.backend.describe(),
            "face_recognition": self.recognizer.backend.describe(),
        }

    def process_image(
        self,
        img_bgr: np.ndarray,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        Detect, align, and extract face embeddings for all faces in image.

        Uses SCRFD 5-point landmarks for similarity-transform alignment
        into ArcFace 112x112 canonical coordinate space.
        Falls back to bbox-based alignment if landmarks are unavailable.
        """
        boxes, scores, landmarks = self.detector.detect(
            img_bgr,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold
        )

        results = []

        for i, (box, score) in enumerate(zip(boxes, scores)):
            # Prefer landmark-based alignment, fallback to bbox
            lmk = landmarks[i] if landmarks is not None and len(landmarks) > i else None
            aligned_face = self.aligner.align(img_bgr, bbox=box, landmarks=lmk)
            embedding = self.recognizer.extract_embedding(aligned_face)

            result_entry: Dict[str, Any] = {
                "bbox": box.tolist(),
                "confidence": float(score),
                "aligned_face": aligned_face,
                "embedding": embedding
            }
            if lmk is not None:
                result_entry["landmarks"] = lmk.tolist()

            results.append(result_entry)

        return results




# ============================================================================
# Thread-Safe Singleton Pipeline Loader (for API / application reuse)
# ============================================================================
_pipeline_instance: Optional[FacePipeline] = None
_pipeline_lock = threading.Lock()


def get_pipeline(
    det_model_path: Optional[str] = None,
    rec_model_path: Optional[str] = None,
    conf_threshold: Optional[float] = None,
    iou_threshold: Optional[float] = None,
    force_reload: bool = False
) -> FacePipeline:
    """
    Return a thread-safe singleton FacePipeline instance.
    Models are loaded once and reused across requests unless force_reload is True.
    """
    global _pipeline_instance
    with _pipeline_lock:
        if _pipeline_instance is None or force_reload:
            _pipeline_instance = FacePipeline(
                det_model_path=det_model_path,
                rec_model_path=rec_model_path,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
            )
    return _pipeline_instance


def get_loaded_pipeline() -> Optional[FacePipeline]:
    """Return the current pipeline singleton without creating one (None if not loaded yet)."""
    return _pipeline_instance
