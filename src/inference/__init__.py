"""Inference layer: runtime backends, model management, detector/recognizer adapters."""

from .backend import InferenceBackend, OpenVINOBackend, OnnxRuntimeBackend, create_backend
from .model_manager import ModelManager, get_model_manager
from .detectors import Detector, SCRFDDetector, get_detector_class
from .recognizers import Recognizer, FaceRecognizer, ArcFaceRecognizer, get_recognizer_class

__all__ = [
    "InferenceBackend", "OpenVINOBackend", "OnnxRuntimeBackend", "create_backend",
    "ModelManager", "get_model_manager",
    "Detector", "SCRFDDetector", "get_detector_class",
    "Recognizer", "FaceRecognizer", "ArcFaceRecognizer", "get_recognizer_class",
]
