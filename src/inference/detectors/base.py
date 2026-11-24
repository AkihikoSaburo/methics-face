"""
Detector interface.
Every face detector adapter implements this, so the pipeline never depends
on one specific model (see .agents/rules/project.md).
"""

from abc import ABC, abstractmethod
from typing import Optional, Tuple

import numpy as np

from ..backend import InferenceBackend


class Detector(ABC):
    """Common interface for face detectors."""

    #: Loaded inference runtime (OpenVINO / ONNX Runtime).
    backend: InferenceBackend

    @abstractmethod
    def detect(
        self,
        img_bgr: np.ndarray,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """
        Detect faces in a BGR image.

        Returns:
            boxes (N, 4) [x1, y1, x2, y2], scores (N,), landmarks (N, 5, 2) or None.
        """
