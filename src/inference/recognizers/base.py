"""
Recognizer interface.
Every face recognition adapter implements this, so the pipeline never depends
on one specific model (see .agents/rules/project.md).
"""

from abc import ABC, abstractmethod

import numpy as np

from ..backend import InferenceBackend


class Recognizer(ABC):
    """Common interface for face embedding extractors."""

    #: Loaded inference runtime (OpenVINO / ONNX Runtime).
    backend: InferenceBackend

    @abstractmethod
    def extract_embedding(self, aligned_bgr: np.ndarray) -> np.ndarray:
        """Return an L2-normalized 1-D embedding for one aligned face crop."""
