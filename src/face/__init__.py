"""
Face processing: geometry helpers, alignment and the detect→align→embed pipeline.

Only lightweight helpers are re-exported here; import the pipeline from
`src.face.pipeline` (or `src`) — detectors import `src.face.geometry`, and
re-exporting the pipeline here would create a circular import.
"""

from .geometry import ARCFACE_DST_112, nms, letterbox, sigmoid
from .aligner import FaceAligner

__all__ = ["ARCFACE_DST_112", "nms", "letterbox", "sigmoid", "FaceAligner"]
