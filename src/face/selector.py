"""
Primary-face selection.

Pure logic (no model): given detector boxes, pick the face that most likely
belongs to the person in front of the camera. Frames with several faces are
NOT rejected (expo / crowded hallway); the primary face is the one with the
best combined score of size and closeness to the image center. The result is
only "ambiguous" when two faces are about equally large AND score about the
same, i.e. there is no clear subject.
"""

import math
from dataclasses import dataclass, field
from typing import List, Literal, Optional, Tuple

import numpy as np

SelectionStatus = Literal["ok", "no_face", "ambiguous"]

DEFAULT_SIZE_WEIGHT = 0.6
DEFAULT_AMBIGUITY_MARGIN = 0.10
DEFAULT_AMBIGUITY_SIZE_RATIO = 0.80


@dataclass(frozen=True)
class FaceCandidate:
    """One detected face with its selection scores."""

    index: int                 # index into the detector output
    bbox: Tuple[float, float, float, float]
    det_score: float           # detector confidence
    size: float                # sqrt(area) / sqrt(largest area), in (0, 1]
    centrality: float          # 1 at image center, 0 at a corner
    score: float               # combined selection score


@dataclass(frozen=True)
class PrimaryFaceSelection:
    """Outcome of primary-face selection."""

    status: SelectionStatus
    index: Optional[int] = None                 # chosen face (status == "ok")
    candidates: List[FaceCandidate] = field(default_factory=list)  # best first

    @property
    def primary(self) -> Optional[FaceCandidate]:
        """The chosen candidate, or None if no face / ambiguous."""
        if self.index is None:
            return None
        return next(c for c in self.candidates if c.index == self.index)


def _centrality(bbox: np.ndarray, img_w: int, img_h: int) -> float:
    """1 - (distance of bbox center to image center) / (half image diagonal)."""
    cx = (bbox[0] + bbox[2]) / 2.0
    cy = (bbox[1] + bbox[3]) / 2.0
    half_diag = math.hypot(img_w, img_h) / 2.0
    dist = math.hypot(cx - img_w / 2.0, cy - img_h / 2.0)
    return float(max(0.0, 1.0 - dist / max(half_diag, 1e-6)))


def score_faces(
    boxes: np.ndarray,
    det_scores: np.ndarray,
    image_shape: Tuple[int, ...],
    size_weight: float = DEFAULT_SIZE_WEIGHT,
) -> List[FaceCandidate]:
    """
    Score every detected face and return candidates sorted best first.

    Size uses sqrt(area) (≈ face width) relative to the largest face, so a face
    half as wide scores 0.5 rather than 0.25.
    """
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    if len(boxes) == 0:
        return []

    img_h, img_w = int(image_shape[0]), int(image_shape[1])
    widths = np.clip(boxes[:, 2] - boxes[:, 0], 0.0, None)
    heights = np.clip(boxes[:, 3] - boxes[:, 1], 0.0, None)
    side = np.sqrt(widths * heights)
    max_side = float(side.max()) or 1.0

    w = float(np.clip(size_weight, 0.0, 1.0))
    candidates = []
    for i, box in enumerate(boxes):
        size = float(side[i] / max_side)
        cent = _centrality(box, img_w, img_h)
        candidates.append(FaceCandidate(
            index=i,
            bbox=tuple(float(v) for v in box),
            det_score=float(det_scores[i]),
            size=size,
            centrality=cent,
            score=w * size + (1.0 - w) * cent,
        ))

    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates


def select_primary_face(
    boxes: np.ndarray,
    det_scores: np.ndarray,
    image_shape: Tuple[int, ...],
    size_weight: float = DEFAULT_SIZE_WEIGHT,
    ambiguity_margin: float = DEFAULT_AMBIGUITY_MARGIN,
    ambiguity_size_ratio: float = DEFAULT_AMBIGUITY_SIZE_RATIO,
) -> PrimaryFaceSelection:
    """
    Choose the primary face among detector outputs.

    Returns status "no_face" when nothing was detected, "ambiguous" when the
    runner-up is about as large as the best face (size ratio ≥
    ambiguity_size_ratio) and its score is within ambiguity_margin, otherwise
    "ok" with the chosen detector index.
    """
    candidates = score_faces(boxes, det_scores, image_shape, size_weight)
    if not candidates:
        return PrimaryFaceSelection(status="no_face")

    best = candidates[0]
    if len(candidates) > 1:
        second = candidates[1]
        big, small = max(best.size, second.size), min(best.size, second.size)
        similar_size = big > 0 and (small / big) >= ambiguity_size_ratio
        close_score = (best.score - second.score) < ambiguity_margin
        if similar_size and close_score:
            return PrimaryFaceSelection(status="ambiguous", candidates=candidates)

    return PrimaryFaceSelection(status="ok", index=best.index, candidates=candidates)
