"""
Face quality checks used before running the recognizer (enrollment).

Pure logic on detector output (bbox, score, 5 landmarks) plus the image
pixels for blur; no model is called. Pose angles are rough geometric
estimates from 5 landmarks, good enough to reject extreme poses and to
label pose buckets, not a precise head-pose model.
"""

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .geometry import ARCFACE_DST_112

# Nose-tip depth in front of the eye plane, relative to the inter-eye distance
# (human face proportion, not model specific). Used to turn 2D offsets into angles.
_NOSE_DEPTH_RATIO = 0.55
# Nose position between eye line (0) and mouth line (1) for a frontal face,
# taken from the canonical 5-point template.
_FRONTAL_NOSE_T = float(
    (ARCFACE_DST_112[2, 1] - ARCFACE_DST_112[:2, 1].mean())
    / (ARCFACE_DST_112[3:, 1].mean() - ARCFACE_DST_112[:2, 1].mean())
)
_BLUR_SIZE = 112        # face crop is resized to this before measuring blur
_BLUR_SCALE = 1000.0    # blur = 1000 * var(Laplacian) / var(intensity)
_BLUR_MIN_VAR = 25.0    # intensity variance floor (std 5): an almost flat crop is not "sharp"
_POSE_LABEL_DEG = 15.0  # |angle| above this gets a non-"front" pose label


@dataclass(frozen=True)
class QualityThresholds:
    """Limits a face must meet to be used for enrollment."""

    min_face_size: float = 80.0   # px, shorter side of the bbox
    blur_threshold: float = 35.0  # min contrast-normalized sharpness (see blur_score)
    max_yaw: float = 45.0         # degrees
    max_pitch: float = 35.0       # degrees


@dataclass(frozen=True)
class FaceQuality:
    """Measured quality of one detected face."""

    face_size: float              # px, shorter side of the bbox
    det_score: float
    blur: float                   # contrast-normalized sharpness (higher = sharper)
    yaw: Optional[float]          # degrees, + = nose toward image right; None without landmarks
    pitch: Optional[float]        # degrees, + = looking up; None without landmarks
    pose: Optional[str]           # front | left | right | up | down (image orientation)


def estimate_pose(landmarks: np.ndarray) -> Tuple[float, float]:
    """
    Rough (yaw, pitch) in degrees from 5 landmarks
    [left eye, right eye, nose, mouth left, mouth right] (image coordinates).
    Roll is removed first by rotating so the eyes are level.
    """
    pts = np.asarray(landmarks, dtype=np.float64).reshape(5, 2)
    le, re = pts[0], pts[1]
    roll = math.atan2(re[1] - le[1], re[0] - le[0])
    c, s = math.cos(-roll), math.sin(-roll)
    rot = np.array([[c, -s], [s, c]])
    p = (pts - le) @ rot.T

    eye_dist = max(p[1, 0] - p[0, 0], 1e-6)
    eye_mid = (p[0] + p[1]) / 2.0
    mouth_mid = (p[3] + p[4]) / 2.0
    nose = p[2]

    yaw = math.degrees(math.atan((nose[0] - eye_mid[0]) / eye_dist / _NOSE_DEPTH_RATIO))

    eye_mouth = max(mouth_mid[1] - eye_mid[1], 1e-6)
    t = (nose[1] - eye_mid[1]) / eye_mouth
    # Nose depth relative to eye-mouth distance (same face proportion, rescaled).
    depth = _NOSE_DEPTH_RATIO * eye_dist / eye_mouth
    pitch = math.degrees(math.atan((_FRONTAL_NOSE_T - t) / max(depth, 1e-6)))
    return float(yaw), float(pitch)


def pose_label(yaw: float, pitch: float, limit: float = _POSE_LABEL_DEG) -> str:
    """Bucket a pose: the dominant axis beyond `limit` degrees, else "front"."""
    if abs(yaw) < limit and abs(pitch) < limit:
        return "front"
    if abs(yaw) >= abs(pitch):
        return "right" if yaw > 0 else "left"
    return "up" if pitch > 0 else "down"


def blur_score(img_bgr: np.ndarray, bbox: np.ndarray) -> float:
    """
    Sharpness of the face crop (resized to a fixed size), independent of contrast:
    ``1000 * var(Laplacian) / var(intensity)``.

    The plain variance of the Laplacian grows with the square of the contrast, so
    a sharp but dark/low-contrast ESP32-CAM photo scored like a blurry one
    (samples 8 Des 2026: plain 18-20, normalized 49-60; the same photo blurred with
    sigma 1.5 / 3 px: 27 / 14). Rough scale: LFW faces median ~74, 10th pct ~36.
    """
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in bbox[:4])
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return 0.0
    crop = cv2.cvtColor(img_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    crop = cv2.resize(crop, (_BLUR_SIZE, _BLUR_SIZE), interpolation=cv2.INTER_AREA)
    crop = crop.astype(np.float64)
    lap_var = float(cv2.Laplacian(crop, cv2.CV_64F).var())
    return _BLUR_SCALE * lap_var / max(float(crop.var()), _BLUR_MIN_VAR)


def assess_face(
    img_bgr: np.ndarray,
    bbox: np.ndarray,
    det_score: float,
    landmarks: Optional[np.ndarray] = None,
) -> FaceQuality:
    """Measure size, sharpness and pose of one detected face."""
    bbox = np.asarray(bbox, dtype=np.float64)
    size = float(min(bbox[2] - bbox[0], bbox[3] - bbox[1]))
    yaw = pitch = None
    pose = None
    if landmarks is not None:
        yaw, pitch = estimate_pose(landmarks)
        pose = pose_label(yaw, pitch)
    return FaceQuality(
        face_size=size,
        det_score=float(det_score),
        blur=blur_score(img_bgr, bbox),
        yaw=yaw,
        pitch=pitch,
        pose=pose,
    )


def quality_issues(q: FaceQuality, t: QualityThresholds) -> List[str]:
    """Human-readable reasons the face fails `t`; empty list = acceptable."""
    issues = []
    if q.face_size < t.min_face_size:
        issues.append(f"face too small ({q.face_size:.0f}px < {t.min_face_size:.0f}px)")
    if q.blur < t.blur_threshold:
        issues.append(f"image too blurry (sharpness {q.blur:.0f} < {t.blur_threshold:.0f})")
    if q.yaw is not None and abs(q.yaw) > t.max_yaw:
        issues.append(f"head turned too far ({q.yaw:+.0f}° > ±{t.max_yaw:.0f}°)")
    if q.pitch is not None and abs(q.pitch) > t.max_pitch:
        issues.append(f"head tilted too far ({q.pitch:+.0f}° > ±{t.max_pitch:.0f}°)")
    return issues
