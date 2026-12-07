"""
Liveness signals for attendance scans (docs/panduan-iot-scan.md, Bagian 6).

Report-only for now: the result is written to the log and never rejects a scan.
Thresholds are placeholders until calibrated with real ESP32-CAM photos.

1. Distance: the camera has a fixed focus, so the physical eye distance is
       eye_px (corrected for yaw) * distance_cm / focal_px
   A real adult face gives about 6-7 cm. A face on a phone screen is much
   smaller than a real one, so at the measured distance it comes out far too small.
2. Flash: consecutive no-flash/flash frames (``flash`` = "0101"). A real face
   reflects the LED diffusely and gets clearly brighter. A phone screen emits its
   own light behind glass: it barely brightens and the LED shows as a small
   saturated glare spot.

The distance check can be switched off (LIVENESS_DISTANCE_ENABLED=false, the
default for now): its numbers are still logged, the verdict is "skipped".

Each check is "pass", "fail" or "skipped" (switched off or missing input). Overall: "fail" if any
check failed, "pass" if at least one passed and none failed, else "unknown".
"""

import math
from dataclasses import dataclass
from statistics import median
from typing import List, Literal, Optional, Sequence

import cv2
import numpy as np

from ..config import settings

Verdict = Literal["pass", "fail", "skipped"]
Overall = Literal["pass", "fail", "unknown"]

_GLARE_LEVEL = 250       # gray level counted as saturated
_MIN_COS_YAW = 0.5       # yaw correction is capped at 2x (beyond ~60 deg it is meaningless)


@dataclass(frozen=True)
class LivenessConfig:
    """Thresholds of both checks (LIVENESS_* in .env); still to be calibrated."""

    focal_px: float = 480.0          # 0 disables the distance check
    eye_cm_min: float = 5.0
    eye_cm_max: float = 8.0
    flash_min_gain: float = 1.15     # face brightness flash / no flash
    flash_max_glare: float = 0.02    # extra share of saturated face pixels with flash
    distance_enabled: bool = True    # False: distance numbers logged, verdict "skipped"

    @classmethod
    def from_settings(cls) -> "LivenessConfig":
        return cls(
            focal_px=settings.liveness_focal_px,
            eye_cm_min=settings.liveness_eye_cm_min,
            eye_cm_max=settings.liveness_eye_cm_max,
            flash_min_gain=settings.liveness_flash_min_gain,
            flash_max_glare=settings.liveness_flash_max_glare,
            distance_enabled=settings.liveness_distance_enabled,
        )


@dataclass(frozen=True)
class FaceFrame:
    """Primary face of one uploaded frame (whether or not it passed the quality gate)."""

    index: int                       # position in the upload (matches the ``flash`` string)
    img: np.ndarray
    box: np.ndarray
    landmarks: Optional[np.ndarray]
    yaw: Optional[float]


@dataclass(frozen=True)
class LivenessResult:
    """Scores and verdicts written to the log."""

    overall: Overall
    distance: Verdict
    flash: Verdict
    distance_cm: Optional[float] = None
    eye_px: Optional[float] = None
    eye_cm: Optional[float] = None
    flash_pairs: int = 0
    flash_seq: str = ""              # the request's ``flash`` field, e.g. "0101"
    face_mask: str = ""              # per upload: 1 = a primary face was found, e.g. "1101"
    flash_gain: Optional[float] = None
    flash_glare: Optional[float] = None

    def log_fields(self) -> str:
        """One line of key=value pairs (easy to grep for calibration)."""
        def f(v: Optional[float], d: int) -> str:
            return "-" if v is None else f"{v:.{d}f}"
        return (f"liveness={self.overall} distance={self.distance} flash={self.flash} "
                f"distance_cm={f(self.distance_cm, 1)} eye_px={f(self.eye_px, 1)} "
                f"eye_cm={f(self.eye_cm, 2)} flash_seq={self.flash_seq or '-'} "
                f"faces={self.face_mask or '-'} flash_pairs={self.flash_pairs} "
                f"flash_gain={f(self.flash_gain, 3)} flash_glare={f(self.flash_glare, 4)}")


def eye_distance_px(landmarks: np.ndarray, yaw: Optional[float] = None) -> float:
    """Pixel distance between the eyes, scaled up for a turned head."""
    pts = np.asarray(landmarks, dtype=np.float64).reshape(5, 2)
    d = float(np.linalg.norm(pts[1] - pts[0]))
    if yaw is not None:
        d /= max(math.cos(math.radians(yaw)), _MIN_COS_YAW)
    return d


def distance_check(faces: Sequence[FaceFrame], distance_cm: Optional[float],
                   cfg: LivenessConfig):
    """(verdict, eye_px, eye_cm) from the median eye distance over the given faces."""
    px = [eye_distance_px(f.landmarks, f.yaw) for f in faces if f.landmarks is not None]
    if not px:
        return "skipped", None, None
    eye_px = float(median(px))
    if distance_cm is None or distance_cm <= 0 or cfg.focal_px <= 0:
        return "skipped", eye_px, None
    eye_cm = eye_px * distance_cm / cfg.focal_px
    if not cfg.distance_enabled:
        return "skipped", eye_px, eye_cm
    ok = cfg.eye_cm_min <= eye_cm <= cfg.eye_cm_max
    return ("pass" if ok else "fail"), eye_px, eye_cm


def _face_gray(img: np.ndarray, box: np.ndarray) -> Optional[np.ndarray]:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box[:4])
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)


def flash_pair_scores(off: FaceFrame, on: FaceFrame):
    """(gain, glare) of one no-flash/flash pair, or None if a crop is empty."""
    a, b = _face_gray(off.img, off.box), _face_gray(on.img, on.box)
    if a is None or b is None:
        return None
    gain = float(b.mean()) / max(float(a.mean()), 1.0)
    glare = float((b >= _GLARE_LEVEL).mean()) - float((a >= _GLARE_LEVEL).mean())
    return gain, max(glare, 0.0)


def flash_pairs(faces: Sequence[FaceFrame], flash: Optional[str]) -> List[tuple]:
    """
    Non-overlapping consecutive uploads with different flash ("01" or "10") where
    both have a face, returned as (no-flash, flash). "0101" and "1010" both give 2.
    """
    if not flash:
        return []
    by_index = {f.index: f for f in faces}
    pairs = []
    i = 0
    while i < len(flash) - 1:
        a, b = flash[i], flash[i + 1]
        if a != b and i in by_index and i + 1 in by_index:
            off, on = (i, i + 1) if a == "0" else (i + 1, i)
            pairs.append((by_index[off], by_index[on]))
            i += 2
        else:
            i += 1
    return pairs


def flash_check(faces: Sequence[FaceFrame], flash: Optional[str], cfg: LivenessConfig):
    """(verdict, n_pairs, median gain, max glare) over all no-flash/flash pairs."""
    scores = [s for s in (flash_pair_scores(a, b) for a, b in flash_pairs(faces, flash)) if s]
    if not scores:
        return "skipped", 0, None, None
    gain = float(median(s[0] for s in scores))
    glare = float(max(s[1] for s in scores))
    ok = gain >= cfg.flash_min_gain and glare <= cfg.flash_max_glare
    return ("pass" if ok else "fail"), len(scores), gain, glare


def assess_liveness(
    faces: Sequence[FaceFrame],
    flash: Optional[str],
    distance_cm: Optional[float],
    cfg: Optional[LivenessConfig] = None,
) -> LivenessResult:
    """Run both checks. ``faces``: primary face of every frame where one was found.

    The distance check uses the no-flash frames when there are any (they match
    the distance reading best and are not overexposed).
    """
    cfg = cfg or LivenessConfig.from_settings()
    off = [f for f in faces if flash and f.index < len(flash) and flash[f.index] == "0"]
    d_verdict, eye_px, eye_cm = distance_check(off or list(faces), distance_cm, cfg)
    f_verdict, n_pairs, gain, glare = flash_check(faces, flash, cfg)

    verdicts = (d_verdict, f_verdict)
    if "fail" in verdicts:
        overall: Overall = "fail"
    elif "pass" in verdicts:
        overall = "pass"
    else:
        overall = "unknown"
    found = {f.index for f in faces}
    n = len(flash) if flash else (max(found) + 1 if found else 0)
    mask = "".join("1" if i in found else "0" for i in range(n))
    return LivenessResult(
        overall=overall, distance=d_verdict, flash=f_verdict, distance_cm=distance_cm,
        eye_px=eye_px, eye_cm=eye_cm, flash_pairs=n_pairs, flash_seq=flash or "",
        face_mask=mask, flash_gain=gain, flash_glare=glare,
    )
