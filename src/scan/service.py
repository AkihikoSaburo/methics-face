"""
Attendance scan from an IoT camera (POST /scans, docs/scan-flow.md).

Synchronous part (the device waits for it):
  1. per frame, no recognizer: decode -> detect -> primary face -> quality
     (size, blur, pose). Frames that fail are skipped.
  2. no frame passed => "retake" with the reason of the frame that got furthest.
  3. recognizer only on the best passing frames (at most SCAN_EMBED_FRAMES,
     ranked by detector score x sharpness; the burst frames are nearly
     identical, so more embeddings add little but cost ~130-245 ms each).
     No-flash frames (``flash`` "0") are preferred because enrollment photos
     are taken without flash; flash frames are only used when no no-flash
     frame passed. With 2+ embedded frames they must show the same person,
     otherwise "retake" (inconsistent_identity).
  4. "accepted": search the database with the mean embedding (one query, a few
     ms) and store the result in the outbox. Sending it to the web service
     happens in the background (src/scan/delivery.py).
  5. liveness (distance + flash pair, src/scan/liveness.py) is computed for
     accepted scans and only logged; it never changes the answer yet.
"""

import logging

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence

import cv2
import numpy as np

from ..config import settings
from ..db import outbox as outbox_repo
from ..db import repository
from ..enrollment.service import consistency_outliers, frame_rank
from ..face.quality import FaceQuality, QualityThresholds, assess_face
from ..identification.service import IdentifyResult, identify_embedding
from .liveness import FaceFrame, LivenessConfig, LivenessResult, assess_liveness

logger = logging.getLogger(__name__)

RetakeReason = Literal[
    "invalid_image", "no_face", "multiple_faces", "too_far", "blurry", "bad_pose",
    "inconsistent_identity",
]

#: Short texts for the 240x80 text area of the device screen.
RETAKE_MESSAGES: Dict[str, str] = {
    "invalid_image": "Gagal membaca foto, coba lagi",
    "no_face": "Wajah tidak terlihat",
    "multiple_faces": "Satu orang saja di depan kamera",
    "too_far": "Mendekat ke kamera",
    "blurry": "Foto buram, tahan posisi",
    "bad_pose": "Hadap lurus ke kamera",
    "inconsistent_identity": "Satu orang saja di depan kamera",
}

# How far a frame got before failing: the retake reason is taken from the frame
# that got furthest (e.g. one blurry frame + three without a face => "blurry").
_PROGRESS = ["invalid_image", "no_face", "multiple_faces", "too_far", "blurry", "bad_pose"]


@dataclass(frozen=True)
class ScanConfig:
    """Thresholds for the scan quality gate (defaults from settings / .env)."""

    quality: QualityThresholds
    consistency_threshold: float
    max_embed_frames: int = 2   # recognizer runs on at most this many best frames

    @classmethod
    def from_settings(cls) -> "ScanConfig":
        """Same quality limits as enrollment; still to be calibrated on ESP32 photos."""
        return cls(
            quality=QualityThresholds(
                min_face_size=settings.min_face_size,
                blur_threshold=settings.blur_threshold,
                max_yaw=settings.enroll_max_yaw,
                max_pitch=settings.enroll_max_pitch,
            ),
            consistency_threshold=settings.enroll_consistency_threshold,
            max_embed_frames=settings.scan_embed_frames,
        )


@dataclass(frozen=True)
class _GoodFrame:
    img: np.ndarray
    box: np.ndarray
    score: float
    landmarks: Optional[np.ndarray]
    quality: FaceQuality
    flash_on: bool = False


@dataclass
class ScanCheck:
    """Outcome of the quality gate."""

    status: Literal["accepted", "retake"]
    reason: Optional[str] = None
    frames_used: int = 0
    embedding: Optional[np.ndarray] = None   # mean of the frames' embeddings, L2-normalized
    faces: List[FaceFrame] = field(default_factory=list)  # primary face per frame (liveness)


@dataclass
class ScanOutcome:
    """Outcome of a whole scan request (what the device gets back)."""

    status: Literal["accepted", "retake"]
    scan_id: Optional[str] = None
    frames_used: int = 0
    reason: Optional[str] = None
    message: Optional[str] = None
    identification: Optional[IdentifyResult] = None  # for logging / tests; never sent to the device
    liveness: Optional[LivenessResult] = None        # report-only, logged


def decode_frame(data: bytes) -> Optional[np.ndarray]:
    """Decode JPEG/PNG bytes to BGR, or None if the bytes are not an image."""
    if not data:
        return None
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    return img


def frame_quality_reason(q: FaceQuality, t: QualityThresholds) -> Optional[str]:
    """First quality problem of a face (too_far, blurry, bad_pose) or None."""
    if q.face_size < t.min_face_size:
        return "too_far"
    if q.blur < t.blur_threshold:
        return "blurry"
    if (q.yaw is not None and abs(q.yaw) > t.max_yaw) or (
        q.pitch is not None and abs(q.pitch) > t.max_pitch
    ):
        return "bad_pose"
    return None


def check_frames(pipeline: Any, frames: Sequence[bytes], cfg: ScanConfig,
                 flash: Optional[str] = None) -> ScanCheck:
    """Quality gate: decide accepted/retake; the recognizer only runs on good frames.

    ``flash``: one "0"/"1" per frame (None = all treated as no-flash).
    """
    good: List[_GoodFrame] = []
    faces: List[FaceFrame] = []
    reasons: List[str] = []
    for idx, data in enumerate(frames):
        img = decode_frame(data)
        if img is None:
            reasons.append("invalid_image")
            continue
        boxes, scores, landmarks = pipeline.detect(img)
        selection = pipeline.select_primary(img, boxes, scores)
        if selection.status == "no_face":
            reasons.append("no_face")
            continue
        if selection.status == "ambiguous":
            reasons.append("multiple_faces")
            continue
        i = selection.index
        lmk = landmarks[i] if landmarks is not None and len(landmarks) > i else None
        q = assess_face(img, boxes[i], float(scores[i]), lmk)
        faces.append(FaceFrame(idx, img, boxes[i], lmk, q.yaw))
        problem = frame_quality_reason(q, cfg.quality)
        if problem:
            reasons.append(problem)
            continue
        flash_on = bool(flash) and idx < len(flash) and flash[idx] == "1"
        good.append(_GoodFrame(img, boxes[i], float(scores[i]), lmk, q, flash_on))

    if not good:
        reason = max(reasons, key=_PROGRESS.index) if reasons else "invalid_image"
        return ScanCheck("retake", reason=reason, faces=faces)

    # No-flash frames only, unless none passed (enrollment photos have no flash).
    pool = [g for g in good if not g.flash_on] or good
    # Best frames first (stable: ties keep upload order); embed only the top few.
    pool.sort(key=lambda g: frame_rank(g.quality, cfg.quality.blur_threshold), reverse=True)
    chosen = pool[: max(1, cfg.max_embed_frames)]
    embs = np.stack([
        pipeline.embed_face(g.img, g.box, g.score, g.landmarks)["embedding"] for g in chosen
    ]).astype(np.float32)
    if consistency_outliers(embs, cfg.consistency_threshold):
        return ScanCheck("retake", reason="inconsistent_identity", faces=faces)

    mean = embs.mean(axis=0)
    mean /= max(float(np.linalg.norm(mean)), 1e-12)
    return ScanCheck("accepted", frames_used=len(chosen), embedding=mean, faces=faces)


def iso_utc(dt: datetime) -> str:
    """RFC 3339 UTC with a trailing Z, e.g. 2026-12-05T08:01:02Z (sub-seconds kept if present)."""
    s = dt.astimezone(timezone.utc).isoformat()
    return s.replace("+00:00", "Z")


def build_payload(
    scan_id: str,
    device_id: str,
    captured_at: datetime,
    result: IdentifyResult,
    frames_used: int,
) -> Dict[str, Any]:
    """JSON body for POST /api/v1/face-results (docs/scan-flow.md, Bagian 5). No vectors."""
    return {
        "scan_id": scan_id,
        "device_id": device_id,
        "captured_at": iso_utc(captured_at),
        "status": result.status,
        "nim": result.nim,
        "similarity": result.similarity,
        "candidates": [{"nim": c.nim, "similarity": c.similarity} for c in result.candidates],
        "needs_secondary_verification": result.status in ("twin", "ambiguous"),
        "model_id": result.model_id,
        "frames_used": frames_used,
    }


def process_scan(
    pipeline: Any,
    frames: Sequence[bytes],
    device_id: str,
    captured_at: datetime,
    cfg: Optional[ScanConfig] = None,
    repo: Any = repository,
    outbox: Any = outbox_repo,
    on_enqueued: Optional[Callable[[], None]] = None,
    flash: Optional[str] = None,
    distance_cm: Optional[float] = None,
    liveness_cfg: Optional[LivenessConfig] = None,
) -> ScanOutcome:
    """
    Run the quality gate; when accepted, identify and store the result in the
    outbox (database errors propagate: the caller answers 503 and the device retries).
    Liveness is computed for accepted scans and only reported (``outcome.liveness``).
    """
    cfg = cfg or ScanConfig.from_settings()
    check = check_frames(pipeline, frames, cfg, flash)
    if check.status == "retake":
        return ScanOutcome("retake", reason=check.reason,
                           message=RETAKE_MESSAGES[check.reason])

    result = identify_embedding(
        check.embedding, pipeline.rec_model_id, threshold=pipeline.sim_threshold, repo=repo
    )
    scan_id = str(uuid.uuid4())
    payload = build_payload(scan_id, device_id, captured_at, result, check.frames_used)
    outbox.enqueue(scan_id, device_id, captured_at, payload)
    if on_enqueued is not None:
        on_enqueued()
    try:
        liveness = assess_liveness(check.faces, flash, distance_cm, liveness_cfg)
    except Exception:  # report-only: never let it break an accepted scan
        logger.exception("Liveness check of scan %s failed", scan_id)
        liveness = None
    return ScanOutcome("accepted", scan_id=scan_id, frames_used=check.frames_used,
                       identification=result, liveness=liveness)
