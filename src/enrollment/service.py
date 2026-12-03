"""
Enrollment service: turn face images of one student into stored embeddings.

Order is fixed so the recognizer never runs on images that will be rejected:
  1. detect + choose primary face + quality check on ALL images (no recognizer)
     -> any image with no face / ambiguous face / low quality => "failed"
  2. recognizer on the primary face of every image
  3. identity consistency across images
  4. duplicate / twin check against other NIMs in the database
  5. store in one transaction (replaces old embeddings for this model_id)

Video (`enroll_video`) follows the same principle, but frames that fail are
skipped instead of failing the request, and the recognizer only runs on a
pose-diverse pool of good frames (bounded, not every frame).
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Set, Tuple

import numpy as np

from ..config import settings
from ..db import repository
from ..face.quality import FaceQuality, QualityThresholds, assess_face, quality_issues
from .camera import CameraProfile

EnrollmentStatus = Literal["registered", "possible_duplicate", "failed"]


@dataclass(frozen=True)
class EnrollmentConfig:
    """Tunable thresholds for enrollment (defaults come from settings / .env)."""

    quality: QualityThresholds
    duplicate_threshold: float
    consistency_threshold: float
    search_k: int
    min_embeddings: int = 3          # video: fewer usable frames => failed
    max_embeddings: int = 8          # video: embeddings stored per NIM
    no_face_grace_seconds: float = 2.0  # video: stop early if no face by then
    camera: CameraProfile = CameraProfile()  # make frames look like the attendance camera (default: off)

    @classmethod
    def from_settings(cls) -> "EnrollmentConfig":
        """Build the config from environment settings."""
        return cls(
            quality=QualityThresholds(
                min_face_size=settings.min_face_size,
                blur_threshold=settings.blur_threshold,
                max_yaw=settings.enroll_max_yaw,
                max_pitch=settings.enroll_max_pitch,
            ),
            duplicate_threshold=settings.duplicate_threshold,
            consistency_threshold=settings.enroll_consistency_threshold,
            search_k=settings.identify_top_k,
            min_embeddings=settings.enroll_min_embeddings,
            max_embeddings=settings.enroll_max_embeddings,
            no_face_grace_seconds=settings.video_no_face_grace_seconds,
            camera=CameraProfile.parse(
                settings.enroll_camera_resolution, settings.enroll_jpeg_quality
            ),
        )


@dataclass(frozen=True)
class ImageIssue:
    """Why one uploaded image was rejected (index is 1-based)."""

    index: int
    filename: Optional[str]
    reason: str          # no_face | ambiguous_face | low_quality | inconsistent_identity
    detail: str


@dataclass
class EnrollmentResult:
    """Outcome of an enrollment attempt."""

    status: EnrollmentStatus
    nim: str
    model_id: str
    reason: Optional[str] = None
    detail: Optional[str] = None
    num_embeddings: int = 0
    similar_subjects: List[Tuple[str, float]] = field(default_factory=list)
    image_issues: List[ImageIssue] = field(default_factory=list)
    video: Optional["VideoStats"] = None


@dataclass
class VideoStats:
    """Frame counts of a video enrollment (for the operator / debugging)."""

    frames_sampled: int = 0
    frames_with_face: int = 0
    frames_ambiguous: int = 0
    frames_low_quality: int = 0
    frames_candidate: int = 0      # passed detection + quality
    frames_embedded: int = 0       # recognizer ran on these
    frames_rejected_identity: int = 0
    frames_used: int = 0           # stored embeddings
    stopped_early: bool = False

    def as_dict(self) -> Dict[str, Any]:
        """Plain dict (for the API response)."""
        return asdict(self)


@dataclass(frozen=True)
class _PreparedFace:
    """Primary face of one image after detection + quality check (not embedded yet)."""

    index: int
    filename: Optional[str]
    img: np.ndarray
    box: np.ndarray
    score: float
    landmarks: Optional[np.ndarray]
    quality: FaceQuality


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------
def consistency_outliers(embeddings: np.ndarray, threshold: float) -> List[int]:
    """
    Indices whose cosine similarity to the mean of the OTHER embeddings is
    below `threshold` (likely a different person). Needs at least 2 embeddings.
    """
    embs = np.asarray(embeddings, dtype=np.float32)
    n = len(embs)
    if n < 2:
        return []
    total = embs.sum(axis=0)
    out = []
    for i in range(n):
        others = total - embs[i]
        norm = float(np.linalg.norm(others))
        if norm == 0.0:
            continue
        if float(embs[i] @ others) / norm < threshold:
            out.append(i)
    return out


def best_per_nim(hits: Iterable[Tuple[str, float]], exclude: Set[str]) -> Dict[str, float]:
    """Highest similarity per NIM from (nim, similarity) hits, skipping `exclude`."""
    best: Dict[str, float] = {}
    for nim, sim in hits:
        if nim in exclude:
            continue
        if sim > best.get(nim, -1.0):
            best[nim] = sim
    return best


def find_similar_subjects(
    embeddings: np.ndarray,
    model_id: str,
    exclude: Set[str],
    threshold: float,
    k: int,
    repo: Any = repository,
) -> List[Tuple[str, float]]:
    """Other NIMs whose best similarity to any new embedding is ≥ threshold, best first."""
    hits: List[Tuple[str, float]] = []
    for emb in embeddings:
        hits.extend(repo.search_nearest(emb, model_id, k))
    best = best_per_nim(hits, exclude)
    similar = [(n, round(s, 4)) for n, s in best.items() if s >= threshold]
    return sorted(similar, key=lambda x: x[1], reverse=True)


def _summarize_issues(issues: List[ImageIssue]) -> str:
    """Overall failure reason: the most fundamental problem among the images."""
    for reason in ("no_face", "ambiguous_face", "low_quality"):
        if any(i.reason == reason for i in issues):
            return reason
    return issues[0].reason


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------
def prepare_faces(
    pipeline: Any,
    images: Sequence[Tuple[Optional[str], np.ndarray]],
    thresholds: QualityThresholds,
    conf_threshold: Optional[float] = None,
    camera: CameraProfile = CameraProfile(),
) -> Tuple[List[_PreparedFace], List[ImageIssue]]:
    """
    Stage 1 (no recognizer): detect, choose primary face and check quality on every image.
    Images are first converted with `camera` (e.g. downscaled to ESP32 resolution).
    """
    prepared: List[_PreparedFace] = []
    issues: List[ImageIssue] = []
    for idx, (filename, img) in enumerate(images, start=1):
        img = camera.apply(img)
        boxes, scores, landmarks = pipeline.detect(img, conf_threshold=conf_threshold)
        selection = pipeline.select_primary(img, boxes, scores)
        if selection.status == "no_face":
            issues.append(ImageIssue(idx, filename, "no_face", "no face detected"))
            continue
        if selection.status == "ambiguous":
            issues.append(ImageIssue(
                idx, filename, "ambiguous_face",
                f"{len(selection.candidates)} faces of similar size near the center; "
                "only the student should be in front of the camera",
            ))
            continue

        i = selection.index
        lmk = landmarks[i] if landmarks is not None and len(landmarks) > i else None
        q = assess_face(img, boxes[i], float(scores[i]), lmk)
        problems = quality_issues(q, thresholds)
        if problems:
            issues.append(ImageIssue(idx, filename, "low_quality", "; ".join(problems)))
            continue
        prepared.append(_PreparedFace(idx, filename, img, boxes[i], float(scores[i]), lmk, q))
    return prepared, issues


def enroll_images(
    pipeline: Any,
    nim: str,
    images: Sequence[Tuple[Optional[str], np.ndarray]],
    confirm_twin_of: Optional[str] = None,
    conf_threshold: Optional[float] = None,
    cfg: Optional[EnrollmentConfig] = None,
    repo: Any = repository,
) -> EnrollmentResult:
    """
    Enroll `nim` from still images (fail-fast: every image must pass).

    `confirm_twin_of`: operator confirmed `nim` is a twin of that NIM; the
    duplicate check skips that twin group and both NIMs are linked on save.
    """
    cfg = cfg or EnrollmentConfig.from_settings()
    model_id = pipeline.rec_model_id

    def failed(reason: str, detail: str, issues: Optional[List[ImageIssue]] = None) -> EnrollmentResult:
        return EnrollmentResult("failed", nim, model_id, reason=reason, detail=detail,
                                image_issues=issues or [])

    # 0. Cheap DB check before any model work.
    if confirm_twin_of and repo.get_subject(confirm_twin_of) is None:
        return failed("twin_not_found", f"NIM {confirm_twin_of} is not enrolled")

    # 1. Detection + quality on ALL images; recognizer has not run yet.
    prepared, issues = prepare_faces(pipeline, images, cfg.quality, conf_threshold, cfg.camera)
    if issues:
        bad = ", ".join(f"#{i.index}" for i in issues)
        return failed(_summarize_issues(issues), f"rejected image(s): {bad}", issues)

    # 2. Recognizer only on the primary face of images that passed.
    faces = [pipeline.embed_face(p.img, p.box, p.score, p.landmarks) for p in prepared]
    embeddings = np.stack([f["embedding"] for f in faces]).astype(np.float32)

    # 3. All images must show the same person.
    outliers = consistency_outliers(embeddings, cfg.consistency_threshold)
    if outliers:
        bad_issues = [
            ImageIssue(prepared[i].index, prepared[i].filename, "inconsistent_identity",
                       "face does not match the other images")
            for i in outliers
        ]
        bad = ", ".join(f"#{i.index}" for i in bad_issues)
        return failed("inconsistent_identity", f"image(s) {bad} look like a different person",
                      bad_issues)

    # 4-5. Duplicate / twin check, then store.
    return _check_duplicates_and_store(
        nim, model_id, embeddings, [p.quality for p in prepared], confirm_twin_of, cfg, repo
    )


def _check_duplicates_and_store(
    nim: str,
    model_id: str,
    embeddings: np.ndarray,
    qualities: Sequence[FaceQuality],
    confirm_twin_of: Optional[str],
    cfg: EnrollmentConfig,
    repo: Any,
    video: Optional["VideoStats"] = None,
) -> EnrollmentResult:
    """Shared final stage: reject look-alikes of other NIMs, otherwise store atomically."""
    # Own NIM and known twin groups are not duplicates.
    exclude: Set[str] = {nim, *repo.get_twin_members(nim)}
    if confirm_twin_of:
        exclude |= {confirm_twin_of, *repo.get_twin_members(confirm_twin_of)}
    similar = find_similar_subjects(embeddings, model_id, exclude,
                                    cfg.duplicate_threshold, cfg.search_k, repo)
    if similar:
        return EnrollmentResult(
            "possible_duplicate", nim, model_id,
            reason="possible_duplicate",
            detail="face is similar to other enrolled NIM(s); if they are twins, "
                   "resend with confirm_twin_of=<NIM>",
            similar_subjects=similar,
            video=video,
        )

    items = [
        repository.EmbeddingItem(embedding=e, pose=q.pose, quality=q.det_score)
        for e, q in zip(embeddings, qualities)
    ]
    repo.replace_embeddings(nim, model_id, items, twin_with=confirm_twin_of)
    return EnrollmentResult("registered", nim, model_id, num_embeddings=len(items), video=video)


# ---------------------------------------------------------------------------
# Video enrollment
# ---------------------------------------------------------------------------
_FRONT_DEG = 15.0


@dataclass(frozen=True)
class _FrameFace:
    """Primary face of one sampled frame that passed detection + quality (not embedded)."""

    t: float                 # seconds into the video
    aligned: np.ndarray      # aligned crop (small; full frames are not kept)
    quality: FaceQuality
    rank: float              # higher = better frame (detector score x sharpness)


def frame_rank(q: FaceQuality, blur_threshold: float) -> float:
    """Rank a usable frame: detector confidence scaled by sharpness (saturates at 2x threshold)."""
    sharp = min(1.0, q.blur / max(2.0 * blur_threshold, 1e-6))
    return float(q.det_score * sharp)


def select_diverse(
    poses: Sequence[Tuple[Optional[float], Optional[float]]],
    ranks: Sequence[float],
    k: int,
) -> List[int]:
    """
    Greedy pose-diverse pick of `k` indices from (yaw, pitch) poses.

    Starts from the best-ranked frontal face (or best overall), then repeatedly
    adds the face farthest in pose from those already chosen; ties go to the
    better rank. Unknown poses count as frontal.
    """
    n = len(poses)
    if n == 0 or k <= 0:
        return []
    pts = np.array([(y or 0.0, p or 0.0) for y, p in poses], dtype=np.float64)
    rk = np.asarray(ranks, dtype=np.float64)

    front = [i for i in range(n) if abs(pts[i, 0]) < _FRONT_DEG and abs(pts[i, 1]) < _FRONT_DEG]
    first = max(front or range(n), key=lambda i: rk[i])
    chosen = [first]
    min_dist = np.linalg.norm(pts - pts[first], axis=1)
    while len(chosen) < min(k, n):
        best, best_key = -1, None
        for i in range(n):
            if i in chosen:
                continue
            key = (round(float(min_dist[i]), 1), rk[i])
            if best_key is None or key > best_key:
                best, best_key = i, key
        chosen.append(best)
        min_dist = np.minimum(min_dist, np.linalg.norm(pts - pts[best], axis=1))
    return chosen


def identity_inliers(embeddings: np.ndarray, threshold: float) -> List[int]:
    """
    Indices that belong to the dominant identity in `embeddings`.

    Anchor = medoid (embedding most similar to all others), so a passer-by who
    shows up in a few frames, even at the start, cannot become the anchor.
    Faces close to the anchor form a centroid; inliers are faces close to that centroid.
    """
    embs = np.asarray(embeddings, dtype=np.float32)
    if len(embs) == 0:
        return []
    if len(embs) == 1:
        return [0]
    sims = embs @ embs.T
    medoid = int(np.argmax(sims.sum(axis=1)))
    near = sims[medoid] >= threshold
    centroid = embs[near].mean(axis=0)
    centroid /= max(float(np.linalg.norm(centroid)), 1e-12)
    return [i for i, s in enumerate(embs @ centroid) if s >= threshold]


def enroll_video(
    pipeline: Any,
    nim: str,
    frames: Iterable[Tuple[float, np.ndarray]],
    confirm_twin_of: Optional[str] = None,
    conf_threshold: Optional[float] = None,
    cfg: Optional[EnrollmentConfig] = None,
    repo: Any = repository,
) -> EnrollmentResult:
    """
    Enroll `nim` from sampled video frames (timestamp, BGR image).

    0. Every frame is converted with `cfg.camera` (downscaled to the ESP32 resolution).
    1. Detect + primary face + quality on every frame (no recognizer); only the
       aligned crop of good frames is kept. Stops early with `no_face` if no
       face appears within `no_face_grace_seconds`.
    2. Fail with no_face / ambiguous_face / low_quality if fewer than
       `min_embeddings` usable frames.
    3. Recognizer on a pose-diverse pool of at most 2 x `max_embeddings` frames.
    4. Keep the dominant identity (medoid anchor); fail if too few remain.
    5. Pick `max_embeddings` pose-diverse embeddings, duplicate check, store.
    """
    cfg = cfg or EnrollmentConfig.from_settings()
    model_id = pipeline.rec_model_id
    stats = VideoStats()

    def failed(reason: str, detail: str) -> EnrollmentResult:
        return EnrollmentResult("failed", nim, model_id, reason=reason, detail=detail, video=stats)

    if confirm_twin_of and repo.get_subject(confirm_twin_of) is None:
        return failed("twin_not_found", f"NIM {confirm_twin_of} is not enrolled")

    # 1. Detection-only pass over the sampled frames.
    candidates: List[_FrameFace] = []
    for t, img in frames:
        stats.frames_sampled += 1
        img = cfg.camera.apply(img)  # look like the attendance camera before anything else
        boxes, scores, landmarks = pipeline.detect(img, conf_threshold=conf_threshold)
        selection = pipeline.select_primary(img, boxes, scores)
        if selection.status == "no_face":
            if stats.frames_with_face == 0 and t >= cfg.no_face_grace_seconds:
                stats.stopped_early = True
                return failed("no_face", f"no face in the first {cfg.no_face_grace_seconds:g} s of the video")
            continue
        stats.frames_with_face += 1
        if selection.status == "ambiguous":
            stats.frames_ambiguous += 1
            continue

        i = selection.index
        lmk = landmarks[i] if landmarks is not None and len(landmarks) > i else None
        q = assess_face(img, boxes[i], float(scores[i]), lmk)
        if quality_issues(q, cfg.quality):
            stats.frames_low_quality += 1
            continue
        aligned = pipeline.align_face(img, boxes[i], lmk)
        candidates.append(_FrameFace(t, aligned, q, frame_rank(q, cfg.quality.blur_threshold)))

    stats.frames_candidate = len(candidates)
    need = cfg.min_embeddings

    # 2. Enough usable frames? (recognizer has not run yet)
    if stats.frames_with_face < need:
        return failed("no_face", f"only {stats.frames_with_face} frame(s) with a face; need at least {need}")
    if len(candidates) < need:
        if stats.frames_ambiguous > stats.frames_low_quality:
            return failed("ambiguous_face",
                          f"{stats.frames_ambiguous} frame(s) had several equally prominent faces; "
                          "only the student should be in front of the camera")
        return failed("low_quality",
                      f"only {len(candidates)} usable frame(s) (need {need}); "
                      f"{stats.frames_low_quality} too small, blurry or turned too far")

    # 3. Recognizer on a bounded, pose-diverse pool.
    pool_idx = select_diverse(
        [(c.quality.yaw, c.quality.pitch) for c in candidates],
        [c.rank for c in candidates],
        k=2 * cfg.max_embeddings,
    )
    pool = [candidates[i] for i in pool_idx]
    embeddings = np.stack([pipeline.embed_aligned(c.aligned) for c in pool]).astype(np.float32)
    stats.frames_embedded = len(pool)

    # 4. Dominant identity only (drops a passer-by tracked by mistake).
    keep = identity_inliers(embeddings, cfg.consistency_threshold)
    stats.frames_rejected_identity = len(pool) - len(keep)
    if len(keep) < need:
        return failed("inconsistent_identity",
                      f"faces in the video do not consistently match one person "
                      f"({len(keep)} consistent frame(s), need {need})")

    # 5. Final pose-diverse selection, duplicate check, store.
    final = select_diverse(
        [(pool[i].quality.yaw, pool[i].quality.pitch) for i in keep],
        [pool[i].rank for i in keep],
        k=cfg.max_embeddings,
    )
    chosen = [keep[j] for j in final]
    stats.frames_used = len(chosen)
    return _check_duplicates_and_store(
        nim, model_id, embeddings[chosen], [pool[i].quality for i in chosen],
        confirm_twin_of, cfg, repo, video=stats,
    )
