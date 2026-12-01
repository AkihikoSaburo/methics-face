"""
Tests for video enrollment (fake pipeline + fake DB) and the frame sampler
(a tiny real video written with OpenCV).
"""

from typing import List, Optional

import cv2
import numpy as np
import pytest

from src.enrollment.service import (
    EnrollmentConfig,
    enroll_video,
    identity_inliers,
    select_diverse,
)
from src.enrollment.video_reader import (
    VideoReadError,
    VideoTooLargeError,
    sample_frames,
    save_upload,
)
from src.face.geometry import ARCFACE_DST_112
from src.face.quality import QualityThresholds
from src.face.selector import select_primary_face

from test_enrollment import BIG_CENTER, PERSON_A, PERSON_B, FakeRepo, _near

RNG = np.random.default_rng(7)
CFG = EnrollmentConfig(
    quality=QualityThresholds(min_face_size=80, blur_threshold=60, max_yaw=45, max_pitch=35),
    duplicate_threshold=0.5,
    consistency_threshold=0.35,
    search_k=20,
    min_embeddings=3,
    max_embeddings=4,
    no_face_grace_seconds=2.0,
)
SMALL = [300.0, 220.0, 340.0, 270.0]          # fails MIN_FACE_SIZE
TWO_EQUAL = [[170, 140, 310, 320], [330, 140, 470, 320]]


def _landmarks(box: List[float], nose_dx: float = 0.0) -> np.ndarray:
    x1, y1, x2, _ = box
    s = (x2 - x1) / 112.0
    lm = ARCFACE_DST_112 * s + np.array([x1, y1])
    lm[2, 0] += nose_dx * s
    return lm


class FakeVideoPipeline:
    """
    Frame i is described by plan[i] = (boxes, embedding, nose_dx).
    align_face returns a crop tagged with the frame index; embed_aligned maps it back.
    """

    rec_model_id = "face_recognition/test.onnx"

    def __init__(self, plan):
        self.plan = plan
        self.cur = -1
        self.detect_calls = 0
        self.embed_calls = 0

    def frames(self, fps: float = 5.0):
        for i in range(len(self.plan)):
            self.cur = i
            yield i / fps, RNG.integers(0, 255, (480, 640, 3), dtype=np.uint8)

    def detect(self, img, conf_threshold=None, iou_threshold=None):
        self.detect_calls += 1
        boxes, _, dx = self.plan[self.cur]
        b = np.array(boxes, dtype=np.float32).reshape(-1, 4)
        lmk = np.stack([_landmarks(list(x), dx) for x in b]) if len(b) else None
        return b, np.full(len(b), 0.9, dtype=np.float32), lmk

    def select_primary(self, img, boxes, scores):
        return select_primary_face(boxes, scores, img.shape)

    def align_face(self, img, box, landmarks=None):
        return np.full((4, 4), self.cur, dtype=np.int32)

    def embed_aligned(self, aligned):
        self.embed_calls += 1
        return self.plan[int(aligned[0, 0])][1]


def _good(n: int, person=PERSON_A, dxs: Optional[List[float]] = None):
    dxs = dxs or [0.0] * n
    return [([BIG_CENTER], _near(person, 0.3), dxs[i]) for i in range(n)]


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------
def test_select_diverse_spreads_poses():
    poses = [(0, 0), (1, 0), (2, 1), (-30, 0), (30, 0), (0, 20)]
    ranks = [0.5, 0.9, 0.4, 0.3, 0.3, 0.3]
    picked = select_diverse(poses, ranks, 4)
    assert picked[0] == 1                       # best-ranked frontal first
    assert {3, 4, 5} <= set(picked)             # extremes before near-duplicates


def test_select_diverse_bounds():
    assert select_diverse([], [], 3) == []
    assert sorted(select_diverse([(0, 0)] * 3, [0.1, 0.2, 0.3], 10)) == [0, 1, 2]
    assert select_diverse([(None, None)] * 3, [0.1, 0.9, 0.3], 1) == [1]


def test_identity_inliers_drops_passerby_even_at_start():
    embs = np.stack([_near(PERSON_B), _near(PERSON_B)] + [_near(PERSON_A) for _ in range(6)])
    assert identity_inliers(embs, 0.35) == list(range(2, 8))


# ---------------------------------------------------------------------------
# enroll_video
# ---------------------------------------------------------------------------
def test_video_registered_with_pose_diverse_subset():
    plan = _good(12, dxs=[0, 0, 0, 0, 20, 20, -20, -20, 0, 0, 10, -10])
    pipe = FakeVideoPipeline(plan)
    repo = FakeRepo()
    r = enroll_video(pipe, "D121", pipe.frames(), cfg=CFG, repo=repo)
    assert r.status == "registered"
    assert r.num_embeddings == CFG.max_embeddings == r.video.frames_used
    assert pipe.embed_calls == min(12, 2 * CFG.max_embeddings)   # bounded recognizer work
    poses = {i.pose for i in repo.saved[2]}
    assert {"front", "left", "right"} <= poses


def test_video_no_face_at_start_stops_early():
    plan = [([], None, 0.0)] * 50 + _good(10)
    pipe = FakeVideoPipeline(plan)
    r = enroll_video(pipe, "D121", pipe.frames(), cfg=CFG, repo=FakeRepo())
    assert r.status == "failed" and r.reason == "no_face" and r.video.stopped_early
    assert pipe.detect_calls == 11       # frames at t=0.0 .. 2.0 s at 5 fps
    assert pipe.embed_calls == 0


def test_video_too_few_face_frames():
    plan = _good(2) + [([], None, 0.0)] * 5
    pipe = FakeVideoPipeline(plan)
    r = enroll_video(pipe, "D121", pipe.frames(), cfg=CFG, repo=FakeRepo())
    assert r.status == "failed" and r.reason == "no_face"
    assert pipe.embed_calls == 0


def test_video_mostly_low_quality():
    plan = [([SMALL], PERSON_A, 0.0)] * 8 + _good(1)
    pipe = FakeVideoPipeline(plan)
    r = enroll_video(pipe, "D121", pipe.frames(), cfg=CFG, repo=FakeRepo())
    assert r.status == "failed" and r.reason == "low_quality"
    assert r.video.frames_low_quality == 8 and pipe.embed_calls == 0


def test_video_mostly_ambiguous():
    plan = [(TWO_EQUAL, PERSON_A, 0.0)] * 8
    pipe = FakeVideoPipeline(plan)
    r = enroll_video(pipe, "D121", pipe.frames(), cfg=CFG, repo=FakeRepo())
    assert r.status == "failed" and r.reason == "ambiguous_face"


def test_video_passerby_frames_are_dropped_not_fatal():
    plan = _good(2, person=PERSON_B) + _good(8)
    pipe = FakeVideoPipeline(plan)
    repo = FakeRepo()
    r = enroll_video(pipe, "D121", pipe.frames(), cfg=CFG, repo=repo)
    assert r.status == "registered"
    assert r.video.frames_rejected_identity == 2
    stored = np.stack([i.embedding for i in repo.saved[2]])
    assert float((stored @ PERSON_A).min()) > 0.8


def test_video_no_dominant_identity_fails():
    people = [_near(PERSON_A), _near(PERSON_B), _unit_rand(), _unit_rand(), _unit_rand()]
    plan = [([BIG_CENTER], e, 0.0) for e in people]
    pipe = FakeVideoPipeline(plan)
    r = enroll_video(pipe, "D121", pipe.frames(), cfg=CFG, repo=FakeRepo())
    assert r.status == "failed" and r.reason == "inconsistent_identity"


def test_video_possible_duplicate():
    repo = FakeRepo(stored={"D999": [_near(PERSON_A)]})
    pipe = FakeVideoPipeline(_good(5))
    r = enroll_video(pipe, "D121", pipe.frames(), cfg=CFG, repo=repo)
    assert r.status == "possible_duplicate" and r.similar_subjects[0][0] == "D999"
    assert repo.saved is None


def _unit_rand() -> np.ndarray:
    v = RNG.normal(size=512)
    return (v / np.linalg.norm(v)).astype(np.float32)


# ---------------------------------------------------------------------------
# video_reader
# ---------------------------------------------------------------------------
def _write_video(path, seconds: float, fps: int = 30) -> None:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (160, 120))
    assert w.isOpened()
    for i in range(int(seconds * fps)):
        w.write(np.full((120, 160, 3), i % 255, np.uint8))
    w.release()


def test_sample_frames_rate_and_truncation(tmp_path):
    p = tmp_path / "v.avi"
    _write_video(p, seconds=4)
    ts = [t for t, _ in sample_frames(str(p), sample_fps=5, max_seconds=2)]
    assert ts[0] == 0.0 and ts[-1] <= 2.0
    assert 10 <= len(ts) <= 11
    assert all(abs((b - a) - 0.2) < 1e-6 for a, b in zip(ts, ts[1:]))


def test_sample_frames_rejects_garbage(tmp_path):
    p = tmp_path / "bad.mp4"
    p.write_bytes(b"not a video at all")
    with pytest.raises(VideoReadError):
        list(sample_frames(str(p), 5, 20))


def test_save_upload_enforces_size(tmp_path):
    import io, os
    with pytest.raises(VideoTooLargeError):
        save_upload(io.BytesIO(b"x" * 2000), max_bytes=1000)
    path = save_upload(io.BytesIO(b"x" * 500), max_bytes=1000, suffix=".webm")
    assert path.endswith(".webm") and os.path.getsize(path) == 500
    os.remove(path)
    with pytest.raises(VideoReadError):
        save_upload(io.BytesIO(b""), max_bytes=1000)
