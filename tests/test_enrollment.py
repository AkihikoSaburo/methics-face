"""
Tests for the image enrollment service with a fake pipeline and fake DB
(no model files, no PostgreSQL needed).
"""

from typing import Dict, List, Optional

import numpy as np
import pytest

from src.enrollment.service import (
    EnrollmentConfig,
    best_per_nim,
    consistency_outliers,
    enroll_images,
)
from src.face.geometry import ARCFACE_DST_112
from src.face.quality import QualityThresholds
from src.face.selector import select_primary_face

RNG = np.random.default_rng(42)
CFG = EnrollmentConfig(
    quality=QualityThresholds(min_face_size=80, blur_threshold=60, max_yaw=45, max_pitch=35),
    duplicate_threshold=0.5,
    consistency_threshold=0.35,
    search_k=20,
)
BIG_CENTER = [220.0, 120.0, 420.0, 360.0]


def _unit(v: np.ndarray) -> np.ndarray:
    return (v / np.linalg.norm(v)).astype(np.float32)


PERSON_A = _unit(RNG.normal(size=512))
PERSON_B = _unit(RNG.normal(size=512))


def _near(base: np.ndarray, noise: float = 0.3) -> np.ndarray:
    return _unit(base + noise * _unit(RNG.normal(size=512)))


def _sharp_image() -> np.ndarray:
    return RNG.integers(0, 255, (480, 640, 3), dtype=np.uint8)


def _landmarks(box: List[float]) -> np.ndarray:
    x1, y1, x2, y2 = box
    s = (x2 - x1) / 112.0
    return ARCFACE_DST_112 * s + np.array([x1, y1])


class FakePipeline:
    """Detector returns preset boxes per image; recognizer returns preset embeddings."""

    rec_model_id = "face_recognition/test.onnx"

    def __init__(self, boxes_per_image: List[List[List[float]]], embeddings: List[np.ndarray]):
        self.boxes = boxes_per_image
        self.embeddings = list(embeddings)
        self.detect_calls = 0
        self.embed_calls = 0

    def detect(self, img, conf_threshold=None, iou_threshold=None):
        b = np.array(self.boxes[self.detect_calls], dtype=np.float32).reshape(-1, 4)
        self.detect_calls += 1
        lmk = np.stack([_landmarks(list(x)) for x in b]) if len(b) else None
        return b, np.full(len(b), 0.9, dtype=np.float32), lmk

    def select_primary(self, img, boxes, scores):
        return select_primary_face(boxes, scores, img.shape)

    def embed_face(self, img, box, score, landmarks=None):
        emb = self.embeddings[self.embed_calls]
        self.embed_calls += 1
        return {"embedding": emb, "confidence": score, "bbox": list(box)}


class FakeRepo:
    """In-memory stand-in for src.db.repository."""

    def __init__(self, stored: Optional[Dict[str, List[np.ndarray]]] = None,
                 twins: Optional[List[List[str]]] = None):
        self.stored = stored or {}
        self.twins = twins or []
        self.saved = None

    def search_nearest(self, query, model_id, k):
        hits = [(n, float(e @ query)) for n, embs in self.stored.items() for e in embs]
        return sorted(hits, key=lambda h: h[1], reverse=True)[:k]

    def get_twin_members(self, nim):
        for g in self.twins:
            if nim in g:
                return sorted(g)
        return []

    def get_subject(self, nim):
        return {"nim": nim} if nim in self.stored else None

    def replace_embeddings(self, nim, model_id, items, twin_with=None):
        self.saved = (nim, model_id, list(items), twin_with)


def _images(n: int):
    return [(f"img{i}.jpg", _sharp_image()) for i in range(n)]


# ---------------------------------------------------------------------------
def test_registered_and_saved():
    pipe = FakePipeline([[BIG_CENTER]] * 3, [_near(PERSON_A) for _ in range(3)])
    repo = FakeRepo()
    r = enroll_images(pipe, "D121", _images(3), cfg=CFG, repo=repo)
    assert r.status == "registered" and r.num_embeddings == 3
    nim, model_id, items, twin = repo.saved
    assert nim == "D121" and model_id == "face_recognition/test.onnx" and twin is None
    assert items[0].pose == "front"


def test_no_face_in_one_image_fails_before_recognizer():
    pipe = FakePipeline([[BIG_CENTER], [], [BIG_CENTER]], [PERSON_A] * 3)
    repo = FakeRepo()
    r = enroll_images(pipe, "D121", _images(3), cfg=CFG, repo=repo)
    assert r.status == "failed" and r.reason == "no_face"
    assert [i.index for i in r.image_issues] == [2]
    assert r.image_issues[0].filename == "img1.jpg"
    assert pipe.detect_calls == 3  # all images were checked
    assert pipe.embed_calls == 0   # recognizer never ran
    assert repo.saved is None


def test_ambiguous_image_fails():
    two_faces = [[170, 140, 310, 320], [330, 140, 470, 320]]
    pipe = FakePipeline([[BIG_CENTER], two_faces], [PERSON_A] * 2)
    r = enroll_images(pipe, "D121", _images(2), cfg=CFG, repo=FakeRepo())
    assert r.status == "failed" and r.reason == "ambiguous_face"
    assert pipe.embed_calls == 0


def test_background_face_does_not_block():
    pipe = FakePipeline([[BIG_CENTER, [5, 5, 60, 70]]], [_near(PERSON_A)])
    r = enroll_images(pipe, "D121", _images(1), cfg=CFG, repo=FakeRepo())
    assert r.status == "registered"


def test_small_face_is_low_quality():
    pipe = FakePipeline([[[300, 220, 340, 270]]], [PERSON_A])
    r = enroll_images(pipe, "D121", _images(1), cfg=CFG, repo=FakeRepo())
    assert r.status == "failed" and r.reason == "low_quality"
    assert "too small" in r.image_issues[0].detail
    assert pipe.embed_calls == 0


def test_blurry_image_is_low_quality():
    pipe = FakePipeline([[BIG_CENTER]], [PERSON_A])
    flat = [("flat.jpg", np.full((480, 640, 3), 128, np.uint8))]
    r = enroll_images(pipe, "D121", flat, cfg=CFG, repo=FakeRepo())
    assert r.status == "failed" and r.reason == "low_quality"
    assert "blurry" in r.image_issues[0].detail


def test_different_person_is_inconsistent():
    embs = [_near(PERSON_A), _near(PERSON_A), _near(PERSON_B)]
    pipe = FakePipeline([[BIG_CENTER]] * 3, embs)
    repo = FakeRepo()
    r = enroll_images(pipe, "D121", _images(3), cfg=CFG, repo=repo)
    assert r.status == "failed" and r.reason == "inconsistent_identity"
    assert [i.index for i in r.image_issues] == [3]
    assert repo.saved is None


def test_possible_duplicate_then_confirm_twin():
    repo = FakeRepo(stored={"D999": [_near(PERSON_A)]})
    pipe = FakePipeline([[BIG_CENTER]] * 2, [_near(PERSON_A), _near(PERSON_A)])
    r = enroll_images(pipe, "D121", _images(2), cfg=CFG, repo=repo)
    assert r.status == "possible_duplicate"
    assert r.similar_subjects[0][0] == "D999"
    assert repo.saved is None

    pipe = FakePipeline([[BIG_CENTER]] * 2, [_near(PERSON_A), _near(PERSON_A)])
    r = enroll_images(pipe, "D121", _images(2), confirm_twin_of="D999", cfg=CFG, repo=repo)
    assert r.status == "registered"
    assert repo.saved[3] == "D999"


def test_reenroll_known_twin_is_not_duplicate():
    repo = FakeRepo(stored={"D121": [PERSON_A], "D999": [_near(PERSON_A)]},
                    twins=[["D121", "D999"]])
    pipe = FakePipeline([[BIG_CENTER]], [_near(PERSON_A)])
    r = enroll_images(pipe, "D121", _images(1), cfg=CFG, repo=repo)
    assert r.status == "registered"


def test_unknown_twin_fails_before_any_model_work():
    pipe = FakePipeline([[BIG_CENTER]], [PERSON_A])
    r = enroll_images(pipe, "D121", _images(1), confirm_twin_of="NOPE", cfg=CFG, repo=FakeRepo())
    assert r.status == "failed" and r.reason == "twin_not_found"
    assert pipe.detect_calls == 0 and pipe.embed_calls == 0


# ---------------------------------------------------------------------------
def test_consistency_outliers_pure():
    embs = np.stack([_near(PERSON_A), _near(PERSON_A), _near(PERSON_A), _near(PERSON_B)])
    assert consistency_outliers(embs, 0.35) == [3]
    assert consistency_outliers(embs[:1], 0.35) == []


def test_best_per_nim_groups_and_excludes():
    hits = [("A", 0.4), ("B", 0.7), ("A", 0.6), ("C", 0.9)]
    assert best_per_nim(hits, exclude={"C"}) == {"A": 0.6, "B": 0.7}


@pytest.mark.parametrize("n", [1, 6])
def test_image_count_bounds_ok(n):
    pipe = FakePipeline([[BIG_CENTER]] * n, [_near(PERSON_A) for _ in range(n)])
    r = enroll_images(pipe, "D121", _images(n), cfg=CFG, repo=FakeRepo())
    assert r.status == "registered" and r.num_embeddings == n
