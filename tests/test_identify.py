"""Tests for /identify decision logic and service (fake pipeline + fake DB)."""

import numpy as np
import pytest

from src.face.pipeline import PrimaryFaceResult
from src.face.selector import select_primary_face
from src.identification.service import (
    MultipleFacesError,
    NoFaceError,
    decide,
    identify,
)

from test_enrollment import PERSON_A, PERSON_B, FakeRepo, _near

THR, MARGIN = 0.45, 0.05
NO_TWINS = lambda nim: []  # noqa: E731


# ---------------------------------------------------------------------------
# decide() — pure
# ---------------------------------------------------------------------------
def test_empty_db_is_no_match():
    r = decide([], THR, MARGIN, NO_TWINS)
    assert r.status == "no_match" and r.nim is None and r.similarity is None


def test_below_threshold_is_no_match_but_reports_score():
    r = decide([("A", 0.30), ("B", 0.20)], THR, MARGIN, NO_TWINS)
    assert r.status == "no_match" and r.nim is None and r.similarity == 0.30
    assert r.candidates == []


def test_clear_winner_is_match():
    r = decide([("A", 0.70), ("B", 0.50)], THR, MARGIN, NO_TWINS)
    assert r.status == "match" and r.nim == "A" and r.similarity == 0.70
    assert r.candidates == [] and not r.needs_secondary_verification


def test_runner_up_below_threshold_does_not_make_ambiguous():
    r = decide([("A", 0.47), ("B", 0.44)], THR, MARGIN, NO_TWINS)
    assert r.status == "match" and r.nim == "A"


def test_two_close_scores_above_threshold_is_ambiguous():
    r = decide([("A", 0.62), ("B", 0.60), ("C", 0.50)], THR, MARGIN, NO_TWINS)
    assert r.status == "ambiguous" and r.nim is None and r.similarity == 0.62
    assert [c.nim for c in r.candidates] == ["A", "B"]   # C is too far behind
    assert not r.needs_secondary_verification


def test_twin_always_wins_even_with_clear_margin():
    twins = lambda nim: ["A", "A2"] if nim in ("A", "A2") else []  # noqa: E731
    r = decide([("A", 0.80), ("X", 0.30)], THR, MARGIN, twins)
    assert r.status == "twin" and r.nim == "A" and r.needs_secondary_verification
    assert [c.nim for c in r.candidates] == ["A", "A2"]
    assert r.candidates[1].similarity is None   # twin not among nearest hits


def test_twin_candidates_sorted_by_score():
    twins = lambda nim: ["A", "A2"]  # noqa: E731
    r = decide([("A2", 0.70), ("A", 0.69)], THR, MARGIN, twins)
    assert r.status == "twin" and r.nim == "A2"
    assert [c.nim for c in r.candidates] == ["A2", "A"]


# ---------------------------------------------------------------------------
# identify() — with fake pipeline and DB
# ---------------------------------------------------------------------------
class FakeIdPipeline:
    rec_model_id = "face_recognition/test.onnx"
    sim_threshold = THR

    def __init__(self, boxes, embedding=None):
        self.boxes = np.array(boxes, dtype=np.float32).reshape(-1, 4)
        self.embedding = embedding
        self.embed_calls = 0

    def process_primary_face(self, img, conf_threshold=None, iou_threshold=None):
        sel = select_primary_face(self.boxes, np.full(len(self.boxes), 0.9), img.shape)
        if sel.status != "ok":
            return PrimaryFaceResult(status=sel.status, selection=sel)
        self.embed_calls += 1
        return PrimaryFaceResult("ok", sel, {"embedding": self.embedding, "confidence": 0.9})


IMG = np.zeros((480, 640, 3), np.uint8)
CENTER = [220, 120, 420, 360]


def test_identify_match():
    repo = FakeRepo(stored={"A": [_near(PERSON_A) for _ in range(3)], "B": [_near(PERSON_B)]})
    r = identify(FakeIdPipeline([CENTER], _near(PERSON_A)), IMG, repo=repo, margin=MARGIN)
    assert r.status == "match" and r.nim == "A"
    assert r.model_id == "face_recognition/test.onnx" and r.confidence == 0.9


def test_identify_unregistered_is_no_match():
    repo = FakeRepo(stored={"A": [_near(PERSON_A)]})
    r = identify(FakeIdPipeline([CENTER], _near(PERSON_B)), IMG, repo=repo, margin=MARGIN)
    assert r.status == "no_match" and r.nim is None


def test_identify_twin():
    repo = FakeRepo(stored={"A": [_near(PERSON_A)], "A2": [_near(PERSON_A)]}, twins=[["A", "A2"]])
    r = identify(FakeIdPipeline([CENTER], _near(PERSON_A)), IMG, repo=repo, margin=MARGIN)
    assert r.status == "twin" and {c.nim for c in r.candidates} == {"A", "A2"}


def test_identify_no_face_raises_without_recognizer():
    pipe = FakeIdPipeline([], None)
    with pytest.raises(NoFaceError):
        identify(pipe, IMG, repo=FakeRepo())
    assert pipe.embed_calls == 0


def test_identify_two_equal_faces_raises_multiple_faces():
    pipe = FakeIdPipeline([[170, 140, 310, 320], [330, 140, 470, 320]], PERSON_A)
    with pytest.raises(MultipleFacesError):
        identify(pipe, IMG, repo=FakeRepo())
    assert pipe.embed_calls == 0


def test_identify_ignores_small_background_face():
    repo = FakeRepo(stored={"A": [_near(PERSON_A)]})
    pipe = FakeIdPipeline([CENTER, [5, 5, 50, 60]], _near(PERSON_A))
    assert identify(pipe, IMG, repo=repo, margin=MARGIN).status == "match"
