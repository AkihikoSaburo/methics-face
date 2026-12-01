"""Unit tests for primary-face selection (pure logic, no model needed)."""

import numpy as np

from src.face.selector import select_primary_face

IMG = (480, 640, 3)  # h, w, c


def _sel(boxes, scores=None):
    boxes = np.array(boxes, dtype=np.float32).reshape(-1, 4)
    scores = np.full(len(boxes), 0.9) if scores is None else np.array(scores)
    return select_primary_face(boxes, scores, IMG)


def test_no_face():
    sel = _sel([])
    assert sel.status == "no_face"
    assert sel.index is None and sel.primary is None


def test_single_face():
    sel = _sel([[100, 100, 200, 220]])
    assert sel.status == "ok" and sel.index == 0


def test_big_center_face_beats_small_background_faces():
    boxes = [
        [10, 10, 50, 60],        # small, corner
        [240, 140, 400, 340],    # big, center  -> primary
        [560, 300, 620, 370],    # small, edge
    ]
    sel = _sel(boxes)
    assert sel.status == "ok" and sel.index == 1
    assert sel.primary.bbox[0] == 240


def test_choice_ignores_detector_confidence():
    # Background face has higher detector confidence but is small and off-center.
    sel = _sel([[0, 0, 60, 70], [250, 150, 390, 320]], scores=[0.99, 0.6])
    assert sel.status == "ok" and sel.index == 1


def test_two_equal_faces_side_by_side_is_ambiguous():
    # Same size, mirrored around the center -> same score.
    sel = _sel([[170, 140, 310, 320], [330, 140, 470, 320]])
    assert sel.status == "ambiguous"
    assert sel.index is None and len(sel.candidates) == 2


def test_equal_size_but_one_far_off_center_is_ok():
    sel = _sel([[250, 150, 390, 320], [0, 0, 140, 170]])
    assert sel.status == "ok" and sel.index == 0


def test_similar_score_but_different_size_is_ok():
    # Small centered face vs larger off-center face: scores may be close,
    # but sizes differ a lot, so it is not "two people equally in frame".
    sel = _sel([[300, 220, 340, 260], [20, 150, 180, 330]])
    assert sel.status == "ok"
    assert sel.index == 1  # larger face wins


def test_candidates_sorted_best_first():
    sel = _sel([[10, 10, 50, 60], [240, 140, 400, 340]])
    scores = [c.score for c in sel.candidates]
    assert scores == sorted(scores, reverse=True)
