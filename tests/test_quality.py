"""Unit tests for face quality checks (pure logic, no model needed)."""

import math

import cv2
import numpy as np

from src.face.geometry import ARCFACE_DST_112
from src.face.quality import (
    FaceQuality,
    QualityThresholds,
    assess_face,
    estimate_pose,
    pose_label,
    quality_issues,
)

FRONTAL = ARCFACE_DST_112.astype(np.float64) * 2.0 + 50.0  # scaled/shifted template


def test_frontal_template_is_front():
    yaw, pitch = estimate_pose(FRONTAL)
    assert abs(yaw) < 3 and abs(pitch) < 3
    assert pose_label(yaw, pitch) == "front"


def test_pose_is_roll_invariant():
    center = FRONTAL.mean(axis=0)
    a = math.radians(25)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    rolled = (FRONTAL - center) @ rot.T + center
    yaw, pitch = estimate_pose(rolled)
    assert abs(yaw) < 3 and abs(pitch) < 3


def test_nose_shift_gives_yaw_sign():
    lm = FRONTAL.copy()
    lm[2, 0] += 25  # nose toward image right
    yaw, _ = estimate_pose(lm)
    assert yaw > 15 and pose_label(yaw, 0) == "right"
    lm[2, 0] -= 50
    yaw, _ = estimate_pose(lm)
    assert yaw < -15 and pose_label(yaw, 0) == "left"


def test_nose_up_gives_positive_pitch():
    lm = FRONTAL.copy()
    lm[2, 1] -= 20  # nose closer to the eye line = looking up
    _, pitch = estimate_pose(lm)
    assert pitch > 10


def test_blur_ignores_brightness_and_contrast():
    from src.face.quality import blur_score
    rng = np.random.default_rng(3)
    base = cv2.GaussianBlur(rng.integers(0, 256, (200, 200)).astype(np.float32), (0, 0), 1.0)
    base = (base - base.mean()) / base.std()
    box = np.array([20, 20, 180, 180], np.float32)

    def img(mean, std):
        g = np.clip(base * std + mean, 0, 255).astype(np.uint8)
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)

    bright, dark = blur_score(img(128, 50), box), blur_score(img(30, 15), box)
    assert abs(bright - dark) / bright < 0.15          # same sharpness, very different light
    soft = cv2.GaussianBlur(img(30, 15), (0, 0), 2.0)
    assert blur_score(soft, box) < 0.5 * dark          # real blur still lowers it
    flat = np.full((200, 200, 3), 128, np.uint8)
    assert blur_score(flat, box) == 0.0


def test_blur_and_size_measured():
    rng = np.random.default_rng(0)
    sharp = rng.integers(0, 255, (300, 300, 3), dtype=np.uint8)
    blurry = cv2.GaussianBlur(sharp, (31, 31), 10)
    box = np.array([50, 50, 250, 250])
    q_sharp = assess_face(sharp, box, 0.9, FRONTAL)
    q_blur = assess_face(blurry, box, 0.9, FRONTAL)
    assert q_sharp.blur > q_blur.blur
    assert q_sharp.face_size == 200
    assert q_sharp.pose == "front"


def test_no_landmarks_skips_pose():
    img = np.zeros((100, 100, 3), np.uint8)
    q = assess_face(img, np.array([10, 10, 90, 90]), 0.8, None)
    assert q.yaw is None and q.pose is None


def test_quality_issues():
    t = QualityThresholds(min_face_size=80, blur_threshold=60, max_yaw=45, max_pitch=35)
    good = FaceQuality(face_size=120, det_score=0.9, blur=200, yaw=10, pitch=-5, pose="front")
    assert quality_issues(good, t) == []
    bad = FaceQuality(face_size=40, det_score=0.9, blur=10, yaw=60, pitch=40, pose="right")
    assert len(quality_issues(bad, t)) == 4
