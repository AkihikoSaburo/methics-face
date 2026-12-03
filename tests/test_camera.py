"""Tests for the enrollment camera profile (downscale registration frames to ESP32 size)."""

import numpy as np
import pytest

from src.enrollment import CameraProfile, enroll_images, enroll_video
from src.enrollment.service import EnrollmentConfig

from test_enrollment import CFG as IMG_CFG, FakePipeline, FakeRepo, PERSON_A, _near
from test_enrollment_video import CFG as VID_CFG, FakeVideoPipeline

ESP32 = CameraProfile.parse("640x480")


def _frame(h: int, w: int) -> np.ndarray:
    return np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype=np.uint8)


# ---------------------------------------------------------------------------
# CameraProfile
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("w,h,expected", [
    (1920, 1080, (640, 360)),   # landscape 16:9 phone video
    (1080, 1920, (360, 640)),   # portrait (phone held upright): box is rotated
    (1280, 960, (640, 480)),    # same 4:3 aspect as the ESP32
    (640, 480, (640, 480)),     # already ESP32 size
    (320, 240, (320, 240)),     # smaller: never upscaled
])
def test_target_size(w, h, expected):
    assert ESP32.target_size(w, h) == expected


def test_apply_downscales_frame():
    out = ESP32.apply(_frame(1080, 1920))
    assert out.shape == (360, 640, 3) and out.dtype == np.uint8


def test_apply_small_frame_untouched():
    img = _frame(240, 320)
    assert ESP32.apply(img) is img


def test_jpeg_reencode_keeps_shape_and_changes_pixels():
    img = _frame(480, 640)
    out = CameraProfile(jpeg_quality=20).apply(img)
    assert out.shape == img.shape and not np.array_equal(out, img)


@pytest.mark.parametrize("value", ["", "off", "OFF", "0", "none"])
def test_parse_off(value):
    assert not CameraProfile.parse(value).enabled


def test_parse_values():
    assert CameraProfile.parse(" 800X600 ", 12) == CameraProfile(800, 600, 12)


@pytest.mark.parametrize("res,q", [("640", 0), ("640x", 0), ("axb", 0), ("0x480", 0), ("640x480", 101)])
def test_parse_invalid(res, q):
    with pytest.raises(ValueError):
        CameraProfile.parse(res, q)


def test_default_config_does_not_resize():
    assert not EnrollmentConfig(IMG_CFG.quality, 0.5, 0.35, 20).camera.enabled


# ---------------------------------------------------------------------------
# Enrollment sees the downscaled frames
# ---------------------------------------------------------------------------
class _ShapeSpy:
    """Wraps a fake pipeline and records the image shape passed to detect()."""

    def __init__(self, inner):
        self.inner = inner
        self.shapes = []

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def detect(self, img, *a, **kw):
        self.shapes.append(img.shape[:2])
        return self.inner.detect(img, *a, **kw)


def test_enroll_images_uses_camera_profile():
    # Boxes are in ESP32 coordinates (640x360 after downscale of 1920x1080).
    box = [[240.0, 60.0, 400.0, 280.0]]
    spy = _ShapeSpy(FakePipeline([box] * 2, [_near(PERSON_A, 0.1) for _ in range(2)]))
    cfg = EnrollmentConfig(**{**IMG_CFG.__dict__, "camera": ESP32})
    images = [(f"{i}.jpg", _frame(1080, 1920)) for i in range(2)]
    r = enroll_images(spy, "D121", images, cfg=cfg, repo=FakeRepo())
    assert spy.shapes == [(360, 640)] * 2
    assert r.status == "registered"


def test_enroll_video_uses_camera_profile():
    class BigFrames(FakeVideoPipeline):
        def frames(self, fps: float = 5.0):
            for i in range(len(self.plan)):
                self.cur = i
                yield i / fps, _frame(960, 1280)

    from test_enrollment_video import _good
    spy = _ShapeSpy(BigFrames(_good(6)))
    cfg = EnrollmentConfig(**{**VID_CFG.__dict__, "camera": ESP32})
    r = enroll_video(spy, "D121", spy.inner.frames(), cfg=cfg, repo=FakeRepo())
    assert spy.shapes == [(480, 640)] * 6
    assert r.status == "registered"
