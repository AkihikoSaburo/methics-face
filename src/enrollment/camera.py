"""
Make enrollment frames look like the attendance camera (ESP32-CAM).

Registration is recorded with a different (better) camera than attendance.
Embeddings from sharp high-resolution frames match low-resolution ESP32 photos
worse, so every enrollment frame is first downscaled to the ESP32 resolution
(and optionally re-encoded as JPEG) before detection, quality check and the
recognizer run.
"""

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np

_OFF_VALUES = {"", "0", "off", "none", "false"}


@dataclass(frozen=True)
class CameraProfile:
    """
    Target camera for enrollment frames. ``width``/``height`` = 0 disables resizing,
    ``jpeg_quality`` = 0 disables JPEG re-encoding.
    """

    width: int = 0
    height: int = 0
    jpeg_quality: int = 0

    @property
    def enabled(self) -> bool:
        """True if this profile changes frames at all."""
        return (self.width > 0 and self.height > 0) or self.jpeg_quality > 0

    @classmethod
    def parse(cls, resolution: str, jpeg_quality: int = 0) -> "CameraProfile":
        """
        Build from ``"WIDTHxHEIGHT"`` (e.g. ``"640x480"``; ``""``/``"off"`` disables)
        and a JPEG quality 1-100 (0 disables). Raises ValueError on bad input.
        """
        if not 0 <= jpeg_quality <= 100:
            raise ValueError(f"ENROLL_JPEG_QUALITY must be 0-100, got {jpeg_quality}")
        value = (resolution or "").strip().lower()
        if value in _OFF_VALUES:
            return cls(0, 0, jpeg_quality)
        try:
            w, h = (int(p) for p in value.split("x"))
        except ValueError:
            raise ValueError(
                f"ENROLL_CAMERA_RESOLUTION must look like 640x480 or 'off', got {resolution!r}"
            ) from None
        if w <= 0 or h <= 0:
            raise ValueError(f"ENROLL_CAMERA_RESOLUTION must be positive, got {resolution!r}")
        return cls(w, h, jpeg_quality)

    def target_size(self, frame_w: int, frame_h: int) -> Tuple[int, int]:
        """
        Output (width, height): fit the frame inside the camera resolution, keeping
        aspect ratio. The box is rotated for portrait frames (phone held upright),
        and frames are never upscaled.
        """
        if self.width <= 0 or self.height <= 0:
            return frame_w, frame_h
        long_side, short_side = max(self.width, self.height), min(self.width, self.height)
        box_w, box_h = (long_side, short_side) if frame_w >= frame_h else (short_side, long_side)
        scale = min(box_w / frame_w, box_h / frame_h, 1.0)
        return max(1, round(frame_w * scale)), max(1, round(frame_h * scale))

    def apply(self, img: np.ndarray) -> np.ndarray:
        """Return the frame as the attendance camera would deliver it."""
        if not self.enabled:
            return img
        h, w = img.shape[:2]
        tw, th = self.target_size(w, h)
        if (tw, th) != (w, h):
            img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        if self.jpeg_quality > 0:
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
            if ok:
                img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return img
