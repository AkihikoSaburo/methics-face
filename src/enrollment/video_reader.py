"""
Video input for enrollment: save an upload to a temp file and sample frames.

Frames are yielded one at a time (never all kept in memory).
"""

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterator, Optional, Tuple

import cv2
import numpy as np

_COPY_CHUNK = 1024 * 1024
_DEFAULT_FPS = 30.0  # used when the container does not report a frame rate


class VideoTooLargeError(ValueError):
    """Upload exceeds the configured size limit."""


class VideoReadError(ValueError):
    """The file could not be opened/decoded as a video."""


@dataclass
class VideoInfo:
    """Basic facts about a video, filled while sampling."""

    fps: float = 0.0
    duration_s: Optional[float] = None   # from container metadata, may be None
    frames_sampled: int = 0
    truncated: bool = False              # stopped at max_seconds


def save_upload(src: BinaryIO, max_bytes: int, suffix: str = ".mp4") -> str:
    """
    Stream an upload into a temp file, enforcing `max_bytes`.
    Returns the temp file path; caller must delete it (see `remove_quietly`).
    """
    fd, path = tempfile.mkstemp(prefix="methics_enroll_", suffix=suffix)
    written = 0
    try:
        with os.fdopen(fd, "wb") as dst:
            while True:
                chunk = src.read(_COPY_CHUNK)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise VideoTooLargeError(
                        f"video exceeds {max_bytes / (1024 * 1024):g} MB"
                    )
                dst.write(chunk)
    except BaseException:
        remove_quietly(path)
        raise
    if written == 0:
        remove_quietly(path)
        raise VideoReadError("empty video file")
    return path


def remove_quietly(path: Optional[str]) -> None:
    """Delete a temp file, ignoring errors."""
    if path:
        try:
            os.remove(path)
        except OSError:
            pass


def safe_suffix(filename: Optional[str]) -> str:
    """File extension to keep for the temp file (helps OpenCV pick a demuxer)."""
    ext = Path(filename or "").suffix.lower()
    return ext if ext.isascii() and 1 < len(ext) <= 6 and ext[1:].isalnum() else ".mp4"


def sample_frames(
    path: str,
    sample_fps: float,
    max_seconds: float,
    info: Optional[VideoInfo] = None,
) -> Iterator[Tuple[float, np.ndarray]]:
    """
    Yield (timestamp_seconds, BGR frame) at about `sample_fps`, up to `max_seconds`.
    Skipped frames are only grabbed (not decoded to BGR), which is cheaper.
    Fills `info` (if given) as it goes.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        cap.release()
        raise VideoReadError("cannot open video (unsupported or corrupt file)")

    info = info if info is not None else VideoInfo()
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = float(fps) if fps and 1.0 <= fps <= 240.0 else _DEFAULT_FPS
    info.fps = fps
    n_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    info.duration_s = float(n_frames) / fps if n_frames and n_frames > 0 else None

    step = max(1, int(round(fps / max(sample_fps, 0.1))))
    idx = 0
    decoded_any = False
    try:
        while True:
            t = idx / fps
            if t > max_seconds:
                info.truncated = True
                break
            if not cap.grab():
                break
            if idx % step == 0:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    decoded_any = True
                    info.frames_sampled += 1
                    yield t, frame
            idx += 1
    finally:
        cap.release()

    if not decoded_any:
        raise VideoReadError("video has no decodable frames")
