"""Enrollment: register a student's face embeddings from still images or a video."""

from .camera import CameraProfile
from .service import (
    EnrollmentConfig,
    EnrollmentResult,
    ImageIssue,
    VideoStats,
    enroll_images,
    enroll_video,
)
from .video_reader import (
    VideoInfo,
    VideoReadError,
    VideoTooLargeError,
    remove_quietly,
    safe_suffix,
    sample_frames,
    save_upload,
)

__all__ = [
    "CameraProfile",
    "EnrollmentConfig",
    "EnrollmentResult",
    "ImageIssue",
    "VideoStats",
    "enroll_images",
    "enroll_video",
    "VideoInfo",
    "VideoReadError",
    "VideoTooLargeError",
    "remove_quietly",
    "safe_suffix",
    "sample_frames",
    "save_upload",
]
