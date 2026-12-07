"""Attendance scans from IoT cameras: device auth, quality gate, result delivery."""

from .auth import DEVICE_ID_PATTERN, DeviceAuthError, ReplayCache, sign, verify_request
from .delivery import notify_worker, start_worker, stop_worker
from .service import RETAKE_MESSAGES, ScanConfig, ScanOutcome, check_frames, process_scan

__all__ = [
    "DEVICE_ID_PATTERN",
    "DeviceAuthError",
    "ReplayCache",
    "sign",
    "verify_request",
    "notify_worker",
    "start_worker",
    "stop_worker",
    "RETAKE_MESSAGES",
    "ScanConfig",
    "ScanOutcome",
    "check_frames",
    "process_scan",
]
