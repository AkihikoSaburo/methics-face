"""Attendance scans from IoT cameras: device auth, quality gate, result delivery."""

from .auth import (DEVICE_ID_PATTERN, DeviceAuthError, ReplayCache, sign, sign_ping,
                   verify_ping, verify_request)
from .delivery import notify_worker, start_worker, stop_worker
from .liveness import LivenessConfig, LivenessResult, assess_liveness
from .service import RETAKE_MESSAGES, ScanConfig, ScanOutcome, check_frames, process_scan

__all__ = [
    "DEVICE_ID_PATTERN",
    "DeviceAuthError",
    "ReplayCache",
    "sign",
    "sign_ping",
    "verify_ping",
    "verify_request",
    "notify_worker",
    "start_worker",
    "stop_worker",
    "LivenessConfig",
    "LivenessResult",
    "assess_liveness",
    "RETAKE_MESSAGES",
    "ScanConfig",
    "ScanOutcome",
    "check_frames",
    "process_scan",
]
