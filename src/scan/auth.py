"""
Device authentication for POST /scans (docs/scan-flow.md, Bagian 3).

All devices share one secret (DEVICE_SECRET). The secret is never sent; the
device signs each request with HMAC-SHA256 over

    timestamp \\n device_id \\n captured_at \\n distance_cm \\n flash \\n frames_sha256

(docs/panduan-iot-scan.md, Bagian 4). ``distance_cm`` may be the empty string.
POST /devices/ping signs ``timestamp \\n device_id \\n ping`` instead (3 lines,
so it can never match a /scans signature: device_id has no newline).

The HMAC key is the secret string itself as ASCII/UTF-8 bytes (a 64-char hex
string is NOT hex-decoded). A signature is accepted once (anti-replay) and only
while the device clock is within the tolerance of the server clock.
"""

import hashlib
import hmac
import re
import threading
import time
from typing import Dict, Optional, Sequence

DEVICE_ID_PATTERN = r"^[A-Za-z0-9._-]{1,40}$"
_DEVICE_ID_RE = re.compile(DEVICE_ID_PATTERN)
_SIGNATURE_RE = re.compile(r"^[0-9a-f]{64}$")


class DeviceAuthError(Exception):
    """Authentication failed; ``code`` is the API `detail` (e.g. ``invalid_signature``)."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def frames_sha256(frames: Sequence[bytes]) -> str:
    """Lowercase hex SHA-256 of all frame bytes concatenated in upload order."""
    h = hashlib.sha256()
    for f in frames:
        h.update(f)
    return h.hexdigest()


def string_to_sign(timestamp: str, device_id: str, captured_at: str, distance_cm: str,
                   flash: str, frames_hash: str) -> str:
    """The exact text the device signs (form values byte for byte as sent)."""
    return f"{timestamp}\n{device_id}\n{captured_at}\n{distance_cm}\n{flash}\n{frames_hash}"


def sign(secret: str, timestamp: str, device_id: str, captured_at: str, distance_cm: str,
         flash: str, frames: Sequence[bytes]) -> str:
    """Compute the signature a device must send (lowercase hex). Used by tests and tools."""
    msg = string_to_sign(timestamp, device_id, captured_at, distance_cm, flash,
                         frames_sha256(frames))
    return hmac.new(secret.encode("utf-8"), msg.encode("utf-8"), hashlib.sha256).hexdigest()


def ping_string_to_sign(timestamp: str, device_id: str) -> str:
    """The exact text a device signs for POST /devices/ping."""
    return f"{timestamp}\n{device_id}\nping"


def sign_ping(secret: str, timestamp: str, device_id: str) -> str:
    """Signature for POST /devices/ping (lowercase hex)."""
    msg = ping_string_to_sign(timestamp, device_id)
    return hmac.new(secret.encode("utf-8"), msg.encode("utf-8"), hashlib.sha256).hexdigest()


class ReplayCache:
    """
    Signatures already used, kept until they could no longer pass the timestamp
    check. In-memory: valid for one server process (the VPS runs one uvicorn worker).
    """

    def __init__(self) -> None:
        self._seen: Dict[str, float] = {}
        self._lock = threading.Lock()

    def check_and_add(self, signature: str, expires_at: float, now: float) -> bool:
        """Remember ``signature``; False if it was already used."""
        with self._lock:
            if len(self._seen) > 1000:
                self._seen = {s: t for s, t in self._seen.items() if t > now}
            if self._seen.get(signature, 0.0) > now:
                return False
            self._seen[signature] = expires_at
            return True


def verify_request(
    secret: str,
    device_id: Optional[str],
    timestamp: Optional[str],
    signature: Optional[str],
    captured_at: str,
    distance_cm: str,
    flash: str,
    frames: Sequence[bytes],
    replay_cache: ReplayCache,
    tolerance_seconds: int = 300,
    now: Optional[float] = None,
) -> None:
    """
    Raise DeviceAuthError unless the request is correctly signed, fresh and new.

    Codes: ``device_auth_disabled`` (no secret configured), ``invalid_signature``
    (missing/malformed headers or wrong signature), ``timestamp_out_of_range``,
    ``replayed_request``.
    """
    sig = _check_headers(secret, device_id, timestamp, signature)
    expected = sign(secret, timestamp, device_id, captured_at, distance_cm, flash, frames)
    _check_signature(expected, sig, timestamp, replay_cache, tolerance_seconds, now)


def verify_ping(
    secret: str,
    device_id: Optional[str],
    timestamp: Optional[str],
    signature: Optional[str],
    replay_cache: ReplayCache,
    tolerance_seconds: int = 300,
    now: Optional[float] = None,
) -> None:
    """Like verify_request, for POST /devices/ping (no body)."""
    sig = _check_headers(secret, device_id, timestamp, signature)
    expected = sign_ping(secret, timestamp, device_id)
    _check_signature(expected, sig, timestamp, replay_cache, tolerance_seconds, now)


def _check_headers(secret: str, device_id: Optional[str], timestamp: Optional[str],
                   signature: Optional[str]) -> str:
    """Validate the X-Device-* headers; returns the normalized signature."""
    if not secret:
        raise DeviceAuthError("device_auth_disabled")
    if not device_id or not timestamp or not signature:
        raise DeviceAuthError("invalid_signature")
    if not _DEVICE_ID_RE.match(device_id) or not timestamp.isdigit():
        raise DeviceAuthError("invalid_signature")
    sig = signature.strip().lower()
    if not _SIGNATURE_RE.match(sig):
        raise DeviceAuthError("invalid_signature")
    return sig


def _check_signature(expected: str, sig: str, timestamp: str, replay_cache: ReplayCache,
                     tolerance_seconds: int, now: Optional[float]) -> None:
    if not hmac.compare_digest(expected, sig):
        raise DeviceAuthError("invalid_signature")

    now = time.time() if now is None else now
    ts = int(timestamp)
    if abs(now - ts) > tolerance_seconds:
        raise DeviceAuthError("timestamp_out_of_range")
    if not replay_cache.check_and_add(sig, expires_at=ts + tolerance_seconds + 1, now=now):
        raise DeviceAuthError("replayed_request")
