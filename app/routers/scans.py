"""
Attendance scan endpoint for IoT cameras (docs/scan-flow.md).

Not protected by API_TOKEN: devices sign each request with the shared
DEVICE_SECRET (HMAC) instead, see src/scan/auth.py.
"""

import logging
import re
from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, File, Form, Header, HTTPException, UploadFile

from src import get_loaded_pipeline, settings
from src.scan import DeviceAuthError, ReplayCache, notify_worker, process_scan, verify_request

from ..schemas import ScanResponse

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Scans"])

#: Signatures already used (anti-replay), shared by all requests of this process.
replay_cache = ReplayCache()


_FLASH_RE = re.compile(r"^[01]+$")
_DISTANCE_RE = re.compile(r"^[0-9]{1,4}(\.[0-9]{1,2})?$")


def parse_distance_cm(value: str) -> Optional[float]:
    """HC-SR04 reading in cm, e.g. ``28.4``; ``""`` (failed reading) -> None; 400 otherwise."""
    if value == "":
        return None
    if not _DISTANCE_RE.match(value):
        raise HTTPException(400, "distance_cm must be a number in cm (e.g. 28.4) or empty")
    return float(value)


def check_flash(value: str, n_images: int) -> str:
    """One ``0``/``1`` per photo in upload order (e.g. ``0101``); 400 otherwise."""
    if not _FLASH_RE.match(value) or len(value) != n_images:
        raise HTTPException(400, "flash must have one 0/1 per image, e.g. 0101")
    return value


def parse_captured_at(value: str) -> datetime:
    """RFC 3339 timestamp with a timezone (e.g. 2026-12-05T08:01:02Z); 400 otherwise."""
    try:
        dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00").replace("z", "+00:00"))
    except ValueError:
        dt = None
    if dt is None or dt.tzinfo is None:
        raise HTTPException(400, "captured_at must be RFC 3339 with timezone, e.g. 2026-12-05T08:01:02Z")
    return dt


@router.post(
    "/scans",
    response_model=ScanResponse,
    response_model_exclude_none=True,
    responses={
        400: {"description": "Missing/invalid fields, no photo, too many photos, bad captured_at, "
                             "bad distance_cm, flash not one 0/1 per image"},
        401: {"description": "`invalid_signature`, `timestamp_out_of_range` or `replayed_request`"},
        403: {"description": "`unknown_device` (device_id not in DEVICE_IDS)"},
        413: {"description": "`file_too_large`"},
        503: {"description": "`service_unavailable` (models/database) or `device_auth_not_configured`"},
    },
)
def create_scan(
    captured_at: str = Form(..., description="When the photos were taken, RFC 3339 UTC"),
    flash: str = Form(..., description="One 0/1 per image in upload order: 0 = no flash, 1 = flash, e.g. 0101"),
    distance_cm: str = Form("", description="HC-SR04 distance in cm (e.g. 28.4); empty if the reading failed"),
    image: List[UploadFile] = File(..., description="1-4 attendance photos (JPEG, VGA)"),
    x_device_id: Optional[str] = Header(None, description="Device ID, e.g. ESP32-CAM-A1"),
    x_device_timestamp: Optional[str] = Header(None, description="Unix time in seconds"),
    x_device_signature: Optional[str] = Header(
        None, description="hex HMAC-SHA256(DEVICE_SECRET, timestamp\\ndevice_id\\ncaptured_at\\ndistance_cm\\nflash\\nframes_sha256)"
    ),
) -> ScanResponse:
    """
    Check the photos of one attendance scan and answer within about a second.

    `accepted` => the face is identified and the result is sent to the web
    service in the background; poll the web service with `scan_id`.
    `retake` => take the photos again and show `message`.
    """
    if not settings.device_secret:
        logger.warning("Rejected /scans request: DEVICE_SECRET is not configured.")
        raise HTTPException(503, "device_auth_not_configured")
    if not image:
        raise HTTPException(400, "At least one image must be provided.")
    if len(image) > settings.scan_max_images:
        raise HTTPException(400, f"Maximum of {settings.scan_max_images} images are allowed.")

    max_bytes = settings.scan_max_image_kb * 1024
    frames: List[bytes] = []
    for f in image:
        data = f.file.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise HTTPException(413, "file_too_large")
        frames.append(data)

    try:
        verify_request(
            settings.device_secret, x_device_id, x_device_timestamp, x_device_signature,
            captured_at, distance_cm, flash, frames, replay_cache, settings.device_timestamp_tolerance,
        )
    except DeviceAuthError as exc:
        logger.info("Rejected /scans from %r: %s", x_device_id, exc.code)
        raise HTTPException(401, exc.code)
    if settings.device_ids and x_device_id not in settings.device_ids:
        logger.info("Rejected /scans from unknown device %r", x_device_id)
        raise HTTPException(403, "unknown_device")

    captured = parse_captured_at(captured_at)
    distance = parse_distance_cm(distance_cm)
    check_flash(flash, len(frames))
    pipeline = get_loaded_pipeline()
    if pipeline is None:
        raise HTTPException(503, "service_unavailable")

    try:
        outcome = process_scan(pipeline, frames, x_device_id, captured, on_enqueued=notify_worker,
                               flash=flash, distance_cm=distance)
    except Exception:
        logger.exception("Scan from %s failed (database?)", x_device_id)
        raise HTTPException(503, "service_unavailable")

    if outcome.status == "accepted":
        r = outcome.identification
        logger.info("Scan %s from %s accepted: %s %s (%s frames, flash=%s)",
                    outcome.scan_id, x_device_id, r.status, r.nim, outcome.frames_used, flash)
        if outcome.liveness is not None:
            # Report-only (docs/panduan-iot-scan.md, Bagian 6): logged, never rejects.
            logger.info("Liveness scan=%s device=%s nim=%s %s", outcome.scan_id, x_device_id,
                        r.nim, outcome.liveness.log_fields())
        return ScanResponse(status="accepted", scan_id=outcome.scan_id,
                            frames_used=outcome.frames_used)
    logger.info("Scan from %s: retake (%s, distance=%s cm, flash=%s)",
                x_device_id, outcome.reason, distance, flash)
    return ScanResponse(status="retake", reason=outcome.reason, message=outcome.message)
