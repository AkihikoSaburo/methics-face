"""
Device connectivity check for IoT cameras: POST /devices/ping.

Signed like /scans with the shared DEVICE_SECRET (no API_TOKEN), over
``timestamp \n device_id \n ping``. A successful ping stores the server time as
the device's ``last_seen``. Errors use ``{"error": {"code", "message"}}`` (the
format the IoT firmware already handles for the web service).
"""

import logging
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Header
from fastapi.responses import JSONResponse

from src import settings
from src.db import devices as devices_repo
from src.scan import DeviceAuthError, ReplayCache, verify_ping
from src.scan.service import iso_utc

from ..schemas import PingResponse

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Devices"])

#: Signatures already used by pings (separate from /scans; formats never collide).
replay_cache = ReplayCache()

AUTH_MESSAGES = {
    "device_auth_not_configured": "DEVICE_SECRET belum diatur di server.",
    "invalid_signature": "Tanda tangan perangkat tidak valid.",
    "timestamp_out_of_range": "Jam perangkat tidak sinkron dengan server (cek NTP).",
    "replayed_request": "Request yang sama sudah pernah dikirim.",
}


def error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def _error_doc(*codes: str) -> dict:
    return {"description": " / ".join(f"`{c}`" for c in codes)}


@router.post(
    "/devices/ping",
    response_model=PingResponse,
    responses={
        401: _error_doc(*AUTH_MESSAGES),
        403: _error_doc("unknown_device"),
        500: _error_doc("database_error"),
    },
)
def ping_device(
    x_device_id: Optional[str] = Header(None, description="Device ID, e.g. ESP32-CAM-A1"),
    x_device_timestamp: Optional[str] = Header(None, description="Unix time in seconds"),
    x_device_signature: Optional[str] = Header(
        None, description="hex HMAC-SHA256(DEVICE_SECRET, timestamp\\ndevice_id\\nping)"
    ),
):
    """
    Check that the device can reach methics-face and that its secret and clock
    are right. Stores the time of the ping as the device's `last_seen`.
    """
    secret = settings.device_secret
    try:
        if not secret:
            raise DeviceAuthError("device_auth_not_configured")
        verify_ping(secret, x_device_id, x_device_timestamp, x_device_signature,
                    replay_cache, settings.device_timestamp_tolerance)
    except DeviceAuthError as exc:
        code = "device_auth_not_configured" if exc.code == "device_auth_disabled" else exc.code
        logger.info("Rejected ping from %r: %s", x_device_id, code)
        return error(401, code, AUTH_MESSAGES[code])

    if settings.device_ids and x_device_id not in settings.device_ids:
        logger.info("Rejected ping from unknown device %r", x_device_id)
        return error(403, "unknown_device", "Perangkat tidak terdaftar.")

    now = datetime.now(timezone.utc).replace(microsecond=0)
    try:
        devices_repo.touch_last_seen(x_device_id, now)
    except Exception:
        logger.exception("Could not store last_seen of %s", x_device_id)
        return error(500, "database_error", "Gagal memperbarui status perangkat.")

    return PingResponse(status="ok", device_id=x_device_id, last_seen=iso_utc(now),
                        message="Perangkat berhasil terhubung dan status aktif.")
