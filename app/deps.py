"""
Shared FastAPI dependencies and helpers: auth, pipeline access, image codec.
"""

import base64
import logging
import secrets
import time
from typing import Optional

import cv2
import numpy as np
from fastapi import HTTPException, Security, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from src import FacePipeline, get_loaded_pipeline, settings

logger = logging.getLogger(__name__)

#: Set by the app lifespan when the server starts.
start_time: float = 0.0


def uptime_seconds() -> float:
    """Seconds since the server finished starting (0.0 before startup)."""
    return time.time() - start_time if start_time > 0 else 0.0


# ---------------------------------------------------------------------------
# Authentication (Bearer Token)
# ---------------------------------------------------------------------------
bearer_scheme = HTTPBearer(auto_error=False)


async def verify_token(
    credentials: Optional[HTTPAuthorizationCredentials] = Security(bearer_scheme),
) -> str:
    """
    Validate Bearer token against configured API_TOKEN using constant-time comparison.
    Fail-closed: if API_TOKEN is not set or empty, reject all requests.
    """
    configured_token = settings.api_token
    if not configured_token:
        logger.warning(
            "Rejected request to protected endpoint: API_TOKEN is not configured."
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not credentials or not credentials.credentials or not secrets.compare_digest(
        credentials.credentials, configured_token
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return credentials.credentials



# ---------------------------------------------------------------------------
# Pipeline & image helpers
# ---------------------------------------------------------------------------
def get_active_pipeline() -> FacePipeline:
    """Retrieve the initialized pipeline singleton or raise 503."""
    pipeline = get_loaded_pipeline()
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Face Recognition models are not initialized.",
        )
    return pipeline


def decode_image(file_bytes: bytes) -> np.ndarray:
    """Decode uploaded bytes into a BGR OpenCV image."""
    if not file_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Empty image file received.",
        )
    buf = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot decode image. Ensure the file is a valid JPEG/PNG image.",
        )
    return img


def encode_aligned(aligned_bgr: np.ndarray) -> str:
    """Encode an aligned face crop to base64 JPEG string."""
    _, buf = cv2.imencode(".jpg", aligned_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return base64.b64encode(buf.tobytes()).decode("ascii")
