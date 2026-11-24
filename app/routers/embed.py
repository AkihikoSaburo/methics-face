"""Embedding endpoint (protected)."""

import time
from typing import Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status

from ..deps import decode_image, get_active_pipeline, verify_token
from ..schemas import EmbedResponse

router = APIRouter(tags=["Embedding"], dependencies=[Depends(verify_token)])


@router.post("/embed", response_model=EmbedResponse)
async def extract_embedding(
    image: UploadFile = File(..., description="Image file containing a face"),
    conf_threshold: Optional[float] = Query(
        None, ge=0.0, le=1.0, description="Confidence threshold"
    ),
):
    """
    Extract face embedding from the most prominent face in the image.
    """
    pipe = get_active_pipeline()
    file_bytes = await image.read()
    img_bgr = decode_image(file_bytes)

    t0 = time.time()
    faces = pipe.process_image(img_bgr, conf_threshold=conf_threshold)
    elapsed_ms = (time.time() - t0) * 1000

    if not faces:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="No face detected in the uploaded image",
        )

    best = max(faces, key=lambda f: f["confidence"])
    return EmbedResponse(
        embedding=best["embedding"].tolist(),
        confidence=best["confidence"],
        processing_time_ms=round(elapsed_ms, 2),
    )
