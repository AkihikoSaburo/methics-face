"""Enrollment endpoints (protected)."""

import time
from typing import List, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status

from ..deps import decode_image, encode_aligned, get_active_pipeline, verify_token
from ..schemas import RegisterResponse, TemplateEmbedding

router = APIRouter(tags=["Enrollment"], dependencies=[Depends(verify_token)])


@router.post("/register", response_model=RegisterResponse)
async def register_student(
    student_id: str = Query(
        ..., description="Student identifier (e.g. NIM)"
    ),
    images: List[UploadFile] = File(
        ...,
        description=(
            "1-6 face images for the student in different poses "
            "(left, right, top, bottom, front, smile)"
        ),
    ),
    return_aligned: bool = Query(
        False,
        description="If true, include base64-encoded aligned face crops in response",
    ),
    conf_threshold: Optional[float] = Query(
        None, ge=0.0, le=1.0, description="Override detection confidence threshold"
    ),
):
    """
    Register a student by uploading up to 6 face photos (different poses).

    The server extracts a 512-dim ArcFace embedding for each photo.
    Store the returned embeddings in your student-template database
    and use them later with /embed for attendance verification.

    Recommended poses:
    1. Front (straight ahead)
    2. Left (turned ~30° left)
    3. Right (turned ~30° right)
    4. Top (head tilted slightly up)
    5. Bottom (head tilted slightly down)
    6. Smile (natural smile, front-facing)
    """
    if len(images) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one image must be provided.",
        )
    if len(images) > 6:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Maximum of 6 registration images are allowed per request.",
        )

    pipe = get_active_pipeline()
    start = time.time()
    templates: List[TemplateEmbedding] = []

    for idx, img_file in enumerate(images, start=1):
        img_bytes = await img_file.read()
        img_bgr = decode_image(img_bytes)

        faces = pipe.process_image(img_bgr, conf_threshold=conf_threshold)
        if not faces:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"No face detected in image #{idx} "
                    f"('{img_file.filename}'). "
                    f"Ensure the photo contains a clearly visible face."
                ),
            )

        # Pick the most confident face (usually only one per registration photo)
        best = max(faces, key=lambda f: f["confidence"])
        aligned_b64 = encode_aligned(best["aligned_face"]) if return_aligned else None

        templates.append(
            TemplateEmbedding(
                embedding=best["embedding"].tolist(),
                confidence=float(best["confidence"]),
                aligned_face_b64=aligned_b64,
            )
        )

    elapsed_ms = (time.time() - start) * 1000
    return RegisterResponse(
        student_id=student_id,
        num_templates=len(templates),
        templates=templates,
        processing_time_ms=round(elapsed_ms, 2),
    )
