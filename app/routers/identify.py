"""Identification endpoint (protected): who is in this attendance photo?"""

import time
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from src.identification import MultipleFacesError, NoFaceError, identify

from ..deps import decode_image, get_active_pipeline, verify_token
from ..schemas import IdentifyCandidate, IdentifyResponse

router = APIRouter(tags=["Identification"], dependencies=[Depends(verify_token)])


@router.post(
    "/identify",
    response_model=IdentifyResponse,
    responses={422: {"description": "`No face detected` or `multiple faces`"}},
)
def identify_face(
    image: UploadFile = File(..., description="Attendance photo (e.g. from the IoT camera)"),
    conf_threshold: Optional[float] = Form(
        None, ge=0.0, le=1.0, description="Override detection confidence threshold"
    ),
):
    """
    Identify the student in the photo against enrolled faces (1:N).

    Returns `match`, `twin`, `ambiguous` or `no_match` (see docs/konfirmasi.md).
    Embedding vectors never leave the service. The largest, most central face
    is used; small faces in the background are ignored. Two equally prominent
    faces => 422 `multiple faces`; no face => 422 `No face detected`.
    """
    img_bgr = decode_image(image.file.read())
    pipe = get_active_pipeline()

    start = time.perf_counter()
    try:
        result = identify(pipe, img_bgr, conf_threshold=conf_threshold)
    except NoFaceError:
        raise HTTPException(422, "No face detected")
    except MultipleFacesError:
        raise HTTPException(422, "multiple faces")
    elapsed_ms = (time.perf_counter() - start) * 1000

    return IdentifyResponse(
        status=result.status,
        nim=result.nim,
        similarity=result.similarity,
        candidates=[IdentifyCandidate(nim=c.nim, similarity=c.similarity) for c in result.candidates],
        needs_secondary_verification=result.needs_secondary_verification,
        confidence=result.confidence,
        model_id=result.model_id,
        processing_time_ms=round(elapsed_ms, 2),
    )
