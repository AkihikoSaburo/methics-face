"""Enrollment endpoints (protected)."""

import time
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from src import settings
from src.enrollment import (
    EnrollmentResult,
    VideoReadError,
    VideoTooLargeError,
    enroll_images,
    enroll_video,
    remove_quietly,
    safe_suffix,
    sample_frames,
    save_upload,
)

from ..deps import decode_image, get_active_pipeline, verify_token
from ..schemas import EnrollmentResponse, ImageIssueOut, SimilarSubject, VideoStatsOut

router = APIRouter(tags=["Enrollment"], dependencies=[Depends(verify_token)])

MAX_REGISTER_IMAGES = 6
NIM_PATTERN = r"^[A-Za-z0-9._-]{1,20}$"  # face_subject.nim is VARCHAR(20)


@router.post("/register-image", response_model=EnrollmentResponse)
def register_from_images(
    nim: str = Form(..., pattern=NIM_PATTERN, description="Student NIM"),
    images: List[UploadFile] = File(
        ...,
        description=(
            f"1-{MAX_REGISTER_IMAGES} photos of the student (e.g. front, left, right, "
            "up, down, smile). Every photo must pass, otherwise nothing is stored."
        ),
    ),
    confirm_twin_of: Optional[str] = Form(
        None,
        pattern=NIM_PATTERN,
        description="Operator-confirmed twin NIM (resend after status=possible_duplicate)",
    ),
    conf_threshold: Optional[float] = Form(
        None, ge=0.0, le=1.0, description="Override detection confidence threshold"
    ),
):
    """
    Enroll a student from still images and store the embeddings in the service DB.

    Fail-fast: faces are detected and quality-checked on ALL images before the
    recognizer runs; any image with no face, more than one equally prominent
    face, or low quality makes the request `failed` and nothing is stored.
    Re-enrolling a NIM replaces its embeddings for the active recognizer.
    Runs as a sync endpoint (threadpool) so model inference does not block the event loop.
    """
    if not images:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "At least one image must be provided.")
    if len(images) > MAX_REGISTER_IMAGES:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            f"Maximum of {MAX_REGISTER_IMAGES} images are allowed per request.",
        )
    if confirm_twin_of == nim:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "confirm_twin_of must differ from nim.")

    decoded = [(f.filename, decode_image(f.file.read())) for f in images]
    pipe = get_active_pipeline()

    start = time.perf_counter()
    result = enroll_images(
        pipe, nim, decoded, confirm_twin_of=confirm_twin_of, conf_threshold=conf_threshold
    )
    return _to_response(result, start)


@router.post("/register", response_model=EnrollmentResponse)
def register_from_video(
    nim: str = Form(..., pattern=NIM_PATTERN, description="Student NIM"),
    video: UploadFile = File(
        ...,
        description=(
            "Short video of the student's face (e.g. mp4/webm/mov), slowly turning "
            "left, right, up and down. Only the first VIDEO_MAX_SECONDS are used."
        ),
    ),
    confirm_twin_of: Optional[str] = Form(
        None,
        pattern=NIM_PATTERN,
        description="Operator-confirmed twin NIM (resend after status=possible_duplicate)",
    ),
    conf_threshold: Optional[float] = Form(
        None, ge=0.0, le=1.0, description="Override detection confidence threshold"
    ),
):
    """
    Enroll a student from a video recorded by an operator (no liveness check).

    Frames are sampled at VIDEO_SAMPLE_FPS. Faces are detected and
    quality-checked on every sampled frame first; the recognizer only runs on
    a bounded, pose-diverse set of good frames. Frames from other people
    (passers-by) are dropped. Stops early with `no_face` if no face appears at
    the start. Re-enrolling a NIM replaces its embeddings for the active recognizer.
    """
    if confirm_twin_of == nim:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "confirm_twin_of must differ from nim.")

    pipe = get_active_pipeline()
    start = time.perf_counter()
    path = None
    frames = None
    try:
        path = save_upload(
            video.file,
            max_bytes=int(settings.video_max_mb * 1024 * 1024),
            suffix=safe_suffix(video.filename),
        )
        frames = sample_frames(path, settings.video_sample_fps, settings.video_max_seconds)
        result = enroll_video(
            pipe, nim, frames, confirm_twin_of=confirm_twin_of, conf_threshold=conf_threshold
        )
    except VideoTooLargeError as exc:
        raise HTTPException(413, str(exc))  # literal: constant name differs across Starlette versions
    except VideoReadError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Cannot read video: {exc}")
    finally:
        if frames is not None:
            frames.close()  # release the VideoCapture before deleting the file (Windows)
        remove_quietly(path)

    return _to_response(result, start)


def _to_response(result: EnrollmentResult, start: float) -> EnrollmentResponse:
    """Map a service result to the API schema."""
    elapsed_ms = (time.perf_counter() - start) * 1000
    return EnrollmentResponse(
        status=result.status,
        nim=result.nim,
        model_id=result.model_id,
        reason=result.reason,
        detail=result.detail,
        num_embeddings=result.num_embeddings,
        similar_subjects=[SimilarSubject(nim=n, similarity=s) for n, s in result.similar_subjects],
        image_issues=[
            ImageIssueOut(index=i.index, filename=i.filename, reason=i.reason, detail=i.detail)
            for i in result.image_issues
        ],
        video=VideoStatsOut(**result.video.as_dict()) if result.video else None,
        processing_time_ms=round(elapsed_ms, 2),
    )
