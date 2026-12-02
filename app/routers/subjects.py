"""Subject endpoints (protected): inspect or remove an enrolled NIM."""

from fastapi import APIRouter, Depends, HTTPException, Path

from src import get_loaded_pipeline
from src.db import repository

from ..deps import verify_token
from ..schemas import DeleteSubjectResponse, SubjectResponse
from .register import NIM_PATTERN

router = APIRouter(tags=["Subjects"], dependencies=[Depends(verify_token)])

NimPath = Path(..., pattern=NIM_PATTERN, description="Student NIM")


@router.get(
    "/subjects/{nim}",
    response_model=SubjectResponse,
    responses={404: {"description": "NIM is not enrolled"}},
)
def get_subject(nim: str = NimPath) -> SubjectResponse:
    """
    Enrollment info of a NIM: twin group and embedding count per recognizer.

    `enrolled_for_active_model: false` means the NIM was enrolled with another
    recognizer and must re-enroll before /identify can find it.
    """
    subject = repository.get_subject(nim)
    if subject is None:
        raise HTTPException(404, "Subject not found")

    pipeline = get_loaded_pipeline()
    active = pipeline.rec_model_id if pipeline is not None else None
    embeddings = subject["embeddings"]
    return SubjectResponse(
        nim=subject["nim"],
        twin_nims=subject["twin_nims"],
        embeddings=embeddings,
        active_model_id=active,
        enrolled_for_active_model=bool(active and embeddings.get(active, 0) > 0),
        enrolled_at=subject["enrolled_at"],
        updated_at=subject["updated_at"],
    )


@router.delete(
    "/subjects/{nim}",
    response_model=DeleteSubjectResponse,
    responses={404: {"description": "NIM is not enrolled"}},
)
def delete_subject(nim: str = NimPath) -> DeleteSubjectResponse:
    """
    Delete a NIM and all its embeddings (every recognizer).

    A twin left alone in its group is released from the group, so /identify
    no longer reports it as `twin`.
    """
    dissolved = repository.delete_subject(nim)
    if dissolved is None:
        raise HTTPException(404, "Subject not found")
    return DeleteSubjectResponse(nim=nim, twin_group_dissolved=dissolved)
