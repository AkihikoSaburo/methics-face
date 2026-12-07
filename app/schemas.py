"""Pydantic request/response schemas for all endpoints."""

from datetime import datetime
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class IdentifyCandidate(BaseModel):
    """A NIM considered by /identify (no vectors are exposed)."""
    nim: str
    similarity: Optional[float] = Field(
        None, description="Best cosine similarity; null for a twin not among the nearest hits"
    )


class IdentifyResponse(BaseModel):
    """Result of /identify."""
    status: Literal["match", "twin", "ambiguous", "no_match"]
    nim: Optional[str] = Field(None, description="match/twin: identified NIM; otherwise null")
    similarity: Optional[float] = Field(
        None, description="Best similarity found (also for no_match, useful for calibration)"
    )
    candidates: List[IdentifyCandidate] = Field(
        default_factory=list,
        description="twin: whole twin group; ambiguous: NIMs with close scores; otherwise []",
    )
    needs_secondary_verification: bool = Field(
        False, description="true for twin (verify e.g. via QR in the methics app)"
    )
    confidence: Optional[float] = Field(None, description="Detector confidence of the primary face")
    model_id: Optional[str] = Field(None, description="Recognizer used")
    processing_time_ms: float


class HealthResponse(BaseModel):
    status: str
    uptime_seconds: float
    model_loaded: bool
    det_model: str
    rec_model: str
    runtime: Optional[Dict[str, str]] = None  # e.g. {"face_detection": "openvino:CPU", ...}; null while initializing
    database: Literal["ok", "unreachable"] = Field(
        ..., description="Whether PostgreSQL answers a trivial query"
    )


class SubjectResponse(BaseModel):
    """An enrolled NIM (metadata only, embedding vectors are never exposed)."""
    nim: str
    twin_nims: List[str] = Field(
        default_factory=list, description="Other NIMs in the same twin group"
    )
    embeddings: Dict[str, int] = Field(
        default_factory=dict, description="Number of stored embeddings per recognizer model_id"
    )
    active_model_id: Optional[str] = Field(
        None, description="Recognizer currently used by /identify (null while initializing)"
    )
    enrolled_for_active_model: bool = Field(
        ..., description="false => /identify cannot find this NIM until it is re-enrolled"
    )
    enrolled_at: datetime
    updated_at: datetime


class DeleteSubjectResponse(BaseModel):
    """Result of DELETE /subjects/{nim}."""
    nim: str
    deleted: bool = True
    twin_group_dissolved: List[str] = Field(
        default_factory=list,
        description="Former twin(s) left alone in their group, which is now dissolved",
    )


class DownloadModelRequest(BaseModel):
    model_id: str = Field(..., description="Model ID to download from Hugging Face (e.g. face_detection/scrfd_10g.onnx)")
    force: bool = Field(False, description="Force re-download even if already downloaded")


class SwitchModelRequest(BaseModel):
    det_model: Optional[str] = Field(None, description="Detection model ID or relative path")
    rec_model: Optional[str] = Field(None, description="Recognition model ID or relative path")
    conf_threshold: Optional[float] = None
    iou_threshold: Optional[float] = None



class SimilarSubject(BaseModel):
    """Another enrolled NIM whose face is similar (no vectors are exposed)."""
    nim: str
    similarity: float


class ImageIssueOut(BaseModel):
    """Why one uploaded image was rejected."""
    index: int = Field(..., description="1-based position of the image in the upload")
    filename: Optional[str] = None
    reason: Literal["no_face", "ambiguous_face", "low_quality", "inconsistent_identity"]
    detail: str


class VideoStatsOut(BaseModel):
    """Frame counts of a video enrollment."""
    frames_sampled: int
    frames_with_face: int
    frames_ambiguous: int = Field(..., description="Frames skipped: several equally prominent faces")
    frames_low_quality: int = Field(..., description="Frames skipped: too small, blurry or extreme pose")
    frames_candidate: int = Field(..., description="Frames that passed detection + quality")
    frames_embedded: int = Field(..., description="Frames the recognizer ran on")
    frames_rejected_identity: int = Field(..., description="Embedded frames not matching the dominant person")
    frames_used: int = Field(..., description="Embeddings stored")
    stopped_early: bool = Field(..., description="Stopped because no face appeared at the start")


class EnrollmentResponse(BaseModel):
    """Result of /register (video) and /register-image. Embeddings stay in the service DB."""
    status: Literal["registered", "possible_duplicate", "failed"]
    nim: str
    model_id: str = Field(..., description="Recognizer the embeddings belong to")
    reason: Optional[str] = Field(
        None,
        description=(
            "failed: no_face | ambiguous_face | low_quality | inconsistent_identity | "
            "twin_not_found; possible_duplicate: possible_duplicate"
        ),
    )
    detail: Optional[str] = None
    num_embeddings: int = Field(0, description="Embeddings stored (status=registered)")
    similar_subjects: List[SimilarSubject] = Field(
        default_factory=list, description="Similar NIMs (status=possible_duplicate)"
    )
    image_issues: List[ImageIssueOut] = Field(
        default_factory=list, description="Rejected images (/register-image, status=failed)"
    )
    video: Optional[VideoStatsOut] = Field(None, description="Frame counts (/register only)")
    processing_time_ms: float


class PingResponse(BaseModel):
    """Result of POST /devices/ping."""
    status: Literal["ok"]
    device_id: str
    last_seen: str = Field(..., description="Server time of this ping, RFC 3339 UTC")
    message: str


class ScanResponse(BaseModel):
    """Result of POST /scans (quality gate). Identification is sent to the web service."""
    status: Literal["accepted", "retake"]
    scan_id: Optional[str] = Field(
        None, description="accepted: scan ID (UUID) to poll the final result from the web service"
    )
    frames_used: Optional[int] = Field(
        None, description="accepted: photos that passed the quality check"
    )
    reason: Optional[
        Literal["invalid_image", "no_face", "multiple_faces", "too_far", "blurry",
                "bad_pose", "inconsistent_identity"]
    ] = Field(None, description="retake: why the photos must be taken again")
    message: Optional[str] = Field(None, description="retake: short text for the device screen")
