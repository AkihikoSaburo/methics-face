"""
Configuration settings for Face Recognition service and CLI.
Loads settings from environment variables and .env file with safe defaults.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


def load_env_file() -> None:
    """
    Load environment variables from .env file into os.environ if not already set.
    Checks the project root and current working directory without external dependencies.
    """
    project_root = Path(__file__).resolve().parent.parent
    candidate_paths = [
        project_root / ".env",
        Path.cwd() / ".env",
    ]
    seen_paths = set()
    for env_path in candidate_paths:
        try:
            resolved = env_path.resolve()
        except Exception:
            resolved = env_path
        if resolved in seen_paths:
            continue
        seen_paths.add(resolved)

        if env_path.is_file():
            try:
                with open(env_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line or line.startswith("#") or "=" not in line:
                            continue
                        key, val = line.split("=", 1)
                        key = key.strip()
                        val = val.strip()
                        if (val.startswith('"') and val.endswith('"')) or (
                            val.startswith("'") and val.endswith("'")
                        ):
                            val = val[1:-1]
                        if key not in os.environ:
                            os.environ[key] = val
                break
            except Exception:
                pass


# Load .env before initializing settings
load_env_file()


@dataclass(frozen=True)
class Settings:
    # Hugging Face Model Hub Settings
    hf_repo_id: str = os.getenv("HF_REPO_ID", "AkihikoSaburo/methics")
    models_dir: str = os.getenv("MODELS_DIR", "models")
    models_config_file: str = os.getenv("MODELS_CONFIG_FILE", "models_config.json")

    # Default Models (configured via .env or environment variables)
    det_model_path: str = os.getenv(
        "DET_MODEL_PATH", "face_detection/scrfd_2.5g_bnkps.onnx"
    )
    rec_model_path: str = os.getenv(
        "REC_MODEL_PATH", "face_recognition/arcface_r50_fp16.onnx"
    )

    # Inference Runtime (OpenVINO primary, ONNX Runtime fallback)
    inference_backend: str = os.getenv("INFERENCE_BACKEND", "auto").lower()  # auto | openvino | onnxruntime
    ov_device: str = os.getenv("OV_DEVICE", "CPU")
    num_threads: int = int(os.getenv("NUM_THREADS", "0"))  # 0 = auto (all available cores)

    # Detection & Matching Thresholds
    conf_threshold: float = float(os.getenv("CONF_THRESHOLD", "0.50"))
    iou_threshold: float = float(os.getenv("IOU_THRESHOLD", "0.40"))
    sim_threshold: float = float(os.getenv("SIM_THRESHOLD", "0.45"))

    # Primary-face selection (src/face/selector.py)
    primary_size_weight: float = float(os.getenv("PRIMARY_SIZE_WEIGHT", "0.6"))  # rest = centrality
    primary_ambiguity_margin: float = float(os.getenv("PRIMARY_AMBIGUITY_MARGIN", "0.10"))
    primary_ambiguity_size_ratio: float = float(os.getenv("PRIMARY_AMBIGUITY_SIZE_RATIO", "0.80"))

    # Enrollment (src/enrollment/, src/face/quality.py) — values still need calibration
    identify_top_k: int = int(os.getenv("IDENTIFY_TOP_K", "20"))
    identify_margin: float = float(os.getenv("IDENTIFY_MARGIN", "0.05"))
    duplicate_threshold: float = float(os.getenv("DUPLICATE_THRESHOLD", "0.50"))
    enroll_consistency_threshold: float = float(os.getenv("ENROLL_CONSISTENCY_THRESHOLD", "0.35"))
    min_face_size: float = float(os.getenv("MIN_FACE_SIZE", "80"))
    # Contrast-normalized sharpness (src/face/quality.py blur_score), not plain Laplacian variance.
    blur_threshold: float = float(os.getenv("BLUR_THRESHOLD", "35"))
    enroll_max_yaw: float = float(os.getenv("ENROLL_MAX_YAW", "45"))
    enroll_max_pitch: float = float(os.getenv("ENROLL_MAX_PITCH", "35"))
    enroll_min_embeddings: int = int(os.getenv("ENROLL_MIN_EMBEDDINGS", "3"))
    enroll_max_embeddings: int = int(os.getenv("ENROLL_MAX_EMBEDDINGS", "8"))
    # Registration uses a different camera than attendance (ESP32-CAM): enrollment
    # frames are downscaled to this resolution ("WIDTHxHEIGHT", "off" disables) and
    # optionally re-encoded as JPEG (1-100, 0 = off) before any processing.
    enroll_camera_resolution: str = os.getenv("ENROLL_CAMERA_RESOLUTION", "640x480")
    enroll_jpeg_quality: int = int(os.getenv("ENROLL_JPEG_QUALITY", "0"))

    # Video enrollment (POST /register)
    video_max_mb: float = float(os.getenv("VIDEO_MAX_MB", "50"))
    video_max_seconds: float = float(os.getenv("VIDEO_MAX_SECONDS", "20"))
    video_sample_fps: float = float(os.getenv("VIDEO_SAMPLE_FPS", "5"))
    video_no_face_grace_seconds: float = float(os.getenv("VIDEO_NO_FACE_GRACE_SECONDS", "2"))

    # Server Settings
    api_host: str = os.getenv("API_HOST", "0.0.0.0")
    api_port: int = int(os.getenv("API_PORT", "8000"))
    log_level: str = os.getenv("LOG_LEVEL", "INFO").upper()

    # Database (PostgreSQL + pgvector). DATABASE_URL, if set, overrides POSTGRES_*.
    database_url: Optional[str] = os.getenv("DATABASE_URL") or None
    postgres_host: str = os.getenv("POSTGRES_HOST", "localhost")
    postgres_port: int = int(os.getenv("POSTGRES_PORT", "5432"))
    postgres_db: str = os.getenv("POSTGRES_DB", "methics_face")
    postgres_user: str = os.getenv("POSTGRES_USER", "methics_face")
    postgres_password: str = os.getenv("POSTGRES_PASSWORD", "")
    postgres_sslmode: str = os.getenv("POSTGRES_SSLMODE", "disable")
    db_pool_min_size: int = int(os.getenv("DB_POOL_MIN_SIZE", "1"))
    db_pool_max_size: int = int(os.getenv("DB_POOL_MAX_SIZE", "5"))
    db_connect_timeout: int = int(os.getenv("DB_CONNECT_TIMEOUT", "5"))

    # Security
    api_token: Optional[str] = os.getenv("API_TOKEN")

    # Attendance scans from IoT devices (POST /scans, docs/scan-flow.md)
    # Shared HMAC key of all devices; empty => /scans rejects everything (fail-closed).
    device_secret: str = os.getenv("DEVICE_SECRET", "")
    # Optional allowlist "ESP32-CAM-A1,ESP32-CAM-A2"; empty => any device_id is accepted.
    # Unknown devices get 403 unknown_device on /scans and /devices/ping.
    device_ids: tuple = tuple(
        d.strip() for d in os.getenv("DEVICE_IDS", "").split(",") if d.strip()
    )
    device_timestamp_tolerance: int = int(os.getenv("DEVICE_TIMESTAMP_TOLERANCE", "300"))  # seconds
    scan_max_images: int = int(os.getenv("SCAN_MAX_IMAGES", "4"))
    scan_max_image_kb: int = int(os.getenv("SCAN_MAX_IMAGE_KB", "300"))
    # Recognizer runs only on the N best frames that passed the quality check.
    scan_embed_frames: int = int(os.getenv("SCAN_EMBED_FRAMES", "2"))

    # Liveness (src/scan/liveness.py). Report-only: results are logged, scans are
    # never rejected. Placeholders until calibrated with real ESP32-CAM photos.
    # Distance check off by default (8 Des 2026): the device has no case yet, so the
    # face cannot be placed reliably in front of the ultrasonic sensor. When off, the
    # numbers are still logged but the verdict is always "skipped".
    liveness_distance_enabled: bool = os.getenv(
        "LIVENESS_DISTANCE_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")
    liveness_focal_px: float = float(os.getenv("LIVENESS_FOCAL_PX", "480"))  # 0 = no distance check
    liveness_eye_cm_min: float = float(os.getenv("LIVENESS_EYE_CM_MIN", "5.0"))
    liveness_eye_cm_max: float = float(os.getenv("LIVENESS_EYE_CM_MAX", "8.0"))
    liveness_flash_min_gain: float = float(os.getenv("LIVENESS_FLASH_MIN_GAIN", "1.15"))
    liveness_flash_max_glare: float = float(os.getenv("LIVENESS_FLASH_MAX_GLARE", "0.02"))

    # Delivery of scan results to the web service. Empty URL => results stay in the
    # outbox table and are not sent.
    face_results_url: str = os.getenv("FACE_RESULTS_URL", "")
    face_results_token: str = os.getenv("FACE_RESULTS_TOKEN", "")
    face_results_timeout: float = float(os.getenv("FACE_RESULTS_TIMEOUT", "5"))
    face_results_max_age_hours: float = float(os.getenv("FACE_RESULTS_MAX_AGE_HOURS", "24"))

    # Image Processing Defaults
    aligned_face_size: int = int(os.getenv("ALIGNED_FACE_SIZE", "112"))
    input_tensor_size: int = int(os.getenv("INPUT_TENSOR_SIZE", "640"))


settings = Settings()
