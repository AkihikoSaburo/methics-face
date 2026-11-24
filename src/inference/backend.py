"""
Inference backend abstraction.
==============================
OpenVINO is the primary runtime; ONNX Runtime is the fallback.
Detector and recognizer only talk to `InferenceBackend`, so the runtime
can change without touching pre/post-processing code.

Selection (env `INFERENCE_BACKEND`):
  - "auto" (default): try OpenVINO, fall back to ONNX Runtime on any error
  - "openvino":       OpenVINO only (raise if unavailable)
  - "onnxruntime":    ONNX Runtime only
"""

import logging
import os
import threading
from abc import ABC, abstractmethod
from typing import List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

VALID_BACKENDS = ("auto", "openvino", "onnxruntime")


class InferenceBackend(ABC):
    """Common interface for a loaded single-input model."""

    #: Runtime name, e.g. "openvino" or "onnxruntime".
    name: str = "unknown"
    #: Device / provider actually used, e.g. "CPU" or "CPUExecutionProvider".
    device: str = "unknown"

    @property
    @abstractmethod
    def input_name(self) -> str:
        """Name of the (single) model input."""

    @property
    @abstractmethod
    def num_outputs(self) -> int:
        """Number of model outputs."""

    @abstractmethod
    def run(self, blob: np.ndarray) -> List[np.ndarray]:
        """Run inference on one input blob; outputs keep the model's output order."""

    def describe(self) -> str:
        """Short human-readable label, e.g. 'openvino:CPU'."""
        return f"{self.name}:{self.device}"


# ---------------------------------------------------------------------------
# OpenVINO
# ---------------------------------------------------------------------------
class OpenVINOBackend(InferenceBackend):
    """OpenVINO runtime reading the .onnx file directly (no IR conversion needed)."""

    name = "openvino"

    def __init__(
        self,
        model_path: str,
        input_shape: Optional[Sequence[int]] = None,
        device: str = "CPU",
        num_threads: int = 0,
        cache_dir: Optional[str] = None,
    ):
        import openvino as ov  # imported lazily so ORT-only installs still work

        core = ov.Core()
        model = core.read_model(model_path)

        # Fix dynamic input dims to a static shape: OpenVINO runs noticeably
        # faster on static shapes, and the pipeline always feeds a fixed size.
        if input_shape is not None and model.inputs[0].get_partial_shape().is_dynamic:
            model.reshape({model.inputs[0]: ov.PartialShape(list(input_shape))})
            logger.info(f"[OpenVINO] Reshaped input of {os.path.basename(model_path)} to {list(input_shape)}")

        config = {"PERFORMANCE_HINT": "LATENCY"}
        if num_threads > 0:
            config["INFERENCE_NUM_THREADS"] = int(num_threads)
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            core.set_property({"CACHE_DIR": cache_dir})

        self._compiled = core.compile_model(model, device, config)
        self._request = self._compiled.create_infer_request()
        # An InferRequest is not thread-safe; FastAPI may call us from several threads.
        self._lock = threading.Lock()

        self._input_name = self._compiled.inputs[0].get_any_name()
        self._num_outputs = len(self._compiled.outputs)
        self.device = device

    @property
    def input_name(self) -> str:
        return self._input_name

    @property
    def num_outputs(self) -> int:
        return self._num_outputs

    def run(self, blob: np.ndarray) -> List[np.ndarray]:
        with self._lock:
            self._request.infer({0: blob})
            # Copy: output tensors are reused buffers that the next infer overwrites.
            return [
                np.array(self._request.get_output_tensor(i).data, copy=True)
                for i in range(self._num_outputs)
            ]


# ---------------------------------------------------------------------------
# ONNX Runtime
# ---------------------------------------------------------------------------
class OnnxRuntimeBackend(InferenceBackend):
    """ONNX Runtime session tuned for CPU (CUDA used automatically if present)."""

    name = "onnxruntime"

    def __init__(
        self,
        model_path: str,
        num_threads: int = 0,
        providers: Optional[List[str]] = None,
    ):
        import onnxruntime as ort

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = int(num_threads) if num_threads > 0 else 0  # 0 = ORT picks
        sess_options.inter_op_num_threads = 1
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        if providers is None:
            available = ort.get_available_providers()
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if "CUDAExecutionProvider" in available
                else ["CPUExecutionProvider"]
            )

        self._session = ort.InferenceSession(model_path, sess_options=sess_options, providers=providers)
        self._input_name = self._session.get_inputs()[0].name
        self._num_outputs = len(self._session.get_outputs())
        self.device = self._session.get_providers()[0]

    @property
    def input_name(self) -> str:
        return self._input_name

    @property
    def num_outputs(self) -> int:
        return self._num_outputs

    def run(self, blob: np.ndarray) -> List[np.ndarray]:
        return self._session.run(None, {self._input_name: blob})


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def _warmup(backend: InferenceBackend, input_shape: Optional[Sequence[int]]) -> None:
    """One dummy inference so incompatible models fail at load time, not on the first request."""
    if input_shape is None:
        return
    backend.run(np.zeros(tuple(int(d) for d in input_shape), dtype=np.float32))


def create_backend(
    model_path: str,
    input_shape: Optional[Sequence[int]] = None,
    preferred: Optional[str] = None,
    device: Optional[str] = None,
    num_threads: Optional[int] = None,
    cache_dir: Optional[str] = None,
) -> InferenceBackend:
    """
    Load `model_path` with the preferred runtime, falling back to ONNX Runtime.

    Args:
        model_path: Path to the .onnx file.
        input_shape: Static NCHW shape fed by the caller (used for reshape + warm-up).
        preferred: "auto" | "openvino" | "onnxruntime" (default: settings.inference_backend).
        device: OpenVINO device (default: settings.ov_device).
        num_threads: Inference threads, 0 = auto (default: settings.num_threads).
        cache_dir: OpenVINO compiled-model cache dir (default: <models_dir>/.cache/openvino).
    """
    from ..config import settings

    preferred = (preferred or settings.inference_backend).lower()
    if preferred not in VALID_BACKENDS:
        logger.warning(f"Unknown INFERENCE_BACKEND '{preferred}', using 'auto'.")
        preferred = "auto"
    device = device or settings.ov_device
    num_threads = settings.num_threads if num_threads is None else num_threads
    if cache_dir is None:
        cache_dir = os.path.join(settings.models_dir, ".cache", "openvino")

    model_name = os.path.basename(model_path)

    if preferred in ("auto", "openvino"):
        try:
            backend: InferenceBackend = OpenVINOBackend(
                model_path, input_shape=input_shape, device=device,
                num_threads=num_threads, cache_dir=cache_dir,
            )
            _warmup(backend, input_shape)
            logger.info(f"[{model_name}] Runtime: {backend.describe()}")
            return backend
        except Exception as e:
            if preferred == "openvino":
                raise RuntimeError(f"OpenVINO failed to load {model_name}: {e}") from e
            logger.warning(f"[{model_name}] OpenVINO unavailable ({type(e).__name__}: {e}); falling back to ONNX Runtime.")

    backend = OnnxRuntimeBackend(model_path, num_threads=num_threads)
    _warmup(backend, input_shape)
    logger.info(f"[{model_name}] Runtime: {backend.describe()}")
    return backend
