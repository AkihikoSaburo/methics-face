"""Face detector adapters, selected by `architecture` in models_config.json."""

from typing import Dict, Type

from .base import Detector
from .scrfd import SCRFDDetector

#: architecture name -> adapter class. A new model = new entry here + config entry.
DETECTOR_REGISTRY: Dict[str, Type[Detector]] = {
    "scrfd": SCRFDDetector,
}


def get_detector_class(architecture: str) -> Type[Detector]:
    """Return the detector adapter for an architecture name."""
    try:
        return DETECTOR_REGISTRY[architecture.lower()]
    except KeyError:
        raise ValueError(
            f"Unknown detector architecture '{architecture}'. "
            f"Available: {sorted(DETECTOR_REGISTRY)}"
        ) from None


__all__ = ["Detector", "SCRFDDetector", "DETECTOR_REGISTRY", "get_detector_class"]
