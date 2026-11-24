"""Face recognizer adapters, selected by `architecture` in models_config.json."""

from typing import Dict, Type

from .base import Recognizer
from .arcface import FaceRecognizer, ArcFaceRecognizer

#: architecture name -> adapter class. A new model = new entry here + config entry.
RECOGNIZER_REGISTRY: Dict[str, Type[Recognizer]] = {
    "insightface": FaceRecognizer,
    "arcface": FaceRecognizer,
}


def get_recognizer_class(architecture: str) -> Type[Recognizer]:
    """Return the recognizer adapter for an architecture name."""
    try:
        return RECOGNIZER_REGISTRY[architecture.lower()]
    except KeyError:
        raise ValueError(
            f"Unknown recognizer architecture '{architecture}'. "
            f"Available: {sorted(RECOGNIZER_REGISTRY)}"
        ) from None


__all__ = ["Recognizer", "FaceRecognizer", "ArcFaceRecognizer", "RECOGNIZER_REGISTRY", "get_recognizer_class"]
