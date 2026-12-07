"""Identification: 1:N search of an attendance photo against enrolled faces."""

from .service import (
    Candidate,
    IdentifyResult,
    MultipleFacesError,
    NoFaceError,
    decide,
    identify,
    identify_embedding,
)

__all__ = [
    "Candidate",
    "IdentifyResult",
    "MultipleFacesError",
    "NoFaceError",
    "decide",
    "identify",
    "identify_embedding",
]
