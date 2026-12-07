"""
1:N identification: who is in this attendance photo?

Flow: detect -> choose primary face (no face / ambiguous face => error, the
recognizer never runs) -> embed that face only -> kNN search in the database
for the active recognizer -> group hits per NIM -> decide a status.

Statuses (see docs/konfirmasi.md):
  match      top NIM >= threshold and no other NIM >= threshold within `margin`
  twin       top NIM >= threshold and belongs to a twin group (always, even if
             the margin passes); candidates = whole twin group
  ambiguous  2+ non-twin NIMs >= threshold within `margin` of the top one
  no_match   top NIM < threshold (includes students who never enrolled)
NIMs below the threshold are never contenders, so they cannot cause "ambiguous".
"""

from dataclasses import dataclass, field
from typing import Any, Callable, List, Literal, Optional, Sequence, Tuple

import numpy as np

from ..config import settings
from ..db import repository
from ..enrollment.service import best_per_nim

IdentifyStatus = Literal["match", "twin", "ambiguous", "no_match"]


class NoFaceError(Exception):
    """The photo contains no face."""


class MultipleFacesError(Exception):
    """Several equally prominent faces; it is unclear who is checking in."""


@dataclass(frozen=True)
class Candidate:
    """A NIM and its best similarity (None if it was not among the nearest hits)."""

    nim: str
    similarity: Optional[float]


@dataclass
class IdentifyResult:
    """Outcome of identification."""

    status: IdentifyStatus
    nim: Optional[str]
    similarity: Optional[float]          # best similarity found (any status)
    candidates: List[Candidate] = field(default_factory=list)
    needs_secondary_verification: bool = False
    confidence: Optional[float] = None   # detector confidence of the primary face
    model_id: Optional[str] = None


def decide(
    ranked: Sequence[Tuple[str, float]],
    threshold: float,
    margin: float,
    twin_members: Callable[[str], List[str]],
) -> IdentifyResult:
    """
    Pure decision from per-NIM best similarities, sorted best first.
    `twin_members(nim)` returns the NIM's twin group (incl. itself) or [].
    """
    if not ranked or ranked[0][1] < threshold:
        best = round(ranked[0][1], 4) if ranked else None
        return IdentifyResult("no_match", None, best)

    top_nim, top_sim = ranked[0]
    scores = dict(ranked)

    group = twin_members(top_nim)
    if group:
        cands = [Candidate(n, _r(scores.get(n))) for n in group]
        cands.sort(key=lambda c: -1.0 if c.similarity is None else c.similarity, reverse=True)
        return IdentifyResult("twin", top_nim, _r(top_sim), cands, needs_secondary_verification=True)

    close = [(n, s) for n, s in ranked if s >= threshold and top_sim - s < margin]
    if len(close) > 1:
        return IdentifyResult("ambiguous", None, _r(top_sim), [Candidate(n, _r(s)) for n, s in close])

    return IdentifyResult("match", top_nim, _r(top_sim))


def _r(x: Optional[float]) -> Optional[float]:
    return None if x is None else round(float(x), 4)


def identify(
    pipeline: Any,
    img_bgr: np.ndarray,
    conf_threshold: Optional[float] = None,
    threshold: Optional[float] = None,
    margin: Optional[float] = None,
    top_k: Optional[int] = None,
    repo: Any = repository,
) -> IdentifyResult:
    """
    Identify the primary face in `img_bgr` against enrolled embeddings of the
    active recognizer. Raises NoFaceError / MultipleFacesError before the
    recognizer runs when there is no usable primary face.
    """
    result = pipeline.process_primary_face(img_bgr, conf_threshold=conf_threshold)
    if result.status == "no_face":
        raise NoFaceError()
    if result.status == "ambiguous":
        raise MultipleFacesError()

    decision = identify_embedding(
        result.face["embedding"],
        pipeline.rec_model_id,
        threshold=pipeline.sim_threshold if threshold is None else threshold,
        margin=margin,
        top_k=top_k,
        repo=repo,
    )
    decision.confidence = round(float(result.face["confidence"]), 4)
    return decision


def identify_embedding(
    query: np.ndarray,
    model_id: str,
    threshold: float,
    margin: Optional[float] = None,
    top_k: Optional[int] = None,
    repo: Any = repository,
) -> IdentifyResult:
    """
    Search an already computed (L2-normalized) embedding against enrolled
    embeddings of `model_id` and decide a status. No model is called.
    """
    hits = repo.search_nearest(query, model_id, top_k or settings.identify_top_k)
    ranked = sorted(best_per_nim(hits, exclude=set()).items(), key=lambda x: x[1], reverse=True)
    decision = decide(
        ranked,
        threshold=threshold,
        margin=settings.identify_margin if margin is None else margin,
        twin_members=repo.get_twin_members,
    )
    decision.model_id = model_id
    return decision
