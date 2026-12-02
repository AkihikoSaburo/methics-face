"""
Raw-SQL data access for face subjects and embeddings (psycopg v3, no ORM).

Embeddings are L2-normalized, so the pgvector inner-product operator ``<#>``
(which returns the *negative* inner product) gives cosine similarity as ``-(a <#> b)``.
Callers must always pass the active recognizer's ``model_id``.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from psycopg import Connection
from psycopg.rows import dict_row

from .pool import get_pool


@dataclass(frozen=True)
class EmbeddingItem:
    """One embedding to store for a subject."""

    embedding: np.ndarray  # shape (512,), float32, L2-normalized
    pose: Optional[str] = None
    quality: Optional[float] = None


def _link_twin_group(conn: Connection, nims: Sequence[str]) -> int:
    """Put all ``nims`` in one twin group (merging existing groups); return the group id."""
    unique = list(dict.fromkeys(nims))
    cur = conn.cursor(row_factory=dict_row)
    rows = cur.execute(
        "SELECT nim, twin_group_id FROM face_subject WHERE nim = ANY(%s) FOR UPDATE",
        (unique,),
    ).fetchall()
    missing = set(unique) - {r["nim"] for r in rows}
    if missing:
        raise ValueError(f"Unknown NIM(s) for twin group: {sorted(missing)}")

    existing = sorted({r["twin_group_id"] for r in rows if r["twin_group_id"] is not None})
    if existing:
        target = existing[0]
        if len(existing) > 1:  # merge groups that become connected
            cur.execute(
                "UPDATE face_subject SET twin_group_id = %s WHERE twin_group_id = ANY(%s)",
                (target, existing[1:]),
            )
            cur.execute("DELETE FROM twin_group WHERE id = ANY(%s)", (existing[1:],))
    else:
        target = cur.execute("INSERT INTO twin_group DEFAULT VALUES RETURNING id").fetchone()["id"]

    cur.execute(
        "UPDATE face_subject SET twin_group_id = %s, updated_at = now() WHERE nim = ANY(%s)",
        (target, unique),
    )
    return int(target)


def replace_embeddings(
    nim: str,
    model_id: str,
    items: Sequence[EmbeddingItem],
    twin_with: Optional[str] = None,
) -> None:
    """
    Atomically (re)enroll ``nim``: upsert the subject, replace its embeddings for
    ``model_id``, and optionally put it in the same twin group as ``twin_with``.
    """
    with get_pool().connection() as conn:  # commits on success, rolls back on error
        conn.execute(
            """
            INSERT INTO face_subject (nim) VALUES (%s)
            ON CONFLICT (nim) DO UPDATE SET updated_at = now()
            """,
            (nim,),
        )
        conn.execute(
            "DELETE FROM face_embedding WHERE nim = %s AND model_id = %s", (nim, model_id)
        )
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO face_embedding (nim, model_id, embedding, pose, quality)
                VALUES (%s, %s, %s, %s, %s)
                """,
                [
                    (nim, model_id, np.asarray(i.embedding, dtype=np.float32), i.pose, i.quality)
                    for i in items
                ],
            )
        if twin_with:
            _link_twin_group(conn, [nim, twin_with])


def search_nearest(
    query: np.ndarray, model_id: str, k: int
) -> List[Tuple[str, float]]:
    """
    Top-``k`` nearest *embeddings* (not subjects) for ``model_id`` as ``(nim, similarity)``,
    best first. Similarity is cosine (= inner product for normalized vectors).
    Grouping per NIM is the caller's job.
    """
    vec = np.asarray(query, dtype=np.float32)
    with get_pool().connection() as conn:
        rows = conn.execute(
            """
            SELECT nim, -(embedding <#> %(q)s::vector) AS similarity
            FROM face_embedding
            WHERE model_id = %(m)s
            ORDER BY embedding <#> %(q)s::vector
            LIMIT %(k)s
            """,
            {"q": vec, "m": model_id, "k": k},
        ).fetchall()
    return [(r[0], float(r[1])) for r in rows]


def get_twin_members(nim: str) -> List[str]:
    """All NIMs in the same twin group as ``nim`` (including itself); ``[]`` if not a twin."""
    with get_pool().connection() as conn:
        rows = conn.execute(
            """
            SELECT s.nim FROM face_subject s
            WHERE s.twin_group_id = (SELECT twin_group_id FROM face_subject WHERE nim = %s)
              AND s.twin_group_id IS NOT NULL
            ORDER BY s.nim
            """,
            (nim,),
        ).fetchall()
    return [r[0] for r in rows]


def get_subject(nim: str) -> Optional[Dict[str, Any]]:
    """Subject metadata (never vectors): twin info and embedding count per model_id."""
    with get_pool().connection() as conn:
        cur = conn.cursor(row_factory=dict_row)
        subject = cur.execute(
            "SELECT nim, twin_group_id, enrolled_at, updated_at FROM face_subject WHERE nim = %s",
            (nim,),
        ).fetchone()
        if subject is None:
            return None
        counts = cur.execute(
            "SELECT model_id, count(*) AS n FROM face_embedding WHERE nim = %s GROUP BY model_id",
            (nim,),
        ).fetchall()
    subject["embeddings"] = {c["model_id"]: int(c["n"]) for c in counts}
    subject["twin_nims"] = [n for n in get_twin_members(nim) if n != nim]
    return subject


def delete_subject(nim: str) -> Optional[List[str]]:
    """
    Delete a subject (embeddings cascade). Returns None if it did not exist.

    If the subject was a twin and its group is left with fewer than 2 members,
    the group is dissolved in the same transaction; otherwise the remaining NIM
    would be reported as ``twin`` by /identify forever. Returns the NIMs whose
    twin group was dissolved (``[]`` if none).
    """
    with get_pool().connection() as conn:
        row = conn.execute(
            "DELETE FROM face_subject WHERE nim = %s RETURNING twin_group_id", (nim,)
        ).fetchone()
        if row is None:
            return None
        group_id = row[0]
        if group_id is None:
            return []
        rest = conn.execute(
            "SELECT nim FROM face_subject WHERE twin_group_id = %s ORDER BY nim FOR UPDATE",
            (group_id,),
        ).fetchall()
        if len(rest) >= 2:
            return []
        conn.execute(
            "UPDATE face_subject SET twin_group_id = NULL, updated_at = now() "
            "WHERE twin_group_id = %s",
            (group_id,),
        )
        conn.execute("DELETE FROM twin_group WHERE id = %s", (group_id,))
        return [r[0] for r in rest]


def ping() -> bool:
    """True if the database answers a trivial query (for /health)."""
    try:
        with get_pool().connection() as conn:
            conn.execute("SELECT 1")
        return True
    except Exception:
        return False
