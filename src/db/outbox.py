"""
Outbox of scan results waiting to be sent to the web service (raw SQL, psycopg v3).

A result is stored before it is sent, so it survives a crash of this service or
an outage of the web service. Rows are claimed with a short lease
(``FOR UPDATE SKIP LOCKED``) so several worker threads/processes never send the
same row at the same time; a crashed worker's lease simply expires.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .pool import get_pool


@dataclass(frozen=True)
class OutboxItem:
    """One pending scan result claimed for delivery."""

    scan_id: str
    payload: Dict[str, Any]
    attempts: int          # failed attempts so far
    created_at: datetime


def enqueue(scan_id: str, device_id: str, captured_at: datetime, payload: Dict[str, Any]) -> None:
    """Store a new scan result as pending, due immediately."""
    with get_pool().connection() as conn:
        conn.execute(
            """
            INSERT INTO scan_outbox (scan_id, device_id, captured_at, payload)
            VALUES (%s, %s, %s, %s)
            """,
            (scan_id, device_id, captured_at, Jsonb(payload)),
        )


def claim_due(limit: int, lease_seconds: float) -> List[OutboxItem]:
    """
    Claim up to ``limit`` due pending rows, oldest first. Their ``next_attempt_at``
    is pushed ``lease_seconds`` ahead so no one else picks them while they are sent.
    """
    with get_pool().connection() as conn:
        rows = conn.cursor(row_factory=dict_row).execute(
            """
            UPDATE scan_outbox o
            SET next_attempt_at = now() + make_interval(secs => %(lease)s)
            FROM (
                SELECT scan_id FROM scan_outbox
                WHERE state = 'pending' AND next_attempt_at <= now()
                ORDER BY next_attempt_at
                LIMIT %(limit)s
                FOR UPDATE SKIP LOCKED
            ) due
            WHERE o.scan_id = due.scan_id
            RETURNING o.scan_id, o.payload, o.attempts, o.created_at
            """,
            {"lease": lease_seconds, "limit": limit},
        ).fetchall()
    return [
        OutboxItem(str(r["scan_id"]), r["payload"], int(r["attempts"]), r["created_at"])
        for r in sorted(rows, key=lambda r: r["created_at"])
    ]


def mark_delivered(scan_id: str) -> None:
    """The web service accepted the result."""
    with get_pool().connection() as conn:
        conn.execute(
            """
            UPDATE scan_outbox
            SET state = 'delivered', attempts = attempts + 1, last_error = NULL,
                finished_at = now()
            WHERE scan_id = %s
            """,
            (scan_id,),
        )


def mark_failed(scan_id: str, error: str) -> None:
    """Give up on the result (rejected permanently or too old)."""
    with get_pool().connection() as conn:
        conn.execute(
            """
            UPDATE scan_outbox
            SET state = 'failed', attempts = attempts + 1, last_error = %s,
                finished_at = now()
            WHERE scan_id = %s
            """,
            (error[:500], scan_id),
        )


def reschedule(scan_id: str, delay_seconds: float, error: str) -> None:
    """Temporary failure: try again after ``delay_seconds``."""
    with get_pool().connection() as conn:
        conn.execute(
            """
            UPDATE scan_outbox
            SET attempts = attempts + 1, last_error = %s,
                next_attempt_at = now() + make_interval(secs => %s)
            WHERE scan_id = %s
            """,
            (error[:500], delay_seconds, scan_id),
        )
