"""Device status (last ping) for POST /devices/ping (raw SQL, psycopg v3)."""

from datetime import datetime

from .pool import get_pool


def touch_last_seen(device_id: str, seen_at: datetime) -> None:
    """Set ``last_seen`` of a device to ``seen_at`` (inserted on its first ping)."""
    with get_pool().connection() as conn:
        conn.execute(
            """
            INSERT INTO device_status (device_id, last_seen) VALUES (%s, %s)
            ON CONFLICT (device_id) DO UPDATE SET last_seen = EXCLUDED.last_seen
            """,
            (device_id, seen_at),
        )
