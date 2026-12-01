"""
PostgreSQL connection pool (psycopg v3 + psycopg_pool) as a process-wide singleton.

Schema (``schema.sql``) is applied once at startup. Startup fails fast if the
database is unreachable, so container restart policy / ``depends_on`` handle it.
"""

import logging
import threading
from pathlib import Path
from typing import Optional

import psycopg
from pgvector.psycopg import register_vector
from psycopg.conninfo import make_conninfo
from psycopg_pool import ConnectionPool

from ..config import settings

logger = logging.getLogger(__name__)

_SCHEMA_PATH = Path(__file__).with_name("schema.sql")
#: Arbitrary constant key so concurrent starters do not race on DDL.
_SCHEMA_LOCK_KEY = 727_001

_pool: Optional[ConnectionPool] = None
_lock = threading.Lock()


def build_conninfo() -> str:
    """Build a libpq conninfo string from DATABASE_URL or the POSTGRES_* settings."""
    if settings.database_url:
        return make_conninfo(
            settings.database_url, connect_timeout=settings.db_connect_timeout
        )
    return make_conninfo(
        host=settings.postgres_host,
        port=settings.postgres_port,
        dbname=settings.postgres_db,
        user=settings.postgres_user,
        password=settings.postgres_password,
        sslmode=settings.postgres_sslmode,
        connect_timeout=settings.db_connect_timeout,
    )


def apply_schema(conninfo: str) -> None:
    """Run schema.sql (idempotent) on a short-lived connection, guarded by an advisory lock."""
    sql = _SCHEMA_PATH.read_text(encoding="utf-8")
    with psycopg.connect(conninfo) as conn:
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (_SCHEMA_LOCK_KEY,))
        conn.execute(sql)  # no params -> multiple statements allowed
    logger.info("Database schema is up to date.")


def _configure(conn: psycopg.Connection) -> None:
    """Per-connection setup: register the pgvector type adapters."""
    register_vector(conn)
    conn.commit()  # pool requires connections to be idle after configure


def init_pool() -> ConnectionPool:
    """Apply the schema and open the pool. Raises if the database is unreachable."""
    global _pool
    with _lock:
        if _pool is not None:
            return _pool
        conninfo = build_conninfo()
        apply_schema(conninfo)  # must run first: register_vector needs the extension
        pool = ConnectionPool(
            conninfo,
            min_size=settings.db_pool_min_size,
            max_size=settings.db_pool_max_size,
            timeout=settings.db_connect_timeout,
            configure=_configure,
            open=False,
        )
        pool.open(wait=True, timeout=settings.db_connect_timeout)
        _pool = pool
        logger.info(
            "Database pool ready (min=%d, max=%d).",
            settings.db_pool_min_size,
            settings.db_pool_max_size,
        )
        return _pool


def get_pool() -> ConnectionPool:
    """Return the initialized pool or raise RuntimeError."""
    if _pool is None:
        raise RuntimeError("Database pool is not initialized; call init_pool() first.")
    return _pool


def close_pool() -> None:
    """Close the pool (no-op if it was never opened)."""
    global _pool
    with _lock:
        if _pool is not None:
            _pool.close()
            _pool = None
            logger.info("Database pool closed.")
