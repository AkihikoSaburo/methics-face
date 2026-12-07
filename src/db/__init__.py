"""PostgreSQL + pgvector access layer (psycopg v3, raw SQL)."""

from . import devices, outbox
from .pool import close_pool, get_pool, init_pool
from .repository import (
    EmbeddingItem,
    delete_subject,
    get_subject,
    get_twin_members,
    ping,
    replace_embeddings,
    search_nearest,
)

__all__ = [
    "devices",
    "outbox",
    "init_pool",
    "get_pool",
    "close_pool",
    "EmbeddingItem",
    "replace_embeddings",
    "search_nearest",
    "get_subject",
    "get_twin_members",
    "delete_subject",
    "ping",
]
