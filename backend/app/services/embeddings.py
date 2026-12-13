"""Chunk embeddings: the separate job that fills ``chunks.embedding``.

``normalize_parse`` writes the chunk text and leaves ``embedding``,
``model_name`` and ``embedded_at`` NULL. This module encodes that text with the
same model the ``embedding/`` prototype uses
(``paraphrase-multilingual-MiniLM-L12-v2``, 384 dimensions, L2-normalised so
``pgvector`` cosine distance is a true cosine distance).

The model is loaded once per process. Nothing here runs during ingestion: the
callers are ``python -m app.cli embed`` (batch backfill) and
``POST /documents/{id}/embed`` (one document).
"""

from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Sequence

from sqlalchemy import ColumnElement, func, or_, select
from sqlalchemy.orm import Session

from app.models import EMBEDDING_DIMENSIONS, Chunk, utcnow

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_BATCH_SIZE = 32


class EmbeddingError(RuntimeError):
    """The encoder cannot be loaded or returned an unexpected vector."""


@dataclass
class EmbeddingStats:
    """Counts for one ``embed_chunks`` call."""

    selected: int = 0
    embedded: int = 0
    skipped: int = 0


_encoder: Any = None
_encoder_lock = threading.Lock()


def get_encoder() -> Any:
    """Load the sentence-transformers model once, then reuse it."""
    global _encoder
    with _encoder_lock:
        if _encoder is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:  # pragma: no cover - dependency check
                raise EmbeddingError(
                    "sentence-transformers is not installed; "
                    "install the embedding extra"
                ) from exc
            try:
                _encoder = SentenceTransformer(EMBEDDING_MODEL)
            except Exception as exc:  # network, cache or weights error
                raise EmbeddingError(
                    f"cannot load {EMBEDDING_MODEL}: {exc}"
                ) from exc
        return _encoder


def encode_texts(
    texts: Sequence[str],
    *,
    encoder: Any = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> list[list[float]]:
    """Encode texts to unit-length vectors.

    ``encoder`` is injectable so tests do not download or load the model; it
    only has to provide ``encode(list[str], ...)`` like a SentenceTransformer.
    """
    if not texts:
        return []
    model = encoder if encoder is not None else get_encoder()
    vectors = model.encode(
        list(texts), batch_size=batch_size, normalize_embeddings=True
    )
    result = [[float(value) for value in vector] for vector in vectors]
    for vector in result:
        if len(vector) != EMBEDDING_DIMENSIONS:
            raise EmbeddingError(
                f"model {EMBEDDING_MODEL} returned {len(vector)} dimensions, "
                f"expected {EMBEDDING_DIMENSIONS}"
            )
    return result


def _needs_embedding() -> ColumnElement[bool]:
    """Rows never embedded, or embedded with a different model."""
    return or_(
        Chunk.embedding.is_(None),
        func.coalesce(Chunk.model_name, "") != EMBEDDING_MODEL,
    )


def embed_chunks(
    session: Session,
    *,
    parse_id: uuid.UUID | None = None,
    force: bool = False,
    limit: int | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    encoder: Any = None,
    now: datetime | None = None,
) -> EmbeddingStats:
    """Embed the chunks of one parse or of every parse. Caller commits.

    ``force`` re-encodes rows that already carry the current model name (use it
    after a chunk-text change); otherwise only NULL/other-model rows are
    selected. Empty chunk text is skipped, never embedded as a zero vector.
    """
    statement = select(Chunk).order_by(
        Chunk.parse_id, Chunk.kind, Chunk.source_ref
    )
    if parse_id is not None:
        statement = statement.where(Chunk.parse_id == parse_id)
    if not force:
        statement = statement.where(_needs_embedding())
    if limit is not None:
        statement = statement.limit(limit)

    rows = list(session.scalars(statement))
    stats = EmbeddingStats(selected=len(rows))
    usable = [chunk for chunk in rows if (chunk.text or "").strip()]
    stats.skipped = stats.selected - len(usable)
    if not usable:
        return stats

    stamp = now or utcnow()
    for start in range(0, len(usable), batch_size):
        batch = usable[start : start + batch_size]
        vectors = encode_texts(
            [chunk.text for chunk in batch],
            encoder=encoder,
            batch_size=batch_size,
        )
        for chunk, vector in zip(batch, vectors):
            chunk.embedding = vector
            chunk.model_name = EMBEDDING_MODEL
            chunk.embedded_at = stamp
            stats.embedded += 1

    session.flush()
    logger.info(
        "chunks_embedded selected=%d embedded=%d skipped=%d model=%s",
        stats.selected,
        stats.embedded,
        stats.skipped,
        EMBEDDING_MODEL,
    )
    return stats


__all__ = [
    "DEFAULT_BATCH_SIZE",
    "EMBEDDING_DIMENSIONS",
    "EMBEDDING_MODEL",
    "EmbeddingError",
    "EmbeddingStats",
    "embed_chunks",
    "encode_texts",
    "get_encoder",
]
