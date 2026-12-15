"""Chunk embeddings: the separate job that fills ``chunks.embedding``.

``normalize_parse`` writes the chunk text and leaves ``embedding``,
``model_name`` and ``embedded_at`` NULL. This module encodes that text with
``BAAI/bge-m3`` (1024 dimensions, dense CLS vector, L2-normalised so
``pgvector`` cosine distance is a true cosine distance). The same job fills
``offer_chunks.embedding`` through ``embed_offer_chunks``.

**Why the encoder is not a SentenceTransformer.** bge-m3 ships no
``modules.json`` / ``1_Pooling`` config, so ``SentenceTransformer("BAAI/bge-m3")``
falls back to mean pooling. Measured on five strings, that vector has cosine
0.77-0.82 with the real CLS vector, i.e. it is a different space. ``Encoder``
does the CLS pooling bge-m3 was trained for, and nothing in the repo calls
``SentenceTransformer`` for the backend model.

**No silent truncation.** bge-m3 accepts 8192 tokens; the largest unit the
normaliser builds is an order of magnitude below ``EMBEDDING_MAX_TOKENS``, so
a text that does not fit is a bug, not a long CV. ``Encoder.encode`` raises
``EmbeddingError`` instead of dropping the tail.

The model is loaded once per process and only when there is something to
encode. Callers: the upload/reparse path (``EMBED_AFTER_PARSE``), offer
creation, ``python -m app.cli embed`` and ``POST /documents/{id}/embed``.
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

from app.models import (
    EMBEDDING_DIMENSIONS,
    Chunk,
    OfferChunk,
    utcnow,
)

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "BAAI/bge-m3"
# 8192 is the model maximum. 1024 leaves a 13x margin over the largest chunk
# the corpus produces (experience blocks, p99 = 72 tokens) while bounding
# attention memory; anything above it fails loudly (see module docstring).
EMBEDDING_MAX_TOKENS = 1024
DEFAULT_BATCH_SIZE = 32


class EmbeddingError(RuntimeError):
    """The encoder cannot be loaded or returned an unexpected vector."""


@dataclass
class EmbeddingStats:
    """Counts for one embed call."""

    selected: int = 0
    embedded: int = 0
    skipped: int = 0


class Encoder:
    """bge-m3 dense encoder: CLS pooling, L2-normalised, no truncation.

    Exposes the subset of the ``SentenceTransformer`` interface the job uses
    (``encode(texts, batch_size=..., normalize_embeddings=...)``), so tests can
    inject a stand-in and never download weights.
    """

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL,
        *,
        max_tokens: int = EMBEDDING_MAX_TOKENS,
        tokenizer: Any = None,
        model: Any = None,
    ) -> None:
        """Load bge-m3, or accept an already-built tokenizer/model.

        The arguments exist for tests: passing both keeps the guard and the
        pooling under test without downloading 2 GB of weights.
        """
        import torch

        self._torch = torch
        self.model_name = model_name
        self.max_tokens = max_tokens
        if tokenizer is None or model is None:
            from transformers import AutoModel, AutoTokenizer

            if tokenizer is None:
                tokenizer = AutoTokenizer.from_pretrained(model_name)
            if model is None:
                model = AutoModel.from_pretrained(model_name)
        self.tokenizer = tokenizer
        # eval() disables dropout: the same text must give the same vector.
        self.model = model.eval()

    def count_tokens(self, text: str) -> int:
        """bge-m3 token count of ``text`` (special tokens excluded)."""
        return len(
            self.tokenizer(
                text, truncation=False, add_special_tokens=False
            )["input_ids"]
        )

    def encode(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
        normalize_embeddings: bool = True,
    ) -> list[list[float]]:
        """Encode ``texts``; raise if any text would be truncated."""
        import numpy as np

        texts = list(texts)
        if not texts:
            return []

        lengths = [self.count_tokens(text) for text in texts]
        oversized = [
            (index, length)
            for index, length in enumerate(lengths)
            if length > self.max_tokens
        ]
        if oversized:
            detail = ", ".join(f"#{index}={length}" for index, length in oversized[:5])
            raise EmbeddingError(
                f"{len(oversized)} text(s) exceed max_tokens={self.max_tokens} "
                f"and would be truncated: {detail}"
            )

        batches: list[np.ndarray] = []
        # inference_mode keeps autograd off; deterministic for eval() weights.
        with self._torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                encoded = self.tokenizer(
                    batch, padding=True, truncation=False, return_tensors="pt"
                )
                hidden = self.model(**encoded).last_hidden_state
                # bge-m3's sentence vector is the CLS token, not the mean.
                vector = hidden[:, 0]
                if normalize_embeddings:
                    vector = self._torch.nn.functional.normalize(vector, p=2, dim=1)
                batches.append(vector.cpu().numpy())

        return [[float(value) for value in row] for row in np.concatenate(batches)]


_encoder: Any = None
_encoder_lock = threading.Lock()


def get_encoder() -> Any:
    """Load the bge-m3 encoder once, then reuse it."""
    global _encoder
    with _encoder_lock:
        if _encoder is None:
            try:
                _encoder = Encoder()
            except ImportError as exc:  # pragma: no cover - dependency check
                raise EmbeddingError(
                    "transformers/torch are not installed; "
                    "install the embedding extra"
                ) from exc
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
    only has to provide ``encode(list[str], ...)`` like ``Encoder``.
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


def _offer_chunk_needs_embedding() -> ColumnElement[bool]:
    return or_(
        OfferChunk.embedding.is_(None),
        func.coalesce(OfferChunk.model_name, "") != EMBEDDING_MODEL,
    )


def _fill_rows(
    session: Session,
    rows: Sequence[Any],
    *,
    batch_size: int,
    encoder: Any,
    now: datetime | None,
    stats: EmbeddingStats,
) -> None:
    """Encode ``rows`` in place. Shared by chunks and offer chunks."""
    usable = [row for row in rows if (row.text or "").strip()]
    stats.skipped = stats.selected - len(usable)
    if not usable:
        return

    stamp = now or utcnow()
    for start in range(0, len(usable), batch_size):
        batch = usable[start : start + batch_size]
        vectors = encode_texts(
            [row.text for row in batch],
            encoder=encoder,
            batch_size=batch_size,
        )
        for row, vector in zip(batch, vectors):
            row.embedding = vector
            row.model_name = EMBEDDING_MODEL
            row.embedded_at = stamp
            stats.embedded += 1

    session.flush()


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
    _fill_rows(
        session,
        rows,
        batch_size=batch_size,
        encoder=encoder,
        now=now,
        stats=stats,
    )
    logger.info(
        "chunks_embedded selected=%d embedded=%d skipped=%d model=%s",
        stats.selected,
        stats.embedded,
        stats.skipped,
        EMBEDDING_MODEL,
    )
    return stats


def embed_offer_chunks(
    session: Session,
    *,
    offer_id: uuid.UUID | None = None,
    force: bool = False,
    limit: int | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    encoder: Any = None,
    now: datetime | None = None,
) -> EmbeddingStats:
    """Embed the requirement units of one offer or of every offer.

    Same selection rules as ``embed_chunks``. ``services.offers`` clears
    ``embedding``/``model_name`` only for units whose text changed, so a plain
    run re-embeds exactly those and nothing else.
    """
    statement = select(OfferChunk).order_by(
        OfferChunk.offer_id, OfferChunk.kind, OfferChunk.source_ref
    )
    if offer_id is not None:
        statement = statement.where(OfferChunk.offer_id == offer_id)
    if not force:
        statement = statement.where(_offer_chunk_needs_embedding())
    if limit is not None:
        statement = statement.limit(limit)

    rows = list(session.scalars(statement))
    stats = EmbeddingStats(selected=len(rows))
    _fill_rows(
        session,
        rows,
        batch_size=batch_size,
        encoder=encoder,
        now=now,
        stats=stats,
    )
    logger.info(
        "offer_chunks_embedded selected=%d embedded=%d skipped=%d model=%s",
        stats.selected,
        stats.embedded,
        stats.skipped,
        EMBEDDING_MODEL,
    )
    return stats


__all__ = [
    "DEFAULT_BATCH_SIZE",
    "EMBEDDING_DIMENSIONS",
    "EMBEDDING_MAX_TOKENS",
    "EMBEDDING_MODEL",
    "Encoder",
    "EmbeddingError",
    "EmbeddingStats",
    "embed_chunks",
    "embed_offer_chunks",
    "encode_texts",
    "get_encoder",
]
