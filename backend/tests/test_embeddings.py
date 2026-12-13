"""The chunk embedding job: same model as ``embedding/``, idempotent."""

from __future__ import annotations

import unittest

from sqlalchemy import select

from app.models import EMBEDDING_DIMENSIONS, Chunk
from app.services.embeddings import (
    EMBEDDING_MODEL,
    EmbeddingError,
    embed_chunks,
    encode_texts,
)
from tests.base import DatabaseTestCase
from tests.test_normalize import CV, seed_parse


class FakeEncoder:
    """Stands in for SentenceTransformer: no download and no model load."""

    def __init__(self) -> None:
        self.batches: list[list[str]] = []

    def encode(self, texts, **kwargs):
        self.batches.append(list(texts))
        return [
            [float(index + 1)] * EMBEDDING_DIMENSIONS
            for index, _ in enumerate(texts)
        ]


class EncodeTests(unittest.TestCase):
    def test_wrong_dimension_is_an_error(self) -> None:
        class ShortEncoder:
            def encode(self, texts, **kwargs):
                return [[0.0] * 10 for _ in texts]

        with self.assertRaises(EmbeddingError):
            encode_texts(["Python"], encoder=ShortEncoder())

    def test_empty_input_needs_no_model(self) -> None:
        self.assertEqual(encode_texts([], encoder=object()), [])


class EmbeddingJobTests(DatabaseTestCase):
    def test_fills_every_chunk_and_is_idempotent(self) -> None:
        encoder = FakeEncoder()
        with self.session() as session:
            parse = seed_parse(session, CV, self.settings)
            session.commit()

            stats = embed_chunks(session, encoder=encoder)
            session.commit()

            self.assertEqual((stats.selected, stats.embedded), (5, 5))
            chunks = session.scalars(
                select(Chunk).where(Chunk.parse_id == parse.id)
            ).all()
            self.assertEqual(len(chunks), 5)
            for chunk in chunks:
                self.assertEqual(len(chunk.embedding), EMBEDDING_DIMENSIONS)
                self.assertEqual(chunk.model_name, EMBEDDING_MODEL)
                self.assertIsNotNone(chunk.embedded_at)
            self.assertEqual(len(encoder.batches), 1)

            # Nothing is stale, so a second run selects nothing.
            batches = list(encoder.batches)
            again = embed_chunks(session, encoder=encoder)
            session.commit()
            self.assertEqual((again.selected, again.embedded), (0, 0))
            self.assertEqual(encoder.batches, batches)

            # force re-encodes the same rows.
            forced = embed_chunks(session, encoder=encoder, force=True)
            session.commit()
            self.assertEqual(forced.embedded, 5)

    def test_batching_limit_and_parse_scope(self) -> None:
        encoder = FakeEncoder()
        with self.session() as session:
            first = seed_parse(session, CV, self.settings)
            second = seed_parse(session, CV, self.settings)
            session.commit()

            stats = embed_chunks(
                session, encoder=encoder, batch_size=2, limit=3
            )
            session.commit()
            self.assertEqual(stats.embedded, 3)
            self.assertEqual([len(batch) for batch in encoder.batches], [2, 1])

            rest = embed_chunks(session, encoder=encoder)
            session.commit()
            self.assertEqual(rest.embedded, 10 - 3)

            scoped = embed_chunks(
                session, parse_id=first.id, encoder=encoder, force=True
            )
            session.commit()
            self.assertEqual(
                scoped.selected,
                len(
                    session.scalars(
                        select(Chunk.id).where(Chunk.parse_id == first.id)
                    ).all()
                ),
            )
            self.assertNotEqual(
                session.scalars(
                    select(Chunk.model_name)
                    .where(Chunk.parse_id == second.id)
                    .limit(1)
                ).one(),
                None,
            )
