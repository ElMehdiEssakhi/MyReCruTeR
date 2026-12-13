"""Embedding follows a stored parse: first parse and reparse, never fatal."""

from __future__ import annotations

import unittest

from sqlalchemy import select

from app.models import Chunk, Document, Parse
from app.services.embeddings import EmbeddingError
from app.services.pipeline import DocumentPipeline
from app.worker import bind_repository
from tests.base import DatabaseTestCase
from tests.test_embeddings import FakeEncoder
from tests.test_normalize import CV as SEED_CV

TEXT = (
    "Sara Fassi, ingenieure backend. "
    "Email: sara.fassi@example.fr. "
    "Telephone: +212 6 12 34 56 78. "
    "Python, FastAPI, PostgreSQL."
)


class StubExtractor:
    name = "stub"
    version = "1.0.0"

    def extract(self, data):
        return {"text": TEXT, "method": "stub", "warnings": []}


class RichParser:
    """Returns a complete CV so normalisation produces chunks."""

    name = "rich"
    version = "1.0.0"

    def parse(self, text):
        return {"cv": SEED_CV, "meta": {}}


class RaisingEncoder:
    """A model that cannot be loaded, without downloading anything."""

    def encode(self, texts, **kwargs):
        raise EmbeddingError("model unavailable")


class EmbedAfterParseTests(DatabaseTestCase):
    def _pipeline(self, session, *, encoder, embed: bool = True):
        settings = self.settings.model_copy(
            update={"embed_after_parse": embed}
        )
        return DocumentPipeline(
            settings=settings,
            session=session,
            repository=bind_repository(settings, session),
            extractor=StubExtractor(),
            parser=RichParser(),
            embed_encoder=encoder,
        )

    def _ingest(self, session, *, encoder, embed: bool = True):
        return self._pipeline(
            session, encoder=encoder, embed=embed
        ).process_bytes(
            b"stub", filename="cv.pdf", source_path=str(self.root / "cv.pdf")
        )

    def _chunks(self, session, parse_id):
        return list(
            session.scalars(select(Chunk).where(Chunk.parse_id == parse_id)).all()
        )

    def test_first_parse_is_embedded(self) -> None:
        encoder = FakeEncoder()
        with self.session() as session:
            outcome = self._ingest(session, encoder=encoder)
            self.assertIsNotNone(outcome.current_parse)
            chunks = self._chunks(session, outcome.current_parse.id)
            self.assertTrue(chunks)
            self.assertTrue(all(chunk.embedding is not None for chunk in chunks))
            self.assertEqual(len(encoder.batches), 1)
            self.assertIsNone(outcome.document.error_code)

    def test_failed_embedding_keeps_the_parse(self) -> None:
        with self.session() as session:
            outcome = self._ingest(session, encoder=RaisingEncoder())
            self.assertIsNotNone(outcome.current_parse)
            document = session.get(Document, outcome.document.id)
            self.assertEqual(document.error_code, "EMBEDDING_FAILED")
            self.assertEqual(document.error_detail, "EmbeddingError")
            self.assertIn(document.status, {"parsed", "needs_review"})
            chunks = self._chunks(session, outcome.current_parse.id)
            self.assertTrue(chunks)
            self.assertTrue(all(chunk.embedding is None for chunk in chunks))

    def test_reparse_embeds_replaced_chunks(self) -> None:
        with self.session() as session:
            outcome = self._ingest(
                session, encoder=FakeEncoder(), embed=False
            )
            old_parse_id = outcome.current_parse.id
            self.assertTrue(
                all(
                    chunk.embedding is None
                    for chunk in self._chunks(session, old_parse_id)
                )
            )
            document = session.get(Document, outcome.document.id)

            pipeline = self._pipeline(session, encoder=FakeEncoder(), embed=True)
            stored = pipeline.reparse(document, embed=True)

            self.assertNotEqual(stored.parse.id, old_parse_id)
            self.assertIsNone(stored.embedding.error)
            self.assertGreater(stored.embedding.stats.embedded, 0)
            chunks = self._chunks(session, stored.parse.id)
            self.assertTrue(all(chunk.embedding is not None for chunk in chunks))

    def test_reparse_without_embed_leaves_chunks_empty(self) -> None:
        with self.session() as session:
            outcome = self._ingest(session, encoder=FakeEncoder())
            document = session.get(Document, outcome.document.id)

            pipeline = self._pipeline(session, encoder=FakeEncoder(), embed=True)
            stored = pipeline.reparse(document, embed=False)

            self.assertIsNone(stored.embedding)
            chunks = self._chunks(session, stored.parse.id)
            self.assertTrue(chunks)
            self.assertTrue(all(chunk.embedding is None for chunk in chunks))

    def test_reparse_embedding_failure_keeps_the_new_parse(self) -> None:
        with self.session() as session:
            outcome = self._ingest(session, encoder=FakeEncoder())
            document = session.get(Document, outcome.document.id)
            old_parse_id = outcome.current_parse.id

            pipeline = self._pipeline(
                session, encoder=RaisingEncoder(), embed=True
            )
            stored = pipeline.reparse(document, embed=True)

            self.assertNotEqual(stored.parse.id, old_parse_id)
            self.assertEqual(stored.embedding.error, "embedding_unavailable")
            fresh = session.get(Document, outcome.document.id)
            self.assertEqual(fresh.error_code, "EMBEDDING_FAILED")
            # The new parse survives the failed embed.
            self.assertIsNotNone(session.get(Parse, stored.parse.id))


if __name__ == "__main__":
    unittest.main()
