"""Ingestion: duplicate hashes, half-written files, bad PDFs, empty text."""

from __future__ import annotations

import unittest
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from app.models import Document, Parse, Profile, TextExtraction
from app.worker import InboxWorker, bind_repository
from tests.base import (
    DatabaseTestCase,
    make_blank_pdf,
    make_pdf,
    test_session_factory,
)

CV_TEXT = """Sara Fassi
Developpeuse Backend
Email: sara.fassi@example.fr
Telephone: +212 6 12 34 56 78
Paris, France
Python, FastAPI, PostgreSQL
Experienced backend engineer building reliable APIs.
"""


class IngestionTests(DatabaseTestCase):
    def worker(self) -> InboxWorker:
        return InboxWorker(
            settings=self.settings, session_factory=test_session_factory
        )

    def test_pipeline_extracts_and_parses_and_moves_file(self) -> None:
        path = self.settings.inbox_dir / "cv.pdf"
        path.write_bytes(make_pdf(CV_TEXT))

        with self.session() as session:
            outcome = self.pipeline(session).process_file(path)

        self.assertFalse(outcome.skipped_duplicate)
        self.assertEqual(outcome.document.status, "needs_review")  # placeholder gaps
        self.assertTrue(Path(outcome.document.source_path).exists())
        self.assertEqual(
            Path(outcome.document.source_path).parent, self.settings.processed_dir
        )
        self.assertFalse(path.exists())

        with self.session() as session:
            document = session.get(Document, outcome.document.id)
            extraction = session.scalar(
                select(TextExtraction).where(
                    TextExtraction.document_id == outcome.document.id
                )
            )
            parse = session.scalar(
                select(Parse).where(Parse.document_id == outcome.document.id)
            )
            self.assertIsNotNone(document)
            self.assertIsNotNone(extraction)
            self.assertIsNotNone(parse)
            self.assertIn("sara.fassi@example.fr", extraction.text)
            self.assertEqual(extraction.extractor_name, "pymupdf_router")
            self.assertEqual(extraction.extractor_version, "0.1.0")
            self.assertEqual(parse.parser_name, "regex_basic")
            self.assertEqual(parse.schema_version, "1")
            self.assertEqual(parse.cv["identity"]["email"], "sara.fassi@example.fr")
            self.assertEqual(parse.cv["identity"]["phone_e164"], "+212612345678")
            self.assertTrue(parse.is_current)
            self.assertIn("identity.full_name", parse.meta["needs_review"])
            profile = session.scalar(
                select(Profile).where(Profile.parse_id == parse.id)
            )
            self.assertIsNotNone(profile)
            self.assertIsNotNone(profile.field)
            self.assertTrue(0.0 <= profile.field_score <= 1.0)

    def test_duplicate_hash_is_skipped_and_kept(self) -> None:
        pdf = make_pdf(CV_TEXT)
        first = self.settings.inbox_dir / "first.pdf"
        first.write_bytes(pdf)
        with self.session() as session:
            pipeline = self.pipeline(session)
            first_outcome = pipeline.process_file(first)
            first_source_path = first_outcome.document.source_path
            second = self.settings.inbox_dir / "second.pdf"
            second.write_bytes(pdf)
            second_outcome = pipeline.process_file(second)

        self.assertFalse(first_outcome.skipped_duplicate)
        self.assertTrue(second_outcome.skipped_duplicate)
        self.assertEqual(first_outcome.document.id, second_outcome.document.id)
        self.assertEqual(second_outcome.document.source_path, first_source_path)
        self.assertFalse(second.exists())
        with self.session() as session:
            count = session.scalar(select(func.count()).select_from(Document))
            self.assertEqual(count, 1)

    def test_half_written_file_waits_for_stable_size(self) -> None:
        data = make_pdf(CV_TEXT)
        path = self.settings.inbox_dir / "writing.pdf"
        split = len(data) // 2
        path.write_bytes(data[:split])

        worker = self.worker()
        self.assertEqual(worker.scan_once(), 0)
        # Still mid-write: size changed, stability counter resets.
        path.write_bytes(data)
        self.assertEqual(worker.scan_once(), 0)
        # Stable across two polls now.
        self.assertEqual(worker.scan_once(), 1)

        with self.session() as session:
            document = session.scalar(select(Document))
            self.assertIsNotNone(document)
            self.assertNotEqual(document.status, "failed")

    def test_bad_pdf_marks_failed_and_moves_to_failed(self) -> None:
        path = self.settings.inbox_dir / "broken.pdf"
        path.write_bytes(b"this is not a pdf")
        worker = self.worker()
        self.assertEqual(worker.scan_once(), 0)
        self.assertEqual(worker.scan_once(), 1)

        with self.session() as session:
            document = session.scalar(select(Document))
            self.assertIsNotNone(document)
            self.assertEqual(document.status, "failed")
            self.assertEqual(document.error_code, "invalid_pdf")
            extraction_count = session.scalar(
                select(func.count()).select_from(TextExtraction)
            )
            self.assertEqual(extraction_count, 0)

        self.assertTrue(any(self.settings.failed_dir.iterdir()))

    def test_empty_text_stops_at_needs_review_without_parser(self) -> None:
        path = self.settings.inbox_dir / "blank.pdf"
        path.write_bytes(make_blank_pdf())
        worker = self.worker()
        self.assertEqual(worker.scan_once(), 0)
        self.assertEqual(worker.scan_once(), 1)

        with self.session() as session:
            document = session.scalar(select(Document))
            extraction = session.scalar(select(TextExtraction))
            parse_count = session.scalar(select(func.count()).select_from(Parse))
            self.assertIsNotNone(document)
            self.assertEqual(document.status, "needs_review")
            self.assertIn("empty_or_short_text", extraction.warnings)
            self.assertEqual(parse_count, 0)

        self.assertTrue(any(self.settings.processed_dir.iterdir()))

    def test_one_bad_file_does_not_stop_the_loop(self) -> None:
        (self.settings.inbox_dir / "a_bad.pdf").write_bytes(b"not a pdf")
        (self.settings.inbox_dir / "b_good.pdf").write_bytes(make_pdf(CV_TEXT))
        worker = self.worker()
        worker.scan_once()
        worker.scan_once()

        with self.session() as session:
            statuses = sorted(session.scalars(select(Document.status)).all())
            self.assertEqual(len(statuses), 2)
            self.assertIn("failed", statuses)
            self.assertTrue(set(statuses) - {"failed"})


class OneRowPerDocumentTests(DatabaseTestCase):
    """A document owns exactly one extraction and one parse."""

    def _ingest(self) -> Document:
        path = self.settings.inbox_dir / "cv.pdf"
        path.write_bytes(make_pdf(CV_TEXT))
        with self.session() as session:
            return self.pipeline(session).process_file(path).document

    def test_writing_an_extraction_replaces_the_previous_one(self) -> None:
        document = self._ingest()

        with self.session() as session:
            repository = bind_repository(self.settings, session)
            old_extraction = repository.get_latest_extraction(document.id)
            old_parse = repository.get_current_parse(document.id)
            self.assertIsNotNone(old_extraction)
            self.assertIsNotNone(old_parse)
            old_extraction_id = old_extraction.id
            old_parse_id = old_parse.id

            new_extraction = repository.add_extraction(
                document_id=document.id,
                extractor_name="pymupdf_router",
                extractor_version="0.1.0",
                text="second text",
                method="pymupdf_text_layer",
                warnings=[],
            )
            new_extraction_id = new_extraction.id
            session.commit()
            self.assertEqual(
                session.scalar(select(func.count()).select_from(TextExtraction)), 1
            )
            self.assertEqual(
                session.scalar(select(func.count()).select_from(Parse)), 0
            )

        # A fresh session proves the rows are really gone from the database.
        # The old parse hung off the replaced extraction, so it is gone too.
        with self.session() as session:
            self.assertIsNone(session.get(TextExtraction, old_extraction_id))
            self.assertIsNone(session.get(Parse, old_parse_id))

            repository = bind_repository(self.settings, session)
            repository.add_parse(
                document_id=document.id,
                extraction_id=new_extraction_id,
                parser_name="regex_basic",
                parser_version="0.1.0",
                schema_version="1",
                cv={},
                meta={},
            )
            session.commit()

        with self.session() as session:
            self.assertEqual(
                session.scalar(select(func.count()).select_from(Parse)), 1
            )

    def test_database_rejects_a_second_extraction_or_parse(self) -> None:
        document = self._ingest()

        with self.session() as session:
            extraction = session.scalar(
                select(TextExtraction).where(
                    TextExtraction.document_id == document.id
                )
            )
            parse = session.scalar(
                select(Parse).where(Parse.document_id == document.id)
            )
            self.assertIsNotNone(extraction)
            self.assertIsNotNone(parse)

            with self.assertRaises(IntegrityError):
                session.add(
                    TextExtraction(
                        document_id=document.id,
                        extractor_name="pymupdf_router",
                        extractor_version="0.1.0",
                        text="duplicate",
                        method="pymupdf_text_layer",
                        warnings=[],
                        char_count=9,
                    )
                )
                session.flush()
            session.rollback()

            with self.assertRaises(IntegrityError):
                session.add(
                    Parse(
                        document_id=document.id,
                        extraction_id=extraction.id,
                        parser_name="regex_basic",
                        parser_version="0.1.0",
                        schema_version="1",
                        cv={},
                        meta={},
                        is_current=True,
                    )
                )
                session.flush()
            session.rollback()


if __name__ == "__main__":
    unittest.main()