"""Ingestion: duplicate hashes, half-written files, bad PDFs, empty text."""

from __future__ import annotations

import unittest
from pathlib import Path

from sqlalchemy import func, select

from app.models import Document, Parse, TextExtraction
from app.worker import InboxWorker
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
            self.assertEqual(extraction.extractor_name, "pypdf")
            self.assertEqual(extraction.extractor_version, "0.1.0")
            self.assertEqual(parse.parser_name, "regex_basic")
            self.assertEqual(parse.schema_version, "1")
            self.assertEqual(parse.cv["identity"]["email"], "sara.fassi@example.fr")
            self.assertEqual(parse.cv["identity"]["phone_e164"], "+212612345678")
            self.assertTrue(parse.is_current)
            self.assertIn("identity.full_name", parse.meta["needs_review"])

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


if __name__ == "__main__":
    unittest.main()
