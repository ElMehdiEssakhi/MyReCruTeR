"""CLI re-extraction: append-only history and missing-file reporting."""

from __future__ import annotations

import io
import unittest
import uuid
from contextlib import redirect_stdout
from pathlib import Path

from sqlalchemy import func, select

from app.cli import cmd_reextract
from app.models import Document, Parse, TextExtraction
from tests.base import DatabaseTestCase, make_pdf, test_session_factory

CV_TEXT = """Sara Fassi
Developpeuse Backend
Email: sara.fassi@example.fr
Telephone: +212 6 12 34 56 78
Paris, France
Python, FastAPI, PostgreSQL
Experienced backend engineer building reliable APIs.
"""


class ReextractCliTests(DatabaseTestCase):
    def _ingest(self) -> tuple[uuid.UUID, Path]:
        path = self.settings.inbox_dir / "cv.pdf"
        path.write_bytes(make_pdf(CV_TEXT))
        with self.session() as session:
            outcome = self.pipeline(session).process_file(path)
            return outcome.document.id, Path(outcome.document.source_path)

    def _reextract(self, document_id: uuid.UUID) -> tuple[int, str]:
        output = io.StringIO()
        with redirect_stdout(output):
            code = cmd_reextract(
                document_id,
                settings=self.settings,
                factory=test_session_factory,
            )
        return code, output.getvalue()

    def test_reextract_replaces_the_previous_rows(self) -> None:
        document_id, source_path = self._ingest()

        with self.session() as session:
            old_extraction_ids = set(
                session.scalars(
                    select(TextExtraction.id).where(
                        TextExtraction.document_id == document_id
                    )
                ).all()
            )
            old_parse_ids = set(
                session.scalars(
                    select(Parse.id).where(Parse.document_id == document_id)
                ).all()
            )
        self.assertEqual(len(old_extraction_ids), 1)
        self.assertEqual(len(old_parse_ids), 1)

        source_path.write_bytes(
            make_pdf(CV_TEXT + "\nSupplemental line added before re-extraction.")
        )
        code, output = self._reextract(document_id)

        self.assertEqual(code, 0, output)
        self.assertIn("extraction=", output)
        self.assertIn("parse=", output)
        self.assertIn("method=pymupdf_text_layer", output)

        with self.session() as session:
            document = session.get(Document, document_id)
            extractions = session.scalars(
                select(TextExtraction).where(
                    TextExtraction.document_id == document_id
                )
            ).all()
            parses = session.scalars(
                select(Parse).where(Parse.document_id == document_id)
            ).all()

            self.assertIsNotNone(document)
            self.assertIn(document.status, {"parsed", "needs_review"})
            # One extraction and one parse per document: the old rows are gone.
            self.assertEqual(len(extractions), 1)
            self.assertEqual(len(parses), 1)
            self.assertTrue(parses[0].is_current)
            self.assertNotIn(parses[0].extraction_id, old_extraction_ids)
            self.assertNotIn(parses[0].id, old_parse_ids)
            self.assertEqual(parses[0].extraction_id, extractions[0].id)

            old_parse = session.get(Parse, next(iter(old_parse_ids)))
            self.assertIsNone(old_parse)

            old_extraction = session.get(
                TextExtraction, next(iter(old_extraction_ids))
            )
            self.assertIsNone(old_extraction)

    def test_reextract_missing_file_reports_without_changing_history(
        self,
    ) -> None:
        document_id, source_path = self._ingest()
        source_path.unlink()

        with self.session() as session:
            document = session.get(Document, document_id)
            status_before = document.status
            extraction_count = session.scalar(
                select(func.count()).select_from(TextExtraction)
            )
            parse_count = session.scalar(
                select(func.count()).select_from(Parse)
            )

        code, output = self._reextract(document_id)

        self.assertEqual(code, 1)
        self.assertIn("no longer on disk", output)
        self.assertIn(str(source_path), output)

        with self.session() as session:
            document = session.get(Document, document_id)
            self.assertEqual(document.status, status_before)
            self.assertEqual(
                session.scalar(
                    select(func.count()).select_from(TextExtraction)
                ),
                extraction_count,
            )
            self.assertEqual(
                session.scalar(select(func.count()).select_from(Parse)),
                parse_count,
            )

    def test_reextract_unknown_document_reports_clearly(self) -> None:
        code, output = self._reextract(uuid.uuid4())
        self.assertEqual(code, 1)
        self.assertIn("not found", output)

    def test_reextract_invalid_file_marks_failed_and_keeps_previous_rows(
        self,
    ) -> None:
        document_id, source_path = self._ingest()
        source_path.write_bytes(b"this is not a pdf")

        with self.session() as session:
            extraction_count = session.scalar(
                select(func.count()).select_from(TextExtraction)
            )
            old_parse = session.scalar(
                select(Parse).where(Parse.document_id == document_id)
            )
            old_parse_id = old_parse.id

        code, output = self._reextract(document_id)

        self.assertEqual(code, 1)
        self.assertIn("invalid_pdf", output)

        with self.session() as session:
            document = session.get(Document, document_id)
            self.assertEqual(document.status, "failed")
            self.assertEqual(document.error_code, "invalid_pdf")
            self.assertEqual(
                session.scalar(
                    select(func.count()).select_from(TextExtraction)
                ),
                extraction_count,
            )
            old_parse = session.get(Parse, old_parse_id)
            self.assertTrue(old_parse.is_current)


if __name__ == "__main__":
    unittest.main()
