"""Shared test setup. Uses the real PostgreSQL test database."""

from __future__ import annotations

import atexit
import io
import os
import tempfile
import unittest
from pathlib import Path

from reportlab.pdfgen import canvas
from sqlalchemy import make_url, text
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings
from app.db import build_engine, build_session_factory
from app.services.pipeline import DocumentPipeline
from app.worker import bind_repository

BACKEND_ROOT = Path(__file__).resolve().parents[1]


def _test_database_url() -> str:
    from app.config import get_settings

    url = os.environ.get("TEST_DATABASE_URL") or get_settings().test_database_url
    if not url:
        raise RuntimeError("TEST_DATABASE_URL is required")
    parsed = make_url(url)
    if not parsed.database or "test" not in parsed.database.lower():
        raise RuntimeError(
            "refusing to run tests: test database name must contain 'test'"
        )
    dev_url = os.environ.get("DATABASE_URL")
    if dev_url and make_url(dev_url) == parsed:
        raise RuntimeError("TEST_DATABASE_URL must differ from DATABASE_URL")
    return url


TEST_DATABASE_URL = _test_database_url()
test_engine = build_engine(TEST_DATABASE_URL)
test_session_factory: sessionmaker[Session] = build_session_factory(test_engine)
atexit.register(test_engine.dispose)


def make_pdf(text_value: str) -> bytes:
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer)
    y = 800
    for line in text_value.splitlines() or [""]:
        pdf.drawString(50, y, line)
        y -= 16
    pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def make_blank_pdf() -> bytes:
    from pypdf import PdfWriter

    buffer = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=595, height=842)
    writer.write(buffer)
    return buffer.getvalue()


class DatabaseTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with test_engine.connect() as connection:
            exists = connection.execute(
                text("SELECT to_regclass('public.documents')")
            ).scalar()
        if exists is None:
            raise RuntimeError(
                "test database is not migrated; run scripts/run_tests.py"
            )

    def setUp(self) -> None:
        with test_engine.begin() as connection:
            connection.execute(
                text(
                    "TRUNCATE TABLE offer_chunks, offer_skills, offers, chunks, profile_skills, skill_review, "
                    "profile_languages, profile_education, profile_experiences, "
                    "profiles, parses, text_extractions, documents "
                    "RESTART IDENTITY CASCADE"
                )
            )
        self._tmp = tempfile.TemporaryDirectory(prefix="ats-test-")
        root = Path(self._tmp.name)
        self.settings = Settings(
            database_url=TEST_DATABASE_URL,
            test_database_url=TEST_DATABASE_URL,
            inbox_dir=root / "inbox",
            processed_dir=root / "processed",
            failed_dir=root / "failed",
            extractor="pymupdf_router",
            parser="regex_basic",
            # Offers stay deterministic in tests regardless of the local
            # .env (which may enable offer_hybrid against a real model).
            offer_parser="offer_regex",
            repository="sqlalchemy",
            poll_interval_seconds=0.01,
            stable_polls=2,
            min_text_chars=20,
            # Never load or download the embedding model in the shared suite;
            # embedding tests pass their own fake encoder and flip this on.
            embed_after_parse=False,
            auth_mode="api_key",
            api_key="test-api-key",
            basic_auth_username="tester",
            basic_auth_password="test-basic-password",
            docs_enabled=False,
        )
        self.settings.ensure_directories()
        self.root = root

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def session(self) -> Session:
        return test_session_factory()

    def pipeline(self, session: Session) -> DocumentPipeline:
        repository = bind_repository(self.settings, session)
        return DocumentPipeline(
            settings=self.settings,
            session=session,
            repository=repository,
        )
