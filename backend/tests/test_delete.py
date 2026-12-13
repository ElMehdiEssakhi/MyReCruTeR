"""Privacy deletion: after DELETE no row remains in any table and file is gone."""

from __future__ import annotations

import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.api.main import create_app
from app.models import (
    Chunk,
    Document,
    Parse,
    Profile,
    ProfileEducation,
    ProfileExperience,
    ProfileLanguage,
    ProfileSkill,
    SkillReview,
    TextExtraction,
)
from tests.base import DatabaseTestCase, make_pdf, test_session_factory

AUTH = {"X-API-Key": "test-api-key"}
CV_TEXT = """Sara Fassi
Email: sara.fassi@example.fr
Telephone: +212 6 12 34 56 78
Paris, France
Python and PostgreSQL engineer with backend experience.
"""


class DeleteTests(DatabaseTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.app = create_app(
            settings=self.settings, session_factory=test_session_factory
        )
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.client.close()
        super().tearDown()

    def test_delete_removes_file_text_parses_embeddings_and_document(self) -> None:
        response = self.client.post(
            "/documents",
            headers=AUTH,
            files={"file": ("cv.pdf", make_pdf(CV_TEXT), "application/pdf")},
        )
        self.assertEqual(response.status_code, 201)
        payload = response.json()
        document_id = payload["id"]
        source_path = Path(payload["source_path"])
        self.assertTrue(source_path.exists())

        with self.session() as session:
            # Normalisation inserted one profile for the parse.
            self.assertEqual(
                session.scalar(select(func.count()).select_from(Profile)), 1
            )

        deleted = self.client.delete(f"/documents/{document_id}", headers=AUTH)
        self.assertEqual(deleted.status_code, 204)
        self.assertFalse(source_path.exists())

        with self.session() as session:
            for model in (
                Document,
                TextExtraction,
                Parse,
                Profile,
                ProfileExperience,
                ProfileEducation,
                ProfileLanguage,
                ProfileSkill,
                SkillReview,
                Chunk,
            ):
                count = session.scalar(select(func.count()).select_from(model))
                self.assertEqual(count, 0, model.__tablename__)

        self.assertEqual(
            self.client.get(f"/documents/{document_id}", headers=AUTH).status_code,
            404,
        )
        self.assertEqual(
            self.client.delete(f"/documents/{document_id}", headers=AUTH).status_code,
            404,
        )


if __name__ == "__main__":
    unittest.main()
