"""API tests with auth, upload, reparse and search."""

from __future__ import annotations

import unittest

from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import select

from app.api.main import create_app
from app.models import Parse
from tests.base import (
    DatabaseTestCase,
    make_pdf,
    test_session_factory,
)

AUTH = {"X-API-Key": "test-api-key"}
CV_TEXT = """Sara Fassi
Developpeuse Backend
Email: sara.fassi@example.fr
Telephone: +212 6 12 34 56 78
Paris, France
Python, FastAPI, PostgreSQL, Docker
Experienced backend engineer building reliable APIs for recruitment teams.
"""


class ApiTests(DatabaseTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.app = create_app(
            settings=self.settings, session_factory=test_session_factory
        )
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.client.close()
        super().tearDown()

    def _upload(self, data: bytes | None = None, name: str = "cv.pdf"):
        payload = make_pdf(CV_TEXT) if data is None else data
        return self.client.post(
            "/documents",
            headers=AUTH,
            files={"file": (name, payload, "application/pdf")},
        )

    def test_data_routes_require_auth_while_docs_are_off(self) -> None:
        self.assertEqual(self.client.get("/documents").status_code, 401)
        self.assertEqual(self.client.get("/meta/registries").status_code, 401)
        self.assertEqual(
            self.client.get("/documents", headers={"X-API-Key": "wrong"}).status_code,
            401,
        )
        self.assertEqual(
            self.client.get("/meta/registries", headers=AUTH).status_code, 200
        )
        for path in ("/docs", "/redoc", "/openapi.json"):
            self.assertIn(
                self.client.get(path, headers=AUTH).status_code,
                (401, 404),
                path,
            )

    def test_docs_enabled_exempts_docs_but_not_data_routes(self) -> None:
        docs_settings = self.settings.model_copy(update={"docs_enabled": True})
        app = create_app(
            settings=docs_settings, session_factory=test_session_factory
        )
        with TestClient(app) as client:
            for path in ("/docs", "/redoc", "/openapi.json"):
                self.assertEqual(client.get(path).status_code, 200, path)

            self.assertEqual(client.get("/documents").status_code, 401)
            self.assertEqual(client.get("/meta/registries").status_code, 401)
            self.assertEqual(
                client.get("/documents", headers=AUTH).status_code, 200
            )

            schema = client.get("/openapi.json").json()
            schemes = schema["components"]["securitySchemes"]
            self.assertIn("ApiKeyAuth", schemes)
            self.assertEqual(schemes["ApiKeyAuth"]["type"], "apiKey")
            self.assertEqual(schemes["ApiKeyAuth"]["in"], "header")
            self.assertEqual(schemes["ApiKeyAuth"]["name"], "X-API-Key")
            self.assertEqual(
                schema["paths"]["/documents"]["get"]["security"],
                [{"ApiKeyAuth": []}],
            )

    def test_missing_secret_fails_closed(self) -> None:
        unconfigured = self.settings.model_copy(
            update={"api_key": SecretStr("")}
        )
        app = create_app(
            settings=unconfigured, session_factory=test_session_factory
        )
        with TestClient(app) as client:
            response = client.get("/meta/registries", headers=AUTH)
            self.assertEqual(response.status_code, 503)

    def test_basic_auth_mode(self) -> None:
        basic_settings = self.settings.model_copy(
            update={
                "auth_mode": "basic",
                "basic_auth_username": "tester",
                "basic_auth_password": SecretStr("test-basic-password"),
            }
        )
        app = create_app(
            settings=basic_settings, session_factory=test_session_factory
        )
        with TestClient(app) as client:
            self.assertEqual(client.get("/meta/registries").status_code, 401)
            response = client.get(
                "/meta/registries",
                auth=("tester", "test-basic-password"),
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(
                client.get(
                    "/meta/registries", auth=("tester", "wrong")
                ).status_code,
                401,
            )

    def test_upload_get_list_and_duplicate(self) -> None:
        pdf = make_pdf(CV_TEXT)
        response = self._upload(pdf)
        self.assertEqual(response.status_code, 201)
        payload = response.json()
        self.assertFalse(payload["duplicate"])
        self.assertEqual(payload["original_filename"], "cv.pdf")
        self.assertEqual(payload["status"], "needs_review")
        self.assertIsNotNone(payload["current_parse"])
        self.assertNotIn("text", payload["extraction"])
        document_id = payload["id"]

        detail = self.client.get(f"/documents/{document_id}", headers=AUTH)
        self.assertEqual(detail.status_code, 200)
        self.assertEqual(
            detail.json()["current_parse"]["cv"]["identity"]["email"],
            "sara.fassi@example.fr",
        )

        listing = self.client.get(
            "/documents", headers=AUTH, params={"status": "needs_review"}
        )
        self.assertEqual(listing.status_code, 200)
        self.assertEqual(listing.json()["total"], 1)
        self.assertEqual(
            self.client.get(
                "/documents", headers=AUTH, params={"status": "parsed"}
            ).json()["total"],
            0,
        )

        duplicate = self._upload(pdf, name="copy.pdf")
        self.assertEqual(duplicate.status_code, 201)
        self.assertTrue(duplicate.json()["duplicate"])
        self.assertEqual(duplicate.json()["id"], document_id)

    def test_empty_upload_is_rejected(self) -> None:
        response = self._upload(data=b"", name="empty.pdf")
        self.assertEqual(response.status_code, 400)

    def test_reparse_replaces_the_previous_parse(self) -> None:
        upload = self._upload().json()
        document_id = upload["id"]
        old_parse_id = upload["current_parse"]["id"]

        response = self.client.post(
            f"/documents/{document_id}/reparse",
            headers=AUTH,
            params={"parser": "regex_basic"},
        )
        self.assertEqual(response.status_code, 200)
        new_parse_id = response.json()["current_parse"]["id"]
        self.assertNotEqual(old_parse_id, new_parse_id)
        # The test settings disable the model, so the embed step reports that
        # instead of silently disappearing from the response.
        self.assertEqual(response.json()["embedding"]["status"], "skipped")

        with self.session() as session:
            parses = list(
                session.scalars(
                    select(Parse).where(Parse.document_id == document_id)
                ).all()
            )
            # One parse per document: the old row is deleted, not kept.
            self.assertEqual(len(parses), 1)
            self.assertTrue(parses[0].is_current)
            self.assertEqual(str(parses[0].id), new_parse_id)

        unknown = self.client.post(
            f"/documents/{document_id}/reparse",
            headers=AUTH,
            params={"parser": "missing_parser"},
        )
        self.assertEqual(unknown.status_code, 400)

        no_embed = self.client.post(
            f"/documents/{document_id}/reparse",
            headers=AUTH,
            params={"parser": "regex_basic", "embed": "false"},
        )
        self.assertEqual(no_embed.status_code, 200)
        self.assertEqual(no_embed.json()["embedding"]["status"], "skipped")

    def test_search_filters_and_snippet(self) -> None:
        payload = self._upload().json()
        document_id = payload["id"]

        with self.session() as session:
            parse = session.get(Parse, payload["current_parse"]["id"])
            parse.cv = {
                "identity": {
                    "full_name": "Sara Fassi",
                    "email": "sara.fassi@example.fr",
                    "emails": ["sara.fassi@example.fr"],
                    "phone_raw": "+212 6 12 34 56 78",
                    "phone_e164": "+212612345678",
                    "city": "Paris",
                    "country": "France",
                    "links": [],
                },
                "summary": "",
                "experiences": [],
                "projects": [],
                "education": [],
                "skills": ["Python", "FastAPI", "PostgreSQL"],
                "languages": [
                    {"name": "Français", "level": "courant", "level_cefr": "C1"},
                    {"name": "English", "level": "fluent", "level_cefr": "B2"},
                ],
                "certifications": [],
            }
            session.commit()

        city = self.client.get(
            "/candidates/search", headers=AUTH, params={"city": "paris"}
        )
        self.assertEqual(city.status_code, 200, city.text)
        self.assertEqual(city.json()["total"], 1)
        self.assertEqual(city.json()["items"][0]["document_id"], document_id)
        self.assertTrue(city.json()["items"][0]["snippet"])

        any_skills = self.client.get(
            "/candidates/search",
            headers=AUTH,
            params=[("skills", "python"), ("skills", "Docker")],
        )
        self.assertEqual(any_skills.json()["total"], 1, any_skills.text)

        all_skills = self.client.get(
            "/candidates/search",
            headers=AUTH,
            params=[
                ("skills", "python"),
                ("skills", "FastAPI"),
                ("skills_mode", "all"),
            ],
        )
        self.assertEqual(all_skills.json()["total"], 1, all_skills.text)

        missing_all = self.client.get(
            "/candidates/search",
            headers=AUTH,
            params=[
                ("skills", "python"),
                ("skills", "COBOL"),
                ("skills_mode", "all"),
            ],
        )
        self.assertEqual(missing_all.json()["total"], 0, missing_all.text)

        languages = self.client.get(
            "/candidates/search",
            headers=AUTH,
            params={"languages": "français"},
        )
        self.assertEqual(languages.json()["total"], 1, languages.text)

        text = self.client.get(
            "/candidates/search", headers=AUTH, params={"q": "FastAPI"}
        )
        self.assertEqual(text.status_code, 200, text.text)
        self.assertEqual(text.json()["total"], 1)
        self.assertNotIn("cv", text.json()["items"][0])

        # OR-ed lexemes: one unknown word must not veto the other.
        text_or = self.client.get(
            "/candidates/search", headers=AUTH, params={"q": "FastAPI COBOL"}
        )
        self.assertEqual(text_or.json()["total"], 1, text_or.text)
        text_miss = self.client.get(
            "/candidates/search", headers=AUTH, params={"q": "COBOL Fortran"}
        )
        self.assertEqual(text_miss.json()["total"], 0, text_miss.text)

        paged = self.client.get(
            "/candidates/search",
            headers=AUTH,
            params={"page": 2, "page_size": 1},
        )
        self.assertEqual(paged.json()["items"], [])
        self.assertEqual(paged.json()["total"], 1)

    def test_profiles_q_is_full_text_not_chunk_distance(self) -> None:
        uploaded = self._upload()
        self.assertEqual(uploaded.status_code, 201, uploaded.text)
        parse_id = uploaded.json()["current_parse"]["id"]
        self.assertIsNotNone(uploaded.json()["field"])

        hit = self.client.get(
            "/profiles", headers=AUTH, params={"q": "python cobol"}
        )
        self.assertEqual(hit.status_code, 200, hit.text)
        self.assertEqual(
            [item["parse_id"] for item in hit.json()["items"]], [parse_id]
        )
        # The old vector ranking exposed a distance; it is gone.
        self.assertNotIn("distance", hit.json()["items"][0])
        self.assertIsNotNone(hit.json()["items"][0]["field"])

        miss = self.client.get(
            "/profiles", headers=AUTH, params={"q": "cobol fortran"}
        )
        self.assertEqual(miss.status_code, 200, miss.text)
        self.assertEqual(miss.json()["total"], 0)
        self.assertEqual(miss.json()["items"], [])


if __name__ == "__main__":
    unittest.main()
