"""Hybrid parser adapter: mapping, guards, env config and status rule.

Unit tests use a fake section LLM (no Ollama). The integration test runs the
real pipeline against PostgreSQL with the parser pinned to ``hybrid``.
"""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from sqlalchemy import select

from app.models import Document, Parse
from app.parsers.hybrid_parser import HybridParser
from app.parsers._hybrid.llm_sections import (
    ExtractionOutcome,
    FullOutcome,
    SectionLLM,
    apply_experience_guards,
)
from app.parsers._hybrid.ollama import (
    ChatResponse,
    OllamaChatClient,
    extract_json,
    prompt_style_for,
)
from app.schemas.cv import CV, Experience, Identity
from app.schemas.meta import Meta
from app.services.pipeline import DocumentPipeline, _parse_status, normalise_parse
from app.worker import bind_repository
from tests.base import DatabaseTestCase, make_pdf

CV_TEXT = """Sara Fassi
sara.fassi@example.fr | +212 6 12 34 56 78
https://www.linkedin.com/in/sara-fassi

PROFIL
Développeuse backend expérimentée.

EXPÉRIENCE PROFESSIONNELLE
05/2025 - Présent : Développeur Backend, OCP Group
- Rédaction de la documentation technique
09/2022 - 05/2025 : Développeur Full Stack, Dell Technologies
- Mise en place de Docker
"""

# No skills/languages/certifications/education sections: those flags must stay
# in meta.needs_review without forcing document status (contact rule test).
CRITICAL_ONLY_TEXT = """Sara Fassi
sara.fassi@example.fr | +212 6 12 34 56 78

PROFIL
Développeuse backend expérimentée.

EXPÉRIENCE PROFESSIONNELLE
05/2025 - Présent : Développeur Backend, OCP Group
- Rédaction de la documentation technique
"""


class FakeSectionLLM:
    """Deterministic stand-in for the vendored SectionLLM."""

    model = "numind/nuextract3:Q4_K_M"

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.full_calls = 0

    def extract(self, name: str, text: str) -> ExtractionOutcome:
        self.calls.append((name, text))
        if name == "experience":
            company = "OCP Group" if "OCP" in text else "Dell Technologies"
            start = "05/2025" if company == "OCP Group" else "09/2022"
            end = "Présent" if company == "OCP Group" else "05/2025"
            title = (
                "Développeur Backend"
                if company == "OCP Group"
                else "Développeur Full Stack"
            )
            payload = {
                "title": title,
                "company": company,
                "start": start,
                "end": end,
                "bullets": ["tronqué"],  # guards overwrite from the block
            }
            # Mirror SectionLLM: verbatim check + bullets from the block.
            payload, guard_error = apply_experience_guards(payload, text)
            assert guard_error is None, guard_error
            return ExtractionOutcome(
                ok=True, payload=payload, calls=1, body="{}"
            )
        if name == "education":
            return ExtractionOutcome(
                ok=True,
                payload=[
                    {
                        "degree": "Master Informatique",
                        "institution": "ENSA",
                        "start_year": "2018",
                        "end_year": "2020",
                    }
                ],
                calls=1,
                body="{}",
            )
        return ExtractionOutcome(ok=False, error="unexpected", calls=1)

    def extract_full(self, text: str) -> FullOutcome:
        self.full_calls += 1
        return FullOutcome(
            data={
                "identity": {
                    "full_name": "Sara Fassi",
                    "email": "sara.fassi@example.fr",
                    "phone": "+212 6 12 34 56 78",
                    "city": "Casablanca",
                    "country": "Maroc",
                },
                "summary": "Résumé complet",
                "experiences": [
                    {
                        "title": "Développeur",
                        "company": "ACME",
                        "start": "2020",
                        "end": "2021",
                        "bullets": [],
                    }
                ],
                "education": [],
                "skills": ["Python"],
                "languages": [{"name": "Français", "level": "C1"}],
                "certifications": [],
            },
            calls=1,
            ok=True,
            raw="{}",
        )


class HybridParserUnitTests(unittest.TestCase):
    def test_empty_text_never_calls_llm(self) -> None:
        fake = FakeSectionLLM()
        parser = HybridParser(llm=fake)
        result = parser.parse("")
        self.assertEqual(fake.calls, [])
        self.assertEqual(fake.full_calls, 0)
        self.assertIn("empty_text", result["meta"].warnings)
        self.assertIn("identity.full_name", result["meta"].needs_review)

    def test_maps_hybrid_output_to_backend_contract(self) -> None:
        parser = HybridParser(llm=FakeSectionLLM())
        cv, meta, _ = normalise_parse(parser, parser.parse(CV_TEXT))

        self.assertEqual(cv.identity.full_name, "Sara Fassi")
        self.assertEqual(cv.identity.email, "sara.fassi@example.fr")
        self.assertEqual(cv.identity.emails, ["sara.fassi@example.fr"])
        self.assertEqual(cv.identity.phone_e164, "+212612345678")
        self.assertEqual(
            [(link.kind, link.url) for link in cv.identity.links],
            [("linkedin", "https://www.linkedin.com/in/sara-fassi")],
        )
        self.assertEqual(len(cv.experiences), 2)
        self.assertEqual(cv.experiences[0].company, "OCP Group")
        self.assertEqual(
            cv.experiences[0].bullets,
            ["Rédaction de la documentation technique"],
        )
        # Not populated by the hybrid shape: schema defaults stay.
        self.assertEqual(cv.projects, [])
        self.assertIsNone(cv.experiences[0].start_iso)
        self.assertFalse(cv.experiences[0].is_current)

        self.assertEqual(meta.parser_name, "hybrid")
        self.assertEqual(meta.source_by_field["identity.email"], "regex")
        self.assertEqual(meta.source_by_field["experiences"], "llm")
        self.assertFalse(meta.fallback_used)
        self.assertGreaterEqual(meta.llm_calls, 2)
        self.assertEqual(meta.llm_model, FakeSectionLLM.model)
        self.assertIn("skills", meta.needs_review)
        self.assertIn("identity.country", meta.needs_review)

    def test_model_none_disables_llm(self) -> None:
        parser = HybridParser(model="none")
        self.assertFalse(parser.use_llm)
        cv, meta, _ = normalise_parse(parser, parser.parse(CV_TEXT))
        self.assertEqual(meta.llm_calls, 0)
        # No call happened: nothing to attribute to a model.
        self.assertEqual(meta.llm_model, "")
        self.assertEqual(cv.experiences, [])
        self.assertIn("experiences", meta.needs_review)
        self.assertIn("hybrid_llm_disabled", meta.warnings)

    def test_model_and_url_from_env(self) -> None:
        with patch.dict(
            os.environ,
            {
                "PARSER_MODEL": "nuextract:latest",
                "OLLAMA_BASE_URL": "http://example.invalid:9999",
            },
        ):
            parser = HybridParser()
        self.assertEqual(parser.model, "nuextract:latest")
        self.assertEqual(parser.ollama_base_url, "http://example.invalid:9999")

    def test_critical_status_rule(self) -> None:
        base = dict(
            identity=Identity(
                full_name="Sara Fassi", email="sara.fassi@example.fr"
            ),
            experiences=[Experience(title="Dev", company="OCP")],
        )
        meta = Meta(needs_review=["skills", "languages"])
        self.assertEqual(_parse_status(CV(**base), meta), "parsed")

        no_name = CV(
            identity=Identity(email="sara.fassi@example.fr"),
            experiences=[Experience(title="Dev")],
        )
        self.assertEqual(_parse_status(no_name, meta), "needs_review")

        no_contact = CV(
            identity=Identity(full_name="Sara Fassi"),
            experiences=[Experience(title="Dev")],
        )
        self.assertEqual(_parse_status(no_contact, meta), "needs_review")

        no_entries = CV(
            identity=Identity(
                full_name="Sara Fassi", email="sara.fassi@example.fr"
            )
        )
        self.assertEqual(_parse_status(no_entries, meta), "needs_review")

        education_only = CV(
            identity=Identity(
                full_name="Sara Fassi", email="sara.fassi@example.fr"
            ),
            education=[{"degree": "Master"}],
        )
        self.assertEqual(_parse_status(education_only, meta), "parsed")


class RecordingChatClient:
    """Chat transport stand-in: records the request, returns a fixed answer."""

    def __init__(self, payload: dict, model: str = "numind/nuextract3:Q4_K_M") -> None:
        self.payload = payload
        self.model = model
        self.calls: list[tuple[list[dict], bool | None]] = []

    def chat(self, messages, *, format_json: bool | None = True) -> ChatResponse:
        self.calls.append((list(messages), format_json))
        return ChatResponse(
            content=json.dumps(self.payload, ensure_ascii=False),
            model=self.model,
            latency_ms=1.0,
        )


NX3_BLOCK = (
    "05/2025 - Présent : Développeur Backend, OCP Group\n"
    "- Rédaction de la documentation technique"
)


class PromptStyleTests(unittest.TestCase):
    """NuExtract 3 is the backend default and gets its own chat prompt."""

    def test_backend_default_is_nuextract3(self) -> None:
        with patch.dict(os.environ, {"PARSER_MODEL": ""}):
            parser = HybridParser()
        self.assertEqual(parser.model, "numind/nuextract3:Q4_K_M")
        self.assertTrue(parser.use_llm)
        llm = SectionLLM(model=parser.model)
        self.assertEqual(llm.style, "nuextract3")
        self.assertIsInstance(llm.client, OllamaChatClient)

    def test_prompt_style_for(self) -> None:
        self.assertEqual(
            prompt_style_for("numind/nuextract3:Q4_K_M"), "nuextract3"
        )
        self.assertEqual(prompt_style_for("nuextract:latest"), "nuextract")
        self.assertEqual(prompt_style_for("gemma3:1b"), "default")
        self.assertEqual(prompt_style_for(None), "default")

    def test_nuextract3_request_shape(self) -> None:
        fake = RecordingChatClient(
            {
                "title": "Développeur Backend",
                "company": "OCP Group",
                "start": "05/2025",
                "end": "Présent",
                "bullets": ["invented"],
            }
        )
        llm = SectionLLM(
            client=fake, model=fake.model, prompt_style="nuextract3"
        )
        outcome = llm.extract("experience", NX3_BLOCK)
        self.assertTrue(outcome.ok, outcome.error)
        self.assertEqual(outcome.model, "numind/nuextract3:Q4_K_M")

        messages, format_json = fake.calls[0]
        self.assertEqual([message["role"] for message in messages],
                         ["template", "user"])
        # format="json": NuExtract 3 otherwise appends a second JSON value.
        self.assertTrue(format_json)
        template = json.loads(messages[0]["content"])
        self.assertEqual(
            sorted(template), ["bullets", "company", "end", "start", "title"]
        )
        self.assertEqual(messages[1]["content"], NX3_BLOCK)
        # The guard still overwrites bullets from the block itself.
        self.assertEqual(outcome.payload["bullets"], [
            "Rédaction de la documentation technique"
        ])

    def test_nuextract3_education_wraps_template_in_a_list(self) -> None:
        fake = RecordingChatClient(
            {"degree": "Master Informatique", "institution": "ENSA",
             "start_year": "2018", "end_year": "2020"}
        )
        llm = SectionLLM(
            client=fake, model=fake.model, prompt_style="nuextract3"
        )
        outcome = llm.extract("education", "2018 - 2020 : Master Informatique")
        self.assertTrue(outcome.ok, outcome.error)
        template = json.loads(fake.calls[0][0][0]["content"])
        self.assertIsInstance(template, list)
        self.assertEqual(sorted(template[0]),
                         ["degree", "end_year", "institution", "start_year"])


class AnswerReaderTests(unittest.TestCase):
    """``extract_json`` tolerance: the first complete JSON value wins."""

    def test_plain_object(self) -> None:
        payload, error = extract_json('{"a": 1}')
        self.assertIsNone(error)
        self.assertEqual(payload, {"a": 1})

    def test_fenced_object(self) -> None:
        payload, _ = extract_json('here:\n```json\n{"a": 1}\n```\nthanks')
        self.assertEqual(payload, {"a": 1})

    def test_trailing_comma_is_repaired(self) -> None:
        payload, _ = extract_json('{"a": [1, 2,],}')
        self.assertEqual(payload, {"a": [1, 2]})

    def test_second_appended_object_is_ignored(self) -> None:
        payload, error = extract_json(
            '{"title": "A"}\n{"title": "B"}'
        )
        self.assertIsNone(error)
        self.assertEqual(payload, {"title": "A"})

    def test_bare_array_is_accepted(self) -> None:
        payload, error = extract_json('[{"degree": "Master"}]')
        self.assertIsNone(error)
        self.assertEqual(payload, [{"degree": "Master"}])

    def test_prose_only_reports_an_error(self) -> None:
        payload, error = extract_json("I cannot help with that.")
        self.assertIsNone(payload)
        self.assertTrue(error)


class HybridParserIntegrationTests(DatabaseTestCase):
    def test_noncritical_flags_do_not_force_needs_review_status(self) -> None:
        path = self.settings.inbox_dir / "cv.pdf"
        path.write_bytes(make_pdf(CRITICAL_ONLY_TEXT))

        with self.session() as session:
            repository = bind_repository(self.settings, session)
            pipeline = DocumentPipeline(
                settings=self.settings,
                session=session,
                repository=repository,
                parser=HybridParser(llm=FakeSectionLLM()),
            )
            outcome = pipeline.process_file(path)

        self.assertEqual(outcome.document.status, "parsed")
        self.assertTrue(Path(outcome.document.source_path).exists())

        with self.session() as session:
            document = session.get(Document, outcome.document.id)
            parse = session.scalar(
                select(Parse).where(Parse.document_id == outcome.document.id)
            )
            self.assertIsNotNone(document)
            self.assertIsNotNone(parse)
            self.assertEqual(parse.parser_name, "hybrid")
            # The model tag is stored with the parse (meta is JSONB).
            self.assertEqual(parse.meta["llm_model"], FakeSectionLLM.model)
            self.assertEqual(parse.cv["identity"]["email"], "sara.fassi@example.fr")
            self.assertEqual(parse.cv["identity"]["full_name"], "Sara Fassi")
            self.assertEqual(len(parse.cv["experiences"]), 1)
            self.assertEqual(
                parse.cv["experiences"][0]["bullets"],
                ["Rédaction de la documentation technique"],
            )
            self.assertEqual(parse.cv["projects"], [])
            # Non-critical flags are kept in meta without changing status.
            self.assertIn("skills", parse.meta["needs_review"])
            self.assertIn("identity.country", parse.meta["needs_review"])
            self.assertEqual(document.status, "parsed")


if __name__ == "__main__":
    unittest.main()
