"""Offer-to-candidate matching tests (PostgreSQL test DB).

Seeds one offer (direct rows, so the scorer is tested in isolation from
the parsers) plus five profiles exercising every scoring component:
perfect match, partial required + language/experience gaps, preferred-only,
no skills at all, and a matching-1.1 profile whose only required skill
evidence is in the CV text.
"""

from __future__ import annotations

import unittest
import uuid

from fastapi.testclient import TestClient
from sqlalchemy import select

from app.api.main import create_app
from app.models import (
    Document,
    Offer,
    OfferSkill,
    Parse,
    Profile,
    ProfileEducation,
    ProfileLanguage,
    ProfileSkill,
    Skill,
    SkillReview,
    TextExtraction,
)
from tests.base import DatabaseTestCase, test_session_factory

AUTH = {"X-API-Key": "test-api-key"}
VERSION = "matching-test"

REQUIRED = ["Python", "SQL", "PostgreSQL"]
PREFERRED = ["Docker", "Kafka"]
OTHER = ["Apache Airflow"]


def _skill_id(session, canonical: str) -> int:
    skill_id = session.scalar(select(Skill.id).where(Skill.canonical == canonical))
    if skill_id is None:
        raise AssertionError(f"seeded skill missing from dictionary: {canonical}")
    return skill_id


def seed_offer(session) -> Offer:
    offer = Offer(
        text_hash=uuid.uuid4().hex,
        title="Data Engineer",
        company="Example",
        contract="cdi",
        location="Casablanca",
        min_years=2,
        max_years=4,
        education_level_min="bac+3",
        education_level_max="bac+5",
        raw_text="seeded offer",
        offer={
            "languages": [
                {"language": "Français", "level": "B2", "requirement": "required"},
                {"language": "Anglais", "level": "B2", "requirement": "required"},
                {"language": "Espagnol", "level": "", "requirement": "excluded"},
            ],
            "unknown_skills": ["problem-solving"],
            "experience": {"min_years": 2, "max_years": 4},
        },
        meta={"needs_review": []},
        parser_name="test",
        parser_version="0.4",
        schema_version="1",
    )
    session.add(offer)
    session.flush()
    for kind, names in (("required", REQUIRED), ("preferred", PREFERRED), ("other", OTHER)):
        for name in names:
            session.add(
                OfferSkill(
                    offer_id=offer.id,
                    skill_id=_skill_id(session, name),
                    kind=kind,
                    parser_version="0.4",
                )
            )
    session.flush()
    return offer


def seed_profile(
    session,
    *,
    name: str,
    skills: list[str],
    languages: list[tuple[str, str | None]],
    exp_months: int,
    degree_level: str,
    cv_text: str = "",
    exp_months_fulltime: int = 0,
    review_skills: list[str] | None = None,
) -> uuid.UUID:
    document = Document(
        sha256=uuid.uuid4().hex,
        original_filename="cv.pdf",
        source_path="/tmp/cv.pdf",
        status="parsed",
    )
    session.add(document)
    session.flush()
    extraction = TextExtraction(
        document_id=document.id,
        extractor_name="pymupdf_router",
        extractor_version="0.1.0",
        text=cv_text,
        method="pymupdf_text_layer",
        warnings=[],
        char_count=len(cv_text),
    )
    session.add(extraction)
    session.flush()
    parse = Parse(
        document_id=document.id,
        extraction_id=extraction.id,
        parser_name="regex_basic",
        parser_version="0.1.0",
        schema_version="1",
        cv={},
        meta={},
    )
    session.add(parse)
    session.flush()
    session.add(
        Profile(
            parse_id=parse.id,
            document_id=document.id,
            full_name=name,
            exp_months_total=exp_months,
            exp_months_fulltime=exp_months_fulltime,
            normalizer_version=VERSION,
        )
    )
    for raw in review_skills or []:
        session.add(
            SkillReview(
                parse_id=parse.id,
                raw=raw,
                normalizer_version=VERSION,
            )
        )
    for skill in skills:
        session.add(
            ProfileSkill(
                parse_id=parse.id,
                skill_id=_skill_id(session, skill),
                normalizer_version=VERSION,
            )
        )
    for position, (iso, cefr) in enumerate(languages):
        session.add(
            ProfileLanguage(
                parse_id=parse.id,
                position=position,
                lang_iso=iso,
                cefr=cefr,
                level_raw="",
                normalizer_version=VERSION,
            )
        )
    session.add(
        ProfileEducation(
            parse_id=parse.id,
            position=0,
            degree_raw="",
            degree_level=degree_level,
            field="",
            institution_norm="",
            normalizer_version=VERSION,
        )
    )
    session.flush()
    return parse.id


class OfferMatchingTests(DatabaseTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.app = create_app(
            settings=self.settings, session_factory=test_session_factory
        )
        self.client = TestClient(self.app)
        with self.session() as session:
            self.offer = seed_offer(session)
            seed_profile(
                session,
                name="Perfect Match",
                skills=[*REQUIRED, *PREFERRED, *OTHER],
                languages=[("fr", "C1"), ("en", "B2")],
                exp_months=48,
                degree_level="bac+5",
            )
            seed_profile(
                session,
                name="Partial Match",
                skills=["Python", "SQL"],
                languages=[("fr", "B1")],
                exp_months=12,
                degree_level="bac+3",
            )
            seed_profile(
                session,
                name="Preferred Only",
                skills=[*PREFERRED],
                languages=[("en", "C1")],
                exp_months=60,
                degree_level="phd",
            )
            seed_profile(
                session,
                name="No Skills",
                skills=[],
                languages=[("fr", "C2"), ("en", "B2")],
                exp_months=36,
                degree_level="bac+5",
            )
            # Matching 1.1 profile: Python only in CV text (no profile
            # link), 36 total months but only 12 full-time, bac+2 against
            # a bac+3 minimum, and a raw uncanonicalised skill that hints
            # at the unscored unknown "problem-solving".
            # Score: required via text 1/3*60=20 + preferred 0 + languages
            # 15 + experience 0.5*5=2.5 + education 0.5*5=2.5 = 40.0.
            seed_profile(
                session,
                name="Text Evidence",
                skills=[],
                languages=[("fr", "C2"), ("en", "B2")],
                exp_months=36,
                exp_months_fulltime=12,
                degree_level="bac+2",
                cv_text="Built data pipelines in Python and Spark daily.",
                review_skills=["Strong problem-solving skills"],
            )
            session.commit()

    def tearDown(self) -> None:
        self.client.close()
        super().tearDown()

    def _matches(self, query: str = "") -> dict:
        response = self.client.get(
            f"/offers/{self.offer.id}/matches{query}", headers=AUTH
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_ranking_and_scores(self) -> None:
        payload = self._matches()
        self.assertEqual(payload["scoring_version"], "matching-1.1")
        self.assertFalse(payload["offer_needs_review"])
        self.assertEqual(payload["profiles_scored"], 5)
        self.assertEqual(payload["total"], 5)
        self.assertIsNone(payload["min_score"])
        self.assertEqual(payload["unscored_unknown_skills"], ["problem-solving"])
        self.assertEqual(payload["required_skills"], sorted(REQUIRED))

        names = [match["full_name"] for match in payload["matches"]]
        self.assertEqual(
            names,
            [
                "Perfect Match",
                "Partial Match",
                "Text Evidence",
                "Preferred Only",
                "No Skills",
            ],
        )
        scores = {match["full_name"]: match["score"] for match in payload["matches"]}
        self.assertEqual(scores["Perfect Match"], 100.0)
        # Partial: 2/3 required (40) + 0 preferred + languages 0.25*15=3.75
        # + experience 0.5*5=2.5 + education 5 = 51.25.
        self.assertAlmostEqual(scores["Partial Match"], 51.25, delta=0.1)
        self.assertAlmostEqual(scores["Text Evidence"], 40.0, delta=0.1)
        self.assertAlmostEqual(scores["Preferred Only"], 32.5, delta=0.1)
        self.assertAlmostEqual(scores["No Skills"], 25.0, delta=0.1)

    def test_breakdown_explains_the_score(self) -> None:
        payload = self._matches()
        perfect, partial = payload["matches"][0], payload["matches"][1]

        breakdown = perfect["breakdown"]
        self.assertEqual(breakdown["required_missing"], [])
        self.assertEqual(breakdown["preferred_missing"], [])
        self.assertEqual(breakdown["other_matched"], ["Apache Airflow"])
        languages = {item["language"]: item for item in breakdown["languages"]}
        self.assertTrue(languages["Français"]["met"])
        self.assertEqual(languages["Français"]["credit"], 1.0)
        self.assertTrue(languages["Anglais"]["met"])
        # Excluded languages are informational, never scored.
        self.assertEqual(languages["Espagnol"]["requirement"], "excluded")
        self.assertIsNone(languages["Espagnol"]["credit"])
        self.assertTrue(breakdown["experience"]["met"])
        self.assertTrue(breakdown["education"]["met"])

        breakdown = partial["breakdown"]
        self.assertEqual(breakdown["required_missing"], ["PostgreSQL"])
        self.assertEqual(breakdown["required_matched_via_text"], [])
        self.assertEqual(breakdown["experience"]["basis"], "total")
        self.assertEqual(breakdown["education"]["credit"], 1.0)
        languages = {item["language"]: item for item in breakdown["languages"]}
        # B1 against a B2 requirement earns half credit but is not "met".
        self.assertEqual(languages["Français"]["credit"], 0.5)
        self.assertFalse(languages["Français"]["met"])
        self.assertFalse(languages["Anglais"]["candidate_present"])
        self.assertEqual(languages["Anglais"]["credit"], 0.0)
        self.assertFalse(breakdown["experience"]["met"])
        self.assertTrue(breakdown["education"]["met"])

    def test_text_evidence_fulltime_and_partial_education(self) -> None:
        payload = self._matches()
        text_match = next(
            match for match in payload["matches"] if match["full_name"] == "Text Evidence"
        )
        breakdown = text_match["breakdown"]
        # Python is only in the CV text: counted, but labelled as such.
        self.assertEqual(breakdown["required_matched"], [])
        self.assertEqual(breakdown["required_matched_via_text"], ["Python"])
        self.assertEqual(breakdown["required_missing"], ["PostgreSQL", "SQL"])
        # 36 total months but only 12 full-time: basis is fulltime, 1.0y.
        self.assertEqual(breakdown["experience"]["basis"], "fulltime")
        self.assertEqual(breakdown["experience"]["candidate_years"], 1.0)
        self.assertFalse(breakdown["experience"]["met"])
        # bac+2 against a bac+3 minimum: half credit, not met.
        self.assertEqual(breakdown["education"]["credit"], 0.5)
        self.assertFalse(breakdown["education"]["met"])
        # Unknown-skill hint is display-only evidence, never scored.
        self.assertEqual(
            breakdown["unknown_hints"],
            [
                {
                    "unknown": "problem-solving",
                    "candidate_raw": "Strong problem-solving skills",
                }
            ],
        )
        perfect = payload["matches"][0]
        self.assertEqual(perfect["breakdown"]["unknown_hints"], [])
        self.assertEqual(perfect["breakdown"]["required_matched_via_text"], [])

    def test_min_score_filter(self) -> None:
        payload = self._matches("?min_score=50")
        self.assertEqual(payload["min_score"], 50.0)
        self.assertEqual(payload["profiles_scored"], 5)
        self.assertEqual(payload["total"], 2)
        self.assertEqual(
            [match["full_name"] for match in payload["matches"]],
            ["Perfect Match", "Partial Match"],
        )

    def test_pagination(self) -> None:
        payload = self._matches("?limit=2&offset=2")
        self.assertEqual(payload["total"], 5)
        self.assertEqual(
            [match["full_name"] for match in payload["matches"]],
            ["Text Evidence", "Preferred Only"],
        )

    def test_unknown_offer_is_404(self) -> None:
        response = self.client.get(
            "/offers/00000000-0000-0000-0000-000000000000/matches", headers=AUTH
        )
        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
