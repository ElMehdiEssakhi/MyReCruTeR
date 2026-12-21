"""Deterministic normalisation: dates, metrics, dictionary rules and chunks."""

from __future__ import annotations

import unittest
import uuid
from datetime import date

from sqlalchemy import func, select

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
from app.services import normalize as rules
from app.services.normalize import NORMALIZER_VERSION, normalize_parse
from tests.base import DatabaseTestCase

RUN_DATE = date(2026, 12, 13)

CV = {
    "identity": {
        "full_name": "Sara Fassi",
        "email": "Sara.Fassi@Example.FR",
        "emails": [],
        "phone_raw": "+212 6 12 34 56 78",
        "phone_e164": None,
        "city": "Casablanca",
        "country": "Maroc",
        "links": [
            {"kind": "linkedin", "url": "linkedin.com/in/sara"},
            {"kind": "github", "url": "https://github.com/sara"},
        ],
    },
    "summary": "Ingénieure backend. Disponible à partir de mars 2027.",
    "experiences": [
        {
            "title": "Stage - Ingénierie IA",
            "company": "Web4Jobs SARL",
            "type": "stage",
            "start": "Août",
            "end": "Septembre 2026",
            "is_current": False,
            "bullets": [
                "Conçu une plateforme adaptative de recommandation en Python."
            ],
        },
        {
            "title": "Data Engineer",
            "company": "Acme",
            "type": "cdi",
            "start": "Janvier 2024",
            "end": "Present",
            "is_current": True,
            "bullets": [
                "Construit des pipelines ETL avec Airflow et PostgreSQL."
            ],
        },
    ],
    "education": [
        {
            "degree": "Diplôme d'Ingénieur d'État",
            "field": "Intelligence Artificielle",
            "institution": "EMSI",
            "start_year": "2025",
            "end_year": "2027",
        }
    ],
    "skills": ["postgres", "Python", "Langages", "Brainfuck", "Docker"],
    "languages": [
        {"name": "Français", "level": "courant"},
        {"name": "Anglais", "level": "intermédiaire"},
    ],
}


def seed_parse(
    session,
    cv: dict,
    settings,
    *,
    field: str | None = None,
    field_score: float | None = None,
) -> Parse:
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
        text="",
        method="pymupdf_text_layer",
        warnings=[],
        char_count=0,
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
    normalize_parse(
        session,
        parse_id=parse.id,
        document_id=document.id,
        cv=cv,
        settings=settings,
        run_date=RUN_DATE,
        field=field,
        field_score=field_score,
    )
    return parse


class DateRuleTests(unittest.TestCase):
    def test_shared_year_range(self) -> None:
        dates = rules.resolve_experience_dates(
            "Août", "Septembre 2026", run_date=RUN_DATE
        )
        self.assertEqual(dates.start, date(2026, 8, 1))
        self.assertEqual(dates.end, date(2026, 9, 1))
        self.assertEqual(dates.precision, "month")
        self.assertEqual(rules.experience_months(dates), 2)

    def test_single_field_range_is_split(self) -> None:
        dates = rules.resolve_experience_dates(
            "Avril - Juin 2025", "", run_date=RUN_DATE
        )
        self.assertEqual(dates.start, date(2025, 4, 1))
        self.assertEqual(dates.end, date(2025, 6, 1))
        self.assertEqual(rules.experience_months(dates), 3)

    def test_months_are_inclusive(self) -> None:
        dates = rules.resolve_experience_dates(
            "Avril", "Juin 2025", run_date=RUN_DATE
        )
        self.assertEqual(rules.experience_months(dates), 3)

    def test_year_only_is_six_months_per_year(self) -> None:
        alone = rules.resolve_experience_dates("2021", "", run_date=RUN_DATE)
        self.assertEqual(alone.precision, "year")
        self.assertEqual(rules.experience_months(alone), 6)

        span = rules.resolve_experience_dates("2019", "2021", run_date=RUN_DATE)
        self.assertEqual(span.precision, "year")
        self.assertEqual(rules.experience_months(span), 18)
        self.assertTrue(span.year_only_rule_used)

    def test_current_marker_uses_run_date(self) -> None:
        dates = rules.resolve_experience_dates(
            "Janvier 2020", "Présent", run_date=RUN_DATE
        )
        self.assertTrue(dates.is_current)
        self.assertEqual(dates.end, date(2026, 12, 1))
        self.assertEqual(rules.experience_months(dates), 84)

    def test_unparseable_date_is_never_guessed(self) -> None:
        dates = rules.resolve_experience_dates("Été", "", run_date=RUN_DATE)
        self.assertIsNone(dates.start)
        self.assertIsNone(dates.end)
        self.assertEqual(dates.precision, "unknown")
        self.assertEqual(rules.experience_months(dates), 0)

    def test_merge_overlapping_intervals(self) -> None:
        merged = rules.merge_intervals([(0, 1), (1, 3), (10, 12)])
        self.assertEqual(merged, [(0, 3), (10, 12)])
        self.assertEqual(rules.merged_months([(0, 1), (1, 3), (10, 12)]), 7)

    def test_gaps_use_a_strict_threshold(self) -> None:
        intervals = [
            (rules.month_index(date(2024, 1, 1)), rules.month_index(date(2024, 4, 1))),
            (rules.month_index(date(2024, 8, 1)), rules.month_index(date(2024, 9, 1))),
        ]
        self.assertEqual(rules.compute_gaps(intervals, 3), [])
        gaps = rules.compute_gaps(intervals, 2)
        self.assertEqual(
            gaps, [{"start": "2024-05", "end": "2024-07", "months": 3}]
        )


class IdentityRuleTests(unittest.TestCase):
    def test_phone_uses_default_region_and_prefix_wins(self) -> None:
        self.assertEqual(
            rules.normalize_phone("06 12 34 56 78", None, "MA"),
            ("+212612345678", "MA"),
        )
        self.assertEqual(
            rules.normalize_phone("+33 6 12 34 56 78", None, "MA"),
            ("+33612345678", "FR"),
        )
        self.assertEqual(rules.normalize_phone("123", None, "MA"), (None, None))

    def test_country_explicit_and_inferred(self) -> None:
        self.assertEqual(rules.country_to_iso("Maroc"), "MA")
        self.assertEqual(rules.country_to_iso("MA"), "MA")
        self.assertIsNone(rules.country_to_iso(""))
        self.assertEqual(rules.city_to_country("casablanca"), "MA")
        self.assertEqual(rules.city_to_country("paris"), "FR")

    def test_languages_map_to_iso_and_cefr(self) -> None:
        self.assertEqual(rules.language_iso("Français"), "fr")
        self.assertEqual(rules.language_iso("English"), "en")
        self.assertEqual(rules.cefr_level("courant"), "C1")
        self.assertEqual(rules.cefr_level("natif"), "C2")
        self.assertEqual(rules.cefr_level("intermédiaire"), "B1")
        self.assertEqual(rules.cefr_level("notions"), "A2")
        self.assertEqual(rules.cefr_level("B2"), "B2")
        self.assertIsNone(rules.cefr_level(""))

    def test_skills_headings_and_company_suffixes(self) -> None:
        self.assertTrue(rules.is_skill_heading("Langages"))
        self.assertTrue(rules.is_skill_heading("Langages & Frameworks"))
        self.assertTrue(
            rules.is_skill_heading("Frameworks & Bibliothèques & Outils")
        )
        self.assertFalse(rules.is_skill_heading("Docker"))
        self.assertFalse(rules.is_skill_heading("HTML/CSS"))
        self.assertEqual(rules.normalize_company("Acme SARL"), "acme")
        self.assertEqual(
            rules.normalize_company("Société Générale SA"), "societe generale"
        )

    def test_degree_levels_use_priority(self) -> None:
        from types import SimpleNamespace

        rows = [
            SimpleNamespace(alias="doctorat", degree_level="phd"),
            SimpleNamespace(alias="diplome d ingenieur", degree_level="bac+5"),
            SimpleNamespace(alias="master", degree_level="bac+5"),
            SimpleNamespace(alias="licence", degree_level="bac+3"),
            SimpleNamespace(alias="dut", degree_level="bac+2"),
            SimpleNamespace(alias="baccalaureat", degree_level="bac"),
        ]
        self.assertEqual(
            rules.degree_level_for("Diplôme d'Ingénieur d'État", rows), "bac+5"
        )
        self.assertEqual(rules.degree_level_for("Master 2 Data", rows), "bac+5")
        self.assertEqual(rules.degree_level_for("Licence Informatique", rows), "bac+3")
        self.assertEqual(rules.degree_level_for("DUT Informatique", rows), "bac+2")
        self.assertEqual(rules.degree_level_for("Doctorat", rows), "phd")
        self.assertEqual(rules.degree_level_for("Formation interne", rows), "unknown")

    def test_availability_patterns(self) -> None:
        self.assertEqual(
            rules.availability_date(
                "Disponible à partir de mars 2027", RUN_DATE
            ),
            date(2027, 3, 1),
        )
        self.assertEqual(
            rules.availability_date("Disponible immédiatement", RUN_DATE),
            date(2026, 12, 1),
        )
        self.assertIsNone(rules.availability_date("Aucune mention", RUN_DATE))


class NormalizeParseTests(DatabaseTestCase):
    def test_stores_classification_fields(self) -> None:
        with self.session() as session:
            parse = seed_parse(
                session, CV, self.settings, field="tech", field_score=0.75
            )
            session.commit()
            profile = session.scalar(
                select(Profile).where(Profile.parse_id == parse.id)
            )
            self.assertEqual((profile.field, profile.field_score), ("tech", 0.75))

    def test_writes_all_derived_rows(self) -> None:
        with self.session() as session:
            parse = seed_parse(session, CV, self.settings)
            session.commit()

            profile = session.scalar(
                select(Profile).where(Profile.parse_id == parse.id)
            )
            self.assertIsNotNone(profile)
            self.assertEqual(profile.email, "sara.fassi@example.fr")
            self.assertEqual(profile.phone_e164, "+212612345678")
            self.assertEqual(profile.country_iso, "MA")
            self.assertFalse(profile.country_inferred)
            self.assertEqual(profile.city_norm, "casablanca")
            self.assertEqual(profile.linkedin_url, "https://linkedin.com/in/sara")
            self.assertEqual(profile.github_url, "https://github.com/sara")
            self.assertEqual(profile.availability_date, date(2027, 3, 1))
            self.assertTrue(profile.is_currently_employed)
            self.assertEqual(profile.last_end_date, date(2026, 12, 1))
            self.assertEqual(profile.exp_months_internship, 2)
            self.assertEqual(profile.exp_months_fulltime, 36)
            self.assertEqual(profile.exp_months_total, 36)
            self.assertEqual(profile.gaps, [])
            self.assertEqual(profile.gap_months_max, 0)
            self.assertEqual(profile.quality["dates_parsed_ratio"], 1.0)
            self.assertFalse(profile.quality["education_missing"])
            self.assertFalse(profile.quality["year_only_rule_used"])
            self.assertEqual(profile.normalizer_version, NORMALIZER_VERSION)

            experiences = session.scalars(
                select(ProfileExperience)
                .where(ProfileExperience.parse_id == parse.id)
                .order_by(ProfileExperience.position)
            ).all()
            self.assertEqual(len(experiences), 2)
            self.assertEqual(experiences[0].kind, "internship")
            self.assertEqual(experiences[0].kind_rule, "title:stage")
            self.assertEqual(experiences[0].months, 2)
            self.assertEqual(experiences[0].company_norm, "web4jobs")
            self.assertEqual(experiences[1].kind, "fulltime")
            self.assertEqual(experiences[1].kind_rule, "type:cdi")
            self.assertTrue(experiences[1].is_current)

            education = session.scalars(
                select(ProfileEducation).where(ProfileEducation.parse_id == parse.id)
            ).all()
            self.assertEqual(len(education), 1)
            self.assertEqual(education[0].degree_level, "bac+5")
            self.assertEqual(education[0].institution_norm, "emsi")
            self.assertEqual(education[0].start_year, 2025)
            self.assertEqual(education[0].end_year, 2027)

            skill_ids = session.scalars(
                select(ProfileSkill.skill_id).where(
                    ProfileSkill.parse_id == parse.id
                )
            ).all()
            self.assertEqual(len(skill_ids), 3)  # PostgreSQL, Python, Docker
            reviewed = session.scalars(
                select(SkillReview.raw).where(SkillReview.parse_id == parse.id)
            ).all()
            self.assertEqual(reviewed, ["Brainfuck"])

            languages = session.scalars(
                select(ProfileLanguage)
                .where(ProfileLanguage.parse_id == parse.id)
                .order_by(ProfileLanguage.position)
            ).all()
            self.assertEqual(
                [(row.lang_iso, row.cefr) for row in languages],
                [("fr", "C1"), ("en", "B1")],
            )

            chunks = session.scalars(
                select(Chunk).where(Chunk.parse_id == parse.id)
            ).all()
            kinds = sorted(chunk.kind for chunk in chunks)
            self.assertEqual(
                kinds,
                [
                    "bullet",
                    "bullet",
                    "education",
                    "experience",
                    "experience",
                    "skills",
                    "summary",
                ],
            )
            for chunk in chunks:
                self.assertIsNone(chunk.embedding)
                self.assertIsNone(chunk.model_name)
                self.assertIsNone(chunk.embedded_at)
                self.assertEqual(len(chunk.text_hash), 64)
                self.assertEqual(chunk.normalizer_version, NORMALIZER_VERSION)

    def test_chunks_do_not_contain_pii(self) -> None:
        cv = {
            "identity": {
                "full_name": "Sara Fassi",
                "email": "sara.fassi@example.fr",
                "phone_raw": "+212 6 12 34 56 78",
                "links": [{"kind": "linkedin", "url": "linkedin.com/in/sara"}],
            },
            "summary": (
                "Sara Fassi - sara.fassi@example.fr - +212 6 12 34 56 78 - "
                "linkedin.com/in/sara"
            ),
        }
        with self.session() as session:
            parse = seed_parse(session, cv, self.settings)
            session.commit()

            chunks = session.scalars(
                select(Chunk).where(Chunk.parse_id == parse.id)
            ).all()
            self.assertEqual([chunk.kind for chunk in chunks], ["summary"])
            text = chunks[0].text
            for secret in (
                "Sara Fassi",
                "sara.fassi@example.fr",
                "+212 6 12 34 56 78",
                "linkedin.com/in/sara",
            ):
                self.assertNotIn(secret, text)
            self.assertIn("[redacted]", text)

    def test_chunk_text_is_a_readable_section(self) -> None:
        with self.session() as session:
            parse = seed_parse(session, CV, self.settings)
            session.commit()

            chunks = {
                chunk.source_ref: chunk.text
                for chunk in session.scalars(
                    select(Chunk).where(Chunk.parse_id == parse.id)
                ).all()
            }
            self.assertEqual(
                chunks["summary"],
                "Ingénieure backend. Disponible à partir de mars 2027.",
            )
            self.assertEqual(
                chunks["experience:0"],
                "Stage - Ingénierie IA — Web4Jobs SARL (2026-08–2026-09)\n"
                "Conçu une plateforme adaptative de recommandation en Python.",
            )
            self.assertEqual(
                chunks["experience:1"],
                "Data Engineer — Acme (2024-01–présent)\n"
                "Construit des pipelines ETL avec Airflow et PostgreSQL.",
            )
            # One bullet chunk per bullet: the unit semantic matching scores.
            self.assertEqual(
                chunks["experience:0:bullet:0"],
                "Conçu une plateforme adaptative de recommandation en Python.",
            )
            self.assertEqual(
                chunks["experience:1:bullet:0"],
                "Construit des pipelines ETL avec Airflow et PostgreSQL.",
            )
            self.assertEqual(
                chunks["education"],
                "bac+5: Diplôme d'Ingénieur d'État, EMSI (2025-2027)",
            )
            self.assertEqual(
                sorted(chunks["skills"].split(", ")),
                ["Docker", "PostgreSQL", "Python"],
            )

    def test_short_bullets_are_skipped_and_long_ones_are_redacted(self) -> None:
        cv = {
            "identity": {
                "full_name": "Sara Fassi",
                "email": "sara.fassi@example.fr",
            },
            "experiences": [
                {
                    "title": "Data Engineer",
                    "company": "Acme",
                    "type": "cdi",
                    "start": "Janvier 2024",
                    "end": "Present",
                    "is_current": True,
                    "bullets": [
                        "ETL.",
                        "Appelé sara.fassi@example.fr pour valider les livraisons.",
                    ],
                }
            ],
        }
        with self.session() as session:
            parse = seed_parse(session, cv, self.settings)
            session.commit()

            bullets = session.scalars(
                select(Chunk)
                .where(Chunk.parse_id == parse.id, Chunk.kind == "bullet")
                .order_by(Chunk.source_ref)
            ).all()
            # "ETL." is below the minimum: it would be pure noise as evidence.
            self.assertEqual(len(bullets), 1)
            self.assertEqual(bullets[0].source_ref, "experience:0:bullet:1")
            self.assertNotIn("sara.fassi@example.fr", bullets[0].text)
            self.assertIn("[redacted]", bullets[0].text)

    def test_normalize_is_idempotent(self) -> None:
        with self.session() as session:
            parse = seed_parse(session, CV, self.settings)
            session.commit()

            def counts() -> tuple[int, int, int, int, list[str]]:
                return (
                    session.scalar(
                        select(func.count()).select_from(Profile).where(
                            Profile.parse_id == parse.id
                        )
                    ),
                    session.scalar(
                        select(func.count()).select_from(ProfileExperience).where(
                            ProfileExperience.parse_id == parse.id
                        )
                    ),
                    session.scalar(
                        select(func.count()).select_from(Chunk).where(
                            Chunk.parse_id == parse.id
                        )
                    ),
                    session.scalar(
                        select(func.count()).select_from(ProfileSkill).where(
                            ProfileSkill.parse_id == parse.id
                        )
                    ),
                    sorted(
                        session.scalars(
                            select(Chunk.text_hash).where(Chunk.parse_id == parse.id)
                        ).all()
                    ),
                )

            first = counts()
            normalize_parse(
                session,
                parse_id=parse.id,
                document_id=parse.document_id,
                cv=CV,
                settings=self.settings,
                run_date=RUN_DATE,
            )
            session.commit()
            self.assertEqual(counts(), first)

    def test_gaps_are_suppressed_without_education(self) -> None:
        cv = {
            "identity": {
                "full_name": "Sara Fassi",
                "email": "sara@example.fr",
                "phone_raw": "+212 6 12 34 56 78",
            },
            "experiences": [
                {
                    "title": "Stage",
                    "company": "Acme",
                    "start": "Janvier 2024",
                    "end": "Mars 2024",
                },
                {
                    "title": "CDI",
                    "company": "Beta",
                    "start": "Août 2024",
                    "end": "Décembre 2024",
                },
            ],
        }
        with self.session() as session:
            parse = seed_parse(session, cv, self.settings)
            session.commit()
            profile = session.scalar(
                select(Profile).where(Profile.parse_id == parse.id)
            )
            self.assertTrue(profile.quality["education_missing"])
            self.assertIsNone(profile.gaps)
            self.assertIsNone(profile.gap_months_max)

    def test_year_only_dates_do_not_suppress_gaps(self) -> None:
        cv = {
            "identity": {"email": "sara@example.fr"},
            "experiences": [
                {
                    "title": "Stage",
                    "company": "Acme",
                    "start": "2021",
                    "end": "2021",
                },
                {
                    "title": "CDI",
                    "company": "Beta",
                    "start": "Août",
                    "end": "Décembre 2024",
                },
                {
                    "title": "Consultant",
                    "company": "Gamma",
                    "start": "2025",
                    "end": "2025",
                },
            ],
            "education": [
                {
                    "degree": "Licence",
                    "institution": "EMSI",
                    "start_year": "2020",
                    "end_year": "2023",
                }
            ],
        }
        with self.session() as session:
            parse = seed_parse(session, cv, self.settings)
            session.commit()
            profile = session.scalar(
                select(Profile).where(Profile.parse_id == parse.id)
            )
            self.assertFalse(profile.quality["education_missing"])
            self.assertTrue(profile.quality["year_only_rule_used"])
            # Year-only dates are coarse but usable: the early-2024 gap is real.
            self.assertEqual(len(profile.gaps), 1)
            self.assertEqual(profile.gaps[0]["months"], 7)

    def test_unknown_experience_date_suppresses_gaps(self) -> None:
        cv = {
            "identity": {"email": "sara@example.fr"},
            "experiences": [
                {
                    "title": "Stage",
                    "company": "Acme",
                    "start": "Janvier 2024",
                    "end": "Mars 2024",
                },
                {"title": "CDI", "company": "Beta", "start": "Été", "end": ""},
            ],
            "education": [
                {
                    "degree": "Licence",
                    "institution": "EMSI",
                    "start_year": "2020",
                    "end_year": "2023",
                }
            ],
        }
        with self.session() as session:
            parse = seed_parse(session, cv, self.settings)
            session.commit()
            profile = session.scalar(
                select(Profile).where(Profile.parse_id == parse.id)
            )
            self.assertEqual(profile.quality["dates_parsed_ratio"], 0.67)
            self.assertIsNone(profile.gaps)
            self.assertIsNone(profile.gap_months_max)


if __name__ == "__main__":
    unittest.main()
