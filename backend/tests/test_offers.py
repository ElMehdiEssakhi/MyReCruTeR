"""Offer parser unit tests and offer API tests (PostgreSQL test DB)."""

from __future__ import annotations

import json
import unittest
import uuid
from types import SimpleNamespace

from fastapi.testclient import TestClient
from sqlalchemy import select

from app.api.main import create_app
from app.models import OfferSkill, Skill
from app.parsers._offer_norm import SkillDictionary
from app.parsers._hybrid.ollama import OllamaError
from app.parsers.offer_hybrid import OfferHybridParser
from app.parsers.offer_parser import DeterministicOfferParser
from tests.base import DatabaseTestCase, test_session_factory

AUTH = {"X-API-Key": "test-api-key"}

AD_TEXT = """Développeur Backend Python (H/F)
Casablanca - CDI
Nous recherchons un développeur backend avec 3 ans d'expérience.
Profil recherché :
- Python (obligatoire)
- SQL
- Docker un plus
Formation : Bac+5 en informatique.
"""


ATLAS_AD = """Data Analyst Senior - Business Intelligence (H/F)

Atlas Data Solutions
Casablanca, Maroc - Hybride (2 jours de télétravail par semaine)
Contrat : CDI
Rémunération : 12 000 - 16 000 MAD brut par mois selon profil

À propos de nous
Atlas Data Solutions est une scale-up marocaine qui aide les entreprises à piloter leur activité grâce à la donnée. Nous accompagnons des clients dans la banque, la distribution et les télécoms.

Missions
- Concevoir et maintenir des tableaux de bord de pilotage pour nos clients
- Écrire des requêtes SQL complexes pour analyser de gros volumes de données
- Automatiser les rapports récurrents avec Python
- Travailler avec les équipes métier pour traduire leurs besoins en indicateurs
- Mettre en place des contrôles de qualité sur les données
- Former les utilisateurs à l'utilisation des tableaux de bord

Profil recherché
- Formation Bac+5 (Master ou diplôme d'ingénieur) en informatique, statistiques ou data science
- 3 à 5 ans d'expérience sur un poste similaire
- Pas besoin d'avoir 10 ans d'expérience : nous valorisons surtout la curiosité et la rigueur
- Français courant, anglais professionnel (niveau B2 minimum)
- Aucune expérience en management d'équipe n'est requise

Compétences requises
- SQL (PostgreSQL de préférence)
- Python (pandas)
- Power BI ou Looker
- Excel avancé

Compétences appréciées
- Airflow serait un plus
- Connaissance de dbt
- Tableau est apprécié
- Une première expérience avec Dataiku est un atout

Ce que nous offrons
- Mutuelle, prime annuelle et budget formation
- Un environnement technique moderne et une équipe de 12 personnes

Pour postuler
Envoyez votre CV à [EMAIL] ou appelez le [PHONE]."""


class OfferParserUnitTests(unittest.TestCase):
    """The deterministic parser alone, with in-memory dictionaries."""

    def test_parse_offer_dict(self) -> None:
        dictionary = SkillDictionary(
            [
                {"canonical": "Python", "aliases": ["python"]},
                {"canonical": "SQL", "aliases": ["sql"]},
                {"canonical": "Docker", "aliases": ["docker"]},
            ]
        )
        result = DeterministicOfferParser().parse(
            AD_TEXT,
            dictionary=dictionary,
            degree_rows=(("bac+5", "bac+5", 10),),
        )
        offer = result["offer"]

        self.assertEqual(offer["contract"], "cdi")
        self.assertEqual(offer["experience"]["min_years"], 3)
        self.assertEqual(offer["education_level"]["min"], "bac+5")
        self.assertIn("Python", offer["required_skills"])
        self.assertIn("SQL", offer["required_skills"])
        self.assertIn("Docker", offer["preferred_skills"])
        self.assertEqual(result["meta"]["parser_name"], "offer_regex")
        self.assertEqual(result["meta"]["needs_review"], ["company", "salary"])
    def test_needs_review_flags_missing_company_location_salary(self) -> None:
        dictionary = SkillDictionary(
            [{"canonical": "Python", "aliases": ["python"]}]
        )
        result = DeterministicOfferParser().parse(
            "Développeur Python\nProfil recherché :\n- Python\n",
            dictionary=dictionary,
            degree_rows=(),
        )
        needs_review = result["meta"]["needs_review"]
        self.assertIn("company", needs_review)
        self.assertIn("location", needs_review)
        self.assertIn("salary", needs_review)


class OfferApiTests(DatabaseTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.app = create_app(
            settings=self.settings, session_factory=test_session_factory
        )
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.client.close()
        super().tearDown()

    def test_create_list_and_get_offer(self) -> None:
        created = self.client.post("/offers", headers=AUTH, json={"text": AD_TEXT})
        self.assertEqual(created.status_code, 201, created.text)
        payload = created.json()

        self.assertFalse(payload["duplicate"])
        self.assertEqual(payload["contract"], "cdi")
        self.assertEqual(payload["min_years"], 3)
        self.assertEqual(payload["education_level_min"], "bac+5")

        offer = payload["offer"]
        self.assertTrue(offer["title"].startswith("Développeur Backend Python"))
        self.assertIn("Python", offer["required_skills"])
        self.assertIn("SQL", offer["required_skills"])
        self.assertIn("Docker", offer["preferred_skills"])
        self.assertEqual(payload["meta"]["parser_name"], "offer_regex")
        self.assertEqual(payload["meta"]["needs_review"], ["company", "salary"])

        # Canonical skill links landed in offer_skills.
        with self.session() as session:
            links = (
                session.execute(
                    select(OfferSkill).where(
                        OfferSkill.offer_id == uuid.UUID(payload["id"])
                    )
                )
                .scalars()
                .all()
            )
        kinds = sorted(link.kind for link in links)
        self.assertEqual(kinds, ["preferred", "required", "required"])

        listing = self.client.get("/offers", headers=AUTH)
        self.assertEqual(listing.status_code, 200)
        self.assertEqual(listing.json()["total"], 1)
        self.assertEqual(listing.json()["items"][0]["id"], payload["id"])

        fetched = self.client.get(f"/offers/{payload['id']}", headers=AUTH)
        self.assertEqual(fetched.status_code, 200)
        self.assertEqual(fetched.json()["offer"]["title"], offer["title"])

    def test_create_offer_duplicate_returns_existing_row(self) -> None:
        first = self.client.post("/offers", headers=AUTH, json={"text": AD_TEXT})
        second = self.client.post("/offers", headers=AUTH, json={"text": AD_TEXT})
        self.assertEqual(first.status_code, 201)
        self.assertEqual(second.status_code, 201)
        self.assertFalse(first.json()["duplicate"])
        self.assertTrue(second.json()["duplicate"])
        self.assertEqual(first.json()["id"], second.json()["id"])

        listing = self.client.get("/offers", headers=AUTH)
        self.assertEqual(listing.json()["total"], 1)

    def test_offer_routes_require_auth_and_validate_input(self) -> None:
        self.assertEqual(
            self.client.post("/offers", json={"text": AD_TEXT}).status_code, 401
        )
        self.assertEqual(self.client.get("/offers").status_code, 401)
        self.assertEqual(
            self.client.post("/offers", headers=AUTH, json={"text": "   "}).status_code,
            400,
        )
        self.assertEqual(
            self.client.post("/offers", headers=AUTH, json={}).status_code, 422
        )

    def test_get_missing_offer_is_404(self) -> None:
        response = self.client.get(
            "/offers/00000000-0000-0000-0000-000000000000", headers=AUTH
        )
        self.assertEqual(response.status_code, 404)

    def test_create_offer_with_hybrid_parser_from_fake_client(self) -> None:
        from app.services.offers import create_offer as create_offer_record

        fake = FakeChatClient(
            [
                {
                    "content": _llm_payload(
                        contract={"value": "CDI", "quote": "Casablanca - CDI"}
                    )
                }
            ]
        )
        parser = OfferHybridParser(client=fake, model="fake")
        with self.session() as session:
            outcome = create_offer_record(session, AD_TEXT, parser=parser)
            self.assertFalse(outcome.duplicate)
            self.assertEqual(outcome.offer.parser_name, "offer_hybrid")
            self.assertEqual(
                outcome.offer.meta["source_by_field"]["contract"], "both"
            )

    def test_real_atlas_ad_regression(self) -> None:
        response = self.client.post("/offers", headers=AUTH, json={"text": ATLAS_AD})
        self.assertEqual(response.status_code, 201, response.text)
        payload = response.json()
        offer = payload["offer"]
        self.assertEqual(offer["title"], "Data Analyst Senior - Business Intelligence")
        self.assertEqual(offer["company"], "Atlas Data Solutions")
        self.assertTrue(offer["location"].startswith("Casablanca"))
        self.assertEqual(offer["contract"], "cdi")
        self.assertIn("12 000", offer["salary"])
        self.assertIn("MAD", offer["salary"])
        self.assertEqual(offer["experience"], {"min_years": 3, "max_years": 5})
        self.assertEqual(offer["education_level"]["min"], "bac+5")
        for skill in ("SQL", "Python", "Power BI", "Excel"):
            self.assertIn(skill, offer["required_skills"])
        self.assertNotIn("SQL", offer["preferred_skills"])
        self.assertIn("PostgreSQL", offer["preferred_skills"])
        for skill in ("Apache Airflow", "dbt", "Tableau", "Dataiku"):
            self.assertIn(skill, offer["preferred_skills"])
        self.assertIn("Looker", offer["required_skills"])
        junk = {"statistiques", "data", "aucune", "requise", "preference", "avance"}
        self.assertTrue(junk.isdisjoint(offer["unknown_skills"]), offer["unknown_skills"])
        self.assertEqual(len(offer["responsibilities"]), 6)
        self.assertEqual(payload["meta"]["needs_review"], [])
        with self.session() as session:
            linked = {
                row.canonical
                for row in session.execute(
                    select(Skill)
                    .join(OfferSkill, OfferSkill.skill_id == Skill.id)
                    .where(OfferSkill.offer_id == uuid.UUID(payload["id"]))
                ).scalars().all()
            }
        self.assertTrue({"dbt", "Looker", "Dataiku"} <= linked)


class FakeChatClient:
    """Queued Ollama responses; exceptions are raised in order."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.num_predict = 2048

    def chat(self, messages, **kwargs):
        self.calls += 1
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(
            content=item.get("content", ""),
            done_reason=item.get("done_reason", "stop"),
        )


def _llm_payload(**overrides):
    payload = {
        "title": "",
        "company": "",
        "location": "",
        "remote": "",
        "seniority": "",
        "contract": {"value": "", "quote": ""},
        "salary": {"value": "", "quote": ""},
        "experience": {"min_years": None, "max_years": None},
        "education_level": "",
        "required_skills": [],
        "preferred_skills": [],
    }
    payload.update(overrides)
    return json.dumps(payload, ensure_ascii=False)


def _hybrid_dictionary():
    return SkillDictionary(
        [
            {"canonical": "Python", "aliases": ["python"]},
            {"canonical": "SQL", "aliases": ["sql"]},
            {"canonical": "PostgreSQL", "aliases": ["postgres"]},
            {"canonical": "Docker", "aliases": ["docker"]},
        ]
    )


HYBRID_DEGREE_ROWS = (("bac+5", "bac+5", 10),)


class HybridOfferParserUnitTests(unittest.TestCase):
    """offer_hybrid merge behaviour against a fake LLM client."""

    def test_agreement_and_llm_only_skill_canonicalised(self) -> None:
        text = (
            "Développeur Backend Python (H/F)\n"
            "Casablanca - CDI\n"
            "Ce que nous offrons :\n"
            "- Stack : Postgres, Docker\n"
            "Profil recherché :\n"
            "- Python (obligatoire)\n"
            "- SQL\n"
            "- Docker un plus\n"
            "Formation : Bac+5 en informatique.\n"
        )
        fake = FakeChatClient(
            [
                {
                    "content": _llm_payload(
                        title="Développeur Backend Python",
                        location="Casablanca",
                        contract={"value": "CDI", "quote": "Casablanca - CDI"},
                        education_level="Bac+5",
                        required_skills=[
                            {"raw": "Python", "quote": "Python (obligatoire)"},
                            {"raw": "Postgres", "quote": "Postgres"},
                        ],
                        preferred_skills=[
                            {"raw": "Docker", "quote": "Docker un plus"}
                        ],
                    )
                }
            ]
        )
        parser = OfferHybridParser(client=fake, model="fake")
        result = parser.parse(
            text, dictionary=_hybrid_dictionary(), degree_rows=HYBRID_DEGREE_ROWS
        )
        offer, meta = result["offer"], result["meta"]

        self.assertEqual(meta["parser_name"], "offer_hybrid")
        self.assertEqual(offer["contract"], "CDI")
        self.assertEqual(meta["source_by_field"]["contract"], "both")
        for skill in ("Python", "SQL", "PostgreSQL"):
            self.assertIn(skill, offer["required_skills"])
        self.assertIn("Docker", offer["preferred_skills"])
        self.assertEqual(meta["source_by_field"]["skills.required"], "both")
        # Only the regex-detected gaps remain flagged; no LLM disagreement.
        self.assertEqual(meta["needs_review"], ["company", "salary"])

    def test_contract_disagreement_keeps_regex_and_flags(self) -> None:
        text = (
            "Développeur Python\n"
            "Contrat : CDD 12 mois (CDI possible)\n"
            "Profil recherché :\n"
            "- Python\n"
        )
        fake = FakeChatClient(
            [
                {
                    "content": _llm_payload(
                        contract={"value": "CDD 12 mois", "quote": "CDD 12 mois"}
                    )
                }
            ]
        )
        parser = OfferHybridParser(client=fake, model="fake")
        result = parser.parse(
            text, dictionary=_hybrid_dictionary(), degree_rows=HYBRID_DEGREE_ROWS
        )

        # Regex checks CDI before CDD and therefore reads "cdi" silently;
        # the disagreement itself is the detector, so it must be flagged.
        self.assertEqual(result["offer"]["contract"], "cdi")
        self.assertIn("contract", result["meta"]["needs_review"])
        self.assertIn(
            "llm_disagreement:contract", result["meta"]["warnings"]
        )
        self.assertEqual(result["meta"]["source_by_field"]["contract"], "regex")

    def test_hallucinated_skill_fails_evidence_and_is_dropped(self) -> None:
        text = "Développeur Python\nProfil recherché :\n- Python\n"
        fake = FakeChatClient(
            [
                {
                    "content": _llm_payload(
                        required_skills=[
                            {
                                "raw": "Kubernetes",
                                "quote": "Kubernetes en production",
                            }
                        ]
                    )
                }
            ]
        )
        parser = OfferHybridParser(client=fake, model="fake")
        result = parser.parse(
            text, dictionary=_hybrid_dictionary(), degree_rows=HYBRID_DEGREE_ROWS
        )

        self.assertNotIn("Kubernetes", result["offer"]["required_skills"])
        self.assertNotIn("kubernetes", result["offer"]["unknown_skills"])
        self.assertIn(
            "llm_evidence_failed:skills.required_skills",
            result["meta"]["warnings"],
        )

    def test_llm_down_falls_back_to_regex(self) -> None:
        text = "Développeur Python\nProfil recherché :\n- Python\n"
        fake = FakeChatClient(
            [OllamaError("down"), OllamaError("down")]
        )
        parser = OfferHybridParser(client=fake, model="fake")
        result = parser.parse(
            text, dictionary=_hybrid_dictionary(), degree_rows=HYBRID_DEGREE_ROWS
        )

        self.assertEqual(fake.calls, 2)
        self.assertEqual(result["offer"]["title"], "Développeur Python")
        self.assertEqual(result["meta"]["parser_name"], "offer_hybrid")
        self.assertIn("llm", result["meta"]["needs_review"])
        self.assertIn("llm_unavailable", result["meta"]["warnings"])
        self.assertEqual(result["meta"]["source_by_field"]["title"], "regex")

    def test_truncated_answer_retries_once_then_falls_back(self) -> None:
        text = "Développeur Python\nProfil recherché :\n- Python\n"
        fake = FakeChatClient(
            [
                {"content": "{", "done_reason": "length"},
                {"content": "{", "done_reason": "length"},
            ]
        )
        parser = OfferHybridParser(client=fake, model="fake")
        result = parser.parse(
            text, dictionary=_hybrid_dictionary(), degree_rows=HYBRID_DEGREE_ROWS
        )

        self.assertEqual(fake.calls, 2)
        self.assertIn("llm_truncated", result["meta"]["warnings"])
        self.assertEqual(result["offer"]["title"], "Développeur Python")

    def test_llm_only_seniority_needs_a_seniority_word(self) -> None:
        text = (
            "Développeur Python (H/F) - CDI - Paris\n"
            "Profil recherché :\n"
            "- Python\n"
        )
        fake = FakeChatClient(
            [
                {
                    "content": _llm_payload(
                        title="Développeur Python (H/F)",
                        seniority="CDI",
                    )
                }
            ]
        )
        parser = OfferHybridParser(client=fake, model="fake")
        result = parser.parse(
            text, dictionary=_hybrid_dictionary(), degree_rows=HYBRID_DEGREE_ROWS
        )

        # Title agreement keeps the cleaned regex form; "CDI" is not a
        # seniority level even though the substring exists in the ad.
        self.assertEqual(result["offer"]["title"], "Développeur Python")
        self.assertEqual(result["offer"]["seniority"], "")
        self.assertIn(
            "llm_evidence_failed:seniority", result["meta"]["warnings"]
        )


if __name__ == "__main__":
    unittest.main()
