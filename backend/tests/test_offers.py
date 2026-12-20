"""Offer parser unit tests and offer API tests (PostgreSQL test DB)."""

from __future__ import annotations

import json
import unittest
import uuid
from types import SimpleNamespace

from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.api.main import create_app
from app.models import OfferChunk, OfferSkill, Skill
from app.parsers._offer_norm import SkillDictionary
from app.parsers._hybrid.llm_sections import load_template
from app.parsers._hybrid.ollama import OllamaError
from app.parsers.offer_hybrid import SCHEMA, OfferHybridParser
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


MARKDOWN_AD = """# DATA SCIENTIST (Junior / Mid-Level)

**Atlas Analytics - Casablanca, Morocco**
Hybrid (3 days remote per week) | Full-time, Permanent contract
**Salary:** 12,000 - 17,000 MAD gross per month

## ABOUT US

Atlas Analytics is a Moroccan data consulting company.

## WHAT YOU'LL DO

- Collect, clean, and preprocess large datasets from multiple sources.
- Build and maintain data pipelines using Python and SQL.

## WHAT WE'RE LOOKING FOR

- 2-3 years of professional experience in Data Science.
- Strong programming skills in Python.
- Advanced SQL knowledge.
"""

HEADER_AD = """DIGITAL MARKETING MANAGER (m/f/d)
Nordlicht Digital - Lyon, France
Remote-first (one office day per month) | Fixed-term contract, 6 months
Salary: €3,500 - €4,200 gross per month

WHAT YOU'LL DO
- Own our clients' acquisition strategy across SEO, paid search and email.
- Plan, launch and optimise Google Ads campaigns.
"""


GESTIONNAIRE_AD = """Offre d'emploi : Gestionnaire de paie (H/F)
Société : Groupe Sahara Distribution
Lieu : Tanger
Contrat : CDI
Salaire : 8 000 - 10 000 MAD net par mois

Description du poste
Vous assurez la gestion complète de la paie et des déclarations sociales.

Missions
- Établir les bulletins de paie mensuels.
- Préparer les déclarations CNSS et AMO.

Profil recherché
- Maîtrise d'Excel et d'un logiciel de paie (Sage Paie).
- Langues : français courant ; l'anglais n'est pas demandé.
"""


DATA_ENGINEER_AD = """DATA ENGINEER (m/f/d)

MaghrebTech Solutions - Rabat, Morocco
Hybrid (2 days remote per week) | Full-time, Permanent contract
Salary: 13,000 - 18,000 MAD gross per month

WHAT YOU'LL DO
- Work with Apache Airflow to schedule and monitor data pipelines.

WHAT WE'RE LOOKING FOR
- Bachelor's or Master's degree in Computer Science, Data Engineering, or a related field.
- 2-4 years of experience in Data Engineering or a similar position.
- Strong programming skills in Python and SQL.
- Experience building ETL/ELT pipelines.
- Good knowledge of Apache Spark and PySpark.
- Experience with relational databases such as PostgreSQL or MySQL.
- Understanding of data warehousing concepts and dimensional modeling.
- Familiarity with Linux environments and Git.
- Professional proficiency in French and English.

NICE TO HAVE
- Experience with Apache Kafka and real-time data streaming.
- Knowledge of Hadoop and HDFS.
- Familiarity with cloud platforms such as AWS, Azure, or Google Cloud.
- Experience with Docker and Kubernetes.
- Knowledge of NoSQL databases such as MongoDB or Cassandra.
- Familiarity with dbt and data orchestration tools.
"""


def _data_engineer_dictionary() -> SkillDictionary:
    entries = [
        ("Python", []), ("SQL", []), ("Apache Spark", ["pyspark"]),
        ("PostgreSQL", ["postgres"]), ("MySQL", []), ("Linux", []), ("Git", []),
        ("ETL/ELT", ["etl", "elt"]), ("Data Warehousing", ["data warehouse"]),
        ("Dimensional Modeling", ["dimensional modelling"]),
        ("Apache Airflow", ["airflow"]),
        ("Kafka", ["apache kafka"]), ("Hadoop", []), ("HDFS", []),
        ("AWS", []), ("Azure", []), ("Google Cloud", []), ("Docker", []),
        ("Kubernetes", []), ("MongoDB", []), ("Cassandra", []), ("dbt", []),
        ("NoSQL", []), ("Data Orchestration", []),
        ("Real-time Streaming", ["real-time data streaming"]),
    ]
    return SkillDictionary(
        [{"canonical": name, "aliases": aliases} for name, aliases in entries]
    )


DATA_ENGINEER_DEGREE_ROWS = (
    ("master", "bac+5", 60),
    ("bachelor", "bac+3", 50),
    ("licence", "bac+3", 50),
)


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

    def test_markdown_ad_is_parsed_like_plain_text(self) -> None:
        dictionary = SkillDictionary(
            [
                {"canonical": "Python", "aliases": ["python"]},
                {"canonical": "SQL", "aliases": ["sql"]},
            ]
        )
        result = DeterministicOfferParser().parse(
            MARKDOWN_AD, dictionary=dictionary, degree_rows=()
        )
        offer, meta = result["offer"], result["meta"]

        # Heading hashes and bold markers must not leak into values.
        self.assertEqual(offer["title"], "DATA SCIENTIST (Junior / Mid-Level)")
        self.assertEqual(offer["company"], "Atlas Analytics")
        self.assertEqual(offer["location"], "Casablanca, Morocco")
        # Comma thousands are part of the amount, not a separate "000 MAD".
        self.assertEqual(offer["salary"], "12,000 - 17,000 MAD")
        self.assertEqual(
            offer["responsibilities"],
            [
                "Collect, clean, and preprocess large datasets from multiple sources.",
                "Build and maintain data pipelines using Python and SQL.",
            ],
        )
        self.assertNotIn("no_sections", meta["warnings"])
        for field in ("title", "company", "location", "salary", "required_skills"):
            self.assertNotIn(field, meta["needs_review"], meta["needs_review"])
        for skill in ("Python", "SQL"):
            self.assertIn(skill, offer["required_skills"])

    def test_company_and_city_on_one_header_line(self) -> None:
        dictionary = SkillDictionary(
            [{"canonical": "Python", "aliases": ["python"]}]
        )
        result = DeterministicOfferParser().parse(
            HEADER_AD, dictionary=dictionary, degree_rows=()
        )
        offer = result["offer"]

        self.assertEqual(offer["company"], "Nordlicht Digital")
        self.assertEqual(offer["location"], "Lyon, France")
        # Euro amounts with grouped thousands keep the whole range.
        self.assertEqual(offer["salary"], "€3,500 - €4,200")
        self.assertNotIn("missing_company", result["meta"]["warnings"])
        self.assertNotIn("missing_location", result["meta"]["warnings"])

    def test_labeled_entreprise_line_fills_company(self) -> None:
        # Boards like MarocAnnonces append a metadata block at the end of
        # the ad; the company must come from there when the header has none.
        dictionary = SkillDictionary(
            [{"canonical": "Python", "aliases": ["python"]}]
        )
        text = (
            "Agent hammam\n"
            "Agadir\n"
            "Pour le compte de l'un de nos clients, nous recrutons un agent hammam.\n"
            "Profil recherché : sens du service, discrétion et professionnalisme.\n"
            "Domaine : Tourisme / Hôtellerie\n"
            "Contrat : Interim\n"
            "Entreprise : Manpower maroc\n"
            "Salaire : A discuter\n"
            "Ville : Agadir\n"
        )
        result = DeterministicOfferParser().parse(
            text, dictionary=dictionary, degree_rows=()
        )
        offer = result["offer"]
        self.assertEqual(offer["company"], "Manpower maroc")
        self.assertNotIn("missing_company", result["meta"]["warnings"])
        self.assertNotIn("company", result["meta"]["needs_review"])

    def test_annonceur_line_is_cut_at_next_label(self) -> None:
        dictionary = SkillDictionary(
            [{"canonical": "Python", "aliases": ["python"]}]
        )
        text = (
            "Comptable confirmé\n"
            "Mohammedia\n"
            "Nous recrutons un comptable confirmé pour un cabinet.\n"
            "Annonceur : F2A Appro Management Téléphone : Non disponible\n"
        )
        result = DeterministicOfferParser().parse(
            text, dictionary=dictionary, degree_rows=()
        )
        self.assertEqual(result["offer"]["company"], "F2A Appro Management")

    def test_entreprise_heading_paragraph_is_not_a_company(self) -> None:
        # Rekrute-style: "ENTREPRISE :" is a heading on its own line; the
        # paragraph below it must not be captured as the company name.
        dictionary = SkillDictionary(
            [{"canonical": "Python", "aliases": ["python"]}]
        )
        text = (
            "Responsable E-Commerce - Casablanca\n"
            "Secteur de l'entreprise : Cosmétique / Parfumerie\n"
            "ENTREPRISE :\n"
            "Une nouvelle enseigne internationale spécialisée dans la "
            "distribution d'articles de sport s'apprête à ouvrir au Maroc.\n"
            "Nous recrutons un responsable e-commerce.\n"
        )
        result = DeterministicOfferParser().parse(
            text, dictionary=dictionary, degree_rows=()
        )
        self.assertEqual(result["offer"]["company"], "")

    def test_confidentiel_company_stays_missing(self) -> None:
        dictionary = SkillDictionary(
            [{"canonical": "Python", "aliases": ["python"]}]
        )
        text = (
            "Responsable import-export\n"
            "Berrechid\n"
            "Nous recrutons un responsable import-export.\n"
            "Entreprise : Confidentiel\n"
            "Contrat : CDI\n"
        )
        result = DeterministicOfferParser().parse(
            text, dictionary=dictionary, degree_rows=()
        )
        self.assertEqual(result["offer"]["company"], "")
        self.assertIn("company", result["meta"]["needs_review"])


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

    def test_create_manual_offer_from_structured_fields(self) -> None:
        fields = {
            "title": "Ingénieur Données",
            "company": "Acme Data",
            "location": "Rabat, Maroc",
            "contract": "CDI",
            "remote": "hybride",
            "salary": "15 000 MAD",
            "seniority": "Senior",
            "description": "Construire des pipelines de données fiables.",
            "responsibilities": [
                "Concevoir l'entrepôt de données",
                "Automatiser les rapports",
            ],
            "benefits": ["Mutuelle"],
            "required_skills": ["Python", "postgres", "Zorglub 9000"],
            "preferred_skills": ["Docker"],
            "other_skills": ["SQL"],
            "experience": {"min_years": 3, "max_years": 5},
            "education": ["Master informatique"],
            "education_level": {"min": "Bac+5", "max": ""},
            "languages": [
                {
                    "language": "français",
                    "level": "B2",
                    "requirement": "required",
                }
            ],
            "raw_text": "Offre collée manuellement",
        }
        created = self.client.post(
            "/offers", headers=AUTH, json={"fields": fields}
        )
        self.assertEqual(created.status_code, 201, created.text)
        payload = created.json()

        self.assertFalse(payload["duplicate"])
        self.assertEqual(payload["status"], "published")
        self.assertEqual(payload["parser_name"], "manual")
        self.assertEqual(payload["title"], "Ingénieur Données")
        self.assertEqual(payload["contract"], "cdi")
        self.assertEqual(payload["min_years"], 3)
        self.assertEqual(payload["max_years"], 5)
        self.assertEqual(payload["education_level_min"], "bac+5")
        self.assertEqual(payload["education_level_max"], "bac+5")

        offer = payload["offer"]
        self.assertEqual(offer["contract_terms"], ["cdi"])
        self.assertEqual(offer["remote"], "hybrid")
        self.assertEqual(offer["source"], "manual")
        self.assertEqual(offer["required_skills"], ["Python", "PostgreSQL"])
        self.assertEqual(offer["preferred_skills"], ["Docker"])
        self.assertEqual(offer["other_skills"], ["SQL"])
        self.assertEqual(offer["unknown_skills"], ["Zorglub 9000"])
        self.assertEqual(
            offer["languages"][0],
            {
                "language": "Français",
                "level": "B2",
                "level_source": "explicit",
                "requirement": "required",
                "raw": "Français B2",
            },
        )
        self.assertEqual(offer["responsibilities"], fields["responsibilities"])
        self.assertIn("unknown_skills", payload["meta"]["needs_review"])
        # Unknown skills stay visible in JSON but get no offer_skills row.
        self.assertEqual(payload["meta"]["parser_version"], "1")

        with self.session() as session:
            links = (
                session.execute(
                    select(OfferSkill.kind, Skill.canonical)
                    .join(Skill, Skill.id == OfferSkill.skill_id)
                    .where(OfferSkill.offer_id == uuid.UUID(payload["id"]))
                )
                .all()
            )
            chunks = session.execute(
                select(func.count())
                .select_from(OfferChunk)
                .where(OfferChunk.offer_id == uuid.UUID(payload["id"]))
            ).scalar_one()
        self.assertEqual(
            sorted(links),
            [
                ("other", "SQL"),
                ("preferred", "Docker"),
                ("required", "PostgreSQL"),
                ("required", "Python"),
            ],
        )
        self.assertGreaterEqual(chunks, 4)

        # Re-submitting identical structured fields is idempotent.
        again = self.client.post(
            "/offers", headers=AUTH, json={"fields": fields}
        )
        self.assertEqual(again.status_code, 201, again.text)
        self.assertTrue(again.json()["duplicate"])
        self.assertEqual(again.json()["id"], payload["id"])

    def test_manual_draft_edit_and_publish_flow(self) -> None:
        created = self.client.post(
            "/offers",
            headers=AUTH,
            json={
                "status": "draft",
                "fields": {
                    "title": "Draft Data Role",
                    "company": "OldCo",
                    "required_skills": ["Python"],
                    "experience": {"min_years": 3, "max_years": 5},
                },
            },
        )
        self.assertEqual(created.status_code, 201, created.text)
        draft = created.json()
        self.assertEqual(draft["status"], "draft")
        offer_id = draft["id"]

        drafts = self.client.get("/offers?status=draft", headers=AUTH).json()
        self.assertEqual([item["id"] for item in drafts["items"]], [offer_id])
        published = self.client.get("/offers?status=published", headers=AUTH).json()
        self.assertEqual(published["total"], 0)

        # Drafts cannot be scored as an offer.
        blocked = self.client.get(f"/offers/{offer_id}/matches", headers=AUTH)
        self.assertEqual(blocked.status_code, 409)

        # Partial PATCH changes only the supplied fields and refreshes links.
        patched = self.client.patch(
            f"/offers/{offer_id}",
            headers=AUTH,
            json={
                "fields": {
                    "company": "NewCo",
                    "required_skills": ["SQL"],
                    "experience": {"min_years": 2},
                }
            },
        )
        self.assertEqual(patched.status_code, 200, patched.text)
        body = patched.json()
        self.assertEqual(body["status"], "draft")
        self.assertEqual(body["company"], "NewCo")
        self.assertEqual(body["offer"]["required_skills"], ["SQL"])
        self.assertEqual(body["offer"]["experience"], {"min_years": 2, "max_years": 5})
        self.assertEqual(body["parser_name"], "manual")
        with self.session() as session:
            linked = {
                row.canonical
                for row in session.execute(
                    select(Skill)
                    .join(OfferSkill, OfferSkill.skill_id == Skill.id)
                    .where(OfferSkill.offer_id == uuid.UUID(offer_id))
                ).scalars().all()
            }
        self.assertEqual(linked, {"SQL"})

        bad = self.client.patch(
            f"/offers/{offer_id}", headers=AUTH, json={"fields": {"title": ""}}
        )
        self.assertEqual(bad.status_code, 422, bad.text)

        published_resp = self.client.patch(
            f"/offers/{offer_id}", headers=AUTH, json={"status": "published"}
        )
        self.assertEqual(published_resp.status_code, 200, published_resp.text)
        self.assertEqual(published_resp.json()["status"], "published")
        scored = self.client.get(f"/offers/{offer_id}/matches", headers=AUTH)
        self.assertEqual(scored.status_code, 200, scored.text)

        self.assertEqual(
            self.client.patch(
                "/offers/00000000-0000-0000-0000-000000000000",
                headers=AUTH,
                json={"status": "draft"},
            ).status_code,
            404,
        )
        self.assertEqual(
            self.client.patch(
                f"/offers/{offer_id}", json={"status": "draft"}
            ).status_code,
            401,
        )

    def test_manual_offer_validation_and_route_guards(self) -> None:
        self.assertEqual(
            self.client.post(
                "/offers",
                headers=AUTH,
                json={"fields": {"company": "No title"}},
            ).status_code,
            422,
        )
        self.assertEqual(
            self.client.post(
                "/offers",
                headers=AUTH,
                json={
                    "text": AD_TEXT,
                    "fields": {"title": "Both sources"},
                },
            ).status_code,
            422,
        )
        self.assertEqual(
            self.client.post(
                "/offers",
                headers=AUTH,
                json={"text": AD_TEXT, "status": "draft"},
            ).status_code,
            400,
        )
        self.assertEqual(
            self.client.post(
                "/offers",
                headers=AUTH,
                json={
                    "fields": {
                        "title": "Bad experience",
                        "experience": {"min_years": 5, "max_years": 2},
                    }
                },
            ).status_code,
            422,
        )
        self.assertEqual(
            self.client.post(
                "/offers",
                json={"fields": {"title": "No auth"}},
            ).status_code,
            401,
        )

    def test_delete_offer_requires_auth_and_cascades(self) -> None:
        created = self.client.post(
            "/offers", headers=AUTH, json={"text": AD_TEXT}
        )
        self.assertEqual(created.status_code, 201, created.text)
        offer_id = created.json()["id"]

        self.assertEqual(self.client.delete(f"/offers/{offer_id}").status_code, 401)
        deleted = self.client.delete(f"/offers/{offer_id}", headers=AUTH)
        self.assertEqual(deleted.status_code, 204, deleted.text)
        self.assertEqual(
            self.client.get(f"/offers/{offer_id}", headers=AUTH).status_code, 404
        )
        self.assertEqual(
            self.client.delete(f"/offers/{offer_id}", headers=AUTH).status_code, 404
        )
        with self.session() as session:
            self.assertEqual(
                session.scalar(select(func.count()).select_from(OfferChunk)), 0
            )
            self.assertEqual(
                session.scalar(select(func.count()).select_from(OfferSkill)), 0
            )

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
        self.assertEqual(offer["contract"], "cdi")
        self.assertEqual(meta["source_by_field"]["contract"], "both")
        for skill in ("Python", "SQL", "PostgreSQL"):
            self.assertIn(skill, offer["required_skills"])
        self.assertIn("Docker", offer["preferred_skills"])
        self.assertEqual(meta["source_by_field"]["skills.required"], "both")
        # Only the regex-detected gaps remain flagged; no LLM disagreement.
        self.assertEqual(meta["needs_review"], ["company", "salary"])

    def test_contract_disagreement_prefers_grounded_llm_and_flags(self) -> None:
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

        # The LLM's grounded type wins, even though the regex's broader
        # match no longer silently overrides it. The disagreement is flagged
        # so a human can confirm the contract type.
        self.assertEqual(result["offer"]["contract"], "cdd")
        self.assertIn("contract", result["meta"]["needs_review"])
        self.assertIn(
            "regex_disagreement:contract", result["meta"]["warnings"]
        )
        self.assertEqual(result["meta"]["source_by_field"]["contract"], "llm")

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
            "llm_evidence_failed:skills.required",
            result["meta"]["warnings"],
        )

    def test_llm_filled_fields_clear_stale_missing_flags(self) -> None:
        text = "Nous recherchons un Data Engineer pour Acme (Lyon).\n\n- Python\n"
        fake = FakeChatClient(
            [
                {
                    "content": _llm_payload(
                        title="Data Engineer",
                        company="Acme",
                        location="Lyon",
                        required_skills=[{"raw": "Python", "quote": "Python"}],
                    )
                }
            ]
        )
        parser = OfferHybridParser(client=fake, model="fake")
        result = parser.parse(
            text, dictionary=_hybrid_dictionary(), degree_rows=HYBRID_DEGREE_ROWS
        )
        offer, meta = result["offer"], result["meta"]

        self.assertEqual(offer["company"], "Acme")
        self.assertEqual(offer["location"], "Lyon")
        self.assertIn("Python", offer["required_skills"])
        for warning in (
            "missing_title",
            "missing_company",
            "missing_location",
            "no_required_skills",
        ):
            self.assertNotIn(warning, meta["warnings"])
        for field in ("title", "company", "location", "required_skills"):
            self.assertNotIn(field, meta["needs_review"], meta["needs_review"])

    def test_offer_template_matches_schema(self) -> None:
        template = load_template("offer")
        self.assertEqual(sorted(template), sorted(SCHEMA["properties"]))

    def test_labelled_headers_and_excluded_language(self) -> None:
        fake = FakeChatClient(
            [
                {
                    "content": _llm_payload(
                        title="Gestionnaire de paie (H/F)",
                        company="Groupe Sahara Distribution",
                        location="Tanger",
                        contract="CDI",
                        salary="8 000 - 10 000 MAD net par mois",
                        description=(
                            "Vous assurez la gestion complète de la paie et des "
                            "déclarations sociales."
                        ),
                        responsibilities=[
                            "Établir les bulletins de paie mensuels.",
                            "Préparer les déclarations CNSS et AMO.",
                        ],
                        languages=[
                            {
                                "language": "Français",
                                "level": "courant",
                                "requirement": "required",
                            },
                            {
                                "language": "Anglais",
                                "level": "",
                                "requirement": "excluded",
                            },
                        ],
                        required_skills=["Excel", "Sage Paie"],
                    )
                }
            ]
        )
        parser = OfferHybridParser(client=fake, model="fake")
        result = parser.parse(
            GESTIONNAIRE_AD,
            dictionary=_hybrid_dictionary(),
            degree_rows=HYBRID_DEGREE_ROWS,
        )
        offer, meta = result["offer"], result["meta"]

        # Labels stay out of the values, (H/F) is stripped, and the model's
        # clean reading beats the regex's "Société : ..." line.
        self.assertEqual(offer["title"], "Gestionnaire de paie")
        self.assertEqual(offer["company"], "Groupe Sahara Distribution")
        self.assertEqual(offer["location"], "Tanger")
        self.assertEqual(offer["contract"], "cdi")
        self.assertEqual(offer["salary"], "8 000 - 10 000 MAD net par mois")
        self.assertEqual(
            offer["responsibilities"],
            [
                "Établir les bulletins de paie mensuels.",
                "Préparer les déclarations CNSS et AMO.",
            ],
        )
        self.assertIn(
            "Vous assurez la gestion complète de la paie", offer["description"]
        )

        languages = {
            item["language"]: item["requirement"] for item in offer["languages"]
        }
        self.assertEqual(languages.get("Français"), "required")
        self.assertEqual(languages.get("Anglais"), "excluded")
        self.assertNotIn("anglais", [
            item["language"].lower() for item in offer["languages"]
            if item["requirement"] != "excluded"
        ])

        # Unknown domain skills stay visible; grounded tech skills canonicalise.
        self.assertIn("excel", offer["unknown_skills"])
        self.assertIn("sage paie", offer["unknown_skills"])

        # Numeric salary details come from the verified display string only.
        salary = offer["evidence"]["salary"]
        self.assertEqual(salary["min"], 8000)
        self.assertEqual(salary["max"], 10000)
        self.assertEqual(salary["currency"], "MAD")
        self.assertEqual(salary["period"], "month")
        self.assertEqual(salary["gross_net"], "net")

        for field in ("title", "company", "location", "contract", "salary"):
            self.assertNotIn(field, meta["needs_review"], meta["needs_review"])

    def test_data_engineer_structure_overrides_wrong_llm_buckets(self) -> None:
        """Regression: NICE TO HAVE skills must never become required.

        The fake model returns the wrong buckets (everything required),
        ``remote`` for a hybrid ad, and a truncated degree wording. The
        section structure, remote enum and degree range must correct all
        three, flag the overrides for review, and keep contract terms.
        """
        text = DATA_ENGINEER_AD
        fake = FakeChatClient(
            [
                {
                    "content": _llm_payload(
                        title="DATA ENGINEER (m/f/d)",
                        company="MaghrebTech Solutions",
                        location="Rabat, Morocco",
                        remote="remote",
                        seniority="senior",
                        contract="Full-time, Permanent contract",
                        salary="13,000 - 18,000 MAD gross per month",
                        experience={"min_years": 2, "max_years": 4},
                        education_level="Master's degree",
                        required_skills=[
                            "Python",
                            "SQL",
                            "Kafka",
                            "AWS",
                            "Docker",
                            "Hadoop",
                        ],
                        preferred_skills=[],
                    )
                }
            ]
        )
        parser = OfferHybridParser(client=fake, model="fake", capture_raw=True)
        result = parser.parse(
            text,
            dictionary=_data_engineer_dictionary(),
            degree_rows=DATA_ENGINEER_DEGREE_ROWS,
        )
        offer, meta = result["offer"], result["meta"]

        self.assertEqual(meta["parser_version"], "0.4")
        self.assertEqual(meta["prompt_version"], "offer-v2")
        self.assertIn("Kafka", meta["llm_raw"])  # debug capture kept raw answer

        # Remote is an enum: hybrid wording beats the model's "remote".
        self.assertEqual(offer["remote"], "hybrid")
        self.assertIn("Hybrid", offer["evidence"]["remote"]["raw"])
        self.assertIn("remote", meta["needs_review"])

        # Degree range keeps both alternatives.
        self.assertEqual(
            offer["education_level"], {"min": "bac+3", "max": "bac+5"}
        )

        # Contract keeps every term; experience stays separate from
        # inferred seniority, and no seniority is invented.
        self.assertEqual(offer["contract"], "full-time")
        self.assertEqual(offer["contract_terms"], ["full-time", "permanent"])
        self.assertEqual(offer["experience"], {"min_years": 2, "max_years": 4})
        self.assertEqual(offer["seniority"], "")
        self.assertEqual(offer["seniority_inferred"], "mid")

        required = offer["required_skills"]
        preferred = offer["preferred_skills"]
        for skill in ("Python", "SQL", "ETL/ELT", "Data Warehousing", "Dimensional Modeling"):
            self.assertIn(skill, required)
        for skill in ("Kafka", "AWS", "Docker", "Hadoop", "HDFS", "Kubernetes", "MongoDB", "Cassandra", "dbt"):
            self.assertNotIn(skill, required)
            self.assertIn(skill, preferred)
        self.assertIn("skill_bucket_overridden:Kafka", meta["warnings"])
        self.assertIn("skills", meta["needs_review"])
        self.assertEqual(offer["unknown_skills"], [])

        # Languages under a requirements heading are required even when
        # the model omitted them entirely.
        languages = {
            item["language"]: item["requirement"] for item in offer["languages"]
        }
        self.assertEqual(languages.get("Français"), "required")
        self.assertEqual(languages.get("Anglais"), "required")

        # Evidence carries the source section/line for classified skills.
        kafka_evidence = offer["evidence"]["preferred_skills"]["Kafka"]
        self.assertEqual(kafka_evidence["section"], "preferred")
        self.assertIn("Apache Kafka", kafka_evidence["line"])
        self.assertIn("Kafka", offer["evidence"]["preferred_skills"])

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
