"""End-to-end tests for the deterministic offer parser on the synthetic ads."""

import unittest
from pathlib import Path

from embedding.offer_parse import parse_offer, parse_path, split_sections
from embedding.offers import SkillDictionary


ADS = Path(__file__).resolve().parents[1] / "data" / "ads" / "synthetic"


class SyntheticOfferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dictionary = SkillDictionary.load()
        cls.offers = {
            path.stem: parse_offer(
                path.read_text(encoding="utf-8"), dictionary=cls.dictionary
            )
            for path in sorted(ADS.glob("*.txt"))
        }

    def offer(self, name):
        return self.offers[name]

    def test_synth_01_core_fields(self):
        offer = self.offer("synth_01")
        self.assertEqual(offer.title, "Ingénieur Data / Pipeline")
        self.assertEqual(offer.company, "")
        self.assertEqual(offer.contract, "cdi")
        self.assertEqual(offer.location, "Paris")
        self.assertEqual(offer.remote, "télétravail")
        self.assertEqual(offer.salary, "45-55 k€")
        self.assertEqual((offer.min_years, offer.max_years), (2, 5))
        self.assertEqual(offer.education_level_min, "bac+5")
        self.assertEqual(offer.education_level_max, "bac+5")

    def test_synth_01_skills(self):
        offer = self.offer("synth_01")
        for skill in ("Python", "SQL", "Apache Airflow", "Apache Spark"):
            self.assertIn(skill, offer.required_skills)
        for skill in ("Kafka", "Docker"):
            self.assertIn(skill, offer.preferred_skills)
        self.assertIn("dbt", offer.preferred_skills)

    def test_synth_01_pii_and_evidence(self):
        offer = self.offer("synth_01")
        self.assertNotIn("recrutement@example-data.fr", offer.raw_text)
        self.assertIn("[EMAIL]", offer.raw_text)
        self.assertIn("pii_redacted:1", offer.warnings)
        self.assertEqual(offer.evidence["required_skills"]["Python"]["tier"], "verbatim")
        self.assertEqual(offer.evidence["unknown_skills"], [])

    def test_synth_02_ambiguous_years_and_prose(self):
        offer = self.offer("synth_02")
        self.assertEqual(offer.title, "Data Analyst")
        self.assertEqual(offer.company, "[Company]")
        self.assertEqual(offer.location, "Lyon")
        self.assertEqual(offer.salary, "40-48 k€")
        self.assertIsNone(offer.min_years)
        self.assertIsNone(offer.max_years)
        self.assertIn("ambiguous_years", offer.warnings)
        self.assertIn("SQL", offer.required_skills)
        self.assertIn("Looker", offer.required_skills)
        self.assertIn("Python", offer.preferred_skills)
        self.assertIn("dbt", offer.preferred_skills)

    def test_synth_03_english_ad_and_degree_range(self):
        offer = self.offer("synth_03")
        self.assertEqual(offer.title, "Machine Learning Engineer")
        self.assertEqual(offer.contract, "full-time")
        self.assertEqual(offer.location, "Remote (EU)")
        self.assertEqual(offer.remote, "Remote-first")
        self.assertEqual((offer.min_years, offer.max_years), (3, None))
        self.assertEqual(offer.education_level_min, "bac+5")
        self.assertEqual(offer.education_level_max, "phd")
        self.assertEqual(
            offer.education,
            ("MSc or PhD in Computer Science, Statistics or a related field",),
        )
        self.assertIn("education_ambiguous", offer.warnings)
        self.assertIn("Apache Airflow", offer.preferred_skills)
        self.assertIn("Snowflake", offer.preferred_skills)
        self.assertIn("kubeflow", offer.unknown_skills)
        languages = {language.language: language for language in offer.languages}
        self.assertEqual(languages["Anglais"].level, "C1")
        self.assertEqual(languages["Anglais"].level_source, "explicit")

    def test_synth_04_hr_requirements(self):
        offer = self.offer("synth_04")
        for skill in ("RH", "Droit du travail", "Paie"):
            self.assertIn(skill, offer.required_skills)
        self.assertEqual(offer.education, ("Bac+3 à Bac+5 en RH ou droit du travail",))
        self.assertEqual((offer.min_years, offer.max_years), (2, None))
        self.assertEqual((offer.education_level_min, offer.education_level_max), ("bac+3", "bac+5"))
        languages = {language.language: language for language in offer.languages}
        self.assertEqual(languages["Anglais"].level, "B1")
        self.assertEqual(languages["Anglais"].level_source, "inferred")

    def test_synth_05_clause_markers(self):
        offer = self.offer("synth_05")
        self.assertIn("Recrutement", offer.required_skills)
        self.assertIn("ATS", offer.required_skills)
        self.assertIn("Marque employeur", offer.preferred_skills)
        languages = {language.language: language for language in offer.languages}
        self.assertEqual(languages["Anglais"].requirement, "required")
        self.assertEqual(languages["Anglais"].level, "B2")
        self.assertEqual(languages["Allemand"].requirement, "preferred")

    def test_synth_06_marker_downgrades_power_bi(self):
        offer = self.offer("synth_06")
        self.assertIn("Excel", offer.required_skills)
        self.assertIn("SAP", offer.required_skills)
        self.assertIn("Contrôle de gestion", offer.required_skills)
        self.assertIn("Power BI", offer.preferred_skills)
        self.assertEqual((offer.min_years, offer.max_years), (3, 5))
        self.assertEqual(offer.salary, "50-60 k€")
        languages = {language.language: language for language in offer.languages}
        self.assertEqual(languages["Anglais"].raw, "Anglais professionnel")

    def test_synth_07_loose_ad(self):
        offer = self.offer("synth_07")
        self.assertEqual(offer.contract, "cdd")
        self.assertEqual(offer.location, "Lille")
        self.assertEqual((offer.min_years, offer.max_years), (1, None))
        self.assertEqual(offer.education_level_min, "bac+2")
        self.assertIn("no_sections", offer.warnings)
        self.assertIn("Sage", offer.preferred_skills)
        self.assertIn("Rapprochement bancaire", offer.other_skills)
        self.assertIn("Facturation", offer.other_skills)

    def test_synth_08_bullets_in_body(self):
        offer = self.offer("synth_08")
        self.assertEqual(len(offer.responsibilities), 4)
        self.assertIn("Vente B2B", offer.required_skills)
        self.assertIn("SaaS", offer.preferred_skills)
        languages = {language.language: language for language in offer.languages}
        self.assertEqual(languages["Anglais"].requirement, "preferred")

    def test_synth_09_marketing_dictionary(self):
        offer = self.offer("synth_09")
        self.assertEqual(offer.location, "Remote-friendly (Paris)")
        self.assertEqual(offer.salary, "40-50 k€")
        self.assertEqual((offer.min_years, offer.max_years), (2, 4))
        for skill in ("SEO", "SEA", "GA4", "Google Ads", "CMS"):
            self.assertIn(skill, offer.required_skills)
        self.assertIn("HubSpot", offer.preferred_skills)

    def test_synth_10_negated_internship(self):
        offer = self.offer("synth_10")
        self.assertEqual(offer.title, "Stage Data Analyst")
        self.assertEqual(offer.company, "DataCorp")
        self.assertEqual(offer.contract, "stage")
        self.assertEqual(offer.location, "Paris")
        self.assertIsNone(offer.min_years)
        self.assertIsNone(offer.max_years)
        self.assertIn("ambiguous_years", offer.warnings)
        self.assertIn("negated_years", offer.warnings)
        self.assertIn("degree_in_progress", offer.warnings)
        self.assertEqual((offer.education_level_min, offer.education_level_max), ("bac+4", "bac+5"))
        self.assertIn("pii_redacted:2", offer.warnings)
        self.assertIn("[EMAIL]", offer.raw_text)
        self.assertIn("[PHONE]", offer.raw_text)
        self.assertNotIn("jean.martin@datacorp.example", offer.raw_text)
        self.assertNotIn("01 23 45 67 89", offer.raw_text)

    def test_all_ads_parse(self):
        offers = parse_path(ADS, dictionary=self.dictionary)
        self.assertEqual(len(offers), 10)
        for offer in offers:
            self.assertTrue(offer.id.startswith("offer_"))
            self.assertTrue(offer.raw_text)


class SectionSplitTests(unittest.TestCase):
    def test_heading_and_inline_heading(self):
        text = (
            "Titre\n\n"
            "Missions\n- A\n- B\n\n"
            "Profil\n- Python\n\n"
            "Un plus : Docker\n\n"
            "Contrat : CDI"
        )
        sections, found = split_sections(text)
        self.assertTrue(found)
        self.assertIn("- A", sections["responsibilities"])
        self.assertIn("- Python", sections["requirements"])
        self.assertIn("Docker", sections["preferred"])
        self.assertIn("CDI", sections["conditions"])


class RealAtlasAdTests(unittest.TestCase):
    """Regression for a real ad, labelled by hand before parser output.

    Expected values come from an independent hand-written table for this
    ad ("Atlas Data Solutions", Data Analyst Senior). The fixture is the
    stored, PII-redacted text: [EMAIL]/[PHONE] placeholders are already in.
    """

    @classmethod
    def setUpClass(cls):
        text = (
            Path(__file__).resolve().parents[1]
            / "data" / "ads" / "real" / "atlas_data_analyst.txt"
        ).read_text(encoding="utf-8")
        cls.offer = parse_offer(text)

    def test_title_company_location(self):
        self.assertEqual(
            self.offer.title, "Data Analyst Senior - Business Intelligence"
        )
        self.assertEqual(self.offer.company, "Atlas Data Solutions")
        self.assertTrue(self.offer.location.startswith("Casablanca"))

    def test_contract_remote_seniority_salary_years_degree(self):
        self.assertEqual(self.offer.contract, "cdi")
        self.assertIn("hybride", self.offer.remote.lower())
        self.assertEqual(self.offer.seniority, "senior")
        self.assertIn("12 000", self.offer.salary)
        self.assertIn("16 000", self.offer.salary)
        self.assertIn("MAD", self.offer.salary)
        self.assertEqual((self.offer.min_years, self.offer.max_years), (3, 5))
        self.assertEqual(self.offer.education_level_min, "bac+5")

    def test_marker_scope_sql_required_postgresql_preferred(self):
        self.assertIn("SQL", self.offer.required_skills)
        self.assertNotIn("SQL", self.offer.preferred_skills)
        self.assertIn("PostgreSQL", self.offer.preferred_skills)

    def test_skills_and_no_unknown_noise(self):
        for skill in ("Python", "Power BI", "Excel"):
            self.assertIn(skill, self.offer.required_skills)
        for skill in ("Apache Airflow", "dbt", "Tableau", "Dataiku"):
            self.assertIn(skill, self.offer.preferred_skills)
        junk = {
            "statistiques", "data", "aucune", "requise", "preference",
            "avance", "looker", "dbt", "dataiku",
        }
        self.assertTrue(junk.isdisjoint(self.offer.unknown_skills))

    def test_responsibilities_and_no_missing_warnings(self):
        self.assertEqual(len(self.offer.responsibilities), 6)
        for warning in (
            "missing_company",
            "missing_location",
            "missing_salary",
            "missing_title",
        ):
            self.assertNotIn(warning, self.offer.warnings)


if __name__ == "__main__":
    unittest.main()
