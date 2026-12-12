"""End-to-end pipeline tests with a fake section LLM (no Ollama needed)."""
from __future__ import annotations

import unittest

from hybrid.llm_sections import ExtractionOutcome, FullOutcome
from hybrid.pipeline import parse, parse_document


CV = """SARA FASSI
Casablanca, Maroc
sara.fassi@yahoo.fr | +212 6 12 34 56 78

PROFIL
Développeuse backend, 4 ans d'expérience.

EXPÉRIENCE PROFESSIONNELLE
05/2025 - Présent : Développeur Backend, OCP Group
- Rédaction de la documentation
09/2022 - 05/2025 : Développeur Full Stack, Dell Technologies
- Mise en place de Docker

FORMATION
2018 - 2020 : Master Informatique
2015 - 2018 : Licence Informatique

COMPÉTENCES
Python, Django, Docker | Git; SQL

LANGUES
Français : Très bon niveau
Anglais: B2
Arabe - natif
"""


class FakeLLM:
    """Deterministic stand-in for SectionLLM."""

    def __init__(self, *, fail: bool = False, full_ok: bool = True,
                 full_data: dict | None = None):
        self.fail = fail
        self.full_ok = full_ok
        self.full_data = full_data or {}
        self.calls: list[tuple[str, str]] = []
        self.full_calls = 0

    def extract(self, name: str, text: str) -> ExtractionOutcome:
        self.calls.append((name, text))
        if self.fail:
            return ExtractionOutcome(ok=False, error="model failure", calls=1,
                                     raw="raw answer")
        if name == "experience":
            company = "OCP Group" if "OCP" in text else "Dell Technologies"
            return ExtractionOutcome(
                ok=True,
                payload={"title": "Développeur", "company": company,
                         "start": "2025" if company == "OCP Group" else "2022",
                         "end": "Présent" if company == "OCP Group" else "2025",
                         "bullets": ["Mission"]},
                calls=1, body="{}",
            )
        if name == "education":
            return ExtractionOutcome(
                ok=True,
                payload=[{"degree": "Master Marketing", "institution": "ISIAM",
                          "start_year": "2021", "end_year": "2022"}],
                calls=1, body="{}",
            )
        if name == "certifications":
            return ExtractionOutcome(ok=True, payload=["MOS"],
                                     calls=1, body="{}")
        return ExtractionOutcome(ok=False, error="unexpected", calls=1)

    def extract_full(self, text: str) -> FullOutcome:
        self.full_calls += 1
        return FullOutcome(data=self.full_data, calls=1, ok=self.full_ok,
                           raw="full raw")


FULL_DATA = {
    "identity": {"full_name": "Jean Dupont", "email": "", "phone": "",
                 "city": "", "country": ""},
    "summary": "Résumé complet",
    "experiences": [{"title": "Dev", "company": "ACME", "start": "2020",
                     "end": "2021", "bullets": []}],
    "education": [{"degree": "Licence", "institution": "",
                   "start_year": "2018", "end_year": "2020"}],
    "skills": ["Python"],
    "languages": [{"name": "Français", "level": "C1"}],
    "certifications": [],
}


class NormalPathTests(unittest.TestCase):
    def test_sections_and_meta(self):
        llm = FakeLLM()
        result = parse_document(CV, llm=llm)
        data = result.data

        self.assertFalse(result.fallback_used)
        self.assertEqual(result.llm_calls, 2)  # one call per experience block
        self.assertEqual([name for name, _ in llm.calls],
                         ["experience", "experience"])
        self.assertEqual(len(data["experiences"]), 2)
        self.assertEqual(data["experiences"][0]["company"], "OCP Group")
        self.assertEqual(data["education"][0]["degree"], "Master Informatique")
        self.assertEqual(data["identity"]["email"], "sara.fassi@yahoo.fr")
        self.assertIn("Python", data["skills"])

        meta = data["_meta"]
        for key in ("sections_found", "llm_calls", "fallback_used",
                    "needs_review", "source_by_field"):
            self.assertIn(key, meta)
        self.assertEqual(meta["llm_calls"], 2)
        self.assertFalse(meta["fallback_used"])
        self.assertEqual(meta["source_by_field"]["email"], "regex")
        self.assertEqual(meta["source_by_field"]["experiences"], "llm")
        self.assertEqual(meta["source_by_field"]["education"], "regex")

    def test_education_regex_failure_uses_llm(self):
        text = CV.replace(
            "2018 - 2020 : Master Informatique\n2015 - 2018 : Licence Informatique",
            "2021-2022 : Master Marketing\nNiveau M2, en cours",
        )
        llm = FakeLLM()
        result = parse_document(text, llm=llm)
        self.assertIn("education", [name for name, _ in llm.calls])
        self.assertEqual(result.data["education"][0]["degree"], "Master Marketing")
        self.assertEqual(result.source_by_field["education"], "llm")
        self.assertEqual(result.llm_calls, 3)

    def test_llm_failure_marks_needs_review_and_keeps_raw(self):
        llm = FakeLLM(fail=True)
        result = parse_document(CV, llm=llm)
        self.assertIn("experiences", result.needs_review)
        self.assertIn("experiences", result.review_raw)
        self.assertIn("OCP Group", result.review_raw["experiences"])
        self.assertTrue(result.llm_raw)
        # Education still succeeds through regex.
        self.assertNotIn("education", result.needs_review)


class OfflineTests(unittest.TestCase):
    def test_no_llm_keeps_regex_fields(self):
        result = parse_document(CV, use_llm=False)
        self.assertEqual(result.llm_calls, 0)
        self.assertEqual(result.data["identity"]["email"], "sara.fassi@yahoo.fr")
        self.assertEqual(result.data["education"][0]["degree"], "Master Informatique")
        self.assertIn("experiences", result.needs_review)
        self.assertIn("experiences", result.review_raw)

    def test_parse_returns_plain_dict_with_meta(self):
        data = parse(CV, use_llm=False)
        self.assertIsInstance(data, dict)
        self.assertIn("_meta", data)


class FallbackTests(unittest.TestCase):
    TEXT = "JEAN DUPONT\njean@example.com\n06 12 34 56 78\nLibre, sans titres.\n"

    def test_fallback_sends_whole_cv_to_llm(self):
        llm = FakeLLM(full_data=FULL_DATA)
        result = parse_document(self.TEXT, llm=llm)
        self.assertTrue(result.fallback_used)
        self.assertEqual(llm.full_calls, 1)
        self.assertEqual(result.llm_calls, 1)
        self.assertEqual(result.data["summary"], "Résumé complet")
        # Identity stays regex-first (deterministic).
        self.assertEqual(result.data["identity"]["email"], "jean@example.com")
        self.assertEqual(result.data["identity"]["full_name"], "JEAN DUPONT")
        self.assertEqual(result.source_by_field["email"], "regex")
        self.assertEqual(result.source_by_field["experiences"], "llm")

    def test_fallback_failure_marks_review(self):
        llm = FakeLLM(full_ok=False)
        result = parse_document(self.TEXT, llm=llm)
        self.assertTrue(result.fallback_used)
        self.assertIn("experiences", result.needs_review)
        self.assertIn("education", result.needs_review)
        self.assertTrue(any("fallback" in warning for warning in result.warnings))
        self.assertEqual(result.data["identity"]["email"], "jean@example.com")

    def test_fallback_without_llm(self):
        result = parse_document(self.TEXT, use_llm=False)
        self.assertTrue(result.fallback_used)
        self.assertIn("experiences", result.needs_review)


if __name__ == "__main__":
    unittest.main()
