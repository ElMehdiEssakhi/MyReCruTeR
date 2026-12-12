"""Splitter tests: headers, aliases, identity block, fallback decision."""
from __future__ import annotations

import unittest

from hybrid.splitter import classify_header, split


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

COMPÉTENCES
Python, Django, Docker | Git; SQL

LANGUES
Français : Très bon niveau
Anglais: B2
Arabe - natif
"""


class HeaderTests(unittest.TestCase):
    def test_known_alias_is_case_and_accent_insensitive(self):
        self.assertEqual(classify_header("COMPETENCES"), "skills")
        self.assertEqual(classify_header("Compétences"), "skills")
        self.assertEqual(classify_header("EXPÉRIENCE PROFESSIONNELLE"), "experience")

    def test_sentence_case_known_alias(self):
        self.assertEqual(
            classify_header("Stages et expériences professionnelles"),
            "experience",
        )

    def test_unknown_uppercase_header_goes_to_other(self):
        self.assertEqual(classify_header("INFORMATIONS DIVERSES"), "other")

    def test_title_case_job_title_is_not_a_header(self):
        self.assertIsNone(classify_header("Développeur Backend"))

    def test_first_all_caps_lines_stay_in_identity(self):
        result = split(CV)
        self.assertIn("SARA FASSI", result.sections["identity"])
        self.assertIn("sara.fassi@yahoo.fr", result.sections["identity"])

    def test_underline_is_not_section_content(self):
        text = "JEAN DUPONT\n\nPROFIL\n______\nIngénieur.\n\nLANGUES\nArabe\n"
        result = split(text)
        self.assertEqual(result.sections["summary"], "Ingénieur.")
        self.assertNotIn("___", result.sections["summary"])


class SplitTests(unittest.TestCase):
    def test_canonical_sections(self):
        result = split(CV)
        self.assertFalse(result.fallback)
        self.assertIn("summary", result.found)
        self.assertIn("experience", result.found)
        self.assertIn("education", result.found)
        self.assertIn("skills", result.found)
        self.assertIn("languages", result.found)
        self.assertIn("OCP Group", result.sections["experience"])
        self.assertIn("Master Informatique", result.sections["education"])
        self.assertNotIn("Master Informatique", result.sections["experience"])

    def test_unknown_header_is_not_merged_into_previous(self):
        text = (
            "JEAN DUPONT\njean@example.com\n\n"
            "COMPÉTENCES\nPython\n\n"
            "INFORMATIONS DIVERSES\nMusique\n"
        )
        result = split(text)
        self.assertEqual(result.sections["skills"], "Python")
        self.assertEqual(result.sections["other"], "Musique")
        self.assertNotIn("Musique", result.sections["skills"])

    def test_fallback_without_headers(self):
        result = split("JEAN DUPONT\njean@example.com\n06 12 34 56 78\n")
        self.assertTrue(result.fallback)
        self.assertTrue(result.warnings)
        self.assertIn("identity", result.sections)

    def test_fallback_when_experience_missing(self):
        text = "JEAN DUPONT\n\nFORMATION\n2018 - 2020 : Master\n\nLANGUES\nFrançais\n"
        result = split(text)
        self.assertTrue(result.fallback)
        self.assertTrue(any("experience" in warning for warning in result.warnings))


if __name__ == "__main__":
    unittest.main()
