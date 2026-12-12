"""Regex-only field tests: contact, lists, education, block splitting."""
from __future__ import annotations

import unittest

from hybrid import regex_fields as fields


class ContactTests(unittest.TestCase):
    def test_email(self):
        self.assertEqual(fields.email("mail: sara.fassi@yahoo.fr, ok"),
                         "sara.fassi@yahoo.fr")

    def test_moroccan_phone_formats(self):
        self.assertEqual(fields.phone("Tél +212 6 12 34 56 78"), "+212 6 12 34 56 78")
        self.assertEqual(fields.phone("00212612345678"), "00212612345678")
        self.assertEqual(fields.phone("0612345678"), "0612345678")

    def test_french_phone_formats(self):
        self.assertEqual(fields.phone("+33 6 12 34 56 78"), "+33 6 12 34 56 78")
        self.assertEqual(fields.phone("0145678901"), "0145678901")

    def test_year_range_is_not_a_phone(self):
        self.assertEqual(fields.phone("2018 - 2020"), "")

    def test_links(self):
        links = fields.links(
            "linkedin.com/in/sara-fassi and https://github.com/sfassi."
        )
        self.assertEqual(links["linkedin"], ["linkedin.com/in/sara-fassi"])
        self.assertEqual(links["github"], ["https://github.com/sfassi"])

    def test_city_prefers_contact_line(self):
        text = "ENCG Settat\nRue Mimousa\nCASABLANCA\n"
        self.assertEqual(fields.city(text), "Casablanca")

    def test_city_accent_insensitive(self):
        self.assertEqual(fields.city("ADRESSE: FES, MAROC"), "Fès")


class NameTests(unittest.TestCase):
    def test_valid_name(self):
        self.assertEqual(fields.full_name("SARA FASSI\n..."), ("SARA FASSI", True))

    def test_single_token_rejected(self):
        self.assertEqual(fields.full_name("SARA\n"), ("", False))

    def test_digits_rejected(self):
        self.assertEqual(fields.full_name("SARA 2\n"), ("", False))

    def test_job_title_rejected(self):
        self.assertEqual(fields.full_name("Développeur Backend\n"), ("", False))

    def test_email_rejected(self):
        self.assertEqual(fields.full_name("sara@example.com\n"), ("", False))


class ListTests(unittest.TestCase):
    def test_skills_split_on_all_separators(self):
        skills = fields.skills("Python, Django | Git; SQL\n• Docker")
        self.assertEqual(set(skills), {"Python", "Django", "Git", "SQL", "Docker"})

    def test_languages_keep_raw_level(self):
        languages = fields.languages(
            "Français : Très bon niveau\n"
            "Anglais: B2\n"
            "Arabe - natif\n"
            "Espagnol (A2)\n"
        )
        by_name = {row["name"]: row["level"] for row in languages}
        self.assertEqual(by_name["Français"], "Très bon niveau")
        self.assertEqual(by_name["Anglais"], "B2")
        self.assertEqual(by_name["Arabe"], "natif")
        self.assertEqual(by_name["Espagnol"], "A2")

    def test_languages_table_layout(self):
        languages = fields.languages("Arabe\nFrançais\nAnglais\nC1\nB2\nC2")
        self.assertEqual(
            [(row["name"], row["level"]) for row in languages],
            [("Arabe", "C1"), ("Français", "B2"), ("Anglais", "C2")],
        )

    def test_languages_inline_bullets(self):
        languages = fields.languages("• Français (C1) • Anglais (B2)")
        self.assertEqual(
            [(row["name"], row["level"]) for row in languages],
            [("Français", "C1"), ("Anglais", "B2")],
        )

    def test_certifications_one_per_line(self):
        certs = fields.certifications("• MOS Word\n• MOS Excel\n")
        self.assertEqual(certs, ["MOS Word", "MOS Excel"])


class EducationTests(unittest.TestCase):
    def test_clean_one_line_entries(self):
        result = fields.education(
            "2018 - 2020 : Master Informatique\n2015 - 2018 : Licence Informatique"
        )
        self.assertTrue(result.ok)
        self.assertEqual(len(result.entries), 2)
        self.assertEqual(result.entries[0]["start_year"], "2018")
        self.assertEqual(result.entries[0]["end_year"], "2020")
        self.assertEqual(result.entries[0]["degree"], "Master Informatique")

    def test_wrapped_entry_fails_for_llm(self):
        result = fields.education(
            "2021-2022 : Master Marketing\nNiveau M2, en cours de préparation."
        )
        self.assertFalse(result.ok)
        self.assertTrue(result.reason)

    def test_empty_section_fails(self):
        self.assertFalse(fields.education("   ").ok)


class BlockTests(unittest.TestCase):
    def test_date_led_blocks(self):
        text = (
            "05/2025 - Présent : Développeur Backend, OCP Group\n"
            "- Documentation\n"
            "09/2022 - 05/2025 : Développeur Full Stack, Dell\n"
            "- Docker"
        )
        blocks = fields.experience_blocks(text)
        self.assertEqual(len(blocks), 2)
        self.assertIn("OCP", blocks[0])
        self.assertIn("Dell", blocks[1])

    def test_title_first_block_is_not_cut(self):
        text = (
            "Développeur Backend\nOCP Group\n05/2025 - Présent\n- Documentation"
        )
        blocks = fields.experience_blocks(text)
        self.assertEqual(len(blocks), 1)
        self.assertIn("Développeur Backend", blocks[0])
        self.assertIn("05/2025", blocks[0])

    def test_blank_line_boundary(self):
        text = "Stage chez A\n\nStage chez B"
        self.assertEqual(len(fields.experience_blocks(text)), 2)


if __name__ == "__main__":
    unittest.main()
