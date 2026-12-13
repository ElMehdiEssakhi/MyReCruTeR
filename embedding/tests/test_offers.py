"""Unit tests for the offer schema, normalisation and dictionaries."""

import unittest

from embedding.offers import (
    LanguageRequirement,
    Offer,
    SkillDictionary,
    fold,
    normalize_text,
    parse_degree,
    parse_languages,
    parse_years,
    redact_pii,
    stable_id,
)


class TextNormalisationTests(unittest.TestCase):
    def test_fold_strips_accents_and_case(self):
        self.assertEqual(fold("  Ingénieur  Données\n"), "ingenieur donnees")

    def test_fold_turns_apostrophes_into_spaces(self):
        self.assertEqual(fold("Diplôme d'ingénieur"), "diplome d ingenieur")

    def test_normalize_text_keeps_paragraphs_and_unifies_dashes(self):
        text = "A\u00a0B\r\n\r\n\r\nC\u2013D"
        self.assertEqual(normalize_text(text), "A B\n\nC-D")

    def test_redact_pii(self):
        clean, count = redact_pii("Contact a@b.com ou 06 12 34 56 78")
        self.assertEqual(count, 2)
        self.assertIn("[EMAIL]", clean)
        self.assertIn("[PHONE]", clean)
        self.assertNotIn("a@b.com", clean)


class YearsTests(unittest.TestCase):
    def test_range(self):
        years = parse_years("2 à 5 ans d'expérience")
        self.assertEqual((years.min_years, years.max_years), (2, 5))
        self.assertFalse(years.ambiguous)

    def test_plus(self):
        years = parse_years("3+ years of experience")
        self.assertEqual((years.min_years, years.max_years), (3, None))

    def test_minimum_word(self):
        years = parse_years("minimum 4 ans")
        self.assertEqual(years.min_years, 4)

    def test_less_than(self):
        years = parse_years("moins de 3 ans")
        self.assertEqual(years.max_years, 3)

    def test_slash_is_ambiguous(self):
        years = parse_years("2/3 ans d'expérience")
        self.assertTrue(years.ambiguous)
        self.assertIsNone(years.min_years)
        self.assertIsNone(years.max_years)

    def test_negated_range_is_not_a_requirement(self):
        years = parse_years("3/5 ans n'est pas nécessaire")
        self.assertTrue(years.negated)
        self.assertTrue(years.ambiguous)
        self.assertIsNone(years.min_years)

    def test_months_are_not_experience(self):
        years = parse_years("CDD 6 mois")
        self.assertIsNone(years.min_years)
        self.assertIsNone(years.max_years)


class DegreeTests(unittest.TestCase):
    def test_bac_range(self):
        degree = parse_degree("Bac+3 à Bac+5 en RH")
        self.assertEqual((degree.level_min, degree.level_max), ("bac+3", "bac+5"))
        self.assertFalse(degree.ambiguous)

    def test_slash_range_is_ambiguous_and_in_progress(self):
        degree = parse_degree("Bac+4/Bac+5 en cours")
        self.assertEqual((degree.level_min, degree.level_max), ("bac+4", "bac+5"))
        self.assertTrue(degree.ambiguous)
        self.assertTrue(degree.in_progress)

    def test_word_levels(self):
        self.assertEqual(parse_degree("Master ou diplôme d'ingénieur").level, "bac+5")
        self.assertEqual(parse_degree("Licence professionnelle").level, "bac+3")
        self.assertEqual(parse_degree("Doctorat").level, "phd")

    def test_msc_or_phd_is_a_range(self):
        degree = parse_degree("MSc or PhD in Computer Science")
        self.assertEqual((degree.level_min, degree.level_max), ("bac+5", "phd"))
        self.assertTrue(degree.ambiguous)


class LanguageTests(unittest.TestCase):
    def test_explicit_cefr(self):
        languages = parse_languages("English fluency (C1)")
        self.assertEqual(len(languages), 1)
        self.assertEqual(languages[0].language, "Anglais")
        self.assertEqual(languages[0].level, "C1")
        self.assertEqual(languages[0].level_source, "explicit")

    def test_inferred_level_and_requirement(self):
        languages = parse_languages(
            "Anglais courant obligatoire ; l'allemand serait un atout"
        )
        by_language = {language.language: language for language in languages}
        self.assertEqual(by_language["Anglais"].level, "B2")
        self.assertEqual(by_language["Anglais"].level_source, "inferred")
        self.assertEqual(by_language["Anglais"].requirement, "required")
        self.assertEqual(by_language["Allemand"].requirement, "preferred")
        self.assertEqual(by_language["Allemand"].level, "")


class SkillDictionaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dictionary = SkillDictionary.load()

    def canonicals(self, text):
        return [match.canonical for match in self.dictionary.find(text)]

    def test_canonical_and_unknown(self):
        found = self.canonicals("Python, SQL and dbt")
        self.assertIn("Python", found)
        self.assertIn("SQL", found)
        self.assertNotIn("dbt", found)

    def test_aliases(self):
        found = self.canonicals("We use JS and Postgres")
        self.assertIn("JavaScript", found)
        self.assertIn("PostgreSQL", found)

    def test_single_letter_skills_are_case_sensitive(self):
        found = self.canonicals("R and Go and C")
        self.assertIn("R", found)
        self.assertIn("Go", found)
        self.assertIn("C", found)

    def test_single_letter_skills_do_not_match_words(self):
        found = self.canonicals("Rémunération et Google")
        self.assertNotIn("R", found)
        self.assertNotIn("Go", found)

    def test_longest_match_wins(self):
        found = self.canonicals("Power BI")
        self.assertEqual(found, ["Power BI"])

    def test_french_canonical_names_keep_accents(self):
        self.assertIn("Contrôle de gestion", self.canonicals("contrôle de gestion"))
        self.assertIn("Comptabilité", self.canonicals("comptabilité"))
        self.assertIn(
            "Rapprochement bancaire", self.canonicals("rapprochements bancaires")
        )


class OfferTests(unittest.TestCase):
    def test_round_trip(self):
        offer = Offer(
            id="offer_test",
            title="Data Analyst",
            required_skills=("SQL", "Python"),
            min_years=2,
            max_years=4,
            languages=(
                LanguageRequirement(
                    language="Anglais",
                    level="B2",
                    level_source="explicit",
                    requirement="required",
                ),
            ),
            warnings=("ambiguous_years",),
        )
        restored = Offer.from_dict(offer.to_dict())
        self.assertEqual(restored.id, "offer_test")
        self.assertEqual(restored.required_skills, ("SQL", "Python"))
        self.assertEqual((restored.min_years, restored.max_years), (2, 4))
        self.assertEqual(restored.languages[0].language, "Anglais")
        self.assertEqual(restored.warnings, ("ambiguous_years",))

    def test_stable_id_ignores_case_and_whitespace(self):
        self.assertEqual(stable_id("Data  Analyst"), stable_id("data analyst"))


if __name__ == "__main__":
    unittest.main()
