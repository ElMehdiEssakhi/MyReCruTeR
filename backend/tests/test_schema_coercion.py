"""Schema coercion must never raise and must never split strings into chars."""

from __future__ import annotations

import unittest

from app.schemas.cv import CV, coerce_cv
from app.schemas.meta import coerce_meta


class CoercionTests(unittest.TestCase):
    def test_root_non_object_returns_empty_cv_with_warning(self) -> None:
        warnings: list[str] = []
        cv = coerce_cv(["not", "an", "object"], warnings)
        self.assertIsInstance(cv, CV)
        self.assertEqual(cv.identity.full_name, "")
        self.assertTrue(warnings)

    def test_null_root_is_valid(self) -> None:
        warnings: list[str] = []
        cv = coerce_cv(None, warnings)
        self.assertEqual(cv.to_dict()["identity"]["email"], "")
        self.assertEqual(cv.to_dict()["experiences"], [])

    def test_wrong_identity_type_becomes_empty_object(self) -> None:
        warnings: list[str] = []
        cv = coerce_cv({"identity": "Sara Fassi"}, warnings)
        self.assertEqual(cv.identity.full_name, "")
        self.assertTrue(any(item.startswith("identity") for item in warnings))

    def test_string_for_list_is_one_item_never_characters(self) -> None:
        cv = coerce_cv({"skills": "Python", "identity": {"emails": "a@b.fr"}})
        self.assertEqual(cv.skills, ["Python"])
        self.assertEqual(cv.identity.emails, ["a@b.fr"])

    def test_number_for_list_becomes_one_string_item(self) -> None:
        cv = coerce_cv({"skills": 42})
        self.assertEqual(cv.skills, ["42"])

    def test_non_dict_items_in_object_lists_are_dropped(self) -> None:
        warnings: list[str] = []
        cv = coerce_cv(
            {
                "experiences": [
                    "not an object",
                    12,
                    {"title": "Engineer"},
                    None,
                ]
            },
            warnings,
        )
        self.assertEqual(len(cv.experiences), 1)
        self.assertEqual(cv.experiences[0].title, "Engineer")
        self.assertGreaterEqual(len(warnings), 3)

    def test_number_for_string_fields(self) -> None:
        cv = coerce_cv(
            {
                "identity": {"full_name": 123, "phone_e164": 33612345678},
                "education": [{"start_year": 2020, "end_year": 2022.0}],
            }
        )
        self.assertEqual(cv.identity.full_name, "123")
        self.assertEqual(cv.identity.phone_e164, "33612345678")
        self.assertEqual(cv.education[0].start_year, "2020")
        self.assertEqual(cv.education[0].end_year, "2022.0")

    def test_benchmark_certification_strings_become_objects(self) -> None:
        cv = coerce_cv({"certifications": ["AWS", "TOEIC"]})
        self.assertEqual([cert.name for cert in cv.certifications], ["AWS", "TOEIC"])

    def test_benchmark_phone_key_still_maps_to_phone_raw(self) -> None:
        cv = coerce_cv({"identity": {"phone": "+212 6 12 34 56 78"}})
        self.assertEqual(cv.identity.phone_raw, "+212 6 12 34 56 78")

    def test_bad_iso_date_is_null_with_warning(self) -> None:
        warnings: list[str] = []
        cv = coerce_cv(
            {"experiences": [{"start_iso": "2021-13", "end_iso": "2021-05"}]},
            warnings,
        )
        self.assertIsNone(cv.experiences[0].start_iso)
        self.assertEqual(cv.experiences[0].end_iso, "2021-05")
        self.assertTrue(any("start_iso" in item for item in warnings))

    def test_experience_type_and_current_are_coerced(self) -> None:
        cv = coerce_cv(
            {
                "experiences": [
                    {"type": "CDI", "is_current": "oui"},
                    {"type": "invented", "is_current": "maybe"},
                ]
            }
        )
        self.assertEqual(cv.experiences[0].type, "cdi")
        self.assertTrue(cv.experiences[0].is_current)
        self.assertIsNone(cv.experiences[1].type)
        self.assertFalse(cv.experiences[1].is_current)

    def test_cefr_is_only_accepted_from_known_levels(self) -> None:
        cv = coerce_cv(
            {
                "languages": [
                    {"name": "Français", "level": "courant", "level_cefr": "b2"},
                    {"name": "English", "level": "fluent", "level_cefr": "native"},
                ]
            }
        )
        self.assertEqual(cv.languages[0].level_cefr, "B2")
        self.assertIsNone(cv.languages[1].level_cefr)

    def test_bullets_string_for_list(self) -> None:
        cv = coerce_cv({"experiences": [{"bullets": "Did the thing"}]})
        self.assertEqual(cv.experiences[0].bullets, ["Did the thing"])

    def test_links_drop_bad_items_and_coerce_kind(self) -> None:
        cv = coerce_cv(
            {
                "identity": {
                    "links": [
                        "not a link",
                        {"kind": "linkedin", "url": "https://x"},
                        {"kind": "mastodon", "url": "https://y"},
                    ]
                }
            }
        )
        self.assertEqual(len(cv.identity.links), 2)
        self.assertEqual(cv.identity.links[1].kind, "other")

    def test_meta_malformed_input(self) -> None:
        warnings: list[str] = []
        meta = coerce_meta(
            {
                "sections_found": "contact",
                "llm_calls": "3",
                "llm_model": "numind/nuextract3:Q4_K_M",
                "fallback_used": "yes",
                "needs_review": "identity.email",
                "source_by_field": {"identity.email": "regex", "x": "made_up"},
                "warnings": None,
            },
            warnings,
        )
        self.assertEqual(meta.sections_found, ["contact"])
        self.assertEqual(meta.llm_calls, 3)
        self.assertEqual(meta.llm_model, "numind/nuextract3:Q4_K_M")
        self.assertTrue(meta.fallback_used)
        self.assertEqual(meta.needs_review, ["identity.email"])
        self.assertEqual(meta.source_by_field["identity.email"], "regex")
        self.assertEqual(meta.source_by_field["x"], "unknown")

    def test_meta_llm_model_must_be_a_string(self) -> None:
        meta = coerce_meta({"llm_model": 42})
        self.assertEqual(meta.llm_model, "")
        meta = coerce_meta({})
        self.assertEqual(meta.llm_model, "")

    def test_meta_non_object(self) -> None:
        warnings: list[str] = []
        meta = coerce_meta("bad", warnings)
        self.assertEqual(meta.needs_review, [])
        self.assertTrue(warnings)

    def test_deeply_wrong_payload_never_raises(self) -> None:
        payload = {
            "identity": {"links": [1, [], {}, {"url": 5}]},
            "experiences": [{"bullets": [1, None, {"x": 1}]}],
            "projects": "project",
            "education": [{"degree": {"nested": True}}],
            "languages": [{"name": 12, "level_cefr": 2}],
            "certifications": [1, "ok"],
        }
        warnings: list[str] = []
        cv = coerce_cv(payload, warnings)
        self.assertIsInstance(cv, CV)
        self.assertTrue(warnings)


if __name__ == "__main__":
    unittest.main()
