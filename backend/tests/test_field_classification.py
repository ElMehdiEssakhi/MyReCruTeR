"""CV domain classification helper: model, baseline fallback, off, isolation."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from app.config import Settings
from app.services import field_classification as classifier

SAMPLE = """Karim Benali
Developpeur Backend
karim.benali@example.com | +212 6 12 34 56 78
Experience professionnelle
Developpeur Backend - Societe X
01/2020 - 12/2024
Competences
Python, SQL, Docker
"""


class _FakeModel:
    classes_ = ("finance", "tech")

    def predict_proba(self, texts):
        return [[0.25, 0.75]]


class FieldClassificationTests(unittest.TestCase):
    def test_baseline_classifies_cv_text(self) -> None:
        settings = Settings(field_classifier_method="baseline")
        field, score = classifier.classify_text(SAMPLE, settings)
        self.assertEqual(field, "tech")
        self.assertGreater(score, 0.0)
        self.assertLessEqual(score, 1.0)

    def test_model_is_used_when_it_loads(self) -> None:
        with patch.object(classifier, "_load_model", return_value=_FakeModel()):
            self.assertEqual(
                classifier.classify_text(SAMPLE, Settings()), ("tech", 0.75)
            )

    def test_auto_falls_back_to_baseline_without_model(self) -> None:
        with patch.object(classifier, "_load_model", return_value=None):
            field, score = classifier.classify_text(SAMPLE, Settings())
        self.assertEqual(field, "tech")
        self.assertGreater(score, 0.0)

        forced = Settings(field_classifier_method="model")
        with patch.object(classifier, "_load_model", return_value=None):
            self.assertEqual(
                classifier.classify_text(SAMPLE, forced), (None, None)
            )

    def test_empty_text_and_off_switch(self) -> None:
        self.assertEqual(classifier.classify_text("  ", Settings()), (None, None))
        off = Settings(field_classifier_method="off")
        self.assertEqual(classifier.classify_text(SAMPLE, off), (None, None))

    def test_classifier_failures_never_raise(self) -> None:
        with patch.object(classifier, "_classifier", return_value=None):
            self.assertEqual(
                classifier.classify_text(SAMPLE, Settings()), (None, None)
            )

        def boom(_text):
            raise RuntimeError("boom")

        with patch.object(classifier, "_classifier", return_value=(boom, None)):
            self.assertEqual(
                classifier.classify_text(SAMPLE, Settings()), (None, None)
            )


if __name__ == "__main__":
    unittest.main()
