"""Tests for the field-level offer evaluator (not for parser accuracy)."""

import unittest

from embedding.offer_eval import _scalar_correct, _set_metrics, evaluate
from embedding.offers import SkillDictionary


class OfferEvalTests(unittest.TestCase):
    def test_set_metrics_detects_missing_skill(self):
        metrics = _set_metrics(["Python", "SQL"], ["Python"])
        self.assertEqual(metrics["tp"], 1)
        self.assertEqual(metrics["recall"], 0.5)
        self.assertLess(metrics["f1"], 1.0)

    def test_set_metrics_empty_both_sides_is_perfect(self):
        metrics = _set_metrics([], [])
        self.assertEqual(metrics["precision"], 1.0)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["f1"], 1.0)

    def test_scalar_comparison_is_case_and_space_insensitive(self):
        self.assertTrue(
            _scalar_correct(
                {"title": "Data  Analyst"}, {"title": "data analyst"}, "title"
            )
        )
        self.assertTrue(
            _scalar_correct(
                {"salary": "45–55 k€"}, {"salary": "45-55k€"}, "salary"
            )
        )

    def test_full_synthetic_run(self):
        summary = evaluate(
            "embedding/data/ads/synthetic/gold",
            "embedding/data/ads/synthetic",
            dictionary=SkillDictionary.load(),
        )
        self.assertEqual(summary["n"], 5)
        self.assertIn("required", summary["skills"])
        self.assertIn("per_offer", summary)


if __name__ == "__main__":
    unittest.main()
