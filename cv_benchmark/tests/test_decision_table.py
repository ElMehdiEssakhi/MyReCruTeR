"""Tests du classement de la table de décision (aucune extraction réelle).

    python -m unittest discover -s cv_benchmark/tests -v
"""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import pandas as pd

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH))

_MODULE = BENCH / "06_decision_table.py"
_spec = importlib.util.spec_from_file_location("decision_table", _MODULE)
dt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dt)


def row(approach, cv_id, field_recall=0.5, token_f1=0.5, cer=0.5, time_s=1.0,
        template="one_column", kind="scan_light", error=None, n_chars=100) -> dict:
    return dict(cv_id=cv_id, template=template, kind=kind, approach=approach,
                field_recall=field_recall, field_recall_fuzzy=field_recall,
                token_f1=token_f1, cer=cer, time_s=time_s, error=error, n_chars=n_chars)


class RankTests(unittest.TestCase):
    def test_higher_field_recall_wins(self):
        cell = pd.DataFrame([row("good", "cv1", field_recall=0.9),
                             row("bad", "cv1", field_recall=0.4)])
        ranking, total = dt._rank(cell, "field_recall", 1.0)
        self.assertEqual(total, 1)
        self.assertEqual(ranking.index[0], "good")
        self.assertEqual(list(ranking.index), ["good", "bad"])

    def test_token_f1_breaks_field_recall_tie(self):
        cell = pd.DataFrame([row("precise", "cv1", field_recall=0.9, token_f1=0.9),
                             row("noisy", "cv1", field_recall=0.9, token_f1=0.6)])
        ranking, _ = dt._rank(cell, "field_recall", 1.0)
        self.assertEqual(ranking.index[0], "precise")

    def test_time_breaks_exact_ties(self):
        # Scores identiques : le gagnant est le plus rapide, pas le premier alphabétique.
        cell = pd.DataFrame([row("slow", "cv1", time_s=9.0),
                             row("fast", "cv1", time_s=0.5)])
        ranking, _ = dt._rank(cell, "field_recall", 1.0)
        self.assertEqual(ranking.index[0], "fast")

    def test_lower_cer_wins(self):
        cell = pd.DataFrame([row("clean", "cv1", cer=0.1),
                             row("dirty", "cv1", cer=0.4)])
        ranking, _ = dt._rank(cell, "cer", 1.0)
        self.assertEqual(ranking.index[0], "clean")

    def test_incomplete_candidate_is_ranked_last(self):
        # `partial` a un score parfait mais n'a mesuré qu'un PDF sur deux.
        cell = pd.DataFrame([
            row("partial", "cv1", field_recall=1.0),
            row("full", "cv1", field_recall=0.5),
            row("full", "cv2", field_recall=0.5),
        ])
        ranking, total = dt._rank(cell, "field_recall", 1.0)
        self.assertEqual(total, 2)
        self.assertEqual(ranking.index[0], "full")
        self.assertFalse(bool(ranking.loc["partial", "_eligible"]))
        self.assertTrue(bool(ranking.loc["full", "_eligible"]))

    def test_min_coverage_relaxes_eligibility(self):
        cell = pd.DataFrame([
            row("partial", "cv1", field_recall=1.0),
            row("full", "cv1", field_recall=0.5),
            row("full", "cv2", field_recall=0.5),
        ])
        ranking, _ = dt._rank(cell, "field_recall", 0.5)
        self.assertEqual(ranking.index[0], "partial")

    def test_errors_and_empty_texts_are_counted(self):
        cell = pd.DataFrame([
            row("a", "cv1", error="RuntimeError: boom"),
            row("a", "cv2", error=None, n_chars=0),
            row("a", "cv3", error=None, n_chars=200),
        ])
        ranking, _ = dt._rank(cell, "field_recall", 1.0)
        self.assertEqual(int(ranking.loc["a", "erreurs"]), 1)
        self.assertEqual(int(ranking.loc["a", "vides"]), 1)


class LoadTests(unittest.TestCase):
    def test_input_of_kind(self):
        self.assertEqual(dt.INPUT_OF_KIND.get("native", "native"), "digital")
        self.assertEqual(dt.INPUT_OF_KIND.get("scan_heavy", "scan_heavy"), "scan_heavy")


if __name__ == "__main__":
    unittest.main()
