import json
import os
import tempfile
import unittest
from pathlib import Path

from field_classifier import cli, data, evaluate, predict, storage, synthetic
from field_classifier.anonymize import anonymize
from field_classifier.baseline import predict_baseline

SAMPLE = """Karim Benali
Développeur Backend
karim.benali@example.com | +212 6 12 34 56 78
Adresse : 12 rue des Fleurs, Rabat
Date de naissance : 01/02/1990
CIN : AB123456
Expérience professionnelle
Développeur Backend - Société X
01/2020 - 12/2024
Compétences
Python, SQL, Docker
"""


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        old = os.environ.get(storage.ENV)
        os.environ[storage.ENV] = str(self.dir)
        self.addCleanup(lambda: os.environ.pop(storage.ENV) if old is None
                        else os.environ.__setitem__(storage.ENV, old))

    def test_anonymize(self):
        out = anonymize(SAMPLE)
        for secret in ("Karim", "Benali", "@", "12 34 56", "Fleurs",
                       "1990", "AB123456"):
            self.assertNotIn(secret, out)
        self.assertIn("Python", out)
        self.assertIn("01/2020 - 12/2024", out)

    def test_baseline(self):
        self.assertEqual(predict_baseline(SAMPLE)[0], "tech")
        self.assertEqual(predict_baseline("Bonjour")[0], "other")

    def test_refuses_repo_and_missing_authorization(self):
        with self.assertRaises(SystemExit):
            storage.outside_repo(storage.REPO_ROOT / "data")
        with self.assertRaises(SystemExit):
            storage.require_authorization(self.dir)
        (self.dir / "authorization.json").write_text(json.dumps(
            {"approved": True}), encoding="utf-8")
        with self.assertRaises(SystemExit):
            storage.require_authorization(self.dir)

    def test_dedup(self):
        docs = [{"keys": {"a@x.ma"}, "shingles": {1}},
                {"keys": {"a@x.ma", "6"}, "shingles": {2}},
                {"keys": set(), "shingles": {3}}]
        self.assertEqual(len(data.group_candidates(docs)), 2)

    def test_rare_classes(self):
        rows = [{"label": c} for c in ["tech"] * 6 + ["hr"] * 6 + ["finance"] * 2]
        out, merged, aside = data.merge_rare(rows, 5)
        self.assertEqual((len(out), merged, len(aside)), (12, {"finance": 2}, 2))

    def test_end_to_end_reproducible(self):
        synthetic.generate(self.dir)
        first = evaluate.evaluate(self.dir)
        report = (self.dir / "reports" / "report.md").read_text("utf-8")
        self.assertEqual(first, evaluate.evaluate(self.dir))
        self.assertEqual(
            report, (self.dir / "reports" / "report.md").read_text("utf-8"))
        self.assertIn("SYNTHÉTIQUES", report)
        cli.main(["train"])
        result = predict.classify_text(SAMPLE)
        self.assertEqual(result["field"], "tech")
        self.assertTrue(0 <= result["score"] <= 1)
        self.assertIsNone(predict.classify_text("")["field"])

    def test_recommendation_rule(self):
        self.assertIn("KEEP", evaluate.recommend(0.2, 0.1, 0.3))
        self.assertIn("DROP", evaluate.recommend(-0.1, -0.2, 0.01))
        self.assertIn("LABEL", evaluate.recommend(0.1, -0.05, 0.2))


if __name__ == "__main__":
    unittest.main()
