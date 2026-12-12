import unittest
from unittest.mock import patch

from embedding.reranker import rerank, rerank_results


class FakeCrossEncoder:
    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def predict(self, pairs):
        self.calls.append(list(pairs))
        return self.scores


class RerankerTests(unittest.TestCase):
    def test_rerank_sorts_by_score_and_preserves_fields(self):
        fake = FakeCrossEncoder([0.1, 0.9, 0.5])
        docs = [
            {"id": "cv_a", "text": "python backend", "original_score": 0.2},
            {"id": "cv_b", "text": "python django api", "original_score": 0.1},
            {"id": "cv_c", "text": "data analyst", "original_score": 0.3},
        ]
        with patch("embedding.reranker.get_reranker", return_value=fake):
            out = rerank("python developer", docs, top_k=2)

        self.assertEqual([d["id"] for d in out], ["cv_b", "cv_c"])
        self.assertEqual(out[0]["original_score"], 0.1)
        self.assertAlmostEqual(out[0]["score"], 0.9)
        self.assertEqual(fake.calls[0][0], ("python developer", "python backend"))

    def test_rerank_empty(self):
        with patch("embedding.reranker.get_reranker") as get_model:
            self.assertEqual(rerank("q", []), [])
            get_model.assert_not_called()

    def test_rerank_validates_top_k(self):
        with self.assertRaises(ValueError):
            rerank("q", [{"id": "a", "text": "x"}], top_k=0)

    def test_rerank_results_builds_texts(self):
        fake = FakeCrossEncoder([0.2, 0.8])
        results = [("cv_a", 0.01, {"skills": 0.1}), ("cv_b", 0.02, {"skills": 0.2})]
        texts = {"cv_a": "alpha", "cv_b": "beta"}
        with patch("embedding.reranker.get_reranker", return_value=fake):
            out = rerank_results("query", results, texts, top_k=1)

        self.assertEqual(out[0]["id"], "cv_b")
        self.assertEqual(out[0]["original_score"], 0.02)
        self.assertEqual(out[0]["text"], "beta")


if __name__ == "__main__":
    unittest.main()
