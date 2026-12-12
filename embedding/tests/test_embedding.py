import unittest

from embedding.bm25 import build_index, search
from embedding.documents import make_documents, tokenize
from embedding.hybrid import hybrid_search, offer_queries, rrf_scores, search_offer


def sample_cvs():
    return [
        {
            "id": "cv_a",
            "identity": {"full_name": "A"},
            "summary": "Backend developer",
            "experiences": [
                {
                    "title": "Python Developer",
                    "company": "Acme",
                    "start": "2022",
                    "end": "2024",
                    "bullets": ["Built REST APIs with Django"],
                }
            ],
            "education": [
                {"degree": "Licence informatique", "institution": "UM5", "start_year": "2019", "end_year": "2022"}
            ],
            "skills": ["Python", "Django", "SQL"],
            "languages": [],
            "certifications": [],
        },
        {
            "id": "cv_b",
            "identity": {"full_name": "B"},
            "summary": "Data analyst",
            "experiences": [
                {
                    "title": "Data Analyst",
                    "company": "DataCorp",
                    "start": "2021",
                    "end": "2023",
                    "bullets": ["Built dashboards and SQL reports"],
                }
            ],
            "education": [
                {"degree": "Master data", "institution": "ENSIAS", "start_year": "2018", "end_year": "2020"}
            ],
            "skills": ["SQL", "Excel", "Power BI"],
            "languages": [],
            "certifications": [],
        },
    ]


class DocumentsTests(unittest.TestCase):
    def test_make_documents_builds_sections(self):
        docs = make_documents(sample_cvs()[0])
        self.assertIn("Python Developer", docs["experience"])
        self.assertIn("Django", docs["skills"])
        self.assertIn("Licence informatique", docs["education"])
        self.assertEqual(docs["projects"], "")
        self.assertNotIn("summary", docs)

    def test_make_documents_includes_projects_when_present(self):
        cv = dict(sample_cvs()[0])
        cv["projects"] = [
            {
                "name": "CV Matcher",
                "role": "Backend Developer",
                "description": "Built a matching API",
                "technologies": ["FastAPI", "PostgreSQL"],
                "bullets": ["Implemented ranking endpoint"],
            }
        ]
        docs = make_documents(cv)
        self.assertIn("CV Matcher", docs["projects"])
        self.assertIn("FastAPI", docs["projects"])
        self.assertIn("ranking endpoint", docs["projects"])

    def test_tokenize_normalizes_and_keeps_tech_tokens(self):
        tokens = tokenize("Développeur Node.js, C++, C# / SQL")
        self.assertIn("developpeur", tokens)
        self.assertIn("node.js", tokens)
        self.assertIn("c++", tokens)
        self.assertIn("c#", tokens)
        self.assertIn("sql", tokens)


class BM25Tests(unittest.TestCase):
    def test_build_index_and_search(self):
        cvs = sample_cvs() + [
            {
                "id": "cv_c",
                "identity": {"full_name": "C"},
                "summary": "Frontend developer",
                "experiences": [{"title": "Frontend Dev", "company": "WebCo", "start": "2020", "end": "2021", "bullets": ["Built React apps"]}],
                "education": [{"degree": "Licence web", "institution": "FST", "start_year": "2017", "end_year": "2020"}],
                "skills": ["JavaScript", "React", "CSS"],
                "languages": [],
                "certifications": [],
            }
        ]
        index = build_index(cvs)
        results = search(index, "Python Django API", "skills", top_k=3)
        self.assertEqual(results[0][0], "cv_a")
        self.assertGreater(results[0][1], results[1][1])


class HybridTests(unittest.TestCase):
    def test_rrf_scores_positive_only(self):
        scores = rrf_scores([("a", 1.0), ("b", 0.0), ("c", 0.5)])
        self.assertIn("a", scores)
        self.assertIn("c", scores)
        self.assertNotIn("b", scores)
        self.assertGreater(scores["a"], scores["c"])

    def test_offer_queries_contains_sections(self):
        offer = {
            "title": "Backend Engineer",
            "description": "Build APIs",
            "responsibilities": ["Design services"],
            "required_skills": ["Python", "SQL"],
            "preferred_skills": ["Docker"],
            "education": ["Bachelor CS"],
        }
        queries = offer_queries(offer)
        self.assertEqual(set(queries), {"experience", "projects", "skills", "education"})
        self.assertIn("Python", queries["skills"])
        self.assertIn("Backend Engineer", queries["experience"])
        self.assertIn("Python", queries["projects"])

    def test_hybrid_search_rejects_unsupported_fusion(self):
        bm25_index = build_index(sample_cvs())
        with self.assertRaises(ValueError):
            hybrid_search(bm25_index, None, None, "python", "skills", fusion="raw")

    def test_hybrid_search_validates_alpha(self):
        bm25_index = build_index(sample_cvs())
        with self.assertRaises(ValueError):
            hybrid_search(bm25_index, None, None, "python", "skills", alpha=2)

    def test_search_offer_validates_weights(self):
        bm25_index = build_index(sample_cvs())
        offer = {"title": "x", "description": "", "responsibilities": [], "required_skills": [], "preferred_skills": [], "education": []}
        with self.assertRaises(ValueError):
            search_offer(bm25_index, None, None, offer, weights={})
        with self.assertRaises(ValueError):
            search_offer(bm25_index, None, None, offer, weights={"experience": -1})


if __name__ == "__main__":
    unittest.main()
