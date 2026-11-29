"""Tests de la logique de routage (aucune extraction réelle, donc rapides).

    python -m unittest discover -s cv_pipeline/tests -v
"""
from __future__ import annotations

import unittest
from pathlib import Path

from cv_pipeline import detect, pipeline
from cv_pipeline.detect import Analysis, PageFeatures, decide


def page(**kw) -> PageFeatures:
    base = dict(number=1, chars=1000, words=150, lines=40, alpha_share=0.90,
                cid_share=0.0, garbage_share=0.0, invisible_share=0.0,
                image_area=0.0, columns=1, tables=0, wide_gap_lines=0.0, rotation=0)
    base.update(kw)
    return PageFeatures(**base)


class DecideTests(unittest.TestCase):
    def analyse(self, *pages: PageFeatures) -> Analysis:
        return decide(Path("x.pdf"), pages)

    def test_clean_single_column_goes_classic(self):
        self.assertEqual(self.analyse(page()).route, "classic")

    def test_two_columns_go_docling(self):
        a = self.analyse(page(columns=2))
        self.assertEqual((a.route, a.kind), ("docling", "digital_complex"))

    def test_table_goes_docling(self):
        a = self.analyse(page(tables=2))
        self.assertEqual(a.route, "docling")
        self.assertIn("tableau", a.reason)

    def test_wide_gaps_go_docling(self):
        self.assertEqual(self.analyse(page(wide_gap_lines=0.4)).route, "docling")

    def test_image_only_page_goes_ocr(self):
        a = self.analyse(page(chars=0, words=0, image_area=1.0))
        self.assertEqual((a.route, a.kind), ("docling_ocr", "scanned"))

    def test_near_blank_text_page_is_not_a_scan(self):
        # Fin de document natif : peu de texte, aucune image.
        a = self.analyse(page(chars=1523, tables=3), page(number=2, chars=48, words=6, image_area=0.0))
        self.assertEqual(a.route, "docling")

    def test_blank_page_with_image_alone_is_not_enough(self):
        # Petit logo + page presque vide : ce n'est pas un scan pleine page.
        a = self.analyse(page(chars=40, words=5, image_area=0.1))
        self.assertEqual(a.route, "classic")

    def test_invisible_layer_under_image_goes_ocr(self):
        a = self.analyse(page(chars=500, invisible_share=0.9, image_area=0.8))
        self.assertEqual((a.route, a.kind), ("docling_ocr", "scanned"))
        self.assertIn("invisible", a.reason)

    def test_cid_layer_goes_ocr(self):
        a = self.analyse(page(cid_share=0.3))
        self.assertEqual((a.route, a.kind), ("docling_ocr", "garbled"))

    def test_garbage_layer_goes_ocr(self):
        self.assertEqual(self.analyse(page(garbage_share=0.2)).route, "docling_ocr")

    def test_scan_wins_over_complexity(self):
        a = self.analyse(page(chars=0, words=0, image_area=1.0, tables=4, columns=3))
        self.assertEqual(a.route, "docling_ocr")

    def test_empty_document_is_safe(self):
        self.assertEqual(self.analyse().route, "docling_ocr")

    def test_rotated_page_is_reported(self):
        self.assertEqual(self.analyse(page(rotation=90)).evidence["rotated_pages"], 1)


class EscalationTests(unittest.TestCase):
    """Le routage se corrige après extraction si le texte est vide."""

    def setUp(self):
        self._extractors = dict(pipeline.EXTRACTORS)
        self._analyze = pipeline.analyze
        pipeline.analyze = lambda path: decide(Path(path), (page(),))

    def tearDown(self):
        pipeline.EXTRACTORS.clear()
        pipeline.EXTRACTORS.update(self._extractors)
        pipeline.analyze = self._analyze

    def test_escalates_when_classic_is_empty(self):
        pipeline.EXTRACTORS["classic"] = lambda path: ""
        pipeline.EXTRACTORS["docling_ocr"] = lambda path: "texte océrisé " * 10
        result = pipeline.run("x.pdf")
        self.assertEqual(result.requested_route, "classic")
        self.assertEqual(result.route, "docling_ocr")
        self.assertEqual(result.fallbacks, ["classic"])
        self.assertIsNone(result.error)
        self.assertIn("vide", result.notes[0])

    def test_escalates_on_exception(self):
        def boom(path):
            raise RuntimeError("boom")
        pipeline.EXTRACTORS["classic"] = boom
        pipeline.EXTRACTORS["docling_ocr"] = lambda path: "x" * 100
        result = pipeline.run("x.pdf")
        self.assertEqual(result.route, "docling_ocr")
        self.assertIsNone(result.error)
        self.assertIn("RuntimeError", result.notes[0])

    def test_reports_error_when_every_route_fails(self):
        pipeline.EXTRACTORS["classic"] = lambda path: ""
        pipeline.EXTRACTORS["docling_ocr"] = lambda path: ""
        result = pipeline.run("x.pdf")
        self.assertEqual(result.route, "docling_ocr")
        self.assertEqual(result.fallbacks, ["classic"])
        self.assertIn("docling_ocr", result.error or "")

    def test_no_escalation_when_text_is_usable(self):
        pipeline.EXTRACTORS["classic"] = lambda path: "y" * 200
        result = pipeline.run("x.pdf")
        self.assertEqual((result.route, result.fallbacks), ("classic", []))

    def test_force_overrides_detection(self):
        pipeline.EXTRACTORS["docling"] = lambda path: "z" * 200
        result = pipeline.run("x.pdf", force="docling")
        self.assertEqual((result.route, result.requested_route), ("docling", "docling"))


class ThresholdTests(unittest.TestCase):
    def test_scan_share_is_majority(self):
        docs = (page(chars=0, words=0, image_area=1.0), page(chars=1200))
        self.assertEqual(decide(Path("x.pdf"), docs).route, "docling_ocr")
        docs = (page(chars=0, words=0, image_area=1.0), page(), page())
        self.assertEqual(decide(Path("x.pdf"), docs).route, "classic")

    def test_constants_stay_coherent(self):
        self.assertLess(detect.MIN_SCAN_IMAGE_AREA, detect.IMAGE_DOMINANT_AREA)
        self.assertLess(detect.MIN_CHARS_PER_PAGE, detect.IMAGE_DOMINANT_MAX_CHARS)


if __name__ == "__main__":
    unittest.main()
