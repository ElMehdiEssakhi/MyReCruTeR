"""Tests de la logique de routage (aucune extraction réelle, donc rapides).

    python -m unittest discover -s cv_pipeline/tests -v
"""
from __future__ import annotations

import unittest
from pathlib import Path

from cv_pipeline import detect, pipeline
from cv_pipeline.detect import (Analysis, PageFeatures, analyze, decide,
                                image_analysis, is_image)


def page(**kw) -> PageFeatures:
    base = dict(number=1, chars=1000, words=150, lines=40, alpha_share=0.90,
                cid_share=0.0, garbage_share=0.0, invisible_share=0.0,
                image_area=0.0, columns=1, tables=0, wide_gap_lines=0.0, rotation=0)
    base.update(kw)
    return PageFeatures(**base)


class DecideTests(unittest.TestCase):
    def analyse(self, *pages: PageFeatures) -> Analysis:
        return decide(Path("x.pdf"), pages)

    def test_clean_single_column_goes_digital(self):
        self.assertEqual(self.analyse(page()).route, "digital")

    def test_two_columns_stay_digital_but_are_flagged(self):
        a = self.analyse(page(columns=2))
        self.assertEqual((a.route, a.kind), ("digital", "digital_complex"))
        self.assertIn("colonnes", a.reason)

    def test_table_stays_digital_but_is_flagged(self):
        a = self.analyse(page(tables=2))
        self.assertEqual((a.route, a.kind), ("digital", "digital_complex"))
        self.assertIn("tableau", a.reason)

    def test_wide_gaps_stay_digital_but_are_flagged(self):
        self.assertEqual(self.analyse(page(wide_gap_lines=0.4)).route, "digital")

    def test_image_only_page_goes_ocr(self):
        a = self.analyse(page(chars=0, words=0, image_area=1.0))
        self.assertEqual((a.route, a.kind), ("ocr", "scanned"))

    def test_near_blank_text_page_is_not_a_scan(self):
        # Fin de document natif : peu de texte, aucune image.
        a = self.analyse(page(chars=1523, tables=3), page(number=2, chars=48, words=6, image_area=0.0))
        self.assertEqual(a.route, "digital")

    def test_blank_page_with_image_alone_is_not_enough(self):
        # Petit logo + page presque vide : ce n'est pas un scan pleine page.
        a = self.analyse(page(chars=40, words=5, image_area=0.1))
        self.assertEqual(a.route, "digital")

    def test_invisible_layer_under_image_goes_ocr(self):
        a = self.analyse(page(chars=500, invisible_share=0.9, image_area=0.8))
        self.assertEqual((a.route, a.kind), ("ocr", "scanned"))
        self.assertIn("invisible", a.reason)

    def test_cid_layer_goes_ocr(self):
        a = self.analyse(page(cid_share=0.3))
        self.assertEqual((a.route, a.kind), ("ocr", "garbled"))

    def test_garbage_layer_goes_ocr(self):
        self.assertEqual(self.analyse(page(garbage_share=0.2)).route, "ocr")

    def test_scan_wins_over_complexity(self):
        a = self.analyse(page(chars=0, words=0, image_area=1.0, tables=4, columns=3))
        self.assertEqual(a.route, "ocr")

    def test_empty_document_is_safe(self):
        self.assertEqual(self.analyse().route, "ocr")

    def test_rotated_page_is_reported(self):
        self.assertEqual(self.analyse(page(rotation=90)).evidence["rotated_pages"], 1)


class ImageTests(unittest.TestCase):
    """Un fichier image est un document comme un autre, sans couche texte."""

    def test_image_suffixes_are_recognized(self):
        for name in ("cv.jpg", "cv.JPEG", "cv.png", "cv.webp", "cv.tif", "cv.TIFF"):
            self.assertTrue(is_image(name), name)
        for name in ("cv.pdf", "cv.txt", "cv", "cv.jpg.pdf"):
            self.assertFalse(is_image(name), name)

    def test_image_goes_ocr_without_opening_the_file(self):
        # Aucun fichier n'existe : analyze() ne doit pas essayer de l'ouvrir.
        a = analyze("does-not-exist.jpg")
        self.assertEqual((a.route, a.kind), ("ocr", "scanned"))
        self.assertEqual(a.evidence["source"], "image")
        self.assertIn("image", a.reason)
        self.assertEqual(a.chars_per_page, 0)

    def test_image_analysis_matches_decide_contract(self):
        a = image_analysis("photo.webp")
        self.assertEqual(a.path, Path("photo.webp"))
        self.assertEqual(len(a.pages), 1)
        self.assertEqual(a.pages[0].image_area, 1.0)

    def test_pipeline_routes_image_to_ocr(self):
        original = dict(pipeline.EXTRACTORS)
        pipeline.EXTRACTORS["ocr"] = lambda path: "texte océrisé " * 30
        try:
            result = pipeline.run("photo.webp")
        finally:
            pipeline.EXTRACTORS.clear()
            pipeline.EXTRACTORS.update(original)
        self.assertEqual((result.route, result.requested_route), ("ocr", "ocr"))
        self.assertEqual(result.kind, "scanned")
        self.assertFalse(result.fallbacks)
        self.assertIsNone(result.error)

    def test_cli_directory_keeps_pdfs_and_images(self):
        import tempfile

        from cv_pipeline import cli

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("a.pdf", "b.jpg", "c.webp", "d.txt"):
                (root / name).write_bytes(b"")
            names = [p.name for p in cli._paths([str(root)])]
        self.assertEqual(names, ["a.pdf", "b.jpg", "c.webp"])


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

    def test_escalates_when_digital_is_empty(self):
        pipeline.EXTRACTORS["digital"] = lambda path: ""
        pipeline.EXTRACTORS["ocr"] = lambda path: "texte océrisé " * 10
        result = pipeline.run("x.pdf")
        self.assertEqual(result.requested_route, "digital")
        self.assertEqual(result.route, "ocr")
        self.assertEqual(result.fallbacks, ["digital"])
        self.assertIsNone(result.error)
        self.assertIn("vide", result.notes[0])

    def test_escalates_on_exception(self):
        def boom(path):
            raise RuntimeError("boom")
        pipeline.EXTRACTORS["digital"] = boom
        pipeline.EXTRACTORS["ocr"] = lambda path: "x" * 100
        result = pipeline.run("x.pdf")
        self.assertEqual(result.route, "ocr")
        self.assertIsNone(result.error)
        self.assertIn("RuntimeError", result.notes[0])

    def test_reports_error_when_every_route_fails(self):
        pipeline.EXTRACTORS["digital"] = lambda path: ""
        pipeline.EXTRACTORS["ocr"] = lambda path: ""
        result = pipeline.run("x.pdf")
        self.assertEqual(result.route, "ocr")
        self.assertEqual(result.fallbacks, ["digital"])
        self.assertIn("ocr", result.error or "")

    def test_no_escalation_when_text_is_usable(self):
        pipeline.EXTRACTORS["digital"] = lambda path: "y" * 200
        result = pipeline.run("x.pdf")
        self.assertEqual((result.route, result.fallbacks), ("digital", []))

    def test_force_overrides_detection(self):
        pipeline.EXTRACTORS["ocr"] = lambda path: "z" * 200
        result = pipeline.run("x.pdf", force="ocr")
        self.assertEqual((result.route, result.requested_route), ("ocr", "ocr"))


class ThresholdTests(unittest.TestCase):
    def test_scan_share_is_majority(self):
        docs = (page(chars=0, words=0, image_area=1.0), page(chars=1200))
        self.assertEqual(decide(Path("x.pdf"), docs).route, "ocr")
        docs = (page(chars=0, words=0, image_area=1.0), page(), page())
        self.assertEqual(decide(Path("x.pdf"), docs).route, "digital")

    def test_constants_stay_coherent(self):
        self.assertLess(detect.MIN_SCAN_IMAGE_AREA, detect.IMAGE_DOMINANT_AREA)
        self.assertLess(detect.MIN_CHARS_PER_PAGE, detect.IMAGE_DOMINANT_MAX_CHARS)


if __name__ == "__main__":
    unittest.main()
