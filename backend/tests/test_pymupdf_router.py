"""Unit tests for the PyMuPDF router extractor and its reading-order helper.

These tests do not touch PostgreSQL and do not load the OCR models: the OCR
route is exercised through a patched ``_ocr_text`` so the routing/warning logic
is covered without a multi-second model load.
"""

from __future__ import annotations

import io
import unittest
from unittest.mock import patch

import pymupdf
from reportlab.pdfgen import canvas

from app.extractors import pymupdf_router as router
from app.extractors.errors import ExtractionError
from app.extractors.pdf_layout import Line, order_texts


def _pdf(text: str) -> bytes:
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer)
    y = 800
    for line in text.splitlines() or [""]:
        pdf.drawString(50, y, line)
        y -= 16
    pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def _image_only_pdf() -> bytes:
    from PIL import Image

    image = Image.new("RGB", (600, 800), "white")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    document = pymupdf.open()
    page = document.new_page(width=595, height=842)
    page.insert_image(page.rect, stream=buffer.getvalue())
    data = document.tobytes()
    document.close()
    return data


def _features(**overrides) -> router.PageFeatures:
    values = {
        "number": 1,
        "chars": 1000,
        "words": 150,
        "lines": 40,
        "alpha_share": 0.85,
        "cid_share": 0.0,
        "garbage_share": 0.0,
        "invisible_share": 0.0,
        "image_area": 0.0,
        "columns": 1,
        "tables": 0,
        "wide_gap_lines": 0.0,
        "rotation": 0,
    }
    values.update(overrides)
    return router.PageFeatures(**values)


class RoutingTests(unittest.TestCase):
    def test_clean_text_routes_digital(self) -> None:
        analysis = router.decide((_features(),))
        self.assertEqual(analysis.route, "digital")
        self.assertEqual(analysis.kind, "digital_simple")

    def test_scanned_page_routes_ocr(self) -> None:
        analysis = router.decide(
            (_features(chars=0, words=0, lines=0, image_area=1.0),)
        )
        self.assertEqual(analysis.route, "ocr")
        self.assertEqual(analysis.kind, "scanned")

    def test_invisible_layer_routes_ocr(self) -> None:
        analysis = router.decide(
            (
                _features(
                    chars=120,
                    invisible_share=0.9,
                    image_area=0.8,
                ),
            )
        )
        self.assertEqual(analysis.route, "ocr")
        self.assertEqual(analysis.kind, "scanned")

    def test_garbled_text_routes_ocr(self) -> None:
        analysis = router.decide((_features(cid_share=0.2),))
        self.assertEqual(analysis.route, "ocr")
        self.assertEqual(analysis.kind, "garbled")

    def test_complex_layout_stays_digital(self) -> None:
        analysis = router.decide((_features(columns=2),))
        self.assertEqual(analysis.route, "digital")
        self.assertEqual(analysis.kind, "digital_complex")


class ReadingOrderTests(unittest.TestCase):
    def test_main_column_is_emitted_before_sidebar(self) -> None:
        lines = [
            Line(50, 100, 300, 112, "body line one"),
            Line(360, 110, 540, 122, "side one"),
            Line(50, 120, 300, 132, "body line two"),
            Line(360, 130, 540, 142, "side two"),
            Line(50, 140, 300, 152, "body line three"),
            Line(360, 150, 540, 162, "side three"),
            Line(50, 160, 300, 172, "body line four"),
            Line(360, 170, 540, 182, "side four"),
        ]
        self.assertEqual(
            order_texts(lines, 600),
            [
                "body line one",
                "body line two",
                "body line three",
                "body line four",
                "side one",
                "side two",
                "side three",
                "side four",
            ],
        )

    def test_linear_document_keeps_input_order(self) -> None:
        lines = [
            Line(50, 100, 300, 112, "first"),
            Line(50, 120, 300, 132, "second"),
            Line(50, 140, 300, 152, "third"),
            Line(50, 160, 300, 172, "fourth"),
            Line(50, 180, 300, 192, "fifth"),
            Line(50, 200, 300, 212, "sixth"),
        ]
        self.assertEqual(
            order_texts(lines, 600),
            ["first", "second", "third", "fourth", "fifth", "sixth"],
        )


class ExtractorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.extractor = router.PyMuPdfRouterExtractor()

    def test_digital_pdf_uses_text_layer(self) -> None:
        result = self.extractor.extract(
            _pdf(
                "Sara Fassi\n"
                "Developpeuse Backend\n"
                "Email: sara.fassi@example.fr\n"
                "Python, FastAPI, PostgreSQL\n"
                "Experienced backend engineer."
            )
        )
        self.assertEqual(result["method"], "pymupdf_text_layer")
        self.assertEqual(result["warnings"], [])
        self.assertIn("sara.fassi@example.fr", result["text"])

    def test_scanned_pdf_uses_ocr_route(self) -> None:
        with patch.object(
            router,
            "_ocr_text",
            return_value=("Sara Fassi\nDeveloppeuse Backend\n" * 5, 0),
        ) as ocr:
            result = self.extractor.extract(_image_only_pdf())

        ocr.assert_called_once()
        self.assertEqual(result["method"], "rapidocr_fr_ppocrv6")
        self.assertIn("scanned_pdf", result["warnings"])
        self.assertNotIn("empty_or_short_text", result["warnings"])

    def test_short_digital_text_escalates_to_ocr(self) -> None:
        long_text = "Sara Fassi\nDeveloppeuse Backend\n" * 5
        with patch.object(
            router, "_ocr_text", return_value=(long_text, 0)
        ) as ocr:
            result = self.extractor.extract(_pdf("Hi"))

        ocr.assert_called_once()
        self.assertEqual(result["method"], "rapidocr_fr_ppocrv6")
        self.assertIn("ocr_fallback", result["warnings"])
        self.assertNotIn("empty_or_short_text", result["warnings"])
        self.assertEqual(result["text"], long_text)

    def test_blank_pdf_reports_empty_text(self) -> None:
        with patch.object(router, "_ocr_text", return_value=("", 0)):
            result = self.extractor.extract(_pdf(""))

        self.assertEqual(result["text"], "")
        self.assertIn("empty_or_short_text", result["warnings"])

    def test_empty_file_raises_stable_code(self) -> None:
        with self.assertRaises(ExtractionError) as caught:
            self.extractor.extract(b"")
        self.assertEqual(caught.exception.code, "empty_file")

    def test_invalid_pdf_raises_stable_code(self) -> None:
        with self.assertRaises(ExtractionError) as caught:
            self.extractor.extract(b"this is not a pdf")
        self.assertEqual(caught.exception.code, "invalid_pdf")

    def test_encrypted_pdf_raises_stable_code(self) -> None:
        from pypdf import PdfWriter

        buffer = io.BytesIO()
        writer = PdfWriter()
        writer.add_blank_page(width=595, height=842)
        writer.encrypt("secret")
        writer.write(buffer)

        with self.assertRaises(ExtractionError) as caught:
            self.extractor.extract(buffer.getvalue())
        self.assertEqual(caught.exception.code, "encrypted_pdf")


if __name__ == "__main__":
    unittest.main()
