"""Two-route PDF text extractor adapted from ``cv_pipeline``.

The reference pipeline sends each document to the cheapest route that can read
it:

- ``digital``: PyMuPDF's text layer, OCR disabled. Clean text is complete and
  much faster than rasterising the document.
- ``ocr``: pages are rendered with PyMuPDF at 200 dpi and read with RapidOCR
  (PP-OCRv6, French). This is the only route that can read a scan, an invisible
  text layer, or a garbled glyph layer.

Routing is measured per document, then corrected if the chosen route returns
less than 50 usable characters. The reference uses ``pdf2image`` for rendering;
this port renders with PyMuPDF directly, so no Poppler binary is required.

The output is the frozen backend contract: ``{text, method, warnings}``. Short
or empty text is reported through the ``empty_or_short_text`` warning, never
raised. Unreadable, encrypted or structurally broken files raise
``ExtractionError`` with a stable code.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

import pymupdf

from app.contracts.registry import register_extractor
from app.contracts.text import TextExtractionResult, TextExtractor
from app.extractors.errors import ExtractionError
from app.extractors.pdf_layout import Line, order_texts

# Below this, extraction is considered failed and the router escalates.
MIN_USABLE_CHARS = 50
# 200 dpi is enough for RapidOCR and keeps page rendering fast.
OCR_DPI = 200
# PP-OCRv6 default is Chinese; French keeps Latin words and accents intact.
OCR_LANG = "fr"

# ---------------------------------------------------------------------------
# Routing thresholds (ported from cv_pipeline/detect.py)
# ---------------------------------------------------------------------------
MIN_CHARS_PER_PAGE = 80
MIN_SCAN_IMAGE_AREA = 0.30
IMAGE_DOMINANT_AREA = 0.50
IMAGE_DOMINANT_MAX_CHARS = 300
INVISIBLE_TEXT_SHARE = 0.60
INVISIBLE_MIN_IMAGE = 0.40
SCANNED_PAGE_SHARE = 0.50

MAX_CID_SHARE = 0.02
MAX_GARBAGE_SHARE = 0.02
MIN_ALPHA_SHARE = 0.50

MIN_COLUMNS_COMPLEX = 2
MIN_TABLE_COMPLEX = 1
MIN_WIDE_GAP_LINES = 0.25

_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)
_GUTTER_RESOLUTION = 200

Route = Literal["digital", "ocr"]
Kind = Literal["scanned", "garbled", "digital_simple", "digital_complex"]

_METHODS: dict[Route, str] = {
    "digital": "pymupdf_text_layer",
    "ocr": "rapidocr_fr_ppocrv6",
}


@dataclass(frozen=True)
class PageFeatures:
    """Measurements for one page, without a verdict."""

    number: int
    chars: int
    words: int
    lines: int
    alpha_share: float
    cid_share: float
    garbage_share: float
    invisible_share: float
    image_area: float
    columns: int
    tables: int
    wide_gap_lines: float
    rotation: int

    @property
    def scan_like(self) -> bool:
        """True when the page is essentially an image with no usable text."""
        if self.chars < MIN_CHARS_PER_PAGE:
            return self.image_area >= MIN_SCAN_IMAGE_AREA
        if (
            self.image_area >= IMAGE_DOMINANT_AREA
            and self.chars < IMAGE_DOMINANT_MAX_CHARS
        ):
            return True
        return (
            self.invisible_share >= INVISIBLE_TEXT_SHARE
            and self.image_area >= INVISIBLE_MIN_IMAGE
        )

    @property
    def garbled(self) -> bool:
        """True when text exists but cannot be used as-is."""
        if self.chars < MIN_CHARS_PER_PAGE:
            return False
        if self.cid_share > MAX_CID_SHARE:
            return True
        if self.garbage_share > MAX_GARBAGE_SHARE:
            return True
        return self.alpha_share < MIN_ALPHA_SHARE

    @property
    def complex_layout(self) -> bool:
        """True when linear reading order is risky."""
        return (
            self.columns >= MIN_COLUMNS_COMPLEX
            or self.tables >= MIN_TABLE_COMPLEX
            or self.wide_gap_lines >= MIN_WIDE_GAP_LINES
        )


@dataclass(frozen=True)
class Analysis:
    """Routing verdict for a whole document."""

    kind: Kind
    route: Route
    reason: str
    evidence: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Geometric measurements
# ---------------------------------------------------------------------------
def _column_bands(
    words: list[tuple[float, float, float, float]],
    width: float,
    min_gap: float = 0.02,
    min_band_share: float = 0.08,
) -> int:
    """Count vertical bands separated by empty horizontal gutters."""
    if not words or width <= 0:
        return 1
    n = _GUTTER_RESOLUTION
    cover = [0] * n
    for x0, _, x1, _ in words:
        a = max(0, min(n - 1, int(x0 / width * n)))
        b = max(0, min(n - 1, int(x1 / width * n)))
        for i in range(a, b + 1):
            cover[i] += 1

    gaps: list[tuple[int, int]] = []
    run = 0
    for i, count in enumerate(cover):
        if count == 0:
            run += 1
            continue
        if run >= min_gap * n:
            gaps.append((i - run, i))
        run = 0
    if run >= min_gap * n:
        gaps.append((n - run, n))
    # Margins are not columns.
    gaps = [gap for gap in gaps if gap[0] > 0 and gap[1] < n]
    if not gaps:
        return 1

    bands, prev, total = [], 0, len(words)
    for a, b in gaps:
        bands.append((prev, a))
        prev = b
    bands.append((prev, n))
    kept = [
        band
        for band in bands
        if _words_in_band(words, width, band, n) >= min_band_share * total
    ]
    return max(1, len(kept))


def _words_in_band(
    words: list[tuple[float, float, float, float]],
    width: float,
    band: tuple[int, int],
    n: int,
) -> int:
    lo, hi = band[0] / n * width, band[1] / n * width
    return sum(1 for x0, _, x1, _ in words if x1 >= lo and x0 <= hi)


def _wide_gap_share(words: list[tuple], width: float) -> float:
    """Share of lines containing an abnormally wide horizontal gap."""
    by_line: dict[tuple[int, int], list[tuple]] = {}
    for x0, _, x1, _, word, block, line, *_ in words:
        by_line.setdefault((block, line), []).append((x0, x1, word))
    if not by_line:
        return 0.0

    suspicious = 0
    for items in by_line.values():
        items.sort()
        if len(items) < 2:
            continue
        span = items[-1][1] - items[0][0]
        gap = max(b[0] - a[1] for a, b in zip(items, items[1:]))
        if span > 0.35 * width and gap > 0.10 * width:
            suspicious += 1
    return suspicious / len(by_line)


def _char_shares(text: str, words: int) -> tuple[float, float, float]:
    stripped = [char for char in text if not char.isspace()]
    if not stripped:
        return 0.0, 0.0, 0.0
    letters = sum(1 for char in stripped if _LETTER.match(char))
    garbage = sum(
        1
        for char in stripped
        if unicodedata.category(char) in {"Cc", "Cf", "Co", "Cs"}
        or char == "\ufffd"
    )
    cid = text.count("(cid:") / max(1, words)
    return letters / len(stripped), cid, garbage / len(stripped)


def _invisible_share(page: pymupdf.Page, chars: int) -> float:
    """Share of text drawn in invisible mode (render mode 3)."""
    if chars <= 0:
        return 0.0
    try:
        trace = page.get_texttrace()
    except Exception:  # noqa: BLE001 - some exotic pages
        return 0.0
    hidden = 0
    for span in trace:
        if span.get("type") != 3:
            continue
        for char in span.get("chars", ()):
            try:
                hidden += len(char[0])
            except (TypeError, IndexError):
                hidden += 1
    return min(1.0, hidden / chars)


def page_features(page: pymupdf.Page) -> PageFeatures:
    """Measure one page. Never raises on an unreadable page."""
    width = page.rect.width or 1.0
    area = abs(page.rect) or 1.0
    text = page.get_text("text")
    chars = len(text.strip())
    words = list(page.get_text("words"))
    alpha, cid, garbage = _char_shares(text, len(words))

    image_area = 0.0
    for image in page.get_images(full=True):
        for rect in page.get_image_rects(image[0]):
            image_area += abs(rect) / area
    image_area = min(1.0, image_area)

    boxes = [(word[0], word[1], word[2], word[3]) for word in words]
    try:
        tables = len(page.find_tables().tables)
    except Exception:  # noqa: BLE001 - no table detector available
        tables = 0

    return PageFeatures(
        number=page.number + 1,
        chars=chars,
        words=len(words),
        lines=len({(word[5], word[6]) for word in words}),
        alpha_share=alpha,
        cid_share=cid,
        garbage_share=garbage,
        invisible_share=_invisible_share(page, chars),
        image_area=image_area,
        columns=_column_bands(boxes, width),
        tables=tables,
        wide_gap_lines=_wide_gap_share(words, width),
        rotation=page.rotation,
    )


# ---------------------------------------------------------------------------
# Routing decision
# ---------------------------------------------------------------------------
def decide(pages: tuple[PageFeatures, ...]) -> Analysis:
    """Choose ``digital`` or ``ocr`` from the page measurements."""
    if not pages:
        return Analysis("scanned", "ocr", "pdf sans page", {})

    scanned = sum(1 for page in pages if page.scan_like) / len(pages)
    garbled = sum(1 for page in pages if page.garbled) / len(pages)
    complex_pages = [
        page for page in pages if page.complex_layout and not page.scan_like
    ]

    evidence = {
        "scanned_page_share": round(scanned, 3),
        "garbled_page_share": round(garbled, 3),
        "chars_per_page": round(
            sum(page.chars for page in pages) / len(pages), 1
        ),
        "max_image_area": round(max(page.image_area for page in pages), 3),
        "max_invisible_share": round(
            max(page.invisible_share for page in pages), 3
        ),
        "max_cid_share": round(max(page.cid_share for page in pages), 3),
        "min_alpha_share": round(min(page.alpha_share for page in pages), 3),
        "max_columns": max(page.columns for page in pages),
        "tables": sum(page.tables for page in pages),
        "max_wide_gap_lines": round(
            max(page.wide_gap_lines for page in pages), 3
        ),
        "rotated_pages": sum(1 for page in pages if page.rotation),
    }

    if scanned >= SCANNED_PAGE_SHARE:
        page = max(pages, key=lambda item: (item.image_area, -item.chars))
        if (
            page.image_area >= IMAGE_DOMINANT_AREA
            and page.chars < IMAGE_DOMINANT_MAX_CHARS
        ):
            reason = "image without a usable text layer"
        elif page.invisible_share >= INVISIBLE_TEXT_SHARE:
            reason = "invisible text layer under an image"
        else:
            reason = "too little text per page"
        return Analysis("scanned", "ocr", reason, evidence)

    if garbled >= 0.5:
        page = max(pages, key=lambda item: item.cid_share)
        if page.cid_share > MAX_CID_SHARE:
            reason = "text layer made of glyphs (cid:)"
        elif page.garbage_share > MAX_GARBAGE_SHARE:
            reason = "replacement / control characters"
        else:
            reason = "too few letters for real text"
        return Analysis("garbled", "ocr", reason, evidence)

    if complex_pages:
        page = complex_pages[0]
        if page.tables:
            reason = f"table detected ({sum(p.tables for p in pages)} total)"
        elif page.columns >= MIN_COLUMNS_COMPLEX:
            reason = f"{page.columns} text columns"
        else:
            reason = "lines with a wide horizontal gap (non-linear reading)"
        return Analysis("digital_complex", "digital", reason, evidence)

    return Analysis(
        "digital_simple",
        "digital",
        "clean text layer, linear layout",
        evidence,
    )


def analyze(document: pymupdf.Document) -> Analysis:
    """Measure every page and return the routing verdict."""
    pages = tuple(page_features(page) for page in document)
    return decide(pages)


# ---------------------------------------------------------------------------
# Extraction routes
# ---------------------------------------------------------------------------
def _digital_text(document: pymupdf.Document) -> tuple[str, int]:
    """Extract the text layer, one visual line at a time, in reading order."""
    lines: list[str] = []
    failed_pages = 0
    for page in document:
        try:
            grouped: dict[tuple[int, int], tuple[list[float], list[str]]] = {}
            for word in page.get_text("words", sort=True):
                key = (word[5], word[6])
                if key not in grouped:
                    grouped[key] = (
                        [word[0], word[1], word[2], word[3]],
                        [word[4]],
                    )
                    continue
                box, words = grouped[key]
                box[0], box[1] = min(box[0], word[0]), min(box[1], word[1])
                box[2], box[3] = max(box[2], word[2]), max(box[3], word[3])
                words.append(word[4])

            page_lines = [
                Line(*box, " ".join(words)) for box, words in grouped.values()
            ]
            lines.extend(order_texts(page_lines, page.rect.width))
        except Exception:  # noqa: BLE001 - isolate a bad page
            failed_pages += 1
    return "\n".join(lines).strip(), failed_pages


@lru_cache(maxsize=1)
def _rapidocr():
    """Memoised OCR engine: model loading costs about one second."""
    from rapidocr import RapidOCR

    return RapidOCR(
        params={
            "Det.lang_type": OCR_LANG,
            "Rec.lang_type": OCR_LANG,
            "Global.log_level": "warning",
        }
    )


def _ocr_page(page: pymupdf.Page) -> list[str]:
    """Render one page and return its OCR lines in reading order."""
    import numpy as np
    from PIL import Image

    pixmap = page.get_pixmap(
        dpi=OCR_DPI, alpha=False, colorspace=pymupdf.csRGB
    )
    image = Image.frombytes(
        "RGB", (pixmap.width, pixmap.height), pixmap.samples
    )
    result = _rapidocr()(np.array(image))
    if result.boxes is None:
        return list(result.txts or ())

    lines: list[Line] = []
    for box, text in zip(result.boxes, result.txts or ()):
        xs = [point[0] for point in box]
        ys = [point[1] for point in box]
        lines.append(Line(min(xs), min(ys), max(xs), max(ys), text))
    return order_texts(lines, image.width)


def _ocr_text(document: pymupdf.Document) -> tuple[str, int]:
    """OCR a document page by page. Page failures are counted, not raised."""
    try:
        _rapidocr()
    except Exception as exc:  # noqa: BLE001 - model/runtime unavailable
        raise ExtractionError("ocr_unavailable") from exc

    lines: list[str] = []
    failed_pages = 0
    for page in document:
        try:
            lines.extend(_ocr_page(page))
        except Exception:  # noqa: BLE001 - isolate a bad page
            failed_pages += 1
    return "\n".join(lines).strip(), failed_pages


# ---------------------------------------------------------------------------
# Registered extractor
# ---------------------------------------------------------------------------
@register_extractor
class PyMuPdfRouterExtractor(TextExtractor):
    """Route a PDF to PyMuPDF text extraction or RapidOCR, then escalate."""

    name = "pymupdf_router"
    version = "0.1.0"

    def extract(self, pdf_bytes: bytes) -> TextExtractionResult:
        if not pdf_bytes:
            raise ExtractionError("empty_file")

        try:
            document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        except Exception as exc:  # pymupdf raises several unrelated classes
            raise ExtractionError("invalid_pdf") from exc

        with document:
            if document.needs_pass:
                try:
                    unlocked = document.authenticate("")
                except Exception:  # noqa: BLE001 - malformed encryption
                    unlocked = 0
                if not unlocked:
                    raise ExtractionError("encrypted_pdf")

            warnings: list[str] = []
            try:
                page_count = document.page_count
            except Exception as exc:  # noqa: BLE001 - malformed page tree
                raise ExtractionError("invalid_pdf") from exc
            if page_count <= 0:
                warnings.append("empty_or_short_text")
                return {
                    "text": "",
                    "method": _METHODS["digital"],
                    "warnings": warnings,
                }

            try:
                analysis = analyze(document)
            except Exception as exc:  # noqa: BLE001 - malformed page tree
                raise ExtractionError("invalid_pdf") from exc

            route: Route = analysis.route
            if route == "ocr":
                warnings.append(
                    "scanned_pdf"
                    if analysis.kind == "scanned"
                    else "garbled_text_layer"
                )

            text, failed = self._extract_route(document, route)
            if failed:
                warnings.append(f"page_extraction_failed:{failed}")

            if len(text) < MIN_USABLE_CHARS and route == "digital":
                warnings.append("ocr_fallback")
                text, failed = self._extract_route(document, "ocr")
                route = "ocr"
                if failed:
                    warnings.append(f"page_extraction_failed:{failed}")

            if len(text) < MIN_USABLE_CHARS:
                warnings.append("empty_or_short_text")

            return {
                "text": text,
                "method": _METHODS[route],
                "warnings": warnings,
            }

    @staticmethod
    def _extract_route(
        document: pymupdf.Document, route: Route
    ) -> tuple[str, int]:
        if route == "ocr":
            return _ocr_text(document)
        return _digital_text(document)
