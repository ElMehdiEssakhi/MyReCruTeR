"""Placeholder PDF text extractor.

This is intentionally simple: pypdf's text layer only. Scanned PDFs and
image-only pages produce the ``empty_or_short_text`` warning; the ingestion
pipeline then stops at ``needs_review`` and does not run a parser.

Replace this class with a real router/OCR extractor later. The only wiring
needed is ``EXTRACTOR=<name>``.
"""

from __future__ import annotations

import io
import logging

from pypdf import PdfReader

from app.contracts.registry import register_extractor
from app.contracts.text import TextExtractionResult, TextExtractor
from app.extractors.errors import ExtractionError

# pypdf logs raw header bytes on malformed files. Those bytes are document
# content, so keep the library quiet unless it is a real error.
logging.getLogger("pypdf").setLevel(logging.ERROR)


@register_extractor
class PypdfTextExtractor(TextExtractor):
    name = "pypdf"
    version = "0.1.0"

    MIN_CHARS = 50

    def extract(self, pdf_bytes: bytes) -> TextExtractionResult:
        if not pdf_bytes:
            raise ExtractionError("empty_file")

        warnings: list[str] = []
        try:
            reader = PdfReader(io.BytesIO(pdf_bytes), strict=False)
        except Exception as exc:  # pypdf raises several unrelated classes
            raise ExtractionError("invalid_pdf") from exc

        if reader.is_encrypted:
            try:
                unlocked = reader.decrypt("")
            except Exception as exc:
                raise ExtractionError("encrypted_pdf") from exc
            if not unlocked:
                raise ExtractionError("encrypted_pdf")

        pages: list[str] = []
        failed_pages = 0
        try:
            page_count = len(reader.pages)
        except Exception as exc:
            raise ExtractionError("invalid_pdf") from exc

        for page in reader.pages:
            try:
                pages.append(page.extract_text() or "")
            except Exception:
                failed_pages += 1
                pages.append("")

        if failed_pages:
            warnings.append(f"page_extraction_failed:{failed_pages}")

        text = "\n\n".join(pages).strip()
        if len(text) < self.MIN_CHARS:
            warnings.append("empty_or_short_text")

        return {
            "text": text,
            "method": "pypdf_text_layer",
            "warnings": warnings,
        }
