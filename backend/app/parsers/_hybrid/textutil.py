"""Text normalisation helpers vendored from ``syntax.preprocess``.

Only the two functions the hybrid splitter/fields use are kept:
``clean_line`` and ``strip_accents``.
"""

from __future__ import annotations

import re
import unicodedata

_DASHES = {
    "\u2010": "-",
    "\u2011": "-",
    "\u2012": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u2212": "-",
}
_QUOTES = {"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"'}


def clean_line(line: str) -> str:
    """Normalise one line without changing its readable content."""
    line = unicodedata.normalize("NFKC", line or "")
    for src, dst in {**_DASHES, **_QUOTES, "\u00a0": " "}.items():
        line = line.replace(src, dst)
    # Some OCR reads the range dash in "2021 - 2024" as a tilde.
    line = re.sub(r"(?<=\d)\s*[~≈]\s*(?=\d)", " - ", line)
    # OCR often confuses the final "I" of "Power BI" with "l" or "1".
    line = re.sub(r"\bPower\s*B[l1|]\b", "Power BI", line)
    line = re.sub(r"[ \t]+", " ", line)
    return line.strip()


def strip_accents(text: str) -> str:
    """Lowercase without accents, for comparing values."""
    text = unicodedata.normalize("NFKD", text or "")
    return "".join(c for c in text if not unicodedata.combining(c)).lower()
