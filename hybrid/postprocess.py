"""Normalisation of the merged regex + LLM output.

The model is asked for *verbatim* strings. This module does the small,
deterministic cleanup:

* trim spaces and bullet glyphs;
* canonicalise "présent / en cours / now" to ``Présent``;
* reduce ``start_year`` / ``end_year`` to the four-digit year when one exists;
* drop empty rows, deduplicate experiences and list entries;
* coerce the result through :func:`syntax.schema.from_dict`, so the output has
  exactly the same shape as ``syntax`` and ``llm_parse``.

No field is invented here: an empty value stays empty.
"""
from __future__ import annotations

import re

from syntax.schema import from_dict

from . import config
from . import splitter

_CURRENT = frozenset({
    "present", "presente", "aujourd hui", "en cours", "actuel",
    "actuellement", "now", "current", "today", "ce jour",
})
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")


def clean_text(value) -> str:
    if value is None:
        return ""
    text = str(value).replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip().strip(config.BULLET_GLYPHS + " \t")


def normalize_date(value) -> str:
    """Keep the date as written, only trim and canonicalise "present"."""
    text = clean_text(value).strip(" .,;:-")
    text = text.replace("–", "-").replace("—", "-")
    if splitter.normalize(text) in _CURRENT:
        return "Présent"
    return text


def normalize_year(value) -> str:
    """``sept. 2019`` -> ``2019``; an unparseable value is kept verbatim."""
    text = clean_text(value).strip(" .,;:-")
    match = _YEAR_RE.search(text)
    return match.group(0) if match else text


def _unique(values: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        key = splitter.normalize(value)
        if value and key and key not in seen:
            seen.add(key)
            out.append(value)
    return out


def clean_experience(row: dict) -> dict:
    bullets = [clean_text(item) for item in (row.get("bullets") or [])]
    return {
        "title": clean_text(row.get("title")),
        "company": clean_text(row.get("company")),
        "start": normalize_date(row.get("start")),
        "end": normalize_date(row.get("end")),
        "bullets": _unique([item for item in bullets if item]),
    }


def clean_education(row: dict) -> dict:
    return {
        "degree": clean_text(row.get("degree")),
        "institution": clean_text(row.get("institution")),
        "start_year": normalize_year(row.get("start_year")),
        "end_year": normalize_year(row.get("end_year")),
    }


def experiences(rows: list[dict]) -> list[dict]:
    out: list[dict] = []
    seen: set[tuple[str, str, str, str]] = set()
    for row in rows:
        cleaned = clean_experience(row)
        if not any(cleaned.values()):
            continue
        key = (
            splitter.normalize(cleaned["title"]),
            splitter.normalize(cleaned["company"]),
            splitter.normalize(cleaned["start"]),
            splitter.normalize(cleaned["end"]),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(cleaned)
    return out


def education(rows: list[dict]) -> list[dict]:
    out: list[dict] = []
    seen: set[tuple[str, str, str, str]] = set()
    for row in rows:
        cleaned = clean_education(row)
        if not any(cleaned.values()):
            continue
        key = (
            splitter.normalize(cleaned["degree"]),
            splitter.normalize(cleaned["institution"]),
            cleaned["start_year"],
            cleaned["end_year"],
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(cleaned)
    return out


def skills(values: list[str]) -> list[str]:
    return _unique([clean_text(value) for value in values])


def languages(values: list[dict]) -> list[dict]:
    out: list[dict] = []
    seen: set[str] = set()
    for row in values:
        name = clean_text(row.get("name"))
        key = splitter.normalize(name)
        if not name or not key or key in seen:
            continue
        seen.add(key)
        out.append({
            "name": name,
            "level": clean_text(row.get("level")).strip(" .,;:"),
        })
    return out


def certifications(values: list[str]) -> list[str]:
    return _unique([clean_text(value) for value in values])


def document(data: dict) -> dict:
    """Coerce the merged dict to the shared schema (drops ``_meta``)."""
    return from_dict(data).to_dict()
