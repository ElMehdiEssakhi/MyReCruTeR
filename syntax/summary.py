"""Résumé / profil : le paragraphe qui suit le titre ``Profil`` / ``Summary``."""
from __future__ import annotations

from . import contact, sections
from .headings import Heading
from .preprocess import clean_line, strip_glyphs


def _is_contact_line(line: str) -> bool:
    if "@" in line or contact.EMAIL_RE.search(line):
        return True
    if contact.phone(line):
        return True
    if any(g in line for g in "✉☎⌂"):
        return True
    # Colonne latérale fusionnée : « Paris, France » atterrit dans le profil.
    return contact._city_pair(line) is not None


def extract(lines: list[str], hs: list[Heading]) -> str:
    blocks = sections.ranges(lines, hs).get("summary", [])
    if not blocks:
        return ""
    parts: list[str] = []
    for _, line in blocks[0]:
        if _is_contact_line(line):
            continue
        value = strip_glyphs(line).strip()
        if value:
            parts.append(value)
    return clean_line(" ".join(parts))
