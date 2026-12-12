"""Regex section splitter: CV text -> ``{canonical section: raw text}``.

The splitter is deliberately shape-based: a short, label-like line whose
normalised label is one of :data:`config.SECTION_ALIASES` opens a section
(aliases are matched case- and accent-insensitively). Everything before the
first header is the implicit ``identity`` block.

Two guards keep job titles out of the header logic:

* an unknown line only becomes an ``other`` header when it is mostly uppercase
  and appears *after* the first known section, so a name/tagline at the top of
  the page stays in identity;
* a known alias may be sentence case ("Stages et expériences professionnelles"),
  but an unknown Title Case line is never a header ("Développeur Backend").

Unknown uppercase headers are mapped to ``other`` and never merged into the
previous section.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

from syntax.preprocess import clean_line, strip_accents

from . import config


def normalize(value: str) -> str:
    """Lowercase, accent-free, punctuation-free comparison key."""
    value = strip_accents(value or "")
    value = re.sub(r"[^a-z0-9]+", " ", value.lower())
    return " ".join(value.split())


_ALIASES: dict[str, str] = {
    normalize(alias): section
    for section, aliases in config.SECTION_ALIASES.items()
    for alias in aliases
}


def alias_for(line: str) -> str | None:
    """Return the canonical section for a known label, else ``None``."""
    value = normalize(line)
    if not value or len(value.split()) > config.HEADER_MAX_WORDS:
        return None
    return _ALIASES.get(value)


def strip_markers(line: str) -> str:
    """Drop a trailing ``:`` / underline and surrounding spaces."""
    return config.TRAILING_MARKER_RE.sub("", (line or "").strip()).strip()


def is_underline(line: str) -> bool:
    return bool(config.UNDERLINE_ONLY_RE.match(line or ""))


def _letters(value: str) -> list[str]:
    return [char for char in value if char.isalpha()]


def upper_share(value: str) -> float:
    letters = _letters(value)
    if not letters:
        return 0.0
    return sum(char.isupper() for char in letters) / len(letters)


_CONNECTORS = frozenset({
    "et", "de", "des", "du", "la", "le", "les", "en", "of", "and", "the",
    "for", "a", "à", "au", "aux", "d'", "l'",
})


def is_title_case(value: str) -> bool:
    tokens = value.split()
    if not tokens:
        return False
    for token in tokens:
        if not token[0].isalpha():
            return False
        if token.lower() in _CONNECTORS:
            continue
        # "Centres d'Intérêt": the elided article is lowercase, the noun is not.
        if token[0].islower() and token[:2].lower() in {"d'", "l'"}:
            rest = token[2:]
            if rest[:1].isupper():
                continue
            return False
        if not token[0].isupper():
            return False
    return True


def label_shape(line: str) -> bool:
    """Short, label-like line (case not considered)."""
    value = strip_markers(line)
    if not value or len(value) > config.HEADER_MAX_CHARS:
        return False
    if any(char in value for char in "@|;!?\"«»"):
        return False
    if value.endswith((".", ",", ":")):
        return False
    tokens = value.split()
    if not 1 <= len(tokens) <= config.HEADER_MAX_WORDS:
        return False
    # Dates, phone numbers and bullets are content, not headers.
    if any(char.isdigit() for char in value):
        return False
    if config.BULLET_PREFIX_RE.match(line):
        return False
    return True


def header_shape(line: str) -> bool:
    """Short, label-like line whose case is uppercase or Title Case."""
    value = strip_markers(line)
    if not label_shape(line):
        return False
    return upper_share(value) >= config.HEADER_UPPER_SHARE or is_title_case(value)


def classify_header(line: str, *, allow_unknown: bool = True) -> str | None:
    """Return a canonical section name when ``line`` opens a section."""
    value = strip_markers(line)
    if not value or not label_shape(line):
        return None

    # Known aliases are matched case-insensitively: real CVs contain sentence
    # case headers such as "Stages et expériences professionnelles".
    section = alias_for(value)
    if section is not None:
        return section
    if not header_shape(line):
        return None

    if not allow_unknown:
        return None
    # Unknown headers: uppercase only, at least two words. A single all-caps
    # word is usually a name, a city or an acronym, not a section title.
    tokens = value.split()
    if upper_share(value) < config.HEADER_UPPER_SHARE:
        return None
    if len(tokens) < config.UNKNOWN_HEADER_MIN_WORDS:
        return None
    return config.OTHER


@dataclass
class SplitResult:
    """Result of :func:`split`."""

    sections: dict[str, str]
    found: list[str] = field(default_factory=list)
    headers: list[tuple[int, str, str]] = field(default_factory=list)
    fallback: bool = False
    warnings: list[str] = field(default_factory=list)

    @property
    def has_experience(self) -> bool:
        return bool(self.sections.get("experience", "").strip())

    def as_dict(self) -> dict:
        return {
            "sections": self.sections,
            "found": self.found,
            "fallback": self.fallback,
            "warnings": self.warnings,
        }


def _build_sections(
    lines: list[str], headers: list[tuple[int, str, str]]
) -> dict[str, str]:
    positions = {index: section for index, section, _ in headers}
    sections: dict[str, list[str]] = {config.IDENTITY: []}
    current = config.IDENTITY

    for index, line in enumerate(lines):
        if index in positions:
            current = positions[index]
            sections.setdefault(current, [])
            continue
        if is_underline(line):
            continue
        sections.setdefault(current, []).append(line)

    out: dict[str, str] = {}
    for name, block in sections.items():
        text = "\n".join(block).strip()
        if text:
            out[name] = text
    # Identity is always present in the contract, even when empty.
    out.setdefault(config.IDENTITY, "")
    return out


def split(text: str) -> SplitResult:
    """Split one CV text into canonical sections and decide the fallback."""
    lines = [clean_line(line) for line in (text or "").splitlines()]
    headers: list[tuple[int, str, str]] = []
    seen_known = False

    for index, line in enumerate(lines):
        if not line.strip() or is_underline(line):
            continue
        section = classify_header(line, allow_unknown=seen_known)
        if section is None:
            continue
        headers.append((index, section, line))
        if section != config.OTHER:
            seen_known = True

    sections = _build_sections(lines, headers)

    found: list[str] = []
    if sections.get(config.IDENTITY, "").strip():
        found.append(config.IDENTITY)
    for _, section, _ in headers:
        if section not in found:
            found.append(section)
    for name in config.SECTION_ORDER:
        if name in sections and name not in found:
            found.append(name)

    detected = {section for _, section, _ in headers
                if section != config.OTHER}

    warnings: list[str] = []
    fallback = len(detected) < 2 or "experience" not in detected
    if len(detected) < 2:
        warnings.append("fallback: fewer than 2 sections detected")
    if "experience" not in detected:
        warnings.append("fallback: no experience section detected")

    return SplitResult(
        sections=sections,
        found=found,
        headers=headers,
        fallback=fallback,
        warnings=warnings,
    )


def iter_headers(headers: Iterable[tuple[int, str, str]]) -> Iterable[str]:
    """Convenience helper for callers that only need the section names."""
    return (section for _, section, _ in headers)
