"""Regex-only fields: identity, skills, languages, education, block splitting.

Nothing here calls a model. Every pattern comes from :mod:`hybrid.config`.

Design notes:

* contact fields are searched in the whole text, not only in the identity
  block, because sidebars often push the e-mail/phone to the bottom of the
  OCR reading order;
* ``full_name`` is the only field restricted to the identity block, and only
  its first non-empty line is considered (the spec's simple check);
* lists are split on newline, comma, bullet, pipe and semicolon;
* education succeeds only when *every* entry is a complete one-line
  ``year range + degree`` record. Otherwise the section goes to the LLM.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from syntax.preprocess import strip_accents

from . import config
from . import splitter


def digits(value: str) -> str:
    return re.sub(r"\D", "", value or "")


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------
def email(text: str) -> str:
    match = config.EMAIL_RE.search(text or "")
    return match.group(0) if match else ""


def phone(text: str) -> str:
    """First plausible Moroccan/French number, skipping dates and year ranges."""
    for pattern in config.PHONE_PATTERNS:
        for match in pattern.finditer(text or ""):
            candidate = match.group(0).strip(" .-")
            if config.YEAR_RANGE_RE.fullmatch(candidate):
                continue
            if config.MONTH_DATE_RE.search(candidate):
                continue
            count = len(digits(candidate))
            if config.PHONE_MIN_DIGITS <= count <= config.PHONE_MAX_DIGITS:
                return candidate
    return ""


def _clean_url(url: str) -> str:
    return url.rstrip(config.URL_TRAILING_CHARS)


def links(text: str) -> dict[str, list[str]]:
    """LinkedIn and GitHub URLs (kept in ``_meta``: the schema has no field)."""
    out: dict[str, list[str]] = {}
    for name, pattern in (("linkedin", config.LINKEDIN_RE),
                          ("github", config.GITHUB_RE)):
        found: list[str] = []
        seen: set[str] = set()
        for match in pattern.finditer(text or ""):
            value = _clean_url(match.group(0))
            if value and value.lower() not in seen:
                seen.add(value.lower())
                found.append(value)
        if found:
            out[name] = found
    return out


def city(text: str) -> str:
    """Best known city in the text (accent- and case-insensitive).

    A city on an address/contact line wins over a city mentioned in a school
    name ("ENCG - Settat"), which is the common source of false positives.
    """
    lines = (text or "").splitlines()
    best: tuple[int, int, int, str] | None = None
    for index, line in enumerate(lines):
        haystack = strip_accents(line).lower()
        window = strip_accents(" ".join(lines[max(0, index - 2):index + 1])).lower()
        contact = any(
            re.search(rf"(?<![a-z0-9]){re.escape(word)}(?![a-z0-9])", window)
            for word in config.CITY_CONTACT_WORDS
        )
        for alias, canonical in config.KNOWN_CITIES.items():
            match = re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])",
                              haystack)
            if not match:
                continue
            # Highest score first: contact line, then earliest line, then the
            # longest alias ("beni mellal" beats "mellal" if both existed).
            rank = (-int(contact), index, -len(alias))
            if best is None or rank < best[:3]:
                best = (*rank, canonical)
    return best[3] if best else ""


def full_name(identity_text: str) -> tuple[str, bool]:
    """First non-empty identity line if it passes the simple name check."""
    for line in (identity_text or "").splitlines():
        value = line.strip()
        if not value:
            continue
        tokens = value.split()
        if not config.NAME_MIN_TOKENS <= len(tokens) <= config.NAME_MAX_TOKENS:
            return "", False
        if any(char.isdigit() for char in value) or "@" in value:
            return "", False
        if not all(config.NAME_TOKEN_RE.match(token) for token in tokens):
            return "", False
        if any(strip_accents(token).lower() in config.NAME_STOPWORDS
               for token in tokens):
            return "", False
        return value, True
    return "", False


# ---------------------------------------------------------------------------
# Lists
# ---------------------------------------------------------------------------
def split_list(text: str) -> list[str]:
    """Split newline / comma / bullet / pipe / semicolon separated values."""
    out: list[str] = []
    for part in config.LIST_SPLIT_RE.split(text or ""):
        value = part.strip().strip(config.BULLET_GLYPHS + " \t:;,-–—.")
        value = re.sub(r"\s+", " ", value)
        if value:
            out.append(value)
    return out


def _plausible_skill(value: str) -> bool:
    if not value or len(value) > config.SKILL_MAX_CHARS:
        return False
    if "@" in value or value.lower().startswith(("http://", "https://", "www.")):
        return False
    tokens = value.split()
    if not 1 <= len(tokens) <= config.SKILL_MAX_WORDS:
        return False
    if strip_accents(tokens[-1]).lower() in config.DANGLING_WORDS:
        return False
    if config.LEVEL_ONLY_RE.match(value):
        return False
    if splitter.alias_for(value) is not None:
        return False
    return True


def skills(text: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in split_list(text):
        if not _plausible_skill(value):
            continue
        key = splitter.normalize(value)
        if key and key not in seen:
            seen.add(key)
            out.append(value)
    return out


def _language_name(value: str) -> str:
    value = value.strip(" \t:;,-–—|.()[]")
    value = re.sub(r"\s+", " ", value)
    if not value or len(value) > config.LANGUAGE_NAME_MAX_CHARS:
        return ""
    if any(char.isdigit() for char in value):
        return ""
    # Continuation of a parenthetical note, not a language name.
    if any(char in value for char in "\"'()[]"):
        return ""
    if len(value.replace(" ", "")) < 2:
        return ""
    if len(value.split()) > config.LANGUAGE_NAME_MAX_WORDS:
        return ""
    if splitter.alias_for(value) is not None:
        return ""
    return value


def _level(value: str) -> str:
    match = config.LEVEL_RE.search(value or "")
    return re.sub(r"\s+", " ", match.group(0)).strip() if match else ""


def languages(text: str) -> list[dict]:
    """``Nom (C1)``, ``Nom : bon niveau``, ``Nom - natif`` and table layouts."""
    out: list[dict] = []
    seen: set[str] = set()
    names_only: list[str] = []
    levels_only: list[str] = []

    def add(name: str, level: str) -> None:
        name = _language_name(name)
        if not name:
            return
        key = splitter.normalize(name)
        if not key or key in seen:
            return
        seen.add(key)
        out.append({"name": name, "level": (level or "").strip(" .,;:")})

    lines: list[str] = []
    for raw in (text or "").splitlines():
        value = raw.strip().strip(config.BULLET_GLYPHS + " \t")
        if not value:
            continue
        if any(separator in value for separator in "|·,;•●▪◦*"):
            lines.extend(part.strip() for part in
                         re.split(r"[|·,;•●▪◦*]", value) if part.strip())
        else:
            lines.append(value)

    for line in lines:
        if config.LEVEL_ONLY_RE.match(line):
            levels_only.append(line.strip(" .:"))
            continue

        explicit = re.match(r"^(?P<name>[^:–—]{1,35}?)\s*[:\-–—]\s*"
                            r"(?P<rest>.+)$", line)
        if explicit:
            name, rest = explicit.group("name"), explicit.group("rest")
            level = _level(rest)
            add(name, level)
            continue

        level = _level(line)
        if level:
            name = line[:config.LEVEL_RE.search(line).start()]
            add(name, level)
            continue

        if _language_name(line):
            names_only.append(line)

    if names_only and levels_only:
        for index, name in enumerate(names_only):
            add(name, levels_only[index] if index < len(levels_only) else "")
    else:
        for name in names_only:
            add(name, "")
    return out


def certifications(text: str) -> list[str]:
    """One cleaned line per certification, no model call."""
    out: list[str] = []
    seen: set[str] = set()
    for raw in (text or "").splitlines():
        value = raw.strip().strip(config.BULLET_GLYPHS + " \t")
        value = re.sub(r"\s+", " ", value).strip(" .;-")
        if not value or len(value) > 150 or value.endswith(":"):
            continue
        if splitter.is_underline(value) or splitter.alias_for(value):
            continue
        key = splitter.normalize(value)
        if key and key not in seen:
            seen.add(key)
            out.append(value)
    return out


# ---------------------------------------------------------------------------
# Education
# ---------------------------------------------------------------------------
@dataclass
class EducationExtraction:
    entries: list[dict] = field(default_factory=list)
    ok: bool = False
    reason: str = ""


def education(text: str) -> EducationExtraction:
    """Strict one-line ``year range + degree`` extraction.

    A single non-fitting line invalidates the whole section: partial regex
    output would silently drop or merge entries, so the caller sends the
    section to the LLM instead.
    """
    entries: list[dict] = []
    for raw in (text or "").splitlines():
        value = raw.strip().strip(config.BULLET_GLYPHS + " \t")
        if not value or splitter.is_underline(value):
            continue
        if splitter.alias_for(value):
            continue
        match = config.EDUCATION_ENTRY_RE.match(value)
        if not match:
            return EducationExtraction(
                reason=f"line does not fit the year/degree pattern: "
                       f"{value[:70]!r}"
            )
        degree = match.group("degree").strip(" .,;:–—-")
        if not degree:
            return EducationExtraction(reason="empty degree")
        entries.append({
            "degree": degree,
            "institution": "",
            "start_year": match.group("start"),
            "end_year": match.group("end"),
        })
    if not entries:
        return EducationExtraction(reason="empty education section")
    return EducationExtraction(entries=entries, ok=True)


# ---------------------------------------------------------------------------
# Experience blocks
# ---------------------------------------------------------------------------
def starts_with_date(line: str) -> bool:
    match = config.DATE_TOKEN_RE.search(line or "")
    return bool(match and match.start() <= config.DATE_START_WINDOW)


def experience_blocks(text: str) -> list[str]:
    """Split an experience section at blank lines and date-led lines.

    A date-led line only opens a new block when the current block already
    contains a date. That keeps a ``title / company / date`` layout together
    instead of cutting the title off its own dates.
    """
    blocks: list[str] = []
    current: list[str] = []

    def flush() -> None:
        if not current:
            return
        joined = "\n".join(current).strip()
        if len(joined) >= config.EXPERIENCE_MIN_CHARS and any(
                char.isalpha() for char in joined):
            blocks.append(joined)

    for raw in (text or "").splitlines():
        value = raw.strip()
        if not value:
            flush()
            current = []
            continue
        if current and starts_with_date(value) and any(
                config.DATE_TOKEN_RE.search(line) for line in current):
            flush()
            current = []
        current.append(value)
    flush()
    return blocks
