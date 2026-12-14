"""Offer text normalisation helpers (ported from the ``embedding`` prototype).

Skill and degree dictionaries are *injected* by the caller: the offers
service loads them from the ``skills`` / ``education_degree_map`` tables, so
this module stays independent of the database and of any data file.

Nothing in this module calls an LLM or the network.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

SCHEMA_VERSION = "1"
PARSER_VERSION = "0.2"

# ---------------------------------------------------------------------------
# Text normalisation
# ---------------------------------------------------------------------------

_DASHES = "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"
_QUOTES = "\u2018\u2019\u201a\u201b\u201c\u201d\u201e\u201f"

_DASH_TABLE = {ord(ch): "-" for ch in _DASHES}
_QUOTE_TABLE = {ord(ch): "'" for ch in "\u2018\u2019\u201a\u201b"}
_QUOTE_TABLE.update({ord(ch): '"' for ch in "\u201c\u201d\u201e\u201f"})


def fold(text: str) -> str:
    """Lowercase, strip accents, collapse whitespace. Used for matching only."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.replace("\u00a0", " ").replace("\u202f", " ")
    text = text.translate(_DASH_TABLE).translate(_QUOTE_TABLE)
    text = text.replace("'", " ")
    text = text.lower()
    return re.sub(r"\s+", " ", text).strip()


def normalize_text(text: str) -> str:
    """Normalise Unicode and whitespace while preserving line structure."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ").replace("\u202f", " ")
    text = text.translate(_DASH_TABLE).translate(_QUOTE_TABLE)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    out: list[str] = []
    blank = False
    for line in lines:
        if line:
            out.append(line)
            blank = False
        elif not blank:
            out.append("")
            blank = True
    return "\n".join(out).strip()


# Ad text is often pasted from Markdown (job boards, README files, e-mails).
# Headings and emphasis markers break the line-shape heuristics, so they are
# removed once, before any section/field extraction.
_MD_HEADING = re.compile(r"^\s{0,3}#{1,6}\s*")
_MD_BOLD = re.compile(r"(\*\*|__)(.+?)\1")
_MD_ITALIC = re.compile(r"(?<![\w*])\*(?![\s*])(.+?)(?<![\s*])\*(?![\w*])")
_MD_STRAY = re.compile(r"\*{2,}")


def strip_markdown(text: str) -> str:
    """Drop Markdown heading/emphasis markers while keeping line structure.

    A Markdown bullet (``* item``) is left alone: only marker runs attached to
    text (``**Salary:**``, ``## Missions``) are removed.
    """
    out: list[str] = []
    for line in text.splitlines():
        line = _MD_HEADING.sub("", line)
        line = _MD_BOLD.sub(r"\2", line)
        line = _MD_ITALIC.sub(r"\1", line)
        line = _MD_STRAY.sub("", line)
        out.append(line.rstrip())
    return "\n".join(out).strip()


_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(
    r"(?<![\d+])(?:0\d(?:[ .\-]?\d{2}){4}|\+\d{1,3}(?:[ .\-]?\d){6,12})(?![\d+])"
)


def redact_pii(text: str) -> tuple[str, int]:
    """Replace e-mail addresses and phone numbers. Returns (text, count)."""
    count = 0

    def _sub(match: re.Match[str]) -> str:
        nonlocal count
        count += 1
        return "[EMAIL]" if "@" in match.group(0) else "[PHONE]"

    text = _EMAIL_RE.sub(_sub, text)
    text = _PHONE_RE.sub(_sub, text)
    return text, count


def _clause_around(text: str, start: int, end: int) -> str:
    """Return the comma/sentence/line delimited clause containing [start, end)."""
    left = 0
    for match in re.finditer(r"[,.;\n]", text[:start]):
        left = match.end()
    right = len(text)
    for match in re.finditer(r"[,.;\n]", text[end:]):
        right = end + match.start()
        break
    return text[left:right].strip()


# ---------------------------------------------------------------------------
# Years of experience
# ---------------------------------------------------------------------------

_YEARS_RANGE = re.compile(
    r"(?<!\d)(?P<a>\d{1,2})\s*(?P<sep>a|to|-|/)\s*(?P<b>\d{1,2})\s*(?:ans?|annees?|years?)(?!\w)"
)
_YEARS_MIN_WORD = re.compile(
    r"(?:minimum|min\.?|at least|au moins)\s*(?P<a>\d{1,2})\s*(?:ans?|annees?|years?)"
)
_YEARS_MIN_SUFFIX = re.compile(
    r"(?<!\d)(?P<a>\d{1,2})\s*(?:ans?|annees?|years?)\s*(?:minimum|min\.?|et plus|\+)"
)
_YEARS_PLUS = re.compile(r"(?<!\d)(?P<a>\d{1,2})\s*\+\s*(?:ans?|annees?|years?)")
_YEARS_MAX = re.compile(
    r"(?:moins de|less than|under)\s*(?P<a>\d{1,2})\s*(?:ans?|annees?|years?)"
)
_YEARS_PLAIN = re.compile(r"(?<!\d)(?P<a>\d{1,2})\s*(?:ans?|annees?|years?)(?!\w)")

_NEGATED_EXPERIENCE = re.compile(
    r"pas (?:necessaire|requis|exige|demande)|pas besoin|non requis|aucune experience"
    r"|not required|no experience|not necessary|n'est pas necessaire"
)


@dataclass(frozen=True)
class YearsRange:
    min_years: int | None = None
    max_years: int | None = None
    raw: str = ""
    ambiguous: bool = False
    negated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_years": self.min_years,
            "max_years": self.max_years,
            "raw": self.raw,
            "ambiguous": self.ambiguous,
            "negated": self.negated,
        }


def parse_years(text: str) -> YearsRange:
    """Extract an experience range from ad text.

    ``2/3 ans`` and ``3/5 ans`` are ambiguous by policy: they are reported but
    not turned into a range. ``6 mois`` is a contract duration, not experience.
    """
    folded = fold(text)

    for pattern, kind in (
        (_YEARS_RANGE, "range"),
        (_YEARS_MIN_WORD, "min"),
        (_YEARS_MIN_SUFFIX, "min"),
        (_YEARS_PLUS, "min"),
        (_YEARS_MAX, "max"),
        (_YEARS_PLAIN, "min"),
    ):
        match = pattern.search(folded)
        if not match:
            continue
        raw = _sentence_for(text, match.group(0)) or _clause_around(
            folded, match.start(), match.end()
        )
        negated = bool(_NEGATED_EXPERIENCE.search(fold(raw)))
        if negated:
            ambiguous = kind == "range" and match.group("sep") == "/"
            return YearsRange(raw=raw, negated=True, ambiguous=ambiguous)
        a = int(match.group("a"))
        if kind == "range":
            b = int(match.group("b"))
            if match.group("sep") == "/":
                return YearsRange(raw=raw, ambiguous=True)
            return YearsRange(min_years=min(a, b), max_years=max(a, b), raw=raw)
        if kind == "max":
            return YearsRange(max_years=a, raw=raw)
        return YearsRange(min_years=a, raw=raw)

    return YearsRange()


# ---------------------------------------------------------------------------
# Education
# ---------------------------------------------------------------------------

_BAC_RANGE = re.compile(
    r"bac\s*\+\s*(?P<a>\d)\s*(?P<sep>a|/|-)\s*(?:bac\s*\+?\s*)?(?P<b>\d)"
)
_BAC_PLUS = re.compile(r"bac\s*\+\s*(?P<n>\d)")
_IN_PROGRESS = re.compile(r"\b(?:en cours|in progress|ongoing|en preparation)\b")


def _bac_level(n: int) -> str:
    if n <= 1:
        return "bac"
    if n == 2:
        return "bac+2"
    if n == 3:
        return "bac+3"
    if n == 4:
        return "bac+4"
    return "bac+5"


@dataclass(frozen=True)
class DegreeInfo:
    level_min: str = ""
    level_max: str = ""
    raw: str = ""
    in_progress: bool = False
    ambiguous: bool = False

    @property
    def level(self) -> str:
        if self.level_min and self.level_min == self.level_max:
            return self.level_min
        return self.level_min or self.level_max

    def to_dict(self) -> dict[str, Any]:
        return {
            "level_min": self.level_min,
            "level_max": self.level_max,
            "level": self.level,
            "raw": self.raw,
            "in_progress": self.in_progress,
            "ambiguous": self.ambiguous,
        }



_DEGREE_RANK = {"bac": 1, "bac+2": 2, "bac+3": 3, "bac+4": 4, "bac+5": 5, "phd": 6}
_DEGREE_COORDINATION = re.compile(r"\b(?:or|and|ou|et|to|-)\b|/")


def _degree_rank(level: str) -> int:
    return _DEGREE_RANK.get(level, 0)


def _levels_in_clause(
    folded_clause: str, degree_rows: list[tuple[str, str, int]]
) -> list[str]:
    """All distinct degree levels named in one clause, lowest first."""
    levels: list[str] = []
    for match in _BAC_PLUS.finditer(folded_clause):
        level = _bac_level(int(match.group("n")))
        if level not in levels:
            levels.append(level)
    for phrase, level, _priority in degree_rows:
        if phrase == "bac":
            # "bac+5" must not also count as a bare "bac".
            pattern = r"(?<![a-z0-9])bac(?![a-z0-9+])"
        else:
            pattern = r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])"
        if re.search(pattern, folded_clause) and level not in levels:
            levels.append(level)
    return sorted(levels, key=_degree_rank)


def _sentence_for(text: str, phrase: str) -> str:
    """Return the sentence containing ``phrase`` (folded comparison)."""
    for line in text.splitlines():
        if phrase not in fold(line):
            continue
        for sentence in re.split(r"(?<=[.;])\s+", line):
            if phrase in fold(sentence):
                return sentence.strip()
        return line.strip()
    return ""


def parse_degree(
    text: str, degree_rows: Iterable[tuple[str, str, int]] = ()
) -> DegreeInfo:
    """Extract a canonical education level, keeping the ad's own wording.

    Coordinated alternatives ("Bachelor's or Master's", "Licence ou
    Master") yield a min/max range across *all* named levels instead of
    collapsing to the highest-priority phrase.
    """
    folded = fold(text)
    in_progress = bool(_IN_PROGRESS.search(folded))
    rows = list(degree_rows)

    match = _BAC_RANGE.search(folded)
    if match:
        a, b = int(match.group("a")), int(match.group("b"))
        raw = _sentence_for(text, match.group(0))
        return DegreeInfo(
            level_min=_bac_level(min(a, b)),
            level_max=_bac_level(max(a, b)),
            raw=raw,
            in_progress=in_progress,
            ambiguous=match.group("sep") == "/",
        )

    # ``MSc or PhD`` means the minimum is a master's, not a doctorate.
    if re.search(r"\bmsc\b", folded) and re.search(r"\bphd\b", folded):
        return DegreeInfo(
            level_min="bac+5",
            level_max="phd",
            raw=_sentence_for(text, "phd"),
            in_progress=in_progress,
            ambiguous=True,
        )

    # Coordinated degree alternatives in one clause -> range.
    for clause in re.split(r"[.;\n]", folded):
        if not _DEGREE_COORDINATION.search(clause):
            continue
        levels = _levels_in_clause(clause, rows)
        if len(levels) >= 2:
            # Raw = the original line holding this clause (a first-word
            # search would match unrelated earlier lines).
            raw_line = ""
            for original_line in text.splitlines():
                for sub_clause in re.split(r"[.;\n]", fold(original_line)):
                    if (
                        _DEGREE_COORDINATION.search(sub_clause)
                        and _levels_in_clause(sub_clause, rows) == levels
                    ):
                        raw_line = original_line.strip()
                        break
                if raw_line:
                    break
            return DegreeInfo(
                level_min=levels[0],
                level_max=levels[-1],
                raw=raw_line,
                in_progress=in_progress,
                ambiguous="/" in clause,
            )

    match = _BAC_PLUS.search(folded)
    if match:
        level = _bac_level(int(match.group("n")))
        return DegreeInfo(
            level_min=level,
            level_max=level,
            raw=_sentence_for(text, match.group(0)),
            in_progress=in_progress,
        )

    for phrase, level, _priority in rows:
        if re.search(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])", folded):
            return DegreeInfo(
                level_min=level,
                level_max=level,
                raw=_sentence_for(text, phrase),
                in_progress=in_progress,
            )

    return DegreeInfo(in_progress=in_progress)


# ---------------------------------------------------------------------------
# Remote mode and inferred seniority
# ---------------------------------------------------------------------------

_HYBRID_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bhybrid\b"),
    re.compile(r"\bhybride\b"),
    re.compile(r"\b\d+\s*%\s*(?:remote|teletravail|teleworking)\b"),
    re.compile(
        r"\b\d+\s*(?:days?|jours?)\s+(?:remote|teletravail|teleworking|de teletravail)\b"
    ),
    re.compile(
        r"\b(?:remote|teletravail|teleworking)\b[^.;\n]{0,40}"
        r"\b\d+\s*(?:days?|jours?)\s*(?:per|par|a|/)\b"
    ),
    re.compile(r"\b(?:partial|partiel|part-time|temps partiel)\s+(?:remote|teletravail)\b"),
    re.compile(r"\bremote\s+(?:partial|partiel)\b"),
    re.compile(r"\bteletravail\s+(?:partiel|hybride)\b"),
)
_REMOTE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b100\s*%\s*(?:remote|teletravail|teleworking)\b"),
    re.compile(r"\bfull(?:y)?\s+(?:remote|teletravail)\b"),
    re.compile(r"\bremote[- ]first\b"),
    re.compile(r"\bremote[- ]only\b"),
    re.compile(r"\bfully\s+remote\b"),
    re.compile(r"\bwork\s+from\s+home\b"),
    re.compile(r"\bremote\b"),
    re.compile(r"\bteletravail\b"),
    re.compile(r"\bteleworking\b"),
    re.compile(r"\btravail\s+a\s+distance\b"),
)
_ONSITE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bon[- ]site\b"),
    re.compile(r"\bonsite\b"),
    re.compile(r"\bsur\s+site\b"),
    re.compile(r"\bin\s+office\b"),
    re.compile(r"\bau\s+bureau\b"),
    re.compile(r"\bpresentiel\b"),
)


def _remote_raw(text: str, folded_match_start: int) -> str:
    """Line containing the folded match, trimmed for evidence storage."""
    for line in (text or "").splitlines():
        if line.strip():
            return line.strip()[:200]
    return ""


def classify_remote(text: str) -> tuple[str, str]:
    """Classify work mode as ``onsite`` | ``hybrid`` | ``remote``.

    Hybrid is checked before plain "remote" so that "Hybrid (2 days
    remote per week)" or "3 days remote per week" are not flattened to
    ``remote``. A percentage below 100 % remote counts as hybrid.
    Returns ``(mode, raw_line)``; mode is ``""`` when unstated.
    """
    if not text:
        return "", ""
    folded = fold(text)

    def raw_for(match: re.Match[str]) -> str:
        line = _sentence_for(text, match.group(0))
        if line:
            return line.strip()[:200]
        return _remote_raw(text, match.start())

    for pattern in _HYBRID_PATTERNS:
        match = pattern.search(folded)
        if not match:
            continue
        if "%" in match.group(0) and "100" in match.group(0):
            continue  # 100 % remote is remote, handled below
        return "hybrid", raw_for(match)
    for pattern in _REMOTE_PATTERNS:
        match = pattern.search(folded)
        if match:
            return "remote", raw_for(match)
    for pattern in _ONSITE_PATTERNS:
        match = pattern.search(folded)
        if match:
            return "onsite", raw_for(match)
    return "", ""


def seniority_from_years(min_years: int | None, max_years: int | None) -> str:
    """Inferred seniority band from an experience range (display only).

    Explicit seniority wording in the ad always wins separately; this is
    a derived hint and never replaces the years range.
    """
    anchor = min_years if min_years is not None else max_years
    if anchor is None:
        return ""
    if min_years is None and max_years is not None:
        # "up to 2 years" reads as entry level, not mid.
        if max_years <= 2:
            return "entry"
        anchor = max_years
    if anchor <= 1:
        return "entry"
    if anchor <= 4:
        return "mid"
    if anchor <= 7:
        return "senior"
    return "lead"


# ---------------------------------------------------------------------------
# Languages
# ---------------------------------------------------------------------------

_LANGUAGES: dict[str, str] = {
    "francais": "Français",
    "french": "Français",
    "anglais": "Anglais",
    "english": "Anglais",
    "espagnol": "Espagnol",
    "spanish": "Espagnol",
    "allemand": "Allemand",
    "german": "Allemand",
    "italien": "Italien",
    "italian": "Italien",
    "arabe": "Arabe",
    "arabic": "Arabe",
    "chinois": "Chinois",
    "chinese": "Chinois",
    "mandarin": "Chinois",
    "portugais": "Portugais",
    "portuguese": "Portugais",
    "neerlandais": "Néerlandais",
    "dutch": "Néerlandais",
    "russe": "Russe",
    "russian": "Russe",
    "japonais": "Japonais",
    "japanese": "Japonais",
}

_CEFR = re.compile(r"\b([abc][12])\b")
_LEVEL_HINTS: tuple[tuple[str, str], ...] = (
    ("courant", "B2"),
    ("fluent", "C1"),
    ("bilingue", "C2"),
    ("natif", "C2"),
    ("native", "C2"),
    ("maternelle", "C2"),
    ("professionnel", "B2"),
    ("professional", "B2"),
    ("intermediaire", "B1"),
    ("intermediate", "B1"),
    ("notions", "A2"),
    ("debutant", "A2"),
    ("basic", "A2"),
)
_REQUIRED_LANGUAGE = re.compile(r"\b(?:obligatoire|requis|exige|indispensable|required|must have)\b")
_PREFERRED_LANGUAGE = re.compile(
    r"\b(?:un plus|atout|apprecie|appreciee|souhaite|souhaitee|serait|idealement|optionnel"
    r"|nice to have|bonus|preferred|desirable)\b"
)


@dataclass(frozen=True)
class LanguageRequirement:
    language: str
    level: str = ""
    level_source: str = ""
    requirement: str = "unspecified"
    raw: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "language": self.language,
            "level": self.level,
            "level_source": self.level_source,
            "requirement": self.requirement,
            "raw": self.raw,
        }

    def _rank(self) -> tuple[int, int, int]:
        return (
            1 if self.level_source == "explicit" else 0,
            1 if self.level else 0,
            1 if self.requirement == "required" else 0,
        )


def _languages_in(folded: str) -> list[str]:
    found: list[str] = []
    for key in sorted(_LANGUAGES, key=len, reverse=True):
        if re.search(r"(?<![a-z])" + re.escape(key) + r"(?![a-z])", folded):
            canonical = _LANGUAGES[key]
            if canonical not in found:
                found.append(canonical)
    return found


def _level_in(folded: str) -> tuple[str, str]:
    match = _CEFR.search(folded)
    if match:
        return match.group(1).upper(), "explicit"
    for hint, level in _LEVEL_HINTS:
        if re.search(r"(?<![a-z])" + re.escape(hint) + r"(?![a-z])", folded):
            return level, "inferred"
    return "", ""


def parse_languages(text: str) -> tuple[LanguageRequirement, ...]:
    """Associate languages with explicit/inferred levels and requirement."""
    found: dict[str, LanguageRequirement] = {}
    for clause in re.split(r"[.;\n,]", text):
        folded = fold(clause)
        languages = _languages_in(folded)
        if not languages:
            continue
        level, source = _level_in(folded)
        if _REQUIRED_LANGUAGE.search(folded):
            requirement = "required"
        elif _PREFERRED_LANGUAGE.search(folded):
            requirement = "preferred"
        else:
            requirement = "unspecified"
        for language in languages:
            candidate = LanguageRequirement(
                language=language,
                level=level,
                level_source=source,
                requirement=requirement,
                raw=clause.strip(),
            )
            current = found.get(language)
            if current is None or candidate._rank() > current._rank():
                found[language] = candidate
    return tuple(found.values())


def canonical_language(value: str) -> str:
    """Map a free-form language name/line to the canonical label."""
    folded = fold(value or "")
    if not folded:
        return ""
    if folded in _LANGUAGES:
        return _LANGUAGES[folded]
    for key in sorted(_LANGUAGES, key=len, reverse=True):
        if re.search(r"(?<![a-z])" + re.escape(key) + r"(?![a-z])", folded):
            return _LANGUAGES[key]
    return value.strip()


def language_level(value: str) -> tuple[str, str]:
    """(CEFR level, source) from an explicit level or a level word."""
    return _level_in(fold(value or ""))


# ---------------------------------------------------------------------------
# Salary
# ---------------------------------------------------------------------------

_SALARY_NUMBER = re.compile(
    r"(?<![\d.,])(?P<num>\d{1,3}(?:[ .,]\d{3})+|\d+(?:[.,]\d{1,2})?)"
    r"(?:\s*(?P<k>k))?(?![\d])",
    re.IGNORECASE,
)


def parse_salary_details(text: str) -> dict[str, Any]:
    """Split a salary sentence into amounts, currency and period.

    Works on the salary *string* only, so it never mistakes experience
    years or headcount for money. A single amount yields equal min/max.
    """
    value = (text or "").strip()
    folded = fold(value)
    details: dict[str, Any] = {
        "display": value,
        "min": None,
        "max": None,
        "currency": "",
        "period": "",
        "gross_net": "",
        "negotiable": bool(
            re.search(r"\b(?:negoci\w*|selon profil|competitive|to be discussed)\b", folded)
        ),
    }
    if not folded:
        return details

    amounts: list[int] = []
    has_k = bool(re.search(r"\bk\b", folded)) or "k€" in value.lower()
    for match in _SALARY_NUMBER.finditer(value):
        raw = match.group("num").replace(" ", "")
        try:
            if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", raw):
                amount = int(re.sub(r"[.,]", "", raw))
            else:
                amount = float(raw.replace(",", "."))
                if match.group("k"):
                    amount *= 1000
                elif has_k and amount < 1000:
                    amount *= 1000
                amount = int(round(amount))
        except ValueError:
            continue
        amounts.append(amount)

    if amounts:
        details["min"] = min(amounts)
        details["max"] = max(amounts)
    if "€" in value or re.search(r"\b(?:eur|euros?)\b", folded):
        details["currency"] = "EUR"
    elif re.search(r"\b(?:mad|dh|dirhams?)\b", folded):
        details["currency"] = "MAD"
    elif "$" in value or re.search(r"\b(?:usd|dollars?)\b", folded):
        details["currency"] = "USD"
    if re.search(r"\b(?:mois|mensuel|month|monthly)\b", folded):
        details["period"] = "month"
    elif re.search(r"\b(?:an|annuel|year|yearly)\b", folded):
        details["period"] = "year"
    elif re.search(r"\b(?:jour|daily|day)\b", folded):
        details["period"] = "day"
    elif re.search(r"\b(?:heure|hour|hourly)\b", folded):
        details["period"] = "hour"
    if re.search(r"\b(?:brut|gross)\b", folded):
        details["gross_net"] = "gross"
    elif re.search(r"\bnet\b", folded):
        details["gross_net"] = "net"
    return details


# ---------------------------------------------------------------------------
# Skills
# ---------------------------------------------------------------------------

_CASE_SENSITIVE = {"Go", "R", "C"}


@dataclass(frozen=True)
class SkillMatch:
    canonical: str
    matched: str
    tier: str
    start: int
    end: int
    # Section/line provenance, filled by the section-aware classifier
    # (``offer_skills``); empty for raw dictionary hits.
    section: str = ""
    line: str = ""

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "canonical": self.canonical,
            "matched": self.matched,
            "tier": self.tier,
        }
        if self.section:
            result["section"] = self.section
        if self.line:
            result["line"] = self.line
        return result


class SkillDictionary:
    """Canonical skill names with aliases, matched on folded text."""

    def __init__(self, entries: Iterable[Mapping[str, Any]]):
        self._aliases: dict[str, str] = {}
        self._categories: dict[str, str] = {}
        for entry in entries:
            canonical = str(entry["canonical"])
            self._categories[canonical] = str(entry.get("category", ""))
            if canonical in _CASE_SENSITIVE:
                continue
            for alias in (canonical, *entry.get("aliases", [])):
                key = fold(str(alias))
                if len(key) < 2:
                    continue
                self._aliases.setdefault(key, canonical)
        self._keys = sorted(self._aliases, key=len, reverse=True)
        self._patterns = {
            key: re.compile(r"(?<![a-z0-9])" + re.escape(key) + r"(?![a-z0-9])")
            for key in self._keys
        }


    @property
    def canonicals(self) -> tuple[str, ...]:
        return tuple(sorted(self._categories))

    def category(self, canonical: str) -> str:
        return self._categories.get(canonical, "")

    def find(self, text: str) -> list[SkillMatch]:
        folded = fold(text)
        hits: list[SkillMatch] = []
        for key in self._keys:
            pattern = self._patterns[key]
            for match in pattern.finditer(folded):
                canonical = self._aliases[key]
                tier = "verbatim" if fold(canonical) == key else "alias"
                hits.append(
                    SkillMatch(canonical, key, tier, match.start(), match.end())
                )
        for canonical in _CASE_SENSITIVE:
            pattern = re.compile(
                rf"(?<![A-Za-zÀ-ÖØ-öø-ÿ0-9+#.]){re.escape(canonical)}"
                rf"(?![A-Za-zÀ-ÖØ-öø-ÿ0-9+#.])"
            )
            for match in pattern.finditer(text):
                hits.append(
                    SkillMatch(canonical, match.group(0), "verbatim", match.start(), match.end())
                )
        return _dedupe_matches(hits)


def _dedupe_matches(hits: list[SkillMatch]) -> list[SkillMatch]:
    """Keep non-overlapping matches, longest first at each start position."""
    ordered = sorted(hits, key=lambda hit: (hit.start, -(hit.end - hit.start)))
    chosen: list[SkillMatch] = []
    last_end = -1
    for hit in ordered:
        if hit.start >= last_end:
            chosen.append(hit)
            last_end = hit.end
    return chosen


# ---------------------------------------------------------------------------
# Offer
# ---------------------------------------------------------------------------


def stable_id(text: str) -> str:
    """Stable id from normalised text, so re-parsing is idempotent."""
    digest = hashlib.sha1(fold(text).encode("utf-8")).hexdigest()[:12]
    return f"offer_{digest}"
