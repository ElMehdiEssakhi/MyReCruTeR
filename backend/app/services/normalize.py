"""Deterministic normalisation of a stored CV into queryable derived tables.

No LLM and no network. The same parse always produces the same rows. Rules:

* dates: French/English month names and abbreviations, year-only dates,
  "present" markers. Unparseable dates become ``NULL`` plus a quality flag;
  they are never guessed.
* duration: inclusive months over merged intervals. A year-only interval
  counts as six months per year spanned (``2021`` = 6, ``2019-2021`` = 18).
* gaps: computed over the union of work and education intervals, suppressed
  when education is missing/unparsed or any experience date is unknown.
* phone: ``phonenumbers`` with ``DEFAULT_PHONE_REGION``; a ``+`` prefix wins.
* country: explicit value, else inferred from the phone or a known city.

Embedding is a separate job: chunks are stored with ``embedding = NULL``.
"""

from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
from typing import Any, Iterable, Sequence

import phonenumbers
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.config import Settings
from app.models import (
    Chunk,
    EducationDegreeMap,
    Profile,
    ProfileEducation,
    ProfileExperience,
    ProfileLanguage,
    ProfileSkill,
    Skill,
    SkillReview,
)
from app.schemas.cv import coerce_cv

logger = logging.getLogger(__name__)

# 1.1.0: chunk text is rebuilt into a fixed per-kind shape.
NORMALIZER_VERSION = "1.1.0"

# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

_TRANSLITERATION = str.maketrans(
    {"œ": "oe", "æ": "ae", "ß": "ss", "ø": "o", "đ": "d", "ł": "l"}
)
_WORDS = re.compile(r"[a-z0-9]+")
_PHRASE_CLEAN = re.compile(r"[^a-z0-9+#.]+")
_ISO_MONTH = re.compile(r"([12]\d{3})-(0[1-9]|1[0-2])")
_SLASH_MONTH = re.compile(r"(0?[1-9]|1[0-2])/([12]\d{3})")
_YEAR = re.compile(r"(?:19|20)\d{2}")


def strip_accents(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", (value or "").translate(_TRANSLITERATION))
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def normalize_text(value: str) -> str:
    """Lowercase, unaccented, whitespace-collapsed."""
    return " ".join(strip_accents(value or "").lower().split())


def normalize_key(value: str) -> str:
    """Key used for dictionary lookups (skills, countries, languages)."""
    return normalize_text(value).strip(" .,;:")


def words(value: str) -> list[str]:
    return _WORDS.findall(strip_accents(value or "").lower())


def phrase_tokens(value: str) -> list[str]:
    """Tokens that keep ``+``, ``#`` and ``.`` (degree phrases, companies)."""
    cleaned = strip_accents(value or "").lower()
    cleaned = _PHRASE_CLEAN.sub(" ", cleaned)
    return cleaned.split()


def _contains_phrase(haystack: Sequence[str], needle: Sequence[str]) -> bool:
    if not needle or len(needle) > len(haystack):
        return False
    size = len(needle)
    for index in range(len(haystack) - size + 1):
        if list(haystack[index : index + size]) == list(needle):
            return True
    return False


def _phrase_lookup(
    haystack: Sequence[str], mapping: Iterable[tuple[tuple[str, ...], Any]]
) -> Any:
    """Longest phrase wins. ``mapping`` must be ordered longest-first."""
    for phrase, value in mapping:
        if _contains_phrase(haystack, phrase):
            return value
    return None


# ---------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------

_MONTHS: dict[str, int] = {}
for _names, _number in (
    (("janvier", "janv", "january", "jan"), 1),
    (("fevrier", "fevr", "fev", "february", "feb"), 2),
    (("mars", "march", "mar"), 3),
    (("avril", "avr", "april", "apr"), 4),
    (("mai", "may"), 5),
    (("juin", "june", "jun"), 6),
    (("juillet", "juil", "july", "jul"), 7),
    (("aout", "august", "aug"), 8),
    (("septembre", "sept", "sep", "september"), 9),
    (("octobre", "oct", "october"), 10),
    (("novembre", "nov", "november"), 11),
    (("decembre", "dec", "december"), 12),
):
    for _name in _names:
        _MONTHS[_name] = _number

_CURRENT_PHRASES: tuple[tuple[str, ...], ...] = (
    ("present",),
    ("presente",),
    ("actuel",),
    ("actuelle",),
    ("aujourd", "hui"),
    ("aujourdhui",),
    ("en", "cours"),
    ("now",),
    ("current",),
    ("currently",),
    ("ongoing",),
)

_RANGE_SEP = re.compile(r"\s*(?:–|—|--|-|\bto\b|\bau\b|\bà\b)\s*", re.IGNORECASE)


@dataclass(frozen=True)
class DateParts:
    year: int | None = None
    month: int | None = None
    current: bool = False

    @property
    def empty(self) -> bool:
        return self.year is None and self.month is None and not self.current


@dataclass(frozen=True)
class ExperienceDates:
    start: date | None
    end: date | None
    precision: str  # month | year | unknown
    is_current: bool
    start_year_only: bool
    end_year_only: bool
    resolved: int
    expected: int

    @property
    def year_only_rule_used(self) -> bool:
        return self.start_year_only or self.end_year_only


@dataclass(frozen=True)
class NormalizeStats:
    experiences: int = 0
    education: int = 0
    skills: int = 0
    unknown_skills: int = 0
    languages: int = 0
    chunks: int = 0

    @property
    def total(self) -> int:
        return (
            self.experiences
            + self.education
            + self.skills
            + self.unknown_skills
            + self.languages
            + self.chunks
        )


def is_current_text(words_value: Sequence[str]) -> bool:
    for phrase in _CURRENT_PHRASES:
        if _contains_phrase(words_value, phrase):
            return True
    return False


def date_parts(value: str | None) -> DateParts:
    """Parse one date string without guessing. Empty/unparseable -> empty."""
    text = (value or "").strip()
    if not text:
        return DateParts()
    if is_current_text(words(text)):
        return DateParts(current=True)

    iso = _ISO_MONTH.fullmatch(text)
    if iso:
        return DateParts(year=int(iso.group(1)), month=int(iso.group(2)))
    slash = _SLASH_MONTH.fullmatch(text)
    if slash:
        return DateParts(year=int(slash.group(2)), month=int(slash.group(1)))

    tokens = words(text)
    year = next(
        (int(token) for token in tokens if _YEAR.fullmatch(token)), None
    )
    month = next((_MONTHS[token] for token in tokens if token in _MONTHS), None)
    if year is None and month is None:
        return DateParts()
    return DateParts(year=year, month=month)


def split_range(value: str) -> tuple[str, str] | None:
    """Split ``"Août - Septembre 2026"`` into its two sides."""
    text = (value or "").strip()
    if not text or _ISO_MONTH.fullmatch(text) or _SLASH_MONTH.fullmatch(text):
        return None
    parts = [part.strip() for part in _RANGE_SEP.split(text)]
    parts = [part for part in parts if part]
    if len(parts) != 2:
        return None
    return parts[0], parts[1]


def _fill_shared_year(start: DateParts, end: DateParts) -> tuple[DateParts, DateParts]:
    if start.year is None and start.month is not None and end.year is not None:
        year = end.year if start.month <= (end.month or 12) else end.year - 1
        start = replace(start, year=year)
    if end.year is None and end.month is not None and start.year is not None:
        year = start.year if end.month >= (start.month or 1) else start.year + 1
        end = replace(end, year=year)
    return start, end


def resolve_experience_dates(
    start_text: str | None,
    end_text: str | None,
    *,
    current: bool = False,
    run_date: date | None = None,
) -> ExperienceDates:
    """Resolve the two date strings of one experience.

    A missing year is filled from the other side of a shared-year range.
    Anything left unresolvable stays ``None`` with precision ``unknown``.
    """
    run_date = run_date or datetime.now(timezone.utc).date()
    start_text = (start_text or "").strip()
    end_text = (end_text or "").strip()
    if start_text and not end_text:
        split = split_range(start_text)
        if split is not None:
            start_text, end_text = split

    start_parts = date_parts(start_text)
    end_parts = date_parts(end_text)
    is_current = bool(current) or end_parts.current
    if is_current and not end_text:
        end_parts = DateParts(current=True)
    if not is_current and not start_parts.current and not end_parts.current:
        start_parts, end_parts = _fill_shared_year(start_parts, end_parts)

    expected = (1 if start_text else 0) + (1 if end_text or is_current else 0)

    resolved_start = 0
    start_date: date | None = None
    start_year_only = False
    if start_parts.year is not None:
        if start_parts.month is not None:
            start_date = date(start_parts.year, start_parts.month, 1)
        else:
            start_date = date(start_parts.year, 1, 1)
            start_year_only = True
        resolved_start = 1
    elif start_parts.month is not None and not is_current:
        # A month without a year is not a date.
        resolved_start = 0

    end_date: date | None = None
    end_year_only = False
    resolved_end = 0
    if is_current:
        end_date = run_date.replace(day=1)
        resolved_end = 1
    elif end_parts.year is not None:
        if end_parts.month is not None:
            end_date = date(end_parts.year, end_parts.month, 1)
        else:
            end_date = date(end_parts.year, 12, 1)
            end_year_only = True
        resolved_end = 1

    if start_date is None:
        precision = "unknown"
    elif is_current:
        precision = "year" if start_year_only else "month"
    elif end_date is None:
        precision = "year" if start_year_only else "unknown"
    elif start_year_only and end_year_only:
        precision = "year"
    else:
        precision = "month"

    if end_text and not is_current and end_date is None:
        precision = "unknown"

    return ExperienceDates(
        start=start_date,
        end=end_date,
        precision=precision,
        is_current=is_current,
        start_year_only=start_year_only,
        end_year_only=end_year_only,
        resolved=resolved_start + resolved_end,
        expected=expected,
    )


def month_index(value: date) -> int:
    return value.year * 12 + (value.month - 1)


def month_string(index: int) -> str:
    year, month = divmod(index, 12)
    return f"{year:04d}-{month + 1:02d}"


def experience_months(value: ExperienceDates) -> int:
    if value.precision == "unknown" or value.start is None:
        return 0
    if value.end is None:
        return 6 if value.start_year_only else 0
    if value.start_year_only and value.end_year_only:
        return 6 * max(1, value.end.year - value.start.year + 1)
    return max(0, month_index(value.end) - month_index(value.start) + 1)


def merge_intervals(intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(item for item in intervals if item[0] <= item[1]):
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def merged_months(intervals: Iterable[tuple[int, int]]) -> int:
    return sum(end - start + 1 for start, end in merge_intervals(intervals))


def experience_interval(value: ExperienceDates) -> tuple[int, int] | None:
    months = experience_months(value)
    if value.start is None or months <= 0:
        return None
    start = month_index(value.start)
    return start, start + months - 1


def compute_gaps(
    intervals: Iterable[tuple[int, int]], threshold: int
) -> list[dict[str, Any]]:
    merged = merge_intervals(intervals)
    gaps: list[dict[str, Any]] = []
    for (_, end), (next_start, _) in zip(merged, merged[1:]):
        gap = next_start - end - 1
        if gap > threshold:
            gaps.append(
                {
                    "start": month_string(end + 1),
                    "end": month_string(next_start - 1),
                    "months": gap,
                }
            )
    return gaps


# ---------------------------------------------------------------------------
# Phone, country, links
# ---------------------------------------------------------------------------

_COUNTRY_ISO = {
    "ma": "MA",
    "maroc": "MA",
    "morocco": "MA",
    "fr": "FR",
    "france": "FR",
    "dz": "DZ",
    "algerie": "DZ",
    "algeria": "DZ",
    "tn": "TN",
    "tunisie": "TN",
    "tunisia": "TN",
    "be": "BE",
    "belgique": "BE",
    "belgium": "BE",
    "ca": "CA",
    "canada": "CA",
    "ch": "CH",
    "suisse": "CH",
    "switzerland": "CH",
    "es": "ES",
    "espagne": "ES",
    "spain": "ES",
    "de": "DE",
    "allemagne": "DE",
    "germany": "DE",
    "it": "IT",
    "italie": "IT",
    "italy": "IT",
    "gb": "GB",
    "uk": "GB",
    "royaume uni": "GB",
    "united kingdom": "GB",
    "us": "US",
    "usa": "US",
    "etats unis": "US",
    "united states": "US",
}
_ISO_CODES = frozenset(
    {"MA", "FR", "DZ", "TN", "BE", "CA", "CH", "ES", "DE", "IT", "GB", "US"}
)

_CITY_COUNTRY: dict[str, str] = {}
for _cities, _iso in (
    (
        (
            "casablanca",
            "rabat",
            "marrakech",
            "marrakesh",
            "fes",
            "tanger",
            "tangier",
            "agadir",
            "oujda",
            "kenitra",
            "meknes",
            "tetouan",
            "sale",
            "mohammedia",
            "el jadida",
            "beni mellal",
        ),
        "MA",
    ),
    (
        (
            "paris",
            "lyon",
            "marseille",
            "toulouse",
            "bordeaux",
            "lille",
            "nantes",
            "nice",
            "rennes",
            "strasbourg",
            "montpellier",
        ),
        "FR",
    ),
    (("bruxelles", "brussels"), "BE"),
    (("montreal", "montréal"), "CA"),
    (("geneve", "geneva", "zurich", "lausanne"), "CH"),
):
    for _city in _cities:
        _CITY_COUNTRY[normalize_text(_city)] = _iso

_CITY_PHRASES = sorted(
    ((tuple(phrase_tokens(name)), iso) for name, iso in _CITY_COUNTRY.items()),
    key=lambda item: len(item[0]),
    reverse=True,
)


def country_to_iso(value: str | None) -> str | None:
    key = normalize_key(value or "")
    if not key:
        return None
    if len(key) == 2 and key.isalpha():
        candidate = key.upper()
        return candidate if candidate in _ISO_CODES else None
    if key in _COUNTRY_ISO:
        return _COUNTRY_ISO[key]
    return _COUNTRY_ISO.get(key.replace("-", " "))


def city_to_country(city_norm: str | None) -> str | None:
    if not city_norm:
        return None
    return _phrase_lookup(words(city_norm), _CITY_PHRASES)


def normalize_phone(
    raw: str | None, existing: str | None, region: str
) -> tuple[str | None, str | None]:
    """Return ``(e164, region)`` for the first candidate that is valid."""
    for candidate in (existing, raw):
        if not candidate or not candidate.strip():
            continue
        try:
            number = phonenumbers.parse(candidate, region)
        except phonenumbers.NumberParseException:
            continue
        if not phonenumbers.is_valid_number(number):
            continue
        e164 = phonenumbers.format_number(
            number, phonenumbers.PhoneNumberFormat.E164
        )
        return e164, phonenumbers.region_code_for_number(number)
    return None, None


def ensure_scheme(url: str) -> str:
    value = (url or "").strip()
    if not value:
        return ""
    if re.match(r"^[a-z][a-z0-9+.-]*://", value, re.IGNORECASE):
        return value
    return f"https://{value}"


# ---------------------------------------------------------------------------
# Company, degree, skills, languages
# ---------------------------------------------------------------------------

_LEGAL_SUFFIXES = frozenset(
    {"sarl", "sa", "sas", "sasu", "eurl", "suarl", "inc", "ltd", "llc", "gmbh"}
)
COMPANY_ALIASES: dict[str, str] = {}


def normalize_company(value: str | None) -> str:
    tokens = phrase_tokens(value or "")
    while tokens and tokens[-1] in _LEGAL_SUFFIXES:
        tokens.pop()
    key = " ".join(tokens)
    return COMPANY_ALIASES.get(key, key)


_SKILL_HEADINGS = frozenset(
    {
        "langages",
        "langages et frameworks",
        "langages de programmation",
        "frameworks",
        "frameworks et bibliotheques",
        "bases de donnees",
        "base de donnees",
        "outils",
        "outils et technologies",
        "technologies",
        "competences",
        "competences techniques",
        "langues",
        "skills",
        "programming languages",
        "databases",
        "tools",
        "libraries",
        "soft skills",
        "methodologies",
        "methodes",
        "environnements",
        "plateformes",
        "devops",
        "cloud",
        "data",
        "web",
        "mobile",
        "autres",
        "divers",
    }
)


def is_skill_heading(raw: str) -> bool:
    key = normalize_key(raw)
    if not key:
        return True
    variants = {
        key,
        key.replace("&", "et"),
        key.replace("/", " "),
        key.replace("&", "et").replace("/", " "),
    }
    if variants & _SKILL_HEADINGS:
        return True
    if ("&" in raw or "/" in raw) and len(key.split()) > 3:
        return True
    return False


_LANGUAGE_ISO = {
    "francais": "fr",
    "french": "fr",
    "anglais": "en",
    "english": "en",
    "arabe": "ar",
    "arabic": "ar",
    "darija": "ar",
    "espagnol": "es",
    "spanish": "es",
    "allemand": "de",
    "german": "de",
    "italien": "it",
    "italian": "it",
    "chinois": "zh",
    "mandarin": "zh",
    "chinese": "zh",
    "portugais": "pt",
    "portuguese": "pt",
    "russe": "ru",
    "russian": "ru",
    "turc": "tr",
    "turkish": "tr",
    "neerlandais": "nl",
    "dutch": "nl",
    "hindi": "hi",
    "japonais": "ja",
    "japanese": "ja",
    "coreen": "ko",
    "korean": "ko",
    "amazigh": "zgh",
    "berbere": "ber",
}
_LANGUAGE_PHRASES = sorted(
    ((tuple(phrase_tokens(name)), iso) for name, iso in _LANGUAGE_ISO.items()),
    key=lambda item: len(item[0]),
    reverse=True,
)

_CEFR_WORDS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("langue", "maternelle"), "C2"),
    (("natif",), "C2"),
    (("maternelle",), "C2"),
    (("bilingue",), "C2"),
    (("bilingual",), "C2"),
    (("courant",), "C1"),
    (("avance",), "C1"),
    (("professionnel",), "B2"),
    (("intermediaire",), "B1"),
    (("scolaire",), "B1"),
    (("notions",), "A2"),
    (("elementaire",), "A2"),
    (("debutant",), "A1"),
)
_CEFR_LEVELS = frozenset({"A1", "A2", "B1", "B2", "C1", "C2"})


def language_iso(value: str | None) -> str | None:
    tokens = phrase_tokens(value or "")
    return _phrase_lookup(tokens, _LANGUAGE_PHRASES)


def cefr_level(value: str | None) -> str | None:
    tokens = phrase_tokens(value or "")
    for token in tokens:
        upper = token.upper()
        if upper in _CEFR_LEVELS:
            return upper
    return _phrase_lookup(tokens, _CEFR_WORDS)


def _extract_year(value: Any) -> int | None:
    if value is None:
        return None
    text = str(value)
    match = _YEAR.search(text)
    return int(match.group(0)) if match else None


def degree_level_for(degree: str | None, rows: Sequence[Any]) -> str:
    tokens = phrase_tokens(degree or "")
    for row in rows:
        if _contains_phrase(tokens, tuple(phrase_tokens(row.alias))):
            return row.degree_level
    return "unknown"


# ---------------------------------------------------------------------------
# Availability
# ---------------------------------------------------------------------------

_IMMEDIATE_AVAILABILITY = (
    "disponible immediatement",
    "disponibilite immediate",
    "disponible des que possible",
    "available immediately",
)
_AVAILABILITY = re.compile(
    r"(?:disponib\w*|available)[^.;\n]{0,30}?"
    r"(?P<when>[a-z]{4,}\s+(?:19|20)\d{2})"
)


def availability_date(summary: str | None, run_date: date) -> date | None:
    text = normalize_text(summary or "")
    if not text:
        return None
    if any(marker in text for marker in _IMMEDIATE_AVAILABILITY):
        return run_date.replace(day=1)
    match = _AVAILABILITY.search(text)
    if match is None:
        return None
    parts = date_parts(match.group("when"))
    if parts.year is None or parts.month is None:
        return None
    return date(parts.year, parts.month, 1)


# ---------------------------------------------------------------------------
# Chunks
# ---------------------------------------------------------------------------

_EMAIL_PATTERN = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE_CANDIDATE = re.compile(r"\+?\d[\d\s().-]{6,}\d")
_REDACTED = "[redacted]"


def _redact(text: str, secrets: Iterable[str]) -> str:
    value = text
    for secret in secrets:
        if secret and len(secret) >= 3:
            value = re.sub(re.escape(secret), _REDACTED, value, flags=re.IGNORECASE)
    value = _EMAIL_PATTERN.sub(_REDACTED, value)

    def _phone(match: re.Match[str]) -> str:
        digits = sum(char.isdigit() for char in match.group(0))
        return _REDACTED if digits >= 9 else match.group(0)

    return _PHONE_CANDIDATE.sub(_phone, value)


def _chunk_text(parts: Iterable[str]) -> str:
    return "\n".join(part.strip() for part in parts if part and part.strip())


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# Bullet chunks are the evidence units semantic matching scores against one
# offer requirement. A bullet this short ("Pipeline ETL.", "2024 - present")
# carries nothing retrievable and only adds noise to the evidence matrix.
# Counted in words, not model tokens, because normalisation must stay
# model-free; five words is roughly the bge-m3 token count of a real bullet.
MIN_BULLET_WORDS = 5
_CONTENT_WORD = re.compile(r"[\w+#.]{2,}", re.UNICODE)


def _word_count(text: str) -> int:
    return len(_CONTENT_WORD.findall(text))


def _date_label(value: date | None, precision: str) -> str:
    """Render a resolved date at the precision it was parsed with."""
    if value is None:
        return ""
    return value.strftime("%Y-%m") if precision == "month" else value.strftime("%Y")


def _experience_span(row: ProfileExperience) -> str:
    """``2021-03–2024-06`` / ``2021–2024`` / ``2024-01–présent``."""
    left = _date_label(row.start_date, row.date_precision)
    right = (
        "présent"
        if row.is_current
        else _date_label(row.end_date, row.date_precision)
    )
    if not left:
        return right
    return f"{left}–{right}" if right else left


def _experience_chunk_text(row: ProfileExperience) -> str:
    """Heading ``Title — Company (dates)``, then one bullet per line."""
    heading = " — ".join(part for part in (row.title_raw, row.company_raw) if part)
    span = _experience_span(row)
    if span:
        heading = f"{heading} ({span})" if heading else span
    return _chunk_text([heading, *row.bullets])


def _education_chunk_line(
    row: ProfileEducation, source: dict[str, Any] | None
) -> str:
    """``bac+5: Master IA, EMSI (2025-2027)``; the level label is omitted when
    the degree could not be mapped (``unknown`` is not a useful prefix)."""
    institution = " ".join(str((source or {}).get("institution") or "").split())
    if row.degree_level not in ("", "unknown"):
        head = (
            f"{row.degree_level}: {row.degree_raw}"
            if row.degree_raw
            else row.degree_level
        )
    else:
        head = row.degree_raw
    line = ", ".join(part for part in (head, institution) if part)
    years = "-".join(
        str(year) for year in (row.start_year, row.end_year) if year is not None
    )
    if years:
        line = f"{line} ({years})" if line else years
    return line


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def normalize_parse(
    session: Session,
    *,
    parse_id: Any,
    document_id: Any,
    cv: dict[str, Any],
    settings: Settings,
    run_date: date | None = None,
    field: str | None = None,
    field_score: float | None = None,
) -> NormalizeStats:
    """Replace the derived rows of one parse. Caller owns the transaction."""
    run_date = run_date or datetime.now(timezone.utc).date()
    data = coerce_cv(cv).to_dict()

    session.execute(
        delete(Profile)
        .where(Profile.parse_id == parse_id)
        .execution_options(synchronize_session=False)
    )
    session.flush()

    identity = data.get("identity") or {}
    experiences = data.get("experiences") or []
    education = data.get("education") or []
    languages = data.get("languages") or []
    raw_skills = data.get("skills") or []
    summary = data.get("summary") or ""

    full_name = " ".join(str(identity.get("full_name") or "").split())
    email = str(identity.get("email") or "").strip().lower()
    if not email:
        emails = identity.get("emails") or []
        email = str(emails[0]).strip().lower() if emails else ""
    raw_phone = str(identity.get("phone_raw") or "")
    existing_phone = identity.get("phone_e164")
    phone_e164, phone_region = normalize_phone(
        raw_phone, existing_phone, settings.default_phone_region.upper()
    )

    city_norm = normalize_text(identity.get("city") or "") or None
    country_iso = country_to_iso(identity.get("country"))
    country_inferred = False
    if country_iso is None:
        if phone_region and len(phone_region) == 2 and phone_region.isalpha():
            country_iso = phone_region.upper()
            country_inferred = True
        else:
            inferred = city_to_country(city_norm)
            if inferred:
                country_iso = inferred
                country_inferred = True

    linkedin_url = ""
    github_url = ""
    for link in identity.get("links") or []:
        url = ensure_scheme(str(link.get("url") or ""))
        if not url:
            continue
        kind = str(link.get("kind") or "").lower()
        if kind == "linkedin" and not linkedin_url:
            linkedin_url = url
        elif kind == "github" and not github_url:
            github_url = url

    # -- experiences -------------------------------------------------------
    experience_rows: list[ProfileExperience] = []
    work_intervals: list[tuple[int, int]] = []
    internship_intervals: list[tuple[int, int]] = []
    fulltime_intervals: list[tuple[int, int]] = []
    resolved_endpoints = 0
    expected_endpoints = 0
    year_only_used = False
    last_end_date: date | None = None
    is_currently_employed = False
    any_unknown_dates = False

    for position, item in enumerate(experiences):
        title_raw = " ".join(str(item.get("title") or "").split())
        company_raw = " ".join(str(item.get("company") or "").split())
        dates = resolve_experience_dates(
            item.get("start"),
            item.get("end"),
            current=bool(item.get("is_current")),
            run_date=run_date,
        )
        kinds = phrase_tokens(title_raw)
        kind: str | None = None
        kind_rule = "none"
        for phrase, value in (
            (("stage",), "internship"),
            (("stagiaire",), "internship"),
            (("intern",), "internship"),
            (("internship",), "internship"),
            (("pfe",), "internship"),
            (("alternance",), "alternance"),
            (("apprenti",), "alternance"),
            (("apprenticeship",), "alternance"),
        ):
            if _contains_phrase(kinds, phrase):
                kind, kind_rule = value, f"title:{phrase[0]}"
                break
        if kind is None:
            declared = str(item.get("type") or "").lower()
            if declared in {"stage", "internship"}:
                kind, kind_rule = "internship", f"type:{declared}"
            elif declared in {"alternance", "apprenticeship"}:
                kind, kind_rule = "alternance", f"type:{declared}"
            elif declared in {"cdi", "cdd", "freelance"}:
                kind, kind_rule = "fulltime", f"type:{declared}"
            elif title_raw and company_raw:
                kind, kind_rule = "fulltime", "title+company"
        if kind is None:
            kind = "unknown"

        months = experience_months(dates)
        interval = experience_interval(dates)
        if interval is not None:
            work_intervals.append(interval)
            if kind == "internship":
                internship_intervals.append(interval)
            elif kind == "fulltime":
                fulltime_intervals.append(interval)
        if dates.precision == "unknown":
            any_unknown_dates = True
        if dates.is_current:
            is_currently_employed = True
        if dates.end is not None:
            if last_end_date is None or dates.end > last_end_date:
                last_end_date = dates.end
        resolved_endpoints += dates.resolved
        expected_endpoints += dates.expected
        if dates.year_only_rule_used:
            year_only_used = True

        bullets = [str(bullet) for bullet in item.get("bullets") or [] if bullet]
        experience_rows.append(
            ProfileExperience(
                parse_id=parse_id,
                position=position,
                title_raw=title_raw,
                title_norm=normalize_text(title_raw),
                company_raw=company_raw,
                company_norm=normalize_company(company_raw),
                start_date=dates.start,
                end_date=dates.end,
                date_precision=dates.precision,
                is_current=dates.is_current,
                kind=kind,
                kind_rule=kind_rule,
                months=months,
                bullets=bullets,
                normalizer_version=NORMALIZER_VERSION,
            )
        )

    # -- education ---------------------------------------------------------
    degree_rows = session.execute(
        select(
            EducationDegreeMap.alias,
            EducationDegreeMap.degree_level,
            EducationDegreeMap.priority,
        ).order_by(EducationDegreeMap.priority.desc())
    ).all()

    education_rows: list[ProfileEducation] = []
    education_intervals: list[tuple[int, int]] = []
    education_missing = True
    education_dates_complete = True
    for position, item in enumerate(education):
        degree_raw = " ".join(str(item.get("degree") or "").split())
        institution_raw = " ".join(str(item.get("institution") or "").split())
        institution_norm = normalize_company(institution_raw)
        if degree_raw or institution_norm:
            education_missing = False
        start_year = _extract_year(item.get("start_year"))
        end_year = _extract_year(item.get("end_year"))
        if start_year is None and end_year is None:
            education_dates_complete = False
        if end_year is not None:
            if start_year is not None:
                education_intervals.append(
                    (start_year * 12, end_year * 12 + 11)
                )
            else:
                education_intervals.append(
                    (end_year * 12, end_year * 12 + 11)
                )
        education_rows.append(
            ProfileEducation(
                parse_id=parse_id,
                position=position,
                degree_raw=degree_raw,
                degree_level=degree_level_for(degree_raw, degree_rows),
                field=" ".join(str(item.get("field") or "").split()),
                institution_norm=institution_norm,
                start_year=start_year,
                end_year=end_year,
                normalizer_version=NORMALIZER_VERSION,
            )
        )

    # -- skills ------------------------------------------------------------
    skill_rows = session.execute(
        select(Skill.id, Skill.canonical, Skill.aliases)
    ).all()
    skill_lookup: dict[str, int] = {}
    canonical_by_id: dict[int, str] = {}
    for row in skill_rows:
        canonical_by_id[row.id] = row.canonical
        skill_lookup.setdefault(normalize_key(row.canonical), row.id)
        for alias in row.aliases or []:
            skill_lookup.setdefault(normalize_key(alias), row.id)

    seen_skills: set[int] = set()
    unknown_skills: list[str] = []
    seen_unknown: set[str] = set()
    for raw in raw_skills:
        value = str(raw).strip()
        if is_skill_heading(value):
            continue
        skill_id = skill_lookup.get(normalize_key(value))
        if skill_id is not None:
            seen_skills.add(skill_id)
            continue
        if value not in seen_unknown:
            seen_unknown.add(value)
            unknown_skills.append(value)

    skill_links = [
        ProfileSkill(
            parse_id=parse_id,
            skill_id=skill_id,
            normalizer_version=NORMALIZER_VERSION,
        )
        for skill_id in sorted(seen_skills)
    ]
    review_rows = [
        SkillReview(
            parse_id=parse_id,
            raw=value,
            normalizer_version=NORMALIZER_VERSION,
        )
        for value in unknown_skills
    ]

    # -- languages ---------------------------------------------------------
    language_rows: list[ProfileLanguage] = []
    for position, item in enumerate(languages):
        name = str(item.get("name") or "").strip()
        level_raw = " ".join(str(item.get("level") or "").split())
        if not name:
            continue
        language_rows.append(
            ProfileLanguage(
                parse_id=parse_id,
                position=position,
                lang_iso=language_iso(name),
                cefr=cefr_level(level_raw) or (
                    str(item.get("level_cefr") or "") or None
                ),
                level_raw=level_raw,
                normalizer_version=NORMALIZER_VERSION,
            )
        )

    # -- metrics -----------------------------------------------------------
    suppress_gaps = (
        education_missing or not education_dates_complete or any_unknown_dates
    )
    if suppress_gaps:
        gaps: list[dict[str, Any]] | None = None
        gap_max: int | None = None
    else:
        gaps = compute_gaps(
            work_intervals + education_intervals, settings.gap_threshold_months
        )
        gap_max = max((gap["months"] for gap in gaps), default=0)

    quality = {
        "dates_parsed_ratio": (
            round(resolved_endpoints / expected_endpoints, 2)
            if expected_endpoints
            else 1.0
        ),
        "education_missing": education_missing,
        "year_only_rule_used": year_only_used,
    }

    profile = Profile(
        parse_id=parse_id,
        document_id=document_id,
        full_name=full_name,
        name_search=normalize_text(full_name),
        email=email or None,
        phone_e164=phone_e164,
        city_norm=city_norm,
        country_iso=country_iso,
        country_inferred=country_inferred,
        linkedin_url=linkedin_url or None,
        github_url=github_url or None,
        exp_months_total=merged_months(work_intervals),
        exp_months_internship=merged_months(internship_intervals),
        exp_months_fulltime=merged_months(fulltime_intervals),
        last_end_date=last_end_date,
        availability_date=availability_date(summary, run_date),
        is_currently_employed=is_currently_employed,
        gaps=gaps if gaps else (None if suppress_gaps else []),
        gap_months_max=gap_max,
        field=field,
        field_score=field_score,
        quality=quality,
        normalizer_version=NORMALIZER_VERSION,
    )
    session.add(profile)
    session.flush()

    # -- chunks ------------------------------------------------------------
    # One chunk per unit; no size-based splitting. The text is the readable
    # version of the section, so it can be embedded as-is:
    #   summary     the summary paragraph
    #   experience  "Title — Company (2021-03–2024-06)" + one bullet per line
    #   education   "bac+5: Master IA, EMSI (2025-2027)" per entry
    #   skills      "Python, Docker, PostgreSQL" (canonical names, no heading)
    # Only whitespace is collapsed: original casing and wording are kept for
    # the multilingual model. Embeddings are a separate job
    # (``app.services.embeddings``).
    chunk_rows: list[Chunk] = []
    secrets = [full_name, email, raw_phone, phone_e164 or ""]
    secrets.extend(str(link.get("url") or "") for link in identity.get("links") or [])

    summary_text = _redact(" ".join(str(summary).split()), secrets)
    if summary_text:
        chunk_rows.append(
            Chunk(
                parse_id=parse_id,
                kind="summary",
                source_ref="summary",
                text=summary_text,
                text_hash=_text_hash(summary_text),
                normalizer_version=NORMALIZER_VERSION,
            )
        )

    for row in experience_rows:
        text = _redact(_experience_chunk_text(row), secrets)
        if text:
            chunk_rows.append(
                Chunk(
                    parse_id=parse_id,
                    kind="experience",
                    source_ref=f"experience:{row.position}",
                    text=text,
                    text_hash=_text_hash(text),
                    normalizer_version=NORMALIZER_VERSION,
                )
            )
        # One chunk per bullet: the block above stays for display and for
        # "whole job" retrieval, the bullets are the evidence units a single
        # offer requirement is scored against. Same redaction as the block.
        for bullet_index, bullet in enumerate(row.bullets or []):
            bullet_text = _redact(" ".join(str(bullet).split()), secrets)
            if _word_count(bullet_text) < MIN_BULLET_WORDS:
                continue
            chunk_rows.append(
                Chunk(
                    parse_id=parse_id,
                    kind="bullet",
                    source_ref=f"experience:{row.position}:bullet:{bullet_index}",
                    text=bullet_text,
                    text_hash=_text_hash(bullet_text),
                    normalizer_version=NORMALIZER_VERSION,
                )
            )

    canonical_skills = [
        canonical_by_id[skill_id]
        for skill_id in sorted(seen_skills)
        if skill_id in canonical_by_id
    ]
    if canonical_skills:
        text = _redact(", ".join(canonical_skills), secrets)
        chunk_rows.append(
            Chunk(
                parse_id=parse_id,
                kind="skills",
                source_ref="skills",
                text=text,
                text_hash=_text_hash(text),
                normalizer_version=NORMALIZER_VERSION,
            )
        )

    education_lines = [
        _education_chunk_line(
            row,
            education[row.position] if row.position < len(education) else None,
        )
        for row in education_rows
    ]
    education_lines = [line for line in education_lines if line]
    if education_lines:
        text = _redact("\n".join(education_lines), secrets)
        chunk_rows.append(
            Chunk(
                parse_id=parse_id,
                kind="education",
                source_ref="education",
                text=text,
                text_hash=_text_hash(text),
                normalizer_version=NORMALIZER_VERSION,
            )
        )

    session.add_all(
        [
            *experience_rows,
            *education_rows,
            *skill_links,
            *review_rows,
            *language_rows,
            *chunk_rows,
        ]
    )
    session.flush()

    return NormalizeStats(
        experiences=len(experience_rows),
        education=len(education_rows),
        skills=len(skill_links),
        unknown_skills=len(review_rows),
        languages=len(language_rows),
        chunks=len(chunk_rows),
    )


__all__ = [
    "NORMALIZER_VERSION",
    "NormalizeStats",
    "availability_date",
    "cefr_level",
    "city_to_country",
    "compute_gaps",
    "country_to_iso",
    "degree_level_for",
    "ensure_scheme",
    "experience_interval",
    "experience_months",
    "is_skill_heading",
    "language_iso",
    "merge_intervals",
    "merged_months",
    "month_index",
    "month_string",
    "normalize_company",
    "normalize_key",
    "normalize_parse",
    "normalize_phone",
    "normalize_text",
    "resolve_experience_dates",
    "split_range",
]
