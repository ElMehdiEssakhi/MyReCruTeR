"""Offer schema and deterministic normalisation.

This is the embedding prototype's independent copy of the offer contract.  It
mirrors the backend shape but uses frozen dataclasses instead of Pydantic, so
``embedding`` does not import ``backend``.  ``Offer.to_dict`` returns a JSON
object that the backend's ``Offer.from_dict`` can consume: extra keys are
ignored there.

Nothing in this module calls an LLM or the network.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping

SCHEMA_VERSION = "1"
PARSER_VERSION = "0.1"

DATA_DIR = Path(__file__).resolve().parent / "data"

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


@lru_cache(maxsize=1)
def load_degree_map(path: str | None = None) -> tuple[tuple[str, str, int], ...]:
    target = Path(path) if path else DATA_DIR / "degree_map.json"
    data = json.loads(target.read_text(encoding="utf-8"))
    rows = [(fold(row["phrase"]), row["level"], int(row["priority"])) for row in data["map"]]
    return tuple(sorted(rows, key=lambda row: row[2], reverse=True))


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


def parse_degree(text: str) -> DegreeInfo:
    """Extract a canonical education level, keeping the ad's own wording."""
    folded = fold(text)
    in_progress = bool(_IN_PROGRESS.search(folded))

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

    match = _BAC_PLUS.search(folded)
    if match:
        level = _bac_level(int(match.group("n")))
        return DegreeInfo(
            level_min=level,
            level_max=level,
            raw=_sentence_for(text, match.group(0)),
            in_progress=in_progress,
        )

    for phrase, level, _priority in load_degree_map():
        if re.search(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])", folded):
            return DegreeInfo(
                level_min=level,
                level_max=level,
                raw=_sentence_for(text, phrase),
                in_progress=in_progress,
            )

    return DegreeInfo(in_progress=in_progress)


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

    def to_dict(self) -> dict[str, Any]:
        return {
            "canonical": self.canonical,
            "matched": self.matched,
            "tier": self.tier,
        }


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

    @classmethod
    def load(cls, path: str | Path | None = None) -> "SkillDictionary":
        target = Path(path) if path else DATA_DIR / "skills.json"
        data = json.loads(target.read_text(encoding="utf-8"))
        return cls(data["skills"])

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


@dataclass(frozen=True)
class Offer:
    id: str
    title: str = ""
    company: str = ""
    description: str = ""
    location: str = ""
    contract: str = ""
    seniority: str = ""
    remote: str = ""
    salary: str = ""
    responsibilities: tuple[str, ...] = ()
    required_skills: tuple[str, ...] = ()
    preferred_skills: tuple[str, ...] = ()
    other_skills: tuple[str, ...] = ()
    unknown_skills: tuple[str, ...] = ()
    min_years: int | None = None
    max_years: int | None = None
    education: tuple[str, ...] = ()
    education_level_min: str = ""
    education_level_max: str = ""
    languages: tuple[LanguageRequirement, ...] = ()
    raw_text: str = ""
    source: str = "parsed"
    schema_version: str = SCHEMA_VERSION
    parser_version: str = PARSER_VERSION
    warnings: tuple[str, ...] = ()
    evidence: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "company": self.company,
            "description": self.description,
            "responsibilities": list(self.responsibilities),
            "required_skills": list(self.required_skills),
            "preferred_skills": list(self.preferred_skills),
            "other_skills": list(self.other_skills),
            "unknown_skills": list(self.unknown_skills),
            "experience": {
                "min_years": self.min_years,
                "max_years": self.max_years,
            },
            "education": list(self.education),
            "education_level": {
                "min": self.education_level_min,
                "max": self.education_level_max,
            },
            "languages": [language.to_dict() for language in self.languages],
            "location": self.location,
            "contract": self.contract,
            "seniority": self.seniority,
            "remote": self.remote,
            "salary": self.salary,
            "raw_text": self.raw_text,
            "source": self.source,
            "schema_version": self.schema_version,
            "parser_version": self.parser_version,
            "warnings": list(self.warnings),
            "evidence": dict(self.evidence),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Offer":
        experience = data.get("experience") or {}
        if not isinstance(experience, dict):
            experience = {"min_years": experience}
        levels = data.get("education_level") or {}
        if isinstance(levels, str):
            levels = {"min": levels, "max": levels}

        languages: list[LanguageRequirement] = []
        for item in data.get("languages") or []:
            if isinstance(item, str):
                languages.append(LanguageRequirement(language=item))
            elif isinstance(item, Mapping):
                languages.append(
                    LanguageRequirement(
                        language=str(item.get("language", "")),
                        level=str(item.get("level", "")),
                        level_source=str(item.get("level_source", "")),
                        requirement=str(item.get("requirement", "unspecified")),
                        raw=str(item.get("raw", "")),
                    )
                )

        def _tuple(key: str) -> tuple[str, ...]:
            return tuple(str(value) for value in (data.get(key) or []))

        return cls(
            id=str(data.get("id") or stable_id(str(data.get("raw_text", "")))),
            title=str(data.get("title", "")),
            company=str(data.get("company", "")),
            description=str(data.get("description", "")),
            location=str(data.get("location", "")),
            contract=str(data.get("contract", "")),
            seniority=str(data.get("seniority", "")),
            remote=str(data.get("remote", "")),
            salary=str(data.get("salary", "")),
            responsibilities=_tuple("responsibilities"),
            required_skills=_tuple("required_skills"),
            preferred_skills=_tuple("preferred_skills"),
            other_skills=_tuple("other_skills"),
            unknown_skills=_tuple("unknown_skills"),
            min_years=experience.get("min_years"),
            max_years=experience.get("max_years"),
            education=_tuple("education"),
            education_level_min=str(levels.get("min", "")),
            education_level_max=str(levels.get("max", "")),
            languages=tuple(languages),
            raw_text=str(data.get("raw_text", "")),
            source=str(data.get("source", "parsed")),
            schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
            parser_version=str(data.get("parser_version", PARSER_VERSION)),
            warnings=_tuple("warnings"),
            evidence=dict(data.get("evidence") or {}),
        )
