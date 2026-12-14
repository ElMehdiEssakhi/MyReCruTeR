"""Section-aware skill classification shared by both offer parsers.

The deterministic parser and the hybrid parser must bucket skills the
same way, so the logic lives here instead of in either one:

* bucket precedence is local marker (``de préférence``, ``un plus``)
  first, then the containing section (requirements -> required,
  preferred -> preferred), then ``other``;
* multi-word skills are matched whole through ``SkillDictionary``
  (longest alias wins) and never split into single words;
* unknown skills are *phrases* left over after known skills are removed
  from a requirement/preferred segment, not residual tokens.

The heading/section split itself still lives in ``offer_parser`` (it is
also used for responsibilities/description); this module receives the
already-split sections. ``_STOPWORDS`` is injected for the same reason:
the word list is large and owned by the deterministic parser.
"""

from __future__ import annotations

import re
from typing import Iterable

from ._offer_norm import SkillDictionary, SkillMatch, fold

REQUIRED_MARKER = re.compile(
    r"\b(?:obligatoire|requis|requise|exige|exigee|indispensable|imperatif|"
    r"required|must have)\b"
)
PREFERRED_MARKER = re.compile(
    r"\b(?:un plus|serait un plus|apprecie|appreciee|souhaite|souhaitee|atout|"
    r"idealement|optionnel|de preference|nice to have|bonus|preferred|"
    r"desirable|advantageous|ideally|a plus)\b"
)

SKILL_SECTIONS = {"requirements", "preferred", "responsibilities", "description", "body"}
UNKNOWN_SECTIONS = {"requirements", "preferred"}

_NOISE_LINE = re.compile(
    r"\[email\]|\[phone\]|@|\bcontact\b|\bcandidature\b|\bpostuler\b|"
    r"\bsalaire\b|\bremuneration\b|k€|€|\bteletravail\b|\brtt\b|\bmutuelle\b|"
    r"\bpackage\b|\bcontrat\b|\bcdi\b|\bcdd\b|\bposte\b|\bremote\b|\bhybride\b"
)
_EDU_CLAUSE = re.compile(
    r"\b(?:bac\+?\d|msc|phd|master|licence|bachelor|degree|diplome|"
    r"formation|university|school|computer science|statistics)\b"
)
_LEVEL_TOKEN = re.compile(r"^[abc][12]$")
_NUMBER_TOKEN = re.compile(r"^\d+(?:[./-]\d+)?[kK]?$")
_DEGREE_TOKEN = re.compile(r"^bac\+?\d$")
_MAX_UNKNOWN_WORDS = 12
_MAX_UNKNOWN_PHRASE_WORDS = 4

_LANGUAGE_KEYS = {
    "francais", "french", "anglais", "english", "espagnol", "spanish",
    "allemand", "german", "italien", "italian", "arabe", "arabic", "chinois",
    "chinese", "mandarin", "portugais", "portuguese", "neerlandais", "dutch",
    "russe", "russian", "japonais", "japanese",
}

# Generic requirement vocabulary: describes a skill area but is not one.
# A leftover phrase made only of these words is dropped; inside a longer
# phrase they still act as separators ("data warehousing concepts").
_GENERIC_WORDS = {
    "programming", "building", "understanding", "familiarity", "concepts",
    "concept", "relational", "databases", "database", "platforms", "platform",
    "environments", "environment", "pipelines", "pipeline", "similar",
    "position", "proficiency", "related", "field", "fields", "tools", "tool",
    "systems", "system", "workflows", "workflow", "processes", "process",
    "solutions", "solution", "technologies", "technology", "modern", "strong",
    "good", "excellent", "advanced", "desired", "ideal",
}


def clauses(line: str) -> list[str]:
    return [
        clause.strip()
        for clause in re.split(
            r"[,;]|(?<=[.!?])\s+|\s+(?:et|and|or|ou)\s+", line
        )
        if clause.strip()
    ]


def segments(clause: str) -> list[tuple[str, bool]]:
    """Split parenthesised parts out: ("SQL (PostgreSQL de préférence)").

    A marker inside parentheses stays scoped to the parenthesised skill
    instead of reclassifying the whole clause.
    """
    parts: list[tuple[str, bool]] = []
    pos = 0
    for match in re.finditer(r"\(([^()]*)\)", clause):
        head = clause[pos : match.start()].strip(" ,;")
        if head:
            parts.append((head, False))
        parts.append((match.group(1).strip(), True))
        pos = match.end()
    tail = clause[pos:].strip(" ,;")
    if tail:
        parts.append((tail, False))
    return parts or [(clause, False)]


def classify_clause(section: str, clause: str) -> str:
    folded = fold(clause)
    if REQUIRED_MARKER.search(folded):
        return "required"
    if PREFERRED_MARKER.search(folded):
        return "preferred"
    if section == "requirements":
        return "required"
    if section == "preferred":
        return "preferred"
    return "other"


def marker_bucket(text: str) -> str | None:
    folded = fold(text)
    if REQUIRED_MARKER.search(folded):
        return "required"
    if PREFERRED_MARKER.search(folded):
        return "preferred"
    return None


def _blank_spans(folded: str, matches: Iterable[SkillMatch]) -> str:
    chars = list(folded)
    for match in matches:
        start = max(0, match.start)
        end = min(len(chars), match.end)
        for index in range(start, end):
            chars[index] = " "
    return "".join(chars)


def unknown_phrases(
    segment: str,
    matches: list[SkillMatch],
    dictionary: SkillDictionary,
    stopwords: set[str] | frozenset[str],
) -> list[str]:
    """Leftover skill *phrases* in one segment, after known skills.

    Consecutive content words stay together ("data warehousing",
    "dimensional modeling"); stopwords/generic words are separators,
    never emitted alone.
    """
    folded = fold(segment)
    if len(folded.split()) > _MAX_UNKNOWN_WORDS:
        return []
    if _EDU_CLAUSE.search(folded) or _NOISE_LINE.search(folded):
        return []
    remainder = _blank_spans(folded, matches)
    remainder = re.sub(r"[()\[\]{}]", " ", remainder)
    # "data" is a separator in the legacy word list but the head of real
    # multi-word concepts; keep it inside phrases, drop it standing alone.
    effective_stopwords = set(stopwords) - {"data"}
    phrases: list[str] = []
    current: list[str] = []

    def flush() -> None:
        if current and len(current) <= _MAX_UNKNOWN_PHRASE_WORDS:
            # Bare adjectives / heads are separators in spirit ("cloud",
            # "analytical"): inside a longer phrase they are kept, alone
            # they are not a skill.
            if not (len(current) == 1 and current[0] in {"data", "cloud", "analytical", "professional"}):
                phrases.append(" ".join(current))
        current.clear()

    for token in re.findall(r"[a-z0-9][a-z0-9+#./-]*", remainder):
        token = token.strip(".-/")
        if len(token) < 3:
            flush()
            continue
        if (
            token in effective_stopwords
            or token in _GENERIC_WORDS
            or token in _LANGUAGE_KEYS
            or _LEVEL_TOKEN.match(token)
            or _NUMBER_TOKEN.match(token)
            or _DEGREE_TOKEN.match(token)
        ):
            flush()
            continue
        if dictionary.find(token):
            flush()
            continue
        current.append(token)
    flush()
    return phrases


def classify_section_skills(
    sections: dict[str, list[str]],
    dictionary: SkillDictionary,
    *,
    stopwords: set[str] | frozenset[str],
) -> dict[str, object]:
    """Bucket every dictionary skill in the skill-bearing sections.

    Returns ``{"required": {canonical: SkillMatch}, "preferred": {...},
    "other": {...}, "unknown": [phrase, ...], "warnings": [...]}``.
    A canonical keeps the strongest bucket it earned (required beats
    preferred beats other); overlaps are reported, never duplicated.
    """
    required: dict[str, SkillMatch] = {}
    preferred: dict[str, SkillMatch] = {}
    other: dict[str, SkillMatch] = {}
    unknown: dict[str, None] = {}
    warnings: list[str] = []

    def record(bucket: str, match: SkillMatch, section: str, line: str) -> None:
        hit = SkillMatch(
            match.canonical,
            match.matched,
            match.tier,
            match.start,
            match.end,
            section=section,
            line=line.strip(),
        )
        targets = {"required": required, "preferred": preferred, "other": other}
        targets[bucket].setdefault(hit.canonical, hit)

    for section, lines in sections.items():
        if section not in SKILL_SECTIONS:
            continue
        for line in lines:
            skip_unknowns = bool(_NOISE_LINE.search(fold(line)))
            for clause in clauses(line):
                outer_bucket = classify_clause(section, clause)
                for segment_text, is_parenthesised in segments(clause):
                    matches = dictionary.find(segment_text)
                    if section in UNKNOWN_SECTIONS and not skip_unknowns:
                        for phrase in unknown_phrases(
                            segment_text, matches, dictionary, stopwords
                        ):
                            unknown.setdefault(phrase, None)
                    segment_bucket = marker_bucket(segment_text)
                    if segment_bucket is not None:
                        bucket = segment_bucket
                    elif is_parenthesised:
                        bucket = outer_bucket
                    else:
                        bucket = classify_clause(section, segment_text)
                    for match in matches:
                        record(bucket, match, section, line)

    for skill in list(preferred):
        if skill in required:
            preferred.pop(skill)
            warnings.append(f"skill_in_both_sections:{skill}")
    for skill in list(other):
        if skill in required or skill in preferred:
            other.pop(skill)
    for phrase in list(unknown):
        if phrase in required or phrase in preferred or phrase in other:
            unknown.pop(phrase)

    return {
        "required": required,
        "preferred": preferred,
        "other": other,
        "unknown": list(unknown),
        "warnings": warnings,
    }


def bucket_verdicts(classified: dict[str, object]) -> dict[str, str]:
    """Canonical -> strong bucket verdict (detector override map).

    Only ``required``/``preferred`` verdicts override the model: they come
    from a local marker or a requirements/preferred section. ``other``
    merely means "mentioned without structure" (body prose, duties), which
    is exactly where the model's reading should decide.
    """
    verdicts: dict[str, str] = {}
    for bucket in ("required", "preferred"):
        for canonical in classified.get(bucket, {}):  # type: ignore[union-attr]
            verdicts.setdefault(str(canonical), bucket)
    return verdicts
