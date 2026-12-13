"""Deterministic, LLM-free job-ad parser (backend port of the prototype).

Normalise the text, split known headings, extract what regex can extract,
and keep the rest as warnings. Nothing here calls a model or the network,
so the output is reproducible. Skill/degree dictionaries are injected by
the caller (loaded from the database by the offers service).
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any, Iterable

from ._offer_norm import (
    PARSER_VERSION,
    SCHEMA_VERSION,
    SkillDictionary,
    SkillMatch,
    fold,
    normalize_text,
    parse_degree,
    parse_languages,
    parse_years,
    redact_pii,
    stable_id,
)

# ---------------------------------------------------------------------------
# Headings
# ---------------------------------------------------------------------------

_HEADINGS: dict[str, tuple[str, ...]] = {
    "responsibilities": (
        "missions",
        "vos missions",
        "votre mission",
        "mission",
        "mes missions",
        "responsabilites",
        "vos responsabilites",
        "les missions",
        "missions principales",
        "activites",
        "taches",
        "what you'll do",
        "what you will do",
        "your role",
        "the role",
        "role",
    ),
    "requirements": (
        "profil",
        "votre profil",
        "le profil",
        "profil recherche",
        "profil recherchee",
        "competences",
        "competences requises",
        "prerequis",
        "requirements",
        "required",
        "must have",
        "ce que nous attendons",
        "what we expect",
        "qualifications",
        "experience",
        "experiences",
    ),
    "preferred": (
        "competences appreciees",
        "competences souhaitees",
        "nice to have",
        "un plus",
        "bonus",
        "atouts",
        "preferred",
        "desirable",
        "plus",
    ),
    "education": (
        "formation",
        "education",
        "diplome",
        "diplomes",
        "qualification",
        "academic background",
    ),
    "languages": ("langues", "languages", "language", "langue"),
    "conditions": (
        "contrat",
        "contract",
        "conditions",
        "what we offer",
        "package",
        "remuneration",
        "salaire",
        "benefits",
        "ce que nous offrons",
    ),
    "about": (
        "a propos",
        "about us",
        "about the company",
        "qui sommes-nous",
        "presentation",
        "notre entreprise",
    ),
    "description": ("description", "le poste", "about the role", "contexte"),
}

_HEADING_LOOKUP = {
    fold(alias): section for section, aliases in _HEADINGS.items() for alias in aliases
}

_SKILL_SECTIONS = {
    "requirements",
    "preferred",
    "responsibilities",
    "description",
    "body",
}
_UNKNOWN_SECTIONS = {"requirements", "preferred"}

_BULLETS = "-*•·–—▪◦"
_MAX_UNKNOWN_LINE_WORDS = 12


def _heading_for(line: str) -> str | None:
    candidate = fold(line).strip(" :;-")
    candidate = re.sub(r"\s+", " ", candidate)
    return _HEADING_LOOKUP.get(candidate)


def split_sections(text: str) -> tuple[dict[str, list[str]], bool]:
    """Split ad text into known sections. Returns (sections, found_heading)."""
    sections: dict[str, list[str]] = {"body": []}
    current = "body"
    found = False

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        # ``Profil : vous avez ...`` keeps the payload with the heading.
        inline = re.match(r"^([^:]{2,40}):\s*(.+)$", line)
        if inline:
            section = _heading_for(inline.group(1))
            if section:
                found = True
                current = section
                sections.setdefault(current, []).append(inline.group(2).strip())
                continue

        section = _heading_for(line)
        if section:
            found = True
            current = section
            sections.setdefault(current, [])
            continue

        sections.setdefault(current, []).append(line)

    return {key: values for key, values in sections.items() if values}, found


# ---------------------------------------------------------------------------
# Field extraction
# ---------------------------------------------------------------------------

_OPENING = re.compile(
    r"^(?:rejoignez|nous recherchons|vous rejoignez|we are looking|about the role|"
    r"dans le cadre|au sein de)\b"
)
_HF = re.compile(r"\s*\((?:h/f|f/h|m/f|f/m)\)\s*", re.IGNORECASE)
_CONTRACTS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("cdi", re.compile(r"\bcdi\b")),
    ("cdd", re.compile(r"\bcdd\b")),
    ("stage", re.compile(r"\bstage\b|\binternship\b")),
    ("alternance", re.compile(r"\balternance\b|\bapprentissage\b")),
    ("freelance", re.compile(r"\bfreelance\b")),
    ("interim", re.compile(r"\binterim\b")),
    ("full-time", re.compile(r"\bfull[- ]time\b")),
    ("part-time", re.compile(r"\bpart[- ]time\b")),
    ("permanent", re.compile(r"\bpermanent\b")),
    ("fixed-term", re.compile(r"\bfixed[- ]term\b")),
)
_DURATION = re.compile(r"\d+\s*(?:mois|months?|ans?|years?)\b")
_REMOTE_PHRASES = (
    "remote-first",
    "remote",
    "hybride",
    "hybrid",
    "teletravail",
    "sur site",
    "on-site",
)
_SALARY = re.compile(
    r"\d{2,3}\s*(?:-\s*\d{2,3})?\s*k\s*€"
    r"|€\s*\d{2,3}\s*(?:-\s*\d{2,3})?\s*k"
    r"|\d{2,3}\s*(?:-\s*\d{2,3})\s*€"
    # MAD / dirham amounts: "12 000 - 16 000 MAD", "12.000 MAD", "15k MAD"
    r"|(?:\d{1,3}(?:[ .]\d{3})+|\d+)\s*-\s*(?:\d{1,3}(?:[ .]\d{3})+|\d+)"
    r"\s*(?:MAD|DH|dirhams?)\b"
    r"|(?:\d{1,3}(?:[ .]\d{3})+|\d+)\s*(?:MAD|DH|dirhams?)\b"
    r"|\d{1,3}\s*k\s*(?:MAD|DH)\b",
    re.IGNORECASE,
)
_SENIORITY = re.compile(
    r"\b(stagiaire|intern|junior|senior|lead|principal|manager|debutant|confirme)\b"
)
_COMPANY = re.compile(
    r"(?i:rejoignez|chez|join)\s+([A-Z][\w&.'-]*(?:\s+[A-Z][\w&.'-]*){0,3})"
)
_PLACEHOLDER_COMPANY = re.compile(r"\[(?!EMAIL\]|PHONE\])[^\]]{2,30}\]")


def _strip_bullet(line: str) -> str:
    line = line.lstrip(_BULLETS + " \t")
    line = re.sub(r"^\d+[.)]\s*", "", line)
    return line.strip()


def extract_title(text: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(tuple(_BULLETS)):
            continue
        if _heading_for(line) or _OPENING.match(fold(line)):
            continue
        cleaned = _HF.sub(" ", line).strip()
        parts = [part.strip() for part in re.split(r"\s+-\s+", cleaned) if part.strip()]
        if not parts:
            continue
        # "Title - CDI - Paris": everything before the contract chunk is
        # the title. Without a contract chunk ("Data Analyst Senior -
        # Business Intelligence"), a trailing multi-word part is a subtitle
        # and stays in the title; only a lone trailing word reads as a city.
        contract_at = next(
            (
                index
                for index, part in enumerate(parts)
                if index > 0
                and (_is_contract_token(part) or _DURATION.fullmatch(fold(part)))
            ),
            None,
        )
        if contract_at is not None:
            title_parts = parts[:contract_at]
        elif len(parts) > 1 and len(parts[-1].split()) == 1:
            title_parts = parts[:-1]
        else:
            title_parts = parts
        title = " - ".join(title_parts).strip()
        if title and len(title.split()) <= 10:
            return title
    return ""


def extract_contract(text: str) -> str:
    folded = fold(text)
    for canonical, pattern in _CONTRACTS:
        if pattern.search(folded):
            return canonical
    return ""


def _is_contract_token(value: str) -> bool:
    folded = fold(value)
    return any(pattern.search(folded) for _canonical, pattern in _CONTRACTS)


def _first_line_parts(text: str) -> list[str]:
    for line in text.splitlines():
        if line.strip() and not _heading_for(line):
            return [
                part.strip()
                for part in re.split(r"\s+(?:-|\|)\s+", line.strip())
            ]
    return []


def extract_location(text: str) -> str:
    parts = _first_line_parts(text)
    saw_contract = False
    for part in parts[1:]:
        folded = fold(part)
        if not part:
            continue
        if _is_contract_token(part) or _DURATION.fullmatch(folded):
            saw_contract = True
            continue
        # A title-line suffix chunk only reads as a location when a
        # contract chunk precedes it ("Title - CDI - Paris La Défense")
        # or it is a lone city word ("Title - Paris"). Otherwise it is
        # title text ("Data Analyst Senior - Business Intelligence").
        if saw_contract or len(part.split()) == 1:
            return part

    for pattern in (
        r"(?:poste\s+)?bas[eé]?\s+[aà]\s+([A-Z][\w' -]{2,40})",
        r"(?:location|lieu)\s*:\s*([^\n.;]{2,40})",
    ):
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1).strip()

    # "Casablanca, Maroc - Hybride (...)" / "Casablanca - CDI": a short
    # place chunk before a dash whose tail carries contract/remote words,
    # on its own line. The title line itself is handled above, skip it.
    remote_markers = (
        "hybride", "hybrid", "remote", "teletravail", "cdi", "cdd",
        "stage", "alternance", "freelance", "interim",
    )
    all_lines = text.splitlines()
    title_index = next(
        (index for index, raw in enumerate(all_lines) if raw.strip()), None
    )
    for index, raw_line in enumerate(all_lines):
        line = raw_line.strip()
        if not line or index == title_index or line.startswith(tuple(_BULLETS)):
            continue
        match = re.match(r"^([^\-\n]{2,40}?)\s+-\s+(.+)$", line)
        if not match:
            continue
        head = match.group(1).strip()
        words = head.split()
        if not (1 <= len(words) <= 3) or not head[0].isupper():
            continue
        if _is_contract_token(head) or _heading_for(line):
            continue
        if any(marker in fold(match.group(2)) for marker in remote_markers):
            return head

    return ""


def extract_remote(text: str) -> str:
    folded = fold(text)
    for phrase in _REMOTE_PHRASES:
        if re.search(r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])", folded):
            for line in text.splitlines():
                folded_line = fold(line)
                start = folded_line.find(phrase)
                if start != -1:
                    return line[start:start + len(phrase)].strip()
            return phrase
    return ""


def extract_salary(text: str) -> str:
    match = _SALARY.search(text)
    return match.group(0).strip() if match else ""


def extract_seniority(title: str) -> str:
    match = _SENIORITY.search(fold(title))
    if not match:
        return ""
    value = match.group(1)
    if value in {"stagiaire", "intern"}:
        return "intern"
    if value == "debutant":
        return "entry"
    if value == "confirme":
        return "confirmed"
    return value


_COMPANY_CONNECTORS = {"de", "du", "des", "la", "le", "les", "et", "of", "the", "and"}


def _company_candidate(line: str) -> bool:
    # Conservative shape test for a bare company line ("Atlas Data Solutions").
    if _heading_for(line) or line.startswith(tuple(_BULLETS)):
        return False
    if _is_contract_token(line) or "@" in line or "[" in line or "," in line:
        return False
    if line[-1:] in ".,;:":
        return False
    words = [word for word in re.split(r"\s+", line.replace("&", " & ")) if word]
    if not 2 <= len(words) <= 5 or len(line) > 40:
        return False
    return all(
        not any(ch.isalpha() for ch in word)
        or word[0].isupper()
        or fold(word) in _COMPANY_CONNECTORS
        for word in words
    )


def extract_company(text: str) -> str:
    placeholder = _PLACEHOLDER_COMPANY.search(text)
    if placeholder:
        return placeholder.group(0)
    match = _COMPANY.search(text)
    if match:
        return match.group(1).strip()
    # Bare line right after the title line (common in real ads):
    # "Atlas Data Solutions" on its own line under the title.
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in lines[1:4]:
        if _company_candidate(line):
            return line
    return ""

def extract_description(text: str, sections: dict[str, list[str]]) -> str:
    if sections.get("description"):
        return " ".join(sections["description"]).strip()
    title = extract_title(text)
    location = extract_location(text)
    for line in text.splitlines():
        line = line.strip()
        if not line or line == title or _HF.sub(" ", line).strip() == title or _heading_for(line):
            continue
        if location and (line == location or line.startswith(location + " -")):
            continue
        if _NOISE_LINE.search(fold(line)):
            continue
        if len(line) >= 40 and not _is_contract_token(line):
            return line
    return ""


def extract_responsibilities(sections: dict[str, list[str]]) -> tuple[str, ...]:
    lines = sections.get("responsibilities", [])
    items = [_strip_bullet(line) for line in lines if _strip_bullet(line)]
    if items:
        return tuple(items)
    # A prose ad can still put bullets in the body (e.g. synth_08).
    bullets = [
        _strip_bullet(line)
        for line in sections.get("body", [])
        if line.lstrip().startswith(tuple(_BULLETS))
    ]
    return tuple(item for item in bullets if item)


# ---------------------------------------------------------------------------
# Skill classification
# ---------------------------------------------------------------------------

_REQUIRED_MARKER = re.compile(
    r"\b(?:obligatoire|requis|requise|exige|exigee|indispensable|imperatif|"
    r"required|must have)\b"
)
_PREFERRED_MARKER = re.compile(
    r"\b(?:un plus|serait un plus|apprecie|appreciee|souhaite|souhaitee|atout|"
    r"idealement|optionnel|de preference|nice to have|bonus|preferred|"
    r"desirable|advantageous|ideally|a plus)\b"
)


def _clauses(line: str) -> list[str]:
    return [
        clause.strip()
        for clause in re.split(
            r"[,;]|(?<=[.!?])\s+|\s+(?:et|and|or|ou)\s+", line
        )
        if clause.strip()
    ]


def _classify(section: str, clause: str) -> str:
    folded = fold(clause)
    if _REQUIRED_MARKER.search(folded):
        return "required"
    if _PREFERRED_MARKER.search(folded):
        return "preferred"
    if section == "requirements":
        return "required"
    if section == "preferred":
        return "preferred"
    return "other"


def _marker_bucket(text: str) -> str | None:
    folded = fold(text)
    if _REQUIRED_MARKER.search(folded):
        return "required"
    if _PREFERRED_MARKER.search(folded):
        return "preferred"
    return None


def _segments(clause: str) -> list[tuple[str, bool]]:
    # Split a clause into (text, is_parenthesised) segments. A marker inside
    # parentheses ("SQL (PostgreSQL de préférence)") must stay scoped to the
    # parenthesised skill instead of reclassifying the whole clause.
    segments: list[tuple[str, bool]] = []
    pos = 0
    for match in re.finditer(r"\(([^()]*)\)", clause):
        head = clause[pos : match.start()].strip(" ,;")
        if head:
            segments.append((head, False))
        segments.append((match.group(1).strip(), True))
        pos = match.end()
    tail = clause[pos:].strip(" ,;")
    if tail:
        segments.append((tail, False))
    return segments or [(clause, False)]


_STOPWORDS = {
    # French function words
    "a", "au", "aux", "avec", "ce", "ces", "cet", "cette", "dans", "de", "des",
    "du", "elle", "en", "et", "eux", "il", "ils", "je", "la", "le", "les",
    "leur", "lui", "ma", "mais", "me", "meme", "mes", "moi", "mon", "ne",
    "nos", "notre", "nous", "on", "ou", "par", "pas", "pour", "qu", "que",
    "qui", "sa", "se", "ses", "son", "sur", "ta", "te", "tes", "toi", "ton",
    "tu", "un", "une", "vos", "votre", "vous", "y", "d", "l", "s", "n", "c",
    "j", "m", "t", "dans", "afin", "ainsi", "alors", "apres", "avant", "car",
    "comme", "comment", "donc", "dont", "egalement", "encore", "entre", "est",
    "ete", "etre", "fait", "faire", "faut", "plus", "peut", "sans", "selon",
    "si", "sont", "tout", "tous", "toute", "toutes", "tres", "trop", "vers",
    # English function words
    "the", "an", "and", "or", "of", "to", "in", "on", "for", "with", "at", "by",
    "from", "as", "is", "are", "be", "will", "you", "your", "we", "our", "us",
    "this", "that", "these", "those", "it", "its", "their", "they", "he", "she",
    "his", "her", "not", "no", "all", "any", "can", "may", "must", "should",
    "would", "could", "have", "has", "had", "do", "does", "did", "more", "most",
    "other", "such", "only", "also", "into", "than", "then", "there", "when",
    "where", "which", "who", "whom", "why", "how", "what", "about", "role",
    "team", "teams", "work", "working", "experience", "experiences", "years",
    "year", "months", "month", "minimum", "maximum", "plus", "bonus", "atout",
    "preferred", "required", "desirable", "ideally", "nice", "have", "strong",
    "good", "knowledge", "ability", "skills", "skill", "using", "use", "used",
    "new", "great", "join", "looking", "apply", "salary", "remote", "hybrid",
    "contract", "full", "time", "part", "permanent", "fixed", "term",
    "internship", "stage", "alternance", "freelance", "interim", "cdi", "cdd",
    "k€", "€", "rtt", "mutuelle", "poste", "candidature", "contact", "email",
    "phone", "bac", "ans", "annees", "mois", "niveau", "generaliste",
    "proactif", "directe", "approche", "deploiement", "politique", "ensemble",
    "cycle", "sujet", "dashboard", "dashboards", "reporting", "connaissance",
    "maitrise", "capacite", "redactionnelle", "rigueur", "confidentialite",
    "autonomie", "sens", "aptitude", "interet", "motivation", "envie",
    "excellent", "solide", "premiere", "premier", "bonne", "forte", "grand",
    "compte", "comptes", "zones", "zone", "date", "lieu", "equivalent",
    "business", "units", "ecarts", "campagnes", "freelances", "agences",
    "conversion", "site", "strategie", "roadmap", "contenu", "technique",
    "produits", "donnees", "analyse", "outils", "outil", "plateforme",
    "equipes", "equipe", "clients", "client", "projets", "projet", "process",
    "qualite", "service", "travail", "groupe", "entreprise", "societe",
    "structure", "collaborateur", "collaborateurs", "management", "gestion",
    "suivi", "appui", "mission", "missions", "profil", "formation", "diplome",
    "salaire", "remuneration", "contrat", "temps", "plein", "partiel",
    "teletravail", "start-up", "scale-up", "cabinet", "cote", "nous",
    "avez", "maitrisez", "connaissez", "travaillez", "participez",
    "recherchons", "cherchons", "souhaitez", "etes", "aimez", "savez",
    "pouvez", "devez", "serez", "sera", "serait", "avoir", "etre", "faire",
    "faut", "peut", "permettre", "assurer", "participer", "collaborer",
    "travailler", "gerer", "suivre", "analyser", "produire", "definir",
    "executer", "piloter", "coordonner", "optimiser", "accompagner",
    "ameliorer", "developper", "renforcer", "rejoindre", "rejoignez",
    "merci", "offrons", "proposons", "aise", "courant", "courante",
    "fluent", "professionnel", "intermediaire", "bilingue", "natif",
    "notions", "debutant", "engineering", "computer", "science",
    "statistics", "related", "field", "masters", "bachelor", "degree",
    "university", "school", "msc", "phd", "similaire", "similaires",
    "apprecie", "appreciee", "apprecies", "appreciees", "obligatoire",
    "idealement", "telephone", "autonome", "perseverant", "redaction",
    "annonces", "fluency", "jours", "semaine", "base", "deplacements",
    "aucune", "aucun", "requise", "requises", "requis", "preference",
    "preferences", "avance", "avancee", "avancees", "statistique",
    "statistiques", "data", "connaissances",
    "ponctuels", "bureau", "hybride", "j/semaine", "marie", "dupont",
}

_LEVEL_TOKEN = re.compile(r"^[abc][12]$")
_NUMBER_TOKEN = re.compile(r"^\d+(?:[./-]\d+)?[kK]?$")
_DEGREE_TOKEN = re.compile(r"^bac\+?\d$")
_EDU_CLAUSE = re.compile(
    r"\b(?:bac\+?\d|msc|phd|master|licence|bachelor|degree|diplome|"
    r"formation|university|school|computer science|statistics)\b"
)
_NOISE_LINE = re.compile(
    r"\[email\]|\[phone\]|@|\bcontact\b|\bcandidature\b|\bpostuler\b|"
    r"\bsalaire\b|\bremuneration\b|k€|€|\bteletravail\b|\brtt\b|\bmutuelle\b|"
    r"\bpackage\b|\bcontrat\b|\bcdi\b|\bcdd\b|\bposte\b|\bremote\b|\bhybride\b"
)


def _unknowns_from_line(
    line: str, matches: Iterable[SkillMatch], dictionary: SkillDictionary
) -> list[str]:
    folded = fold(line)
    if len(folded.split()) > _MAX_UNKNOWN_LINE_WORDS:
        return []
    if _EDU_CLAUSE.search(folded) or _NOISE_LINE.search(folded):
        return []
    for match in sorted(matches, key=lambda item: -len(item.matched)):
        folded = re.sub(
            r"(?<![a-z0-9])" + re.escape(match.matched) + r"(?![a-z0-9])",
            " ",
            folded,
        )
    folded = re.sub(r"[()\[\]{}]", " ", folded)
    found: list[str] = []
    for token in re.findall(r"[a-z0-9][a-z0-9+#./-]*", folded):
        token = token.strip(".-/")
        if len(token) < 3:
            continue
        if token in _STOPWORDS or token in _LANGUAGES_KEYS:
            continue
        if _LEVEL_TOKEN.match(token) or _NUMBER_TOKEN.match(token) or _DEGREE_TOKEN.match(token):
            continue
        if dictionary.find(token):
            continue
        found.append(token)
    return found


_LANGUAGES_KEYS = {
    "francais", "french", "anglais", "english", "espagnol", "spanish",
    "allemand", "german", "italien", "italian", "arabe", "arabic", "chinois",
    "chinese", "mandarin", "portugais", "portuguese", "neerlandais", "dutch",
    "russe", "russian", "japonais", "japanese",
}


def collect_skills(
    sections: dict[str, list[str]], dictionary: SkillDictionary
) -> tuple[
    dict[str, SkillMatch],
    dict[str, SkillMatch],
    dict[str, SkillMatch],
    tuple[str, ...],
    list[str],
]:
    required: dict[str, SkillMatch] = {}
    preferred: dict[str, SkillMatch] = {}
    other: dict[str, SkillMatch] = {}
    unknown: dict[str, None] = {}
    warnings: list[str] = []

    for section, lines in sections.items():
        if section not in _SKILL_SECTIONS:
            continue
        for line in lines:
            skip_unknowns = bool(_NOISE_LINE.search(fold(line)))
            for clause in _clauses(line):
                outer_bucket = _classify(section, clause)
                for segment_text, is_parenthesised in _segments(clause):
                    matches = dictionary.find(segment_text)
                    if section in _UNKNOWN_SECTIONS and not skip_unknowns:
                        for token in _unknowns_from_line(
                            segment_text, matches, dictionary
                        ):
                            unknown.setdefault(token, None)
                    segment_bucket = _marker_bucket(segment_text)
                    if segment_bucket is not None:
                        bucket = segment_bucket
                    elif is_parenthesised:
                        # No marker of its own ("(pandas)"): inherit the
                        # clause class. A parenthesised marker (handled
                        # above) never reaches this branch.
                        bucket = outer_bucket
                    else:
                        bucket = _classify(section, segment_text)
                    for match in matches:
                        if bucket == "required":
                            required.setdefault(match.canonical, match)
                        elif bucket == "preferred":
                            preferred.setdefault(match.canonical, match)
                        else:
                            other.setdefault(match.canonical, match)

    for skill in list(preferred):
        if skill in required:
            preferred.pop(skill)
            warnings.append(f"skill_in_both_sections:{skill}")
    for skill in list(other):
        if skill in required or skill in preferred:
            other.pop(skill)
    for skill in unknown:
        if skill in required or skill in preferred:
            unknown.pop(skill)

    return (
        required,
        preferred,
        other,
        tuple(unknown),
        warnings,
    )


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def parse_offer_dict(
    text: str,
    *,
    dictionary: SkillDictionary,
    degree_rows: Iterable[tuple[str, str, int]] = (),
) -> dict[str, Any]:
    """Parse raw ad text into ``{"offer": ..., "meta": ...}`` dicts."""
    normalized = normalize_text(text)
    clean, pii_count = redact_pii(normalized)

    sections, found_headings = split_sections(clean)
    title = extract_title(clean)
    contract = extract_contract(clean)
    location = extract_location(clean)
    remote = extract_remote(clean)
    salary = extract_salary(clean)
    seniority = extract_seniority(title)
    company = extract_company(clean)
    description = extract_description(clean, sections)
    responsibilities = extract_responsibilities(sections)
    years = parse_years(clean)
    degree = parse_degree(clean, degree_rows)
    languages = tuple(
        replace(language, raw=_strip_bullet(language.raw))
        for language in parse_languages(clean)
    )

    required_map, preferred_map, other_map, unknown, skill_warnings = collect_skills(
        sections, dictionary
    )
    required = tuple(required_map)
    preferred = tuple(preferred_map)
    other = tuple(other_map)
    warnings = list(skill_warnings)

    if not found_headings:
        warnings.append("no_sections")
    if not title:
        warnings.append("missing_title")
    if not company:
        warnings.append("missing_company")
    if not location:
        warnings.append("missing_location")
    if not salary:
        warnings.append("missing_salary")
    if not contract:
        warnings.append("missing_contract")
    if not required:
        warnings.append("no_required_skills")
    if years.ambiguous:
        warnings.append("ambiguous_years")
    if years.negated:
        warnings.append("negated_years")
    if degree.ambiguous:
        warnings.append("education_ambiguous")
    if degree.in_progress:
        warnings.append("degree_in_progress")
    for language in languages:
        if language.level_source == "inferred":
            warnings.append(f"inferred_language_level:{language.language}")
    if pii_count:
        warnings.append(f"pii_redacted:{pii_count}")
    if unknown:
        warnings.append(f"unknown_skills:{len(unknown)}")

    years_dict = years.to_dict()
    years_dict["raw"] = _strip_bullet(years_dict["raw"])
    education_dict = degree.to_dict()
    education_dict["raw"] = _strip_bullet(education_dict["raw"])
    education = (education_dict["raw"],) if education_dict["raw"] else ()
    evidence = {
        "title": {"value": title, "tier": "verbatim"},
        "contract": {"value": contract, "tier": "verbatim"},
        "location": {"value": location, "tier": "verbatim"},
        "remote": {"value": remote, "tier": "verbatim"},
        "salary": {"value": salary, "tier": "verbatim"},
        "years": years_dict,
        "education": education_dict,
        "languages": [language.to_dict() for language in languages],
        "required_skills": {
            skill: {"matched": required_map[skill].matched, "tier": required_map[skill].tier}
            for skill in required
        },
        "preferred_skills": {
            skill: {"matched": preferred_map[skill].matched, "tier": preferred_map[skill].tier}
            for skill in preferred
        },
        "unknown_skills": list(unknown),
    }

    offer = {
        "id": stable_id(clean),
        "title": title,
        "company": company,
        "description": description,
        "location": location,
        "contract": contract,
        "seniority": seniority,
        "remote": remote,
        "salary": salary,
        "responsibilities": list(responsibilities),
        "required_skills": list(required),
        "preferred_skills": list(preferred),
        "other_skills": list(other),
        "unknown_skills": list(unknown),
        "experience": {"min_years": years.min_years, "max_years": years.max_years},
        "education": list(education),
        "education_level": {"min": degree.level_min, "max": degree.level_max},
        "languages": [language.to_dict() for language in languages],
        "raw_text": clean,
        "source": "parsed",
        "schema_version": SCHEMA_VERSION,
        "parser_version": PARSER_VERSION,
        "warnings": list(dict.fromkeys(warnings)),
        "evidence": evidence,
    }
    meta = {
        "parser_name": "offer_regex",
        "parser_version": PARSER_VERSION,
        "schema_version": SCHEMA_VERSION,
        "warnings": list(dict.fromkeys(warnings)),
        "needs_review": _needs_review(warnings, offer),
        "sections_found": sorted(sections),
    }
    return {"offer": offer, "meta": meta}


def _needs_review(warnings: list[str], offer: dict[str, Any]) -> list[str]:
    review: list[str] = []
    if "missing_title" in warnings:
        review.append("title")
    if not offer["company"]:
        review.append("company")
    if not offer["location"]:
        review.append("location")
    if not offer["salary"]:
        review.append("salary")
    if not offer["required_skills"]:
        review.append("required_skills")
    return review


class DeterministicOfferParser:
    """Deterministic offer parser; dictionaries are injected per call."""

    name = "offer_regex"
    version = PARSER_VERSION

    def parse(
        self,
        text: str,
        *,
        dictionary: SkillDictionary,
        degree_rows: Iterable[tuple[str, str, int]] = (),
    ) -> dict[str, Any]:
        return parse_offer_dict(
            text, dictionary=dictionary, degree_rows=degree_rows
        )
