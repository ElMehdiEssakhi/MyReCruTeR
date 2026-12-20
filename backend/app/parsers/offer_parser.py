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
    _languages_in,
    classify_remote,
    fold,
    normalize_text,
    parse_degree,
    parse_languages,
    parse_years,
    redact_pii,
    seniority_from_years,
    stable_id,
    strip_markdown,
)
from .offer_skills import classify_section_skills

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
        "what we're looking for",
        "what we are looking for",
        "what you bring",
        "what you'll need",
        "what you will need",
        "who you are",
        "your profile",
        "qualifications",
        "experience",
        "experiences",
        "required skills",
        "required qualifications",
        "skills required",
        "technical skills",
        "hard skills",
        "mandatory",
        "essential",
    ),
    "preferred": (
        "competences appreciees",
        "competences souhaitees",
        "nice to have",
        "un plus",
        "bonus",
        "atouts",
        "preferred",
        "preferred skills",
        "desirable",
        "plus",
        "bonus points",
        "stand out",
        "would be nice",
        "good to have",
        "a plus",
        "en plus",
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
_DASH = r"[-\u2013\u2014]"
# Thousands can be grouped with a space, a dot or a comma ("12 000", "12.000",
# "12,000"). The grouped form is tried first so a comma amount is never read as
# a partial number ("12,000 MAD" must not become "000 MAD").
_NUM = r"(?:\d{1,3}(?:[ .,]\d{3})*|\d+)"
_AMOUNT = rf"(?:{_NUM}(?:\s*k)?)"
_SALARY = re.compile(
    rf"€\s*{_AMOUNT}(?:\s*{_DASH}\s*€?\s*{_AMOUNT})?"
    rf"|{_AMOUNT}(?:\s*{_DASH}\s*{_AMOUNT})?\s*k\s*€"
    # MAD / dirham amounts: "12 000 - 16 000 MAD", "12.000 MAD", "15k MAD"
    rf"|{_AMOUNT}(?:\s*{_DASH}\s*{_AMOUNT})?\s*(?:MAD|DH|dirhams?)\b"
    rf"|{_NUM}\s*k\s*(?:MAD|DH)\b",
    re.IGNORECASE,
)
_SENIORITY = re.compile(
    r"\b(stagiaire|intern|junior|senior|lead|principal|manager|debutant|confirme)\b"
)
_COMPANY = re.compile(
    r"(?i:rejoignez|chez|join)\s+([A-Z][\w&.'-]*(?:\s+[A-Z][\w&.'-]*){0,3})"
)
_PLACEHOLDER_COMPANY = re.compile(r"\[(?!EMAIL\]|PHONE\])[^\]]{2,30}\]")
# Labeled metadata lines some boards append at the end of the ad
# ("Entreprise : Manpower maroc"). Used only as a fallback. The value must
# share the label's line: a bare "ENTREPRISE :" heading followed by a
# paragraph must not capture the paragraph (``\s`` would cross lines).
_LABELED_COMPANY = re.compile(
    r"(?im)^[ \t]*(entreprise|soci[ée]t[ée]|company|annonceur)[ \t]*:[ \t]*(\S[^\n]*)$"
)
_LABELED_COMPANY_REJECT = {
    "confidentiel", "confidentielle", "non disponible", "n/a", "-", "nc",
}
_LABELED_COMPANY_CUT = re.compile(
    r"\s+(?:t[ée]l[ée]phone|suivez|suivre|site web|http)\b.*$", re.I
)


def _labeled_company(text: str) -> str:
    """Company from a labeled ``Entreprise :``/``Annonceur :`` line, if usable.

    ``Entreprise``/``Société``/``Company`` win over ``Annonceur``; values
    like ``Confidentiel`` or ``Non disponible`` count as missing. The value
    is cut at the next metadata label glued onto the same line.
    """
    by_label: dict[str, str] = {}
    for match in _LABELED_COMPANY.finditer(text):
        label = fold(match.group(1))
        value = _LABELED_COMPANY_CUT.split(match.group(2).strip())[0]
        value = value.strip().rstrip(".,;")
        # A company name is short; a sentence means the label was a
        # section heading or the poster wrote prose, not a name.
        if not value or len(value) > 60 or len(value.split()) > 6:
            continue
        if not any(ch.isalpha() for ch in value):
            continue
        if value.startswith("[") or fold(value) in _LABELED_COMPANY_REJECT:
            continue
        by_label.setdefault(label, value)
    for label in ("entreprise", "societe", "company", "annonceur"):
        if label in by_label:
            return by_label[label]
    return ""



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

    for raw_line in text.splitlines()[1:5]:
        header = _company_header(raw_line.strip())
        if header:
            return header[1]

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
    """Work-mode enum (``onsite`` | ``hybrid`` | ``remote``), "" if unstated."""
    mode, _raw = classify_remote(text)
    return mode


def extract_contract_terms(text: str) -> list[str]:
    """Every canonical contract term present, in ``_CONTRACTS`` order.

    ``Full-time, Permanent contract`` yields both terms instead of
    letting the first match shadow the rest; ``contract`` itself keeps
    the primary term for compatibility.
    """
    folded = fold(text)
    return [
        canonical for canonical, pattern in _CONTRACTS if pattern.search(folded)
    ]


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
_HEADER_SPLIT = re.compile(r"\s+[-\u2013\u2014|]\s+")


def _company_header(line: str) -> tuple[str, str] | None:
    """Split a ``Company - City, Country`` header line.

    Real ads often put the company and the location on one line under the
    title. ``_company_candidate`` rejects that shape because of the comma, so
    recognise it first and return both halves.
    """
    parts = _HEADER_SPLIT.split(line.strip(), maxsplit=1)
    if len(parts) != 2:
        return None
    name, tail = parts[0].strip(), parts[1].strip()
    if (
        not name
        or not tail
        or _heading_for(line)
        or _heading_for(name)
        or _is_contract_token(name)
    ):
        return None
    words = [word for word in name.split() if word]
    if not 1 <= len(words) <= 5 or len(name) > 48:
        return None
    if not all(
        not any(ch.isalpha() for ch in word)
        or word[0].isupper()
        or fold(word) in _COMPANY_CONNECTORS
        for word in words
    ):
        return None
    city, comma, country = tail.partition(",")
    if not comma or not city.strip() or not country.strip():
        return None
    if not country.strip()[0].isupper():
        return None
    return name, tail


def _company_candidate(line: str) -> bool:
    # Conservative shape test for a bare company line ("Atlas Data Solutions").
    if _heading_for(line) or line.startswith(tuple(_BULLETS)):
        return False
    if _is_contract_token(line) or "@" in line or "[" in line or "," in line:
        return False
    if ":" in line:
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
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    # "Nordlicht Digital - Lyon, France": company and city share one header.
    for line in lines[1:4]:
        header = _company_header(line)
        if header:
            return header[0]
    match = _COMPANY.search(text)
    if match:
        return match.group(1).strip()
    # Labeled metadata line ("Entreprise : ...") beats guessing from a
    # bare header line, which on board pages is often navigation chrome.
    labeled = _labeled_company(text)
    if labeled:
        return labeled
    # Bare line right after the title line (common in real ads):
    # "Atlas Data Solutions" on its own line under the title.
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
    # Generic requirement words: they describe a skill, they are not one.
    "logiciel", "logiciels", "outil", "outils", "solution", "solutions",
    "application", "applications", "environnement", "maitrise", "maitriser",
    "connaissance", "connaissances", "competence", "competences", "capacite",
    "capacites",
    # Languages are their own field; never report them as unknown skills.
    "francais", "french", "anglais", "english", "espagnol", "spanish",
    "allemand", "german", "italien", "italian", "arabe", "arabic", "chinois",
    "chinese", "mandarin", "portugais", "portuguese", "neerlandais", "dutch",
    "russe", "russian", "japonais", "japanese",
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
    # Shared implementation (``offer_skills``): same bucket precedence
    # the hybrid parser's deterministic override uses, phrase-level
    # unknowns, and section/line provenance on every hit.
    classified = classify_section_skills(
        sections, dictionary, stopwords=_STOPWORDS
    )
    return (
        classified["required"],  # type: ignore[return-value]
        classified["preferred"],  # type: ignore[return-value]
        classified["other"],  # type: ignore[return-value]
        tuple(classified["unknown"]),  # type: ignore[arg-type]
        list(classified["warnings"]),  # type: ignore[arg-type]
    )


def _apply_language_section_requirement(
    languages: tuple, sections: dict[str, list[str]]
) -> tuple:
    """Section context decides requirement when the clause has no marker.

    "Professional proficiency in French and English" under a requirements
    heading is a required language even though no marker word appears.
    """
    by_section: dict[str, set[str]] = {}
    for section, requirement in (("requirements", "required"), ("preferred", "preferred")):
        found: set[str] = set()
        for line in sections.get(section, []):
            found.update(_languages_in(fold(line)))
        by_section[requirement] = found
    result = []
    for language in languages:
        if language.requirement == "unspecified":
            if language.language in by_section.get("required", set()):
                result.append(replace(language, requirement="required"))
                continue
            if language.language in by_section.get("preferred", set()):
                result.append(replace(language, requirement="preferred"))
                continue
        result.append(language)
    return tuple(result)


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
    normalized = strip_markdown(normalize_text(text))
    clean, pii_count = redact_pii(normalized)

    sections, found_headings = split_sections(clean)
    title = extract_title(clean)
    contract = extract_contract(clean)
    location = extract_location(clean)
    remote, remote_raw = classify_remote(clean)
    salary = extract_salary(clean)
    seniority = extract_seniority(title)
    company = extract_company(clean)
    description = extract_description(clean, sections)
    responsibilities = extract_responsibilities(sections)
    years = parse_years(clean)
    degree = parse_degree(clean, degree_rows)
    languages = _apply_language_section_requirement(
        tuple(
            replace(language, raw=_strip_bullet(language.raw))
            for language in parse_languages(clean)
        ),
        sections,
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
        "remote": {"value": remote, "raw": remote_raw, "tier": "verbatim"},
        "salary": {"value": salary, "tier": "verbatim"},
        "years": years_dict,
        "education": education_dict,
        "languages": [language.to_dict() for language in languages],
        "required_skills": {
            skill: required_map[skill].to_dict() for skill in required
        },
        "preferred_skills": {
            skill: preferred_map[skill].to_dict() for skill in preferred
        },
        "other_skills": {
            skill: other_map[skill].to_dict() for skill in other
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
        "contract_terms": extract_contract_terms(clean),
        "seniority": seniority,
        "seniority_inferred": seniority_from_years(years.min_years, years.max_years),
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
    if offer.get("unknown_skills"):
        review.append("unknown_skills")
    if "education_ambiguous" in warnings:
        review.append("education_level")
    if "ambiguous_years" in warnings:
        review.append("experience")
    return review


_PRESENCE_WARNINGS: tuple[tuple[str, str], ...] = (
    ("missing_title", "title"),
    ("missing_company", "company"),
    ("missing_location", "location"),
    ("missing_salary", "salary"),
    ("missing_contract", "contract"),
)


def refresh_presence(
    warnings: list[str], offer: dict[str, Any]
) -> tuple[list[str], list[str]]:
    """Recompute presence warnings against the final field values.

    The hybrid merge fills fields after the regex pass ran, so copying the
    regex warnings would keep calling populated fields "missing" and send
    them to ``needs_review``. Returns the refreshed warnings and review list.
    """
    refreshed = list(warnings)
    for warning, field in _PRESENCE_WARNINGS:
        if offer.get(field):
            refreshed = [item for item in refreshed if item != warning]
        elif warning not in refreshed:
            refreshed.append(warning)
    if offer.get("required_skills"):
        refreshed = [item for item in refreshed if item != "no_required_skills"]
    elif "no_required_skills" not in refreshed:
        refreshed.append("no_required_skills")
    refreshed = list(dict.fromkeys(refreshed))
    return refreshed, _needs_review(refreshed, offer)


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
