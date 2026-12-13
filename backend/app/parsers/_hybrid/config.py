"""Single source of truth for every regex, alias list and constant.

The pipeline modules (``splitter``, ``regex_fields``, ``llm_sections``,
``postprocess``) contain logic only: no inline regex and no section aliases.
Adding a section label or a city is therefore a one-line change here.

Everything is plain data (tuples, compiled patterns) so it can be imported by
the tests without side effects.
"""
from __future__ import annotations

import re
from pathlib import Path

# ---------------------------------------------------------------------------
# Section aliases
# ---------------------------------------------------------------------------
# Canonical section -> every label observed in French and English CVs.
# Matching is case- and accent-insensitive (see ``splitter.normalize``), so the
# strings below are written naturally and normalised at import time.
SECTION_ALIASES: dict[str, tuple[str, ...]] = {
    "summary": (
        "profil", "profil professionnel", "résumé", "resume", "objectif",
        "objectif professionnel", "à propos", "a propos", "présentation",
        "presentation", "summary", "profile", "about", "about me", "objective",
    ),
    "experience": (
        "expérience", "expériences", "expérience professionnelle",
        "expériences professionnelles", "experience professionnelle",
        "experiences professionnelles", "parcours professionnel",
        "stages", "stage", "stages et expériences professionnelles",
        "stages et experiences professionnelles", "experience", "experiences",
        "work experience", "professional experience", "employment history",
        "work history", "internships",
    ),
    "education": (
        "formation", "formations", "formation académique",
        "formations académiques", "formation academique",
        "formations academiques", "diplôme", "diplômes", "diplome", "diplomes",
        "parcours académique", "parcours academique", "éducation", "education",
        "études", "etudes", "academic background", "qualifications",
        "formation en ligne", "formations en ligne",
        "parcours scolaire", "parcours scolaires", "scolarité", "scolarite",
        "cursus", "cursus scolaire", "études supérieures", "etudes superieures",
    ),
    "skills": (
        "compétence", "compétences", "competence", "competences",
        "compétences techniques", "competences techniques",
        "compétences informatiques", "competences informatiques",
        "compétences clés", "competences cles", "skills", "technical skills",
        "core skills", "key skills", "outils", "logiciels",
        "logiciels et outils", "tools", "technologies",
    ),
    "languages": (
        "langue", "langues", "langues parlées", "langues parlees",
        "languages", "language skills",
    ),
    "certifications": (
        "certification", "certifications", "certificats",
        "certifications obtenues", "formations complémentaires",
        "formations complementaires", "attestations", "certificates",
        "licenses", "licences",
    ),
    # Explicit "other" labels. Unknown headers also land here.
    "other": (
        "loisirs", "centres d'intérêt", "centres d interet",
        "centres d'intérêts", "centres d'intérêt et activités",
        "centres d'intérêt et activités parallèles", "hobbies", "références",
        "references", "divers", "intérêts", "interets", "activités",
        "activites", "travaux et projets", "projets", "projets académiques",
        "projets academiques", "contact", "coordonnées", "coordonnees",
        "informations personnelles", "détails personnels",
        "details personnels", "activités parascolaires",
        "activites parascolaires",
    ),
}

# Order used when a text contains several headers of the same kind.
SECTION_ORDER: tuple[str, ...] = (
    "summary", "experience", "education", "skills", "languages",
    "certifications", "other",
)

IDENTITY = "identity"
OTHER = "other"

# ---------------------------------------------------------------------------
# Header detection
# ---------------------------------------------------------------------------
HEADER_MAX_CHARS = 40
HEADER_MAX_WORDS = 7
# A line is "mostly uppercase" when at least this share of its letters is upper.
HEADER_UPPER_SHARE = 0.70
# Unknown (not in SECTION_ALIASES) headers need uppercase + at least 2 words.
# Title-case is only trusted for known aliases: otherwise a job title such as
# "Développeur Backend" would open a section. See README "known failure cases".
UNKNOWN_HEADER_MIN_WORDS = 2

TRAILING_MARKER_RE = re.compile(r"[\s:：_\u2014\u2013=~\-]+$")
UNDERLINE_ONLY_RE = re.compile(r"^\s*[_=~\-–—]{3,}\s*$")
BULLET_PREFIX_RE = re.compile(r"^[\s•●▪◦·*\-–—]+")

# ---------------------------------------------------------------------------
# Contact fields
# ---------------------------------------------------------------------------
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")

# Tried in order; the first pattern that finds a match wins. Morocco first
# because 06/07 is also a French mobile prefix and this project targets
# Moroccan CVs.
PHONE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:\+212|00212)[\s.\-]?\d(?:[\s.\-]?\d){8}"),
    re.compile(r"(?:\+33|0033)[\s.\-]?\d(?:[\s.\-]?\d){8}"),
    re.compile(r"\b0[5-7](?:[\s.\-]?\d){8}\b"),
    re.compile(r"\b0[1-9](?:[\s.\-]?\d){8}\b"),
)
PHONE_MIN_DIGITS = 9
PHONE_MAX_DIGITS = 15
YEAR_RANGE_RE = re.compile(r"\b(?:19|20)\d{2}\s*[-–]\s*(?:19|20)\d{2}\b")
MONTH_DATE_RE = re.compile(r"\b(?:19|20)\d{2}\s*[-/]\s*(?:0[1-9]|1[0-2])\b")

LINKEDIN_RE = re.compile(
    r"(?:https?://)?(?:www\.)?linkedin\.com/[^\s|,;)\]]+", re.IGNORECASE
)
GITHUB_RE = re.compile(
    r"(?:https?://)?(?:www\.)?github\.com/[^\s|,;)\]]+", re.IGNORECASE
)
URL_TRAILING_CHARS = ".,;:)]}'\""

# Known cities (Morocco + common French ones), alias -> canonical spelling.
# The alias is matched accent- and case-insensitively on the whole text.
KNOWN_CITIES: dict[str, str] = {
    "casablanca": "Casablanca",
    "rabat": "Rabat",
    "marrakech": "Marrakech",
    "marrakesh": "Marrakech",
    "fes": "Fès",
    "fez": "Fès",
    "tanger": "Tanger",
    "tangier": "Tanger",
    "agadir": "Agadir",
    "meknes": "Meknès",
    "oujda": "Oujda",
    "kenitra": "Kénitra",
    "tetouan": "Tétouan",
    "sale": "Salé",
    "safi": "Safi",
    "el jadida": "El Jadida",
    "mohammedia": "Mohammedia",
    "khouribga": "Khouribga",
    "beni mellal": "Béni Mellal",
    "nador": "Nador",
    "settat": "Settat",
    "berrechid": "Berrechid",
    "taza": "Taza",
    "essaouira": "Essaouira",
    "laayoune": "Laâyoune",
    "dakhla": "Dakhla",
    "ifrane": "Ifrane",
    "al hoceima": "Al Hoceïma",
    "errachidia": "Errachidia",
    "ouarzazate": "Ouarzazate",
    "taroudant": "Taroudant",
    "larache": "Larache",
    "khemisset": "Khémisset",
    "guelmim": "Guelmim",
    "chefchaouen": "Chefchaouen",
    "temara": "Témara",
    "bouskoura": "Bouskoura",
    "paris": "Paris",
    "lyon": "Lyon",
    "marseille": "Marseille",
    "toulouse": "Toulouse",
    "bordeaux": "Bordeaux",
    "lille": "Lille",
    "nantes": "Nantes",
    "nice": "Nice",
    "strasbourg": "Strasbourg",
    "rennes": "Rennes",
    "montpellier": "Montpellier",
    "grenoble": "Grenoble",
}

# Words that identify an address/contact line. Used to prefer the city written
# in the contact block over a city mentioned in a school name.
CITY_CONTACT_WORDS: tuple[str, ...] = (
    "rue", "avenue", "boulevard", "bd", "lot", "villa", "residence",
    "adresse", "bp", "b.p", "quartier", "immeuble", "etage", "appartement",
    "hay", "cite", "bloc",
)

# A name candidate: letters, spaces, apostrophes, hyphens and dots.
NAME_TOKEN_RE = re.compile(r"^[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'’.\-]*$")
NAME_MIN_TOKENS = 2
NAME_MAX_TOKENS = 4
# Words that reveal a job title rather than a person name.
NAME_STOPWORDS: frozenset[str] = frozenset({
    "developpeur", "developpeuse", "ingenieur", "analyste", "manager",
    "chef", "charge", "chargee", "consultant", "comptable", "auditeur",
    "responsable", "data", "scientist", "engineer", "developer", "analyst",
    "officer", "specialist", "intern", "stagiaire", "curriculum", "vitae",
    "cv", "resume", "profil", "profile",
})

# ---------------------------------------------------------------------------
# Lists: skills, languages, certifications
# ---------------------------------------------------------------------------
# Newline, comma, bullet, pipe and semicolon all separate entries.
LIST_SPLIT_RE = re.compile(r"[\n\r,|;•●▪◦·]+")
BULLET_GLYPHS = "•●▪◦·*"
SKILL_MAX_WORDS = 10
SKILL_MAX_CHARS = 60
# Words that cannot end a skill: the value was cut or is a sentence fragment.
DANGLING_WORDS: frozenset[str] = frozenset({
    "de", "du", "des", "la", "le", "les", "et", "ou", "a", "au", "aux",
    "en", "pour", "avec", "dans", "sur", "par", "and", "of", "the", "with",
    "for", "in", "to", "on", "at",
})

# CEFR levels and free-text levels. Longer alternatives come first so that
# "très bon niveau" is not truncated to "bon niveau".
LEVEL_RE = re.compile(
    r"(?:(?:niveau|level)\s*)?\b(?:A1|A2|B1|B2|C1|C2)\b"
    r"|\b(?:langue maternelle|mother tongue|natif|native|bilingue|bilingual|"
    r"maternelle)\b"
    r"|\b(?:très bon niveau|tres bon niveau|bon niveau|notions? de base|"
    r"notions?|courant|fluent|débutant|debutant|intermédiaire|intermediaire|"
    r"avancé|avance|excellent|maîtrise|maitrise)\b",
    re.IGNORECASE,
)
# A line that is only a level (table layout: names column, then levels column).
LEVEL_ONLY_RE = re.compile(
    r"^\s*(?:niveau|level)?\s*"
    r"(?:A1|A2|B1|B2|C1|C2|"
    r"langue maternelle|mother tongue|natif|native|bilingue|bilingual|"
    r"maternelle|très bon niveau|tres bon niveau|bon niveau|notions? de base|"
    r"notions?|courant|fluent|débutant|debutant|intermédiaire|intermediaire|"
    r"avancé|avance|excellent|maîtrise|maitrise)\s*[.:]?\s*$",
    re.IGNORECASE,
)
LANGUAGE_NAME_MAX_WORDS = 4
LANGUAGE_NAME_MAX_CHARS = 30

# ---------------------------------------------------------------------------
# Education (regex-only path)
# ---------------------------------------------------------------------------
# A complete entry on ONE line: "2018 - 2020 : Master Informatique".
# If any non-empty line of the section does not fit, the whole section is sent
# to the LLM instead (no partial guess).
EDUCATION_ENTRY_RE = re.compile(
    r"^(?:[-–—:]\s*)?"
    r"(?P<start>(?:19|20)\d{2})\s*(?:[-–—/]|à|to)\s*"
    r"(?P<end>(?:19|20)\d{2})\s*"
    r"(?:[:–—\-]\s*)?"
    r"(?P<degree>[^\s].*)$"
)

# ---------------------------------------------------------------------------
# Experience block splitting
# ---------------------------------------------------------------------------
_MONTHS = (
    r"janvier|février|fevrier|mars|avril|mai|juin|juillet|août|aout|"
    r"septembre|octobre|novembre|décembre|decembre|"
    r"january|february|march|april|may|june|july|august|september|october|"
    r"november|december"
)
DATE_TOKEN_RE = re.compile(
    r"(?:"
    r"(?:0?[1-9]|[12]\d|3[01])[\s./\-]+(?:0?[1-9]|1[0-2])[\s./\-]+(?:19|20)\d{2}"
    r"|(?:0?[1-9]|1[0-2])[\s./\-]+(?:19|20)\d{2}"
    r"|(?:0?[1-9]|[12]\d|3[01])(?:er|e|ème|eme)?[\s./\-]+"
    r"(?:" + _MONTHS + r")(?:[\s./\-]+\d{2,4})?"
    r"|(?:" + _MONTHS + r")\s+(?:19|20)\d{2}"
    r"|(?:" + _MONTHS + r")\b"
    r"|\b(?:19|20)\d{2}\b"
    r"|présent|present|aujourd'?hui|en cours|actuel(?:lement)?|current|now"
    r")",
    re.IGNORECASE,
)
# A date counts as "starting" a line when it begins within this many chars
# (the "Du " in "Du 05/04/2021 au ..." is 3 chars).
DATE_START_WINDOW = 12
EXPERIENCE_MIN_CHARS = 8

# ---------------------------------------------------------------------------
# LLM: NuExtract 3 chat by default; NuExtract 1.x and chat models selectable.
# ---------------------------------------------------------------------------
# ``llm_sections.SectionLLM`` chooses the prompt style from the tag
# (``prompt_style_for``): ``nuextract3`` -> /api/chat with template roles,
# ``nuextract`` (1.x) -> raw /api/generate, anything else -> /api/chat rules.
DEFAULT_MODEL = "numind/nuextract3:Q4_K_M"
OLLAMA_BASE_URL = "http://localhost:11434"
LLM_TIMEOUT = 300.0
LLM_TEMPERATURE = 0.0
LLM_NUM_PREDICT = 2048
LLM_NUM_CTX = 8192
LLM_STOP = ("<|end-output|>",)
OUTPUT_OPEN = "<|output|>"
OUTPUT_CLOSE = "<|end-output|>"

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"

# Full-CV template for the whole-document fallback (empty leaves).
FULL_TEMPLATE: dict = {
    "identity": {
        "full_name": "",
        "email": "",
        "phone": "",
        "city": "",
        "country": "",
    },
    "summary": "",
    "experiences": [
        {"title": "", "company": "", "start": "", "end": "", "bullets": []}
    ],
    "education": [
        {
            "degree": "",
            "institution": "",
            "start_year": "",
            "end_year": "",
        }
    ],
    "skills": [],
    "languages": [{"name": "", "level": ""}],
    "certifications": [],
}

# Fields of the shared schema, used for ``_meta.source_by_field``.
FIELD_ORDER: tuple[str, ...] = (
    "full_name", "email", "phone", "city", "country",
    "summary", "experiences", "education", "skills", "languages",
    "certifications",
)
