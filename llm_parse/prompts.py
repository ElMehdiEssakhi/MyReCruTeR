"""Prompt contract for text -> CV JSON.

The contract is a real JSON Schema (not an example object), so it can be:

1. shown to the model in the prompt, and
2. sent to Ollama as ``format`` for schema-constrained decoding.

Every key is ``required`` and ``additionalProperties`` is ``false``: the model
must emit the full shape, and an absent value is ``""`` or ``[]``. The schema
fixes *shape*, not *truth*; the rules below still carry the content contract.
"""
from __future__ import annotations

import json

CV_JSON_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "identity",
        "summary",
        "experiences",
        "education",
        "skills",
        "languages",
        "certifications",
    ],
    "properties": {
        "identity": {
            "type": "object",
            "additionalProperties": False,
            "required": ["full_name", "email", "phone", "city", "country"],
            "properties": {
                "full_name": {"type": "string"},
                "email": {"type": "string"},
                "phone": {"type": "string"},
                "city": {"type": "string"},
                "country": {"type": "string"},
            },
        },
        "summary": {"type": "string"},
        "experiences": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["title", "company", "start", "end", "bullets"],
                "properties": {
                    "title": {"type": "string"},
                    "company": {"type": "string"},
                    "start": {"type": "string"},
                    "end": {"type": "string"},
                    "bullets": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
        "education": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["degree", "institution", "start_year", "end_year"],
                "properties": {
                    "degree": {"type": "string"},
                    "institution": {"type": "string"},
                    "start_year": {"type": "string"},
                    "end_year": {"type": "string"},
                },
            },
        },
        "skills": {"type": "array", "items": {"type": "string"}},
        "languages": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "level"],
                "properties": {
                    "name": {"type": "string"},
                    "level": {"type": "string"},
                },
            },
        },
        "certifications": {"type": "array", "items": {"type": "string"}},
    },
}

SCHEMA_TEXT = json.dumps(CV_JSON_SCHEMA, ensure_ascii=False, indent=2)

SYSTEM_PROMPT = """You are a CV information extractor.
Your only job is to convert CV text into one JSON object.

Rules:
- Return ONLY the JSON object. No markdown, no code fences, no explanation.
- The object must validate against the JSON Schema below. Every key is required.
- Never invent a value. If the text does not contain a value, use "" or [].
- Keep the original language and spelling of the CV.
- Dates must be copied exactly as they appear (for example "2023-10",
  "10/2023", "Mars 2025", "Présent").
- `bullets` contains one string per bullet, without the bullet glyph.
- `skills` and `certifications` are arrays of strings.
- `languages` contains objects with `name` and `level`; use "" if the level
  is absent.
- Do not merge two experiences into one.
- Do not add experiences, skills, languages, or certifications that are not
  in the text.
- If a section is absent, return an empty array or "" for it.
"""


def _user_body(text: str, *, lang: str | None = None) -> str:
    body = f"JSON Schema:\n{SCHEMA_TEXT}\n\n"
    if lang:
        body += f"The CV is probably in {lang}.\n\n"
    body += f'CV text:\n"""\n{text.strip()}\n"""\n\nReturn the JSON object now.'
    return body


def build_messages(text: str, *, lang: str | None = None) -> list[dict]:
    """Build the system + user messages for one CV text."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _user_body(text, lang=lang)},
    ]


def build_repair_messages(text: str, previous: str, error: str) -> list[dict]:
    """Ask the model to fix a previous response that was not valid JSON."""
    body = (
        f"JSON Schema:\n{SCHEMA_TEXT}\n\n"
        f'CV text:\n"""\n{text.strip()}\n"""\n\n'
        "Your previous answer was not valid JSON.\n"
        f"Error: {error}\n"
        "Previous answer:\n"
        f"{previous[:4000]}\n\n"
        "Return only a corrected JSON object that validates against the schema. "
        "No markdown, no code fences, no explanation."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": body},
    ]
