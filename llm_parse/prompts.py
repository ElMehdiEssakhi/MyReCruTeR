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

# Same shape as CV_JSON_SCHEMA, but with empty leaves instead of JSON Schema
# keywords. Extraction models such as NuExtract are fine-tuned on this
# "template" form: the structure says what to extract, "" / [] mark the leaves.
CV_TEMPLATE = {
    "identity": {
        "full_name": "",
        "email": "",
        "phone": "",
        "city": "",
        "country": "",
    },
    "summary": "",
    "experiences": [
        {
            "title": "",
            "company": "",
            "start": "",
            "end": "",
            "bullets": [],
        }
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

TEMPLATE_TEXT = json.dumps(CV_TEMPLATE, ensure_ascii=False, indent=2)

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


def build_nuextract_messages(
    text: str,
    *,
    template: dict | None = None,
    example: dict | None = None,
) -> list[dict]:
    """Build the prompt format NuExtract (phi-3) was fine-tuned on.

    NuExtract expects a single user message shaped like::

        ### Template:
        { ...output shape with empty leaves... }
        ### Text:
        <document>

    ``example`` is optional; when given it is shown as a filled-in output.
    """
    payload = CV_TEMPLATE if template is None else template
    body = "### Template:\n" + json.dumps(payload, ensure_ascii=False, indent=2)
    if example is not None:
        body += "\n### Example:\n" + json.dumps(example, ensure_ascii=False, indent=2)
    body += f"\n### Text:\n{text.strip()}"
    return [{"role": "user", "content": body}]


def build_nuextract_repair_messages(
    text: str,
    previous: str,
    error: str,
    *,
    template: dict | None = None,
) -> list[dict]:
    """Ask NuExtract to redo an answer that was not valid JSON."""
    payload = CV_TEMPLATE if template is None else template
    body = (
        "### Template:\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
        + f"\n### Text:\n{text.strip()}\n\n"
        + "Your previous answer was not valid JSON.\n"
        + f"Error: {error}\n"
        + "Previous answer:\n"
        + f"{previous[:4000]}\n\n"
        + "Return only a corrected JSON object that follows the template. "
        + "No markdown, no code fences, no explanation."
    )
    return [{"role": "user", "content": body}]


def prompt_style_for(model: str | None) -> str:
    """Return the prompt style that fits a model tag.

    NuExtract models are fine-tuned on the template format; every other model
    gets the generic JSON-Schema prompt.
    """
    return "nuextract" if "nuextract" in (model or "").lower() else "default"


# Section names, in the order they appear in the canonical CV template.
# Used by ``parse_cv_by_section`` to iterate over each section independently.
CV_SECTIONS = (
    "identity",
    "summary",
    "experiences",
    "education",
    "skills",
    "languages",
    "certifications",
)

# Mapping from section name to the list of property keys that belong to it,
# as they appear in ``CV_JSON_SCHEMA``.  When a section is parsed in isolation,
# only these keys are requested from the model.
SECTION_KEYS = {
    "identity": ("full_name", "email", "phone", "city", "country"),
    "summary": ("summary",),
    "experiences": ("title", "company", "start", "end", "bullets"),
    "education": ("degree", "institution", "start_year", "end_year"),
    "skills": ("name", "level"),  # each language has name+level; skills are flat str later
    "languages": ("name", "level"),
    "certifications": ("name",),
}

# NuExtract is a completion model, not a chat model: it stops on its own
# ``<|end|>`` token. When that token is not sampled (greedy decoding, or a
# ``format="json"`` grammar that removes it from the allowed tokens) the model
# keeps writing a new ``### Template:`` / ``### Text:`` block until it exhausts
# ``num_predict``. ``###`` cuts the generation at that boundary.
NUEXTRACT_STOP = ["\n###", "###", "<|end|>", "<|user|>", "<|assistant|>"]


def stop_for(model: str | None, style: str = "auto") -> list[str] | None:
    """Return start-stop sequences for ``model`` (``None`` means "server default")."""
    resolved = prompt_style_for(model) if style == "auto" else style
    return list(NUEXTRACT_STOP) if resolved == "nuextract" else None


def build_section_messages(
    model: str | None,
    text: str,
    *,
    section_name: str,
    lang: str | None = None,
    style: str = "auto",
) -> list[dict]:
    """Build system + user messages for **one CV section only**.

    ``style`` may be ``"auto"`` (detect from model tag), ``"default"``
    (reduced JSON Schema prompt), or ``"nuextract"`` (template prompt).
    """
    resolved = prompt_style_for(model) if style == "auto" else style
    if resolved == "nuextract":
        # NuExtract gets the full template+text prompt; the template already
        # contains the full CV shape.  We rely on the model to only emit the
        # requested section, and the repair logic below copes if it doesn't.
        return build_nuextract_messages(text)
    # default / general model: use a reduced JSON Schema that only requests
    # the keys belonging to *section_name*.
    keys = SECTION_KEYS[section_name]
    reduced: dict = {"type": "object", "additionalProperties": False, "required": list(keys), "properties": {}}
    for key in keys:
        reduced["properties"][key] = {"type": "string"}
    schema_text = json.dumps(reduced, ensure_ascii=False, indent=2)
    user_body = (
        f"JSON Schema:\n{schema_text}\n\n"
        f'CV text:\n"""\n{text.strip()}\n"""\n\n'
        "Return only the JSON object for the "
        f"**{section_name}** section. No markdown, no code fences, no explanation. "
        "If the text does not contain a value for a required key, use \"\" or []."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_body},
    ]


def build_repair_messages_section(
    model: str | None,
    text: str,
    previous: str,
    error: str,
    *,
    section_name: str,
    style: str = "auto",
) -> list[dict]:
    """Repair prompt for a single section, matching the original style."""
    resolved = prompt_style_for(model) if style == "auto" else style
    if resolved == "nuextract":
        return build_nuextract_repair_messages(text, previous, error)
    keys = SECTION_KEYS[section_name]
    reduced: dict = {"type": "object", "additionalProperties": False, "required": list(keys), "properties": {}}
    for key in keys:
        reduced["properties"][key] = {"type": "string"}
    schema_text = json.dumps(reduced, ensure_ascii=False, indent=2)
    user_body = (
        f"JSON Schema:\n{schema_text}\n\n"
        f'CV text:\n"""\n{text.strip()}\n"""\n\n'
        "Your previous answer was not valid JSON.\n"
        f"Error: {error}\n"
        "Previous answer:\n"
        f"{previous[:2000]}\n\n"
        f"Return only the corrected JSON for the **{section_name}** section. "
        "No markdown, no code fences, no explanation. "
        "If the text does not contain a value for a required key, use \"\" or []."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_body},
    ]


def build_messages_for(
    model: str | None,
    text: str,
    *,
    lang: str | None = None,
    style: str = "auto",
) -> list[dict]:
    """Build messages for ``model`` using its preferred prompt format.

    ``style`` may be ``"auto"`` (detect from the model tag), ``"default"``
    (JSON Schema prompt), or ``"nuextract"`` (template prompt).
    """
    resolved = prompt_style_for(model) if style == "auto" else style
    if resolved == "nuextract":
        return build_nuextract_messages(text)
    return build_messages(text, lang=lang)


def build_repair_messages_for(
    model: str | None,
    text: str,
    previous: str,
    error: str,
    *,
    style: str = "auto",
) -> list[dict]:
    """Build the repair messages matching ``model`` (or ``style``)."""
    resolved = prompt_style_for(model) if style == "auto" else style
    if resolved == "nuextract":
        return build_nuextract_repair_messages(text, previous, error)
    return build_repair_messages(text, previous, error)
