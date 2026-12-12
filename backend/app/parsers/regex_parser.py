"""Placeholder rule-based parser: e-mail and phone only.

Everything else is empty and listed in ``meta.needs_review``. It is deliberately
trivial so it can be swapped for a real parser without touching the pipeline.
"""

from __future__ import annotations

import re

from app.contracts.parser import CVParser, ParseResult
from app.contracts.registry import register_parser
from app.schemas.cv import CV, Experience, Identity, Project
from app.schemas.meta import Meta

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
# French / Moroccan-friendly candidate. Dates such as "2023 2024" are rejected
# later because a local number must start with 0 and an international one with +.
PHONE_CANDIDATE_RE = re.compile(r"(?<![\w+])\+?\d(?:[\d\s().\-]{6,}\d)(?![\w])")


def _normalise_phone_e164(raw: str) -> str | None:
    digits = re.sub(r"\D", "", raw)
    if not 8 <= len(digits) <= 15:
        return None
    stripped = raw.lstrip()
    if stripped.startswith("+"):
        return f"+{digits}"
    if stripped.startswith("00"):
        return f"+{digits[2:]}"
    # Local French/Moroccan numbers need a country context that this parser
    # does not have. Do not invent one.
    return None


def _find_phone(text: str) -> str | None:
    for match in PHONE_CANDIDATE_RE.finditer(text):
        raw = match.group(0).strip()
        digits = re.sub(r"\D", "", raw)
        if not 8 <= len(digits) <= 15:
            continue
        # Reject year ranges and other long non-phone numbers.
        if not (raw.startswith("+") or digits.startswith("0")):
            continue
        return raw
    return None


def _missing_fields(cv: CV) -> list[str]:
    """List empty contract fields as dotted paths."""
    paths: list[str] = []

    identity_fields = (
        ("full_name", cv.identity.full_name),
        ("email", cv.identity.email),
        ("phone_raw", cv.identity.phone_raw),
        ("phone_e164", cv.identity.phone_e164),
        ("city", cv.identity.city),
        ("country", cv.identity.country),
    )
    paths.extend(f"identity.{key}" for key, value in identity_fields if not value)
    if not cv.identity.emails:
        paths.append("identity.emails")
    if not cv.identity.links:
        paths.append("identity.links")

    if not cv.summary:
        paths.append("summary")
    if not cv.experiences:
        paths.append("experiences")
    else:
        for index, experience in enumerate(cv.experiences):
            home = f"experiences[{index}]"
            for key, value in (
                ("title", experience.title),
                ("company", experience.company),
                ("location", experience.location),
                ("start", experience.start),
                ("end", experience.end),
                ("start_iso", experience.start_iso),
                ("end_iso", experience.end_iso),
            ):
                if not value:
                    paths.append(f"{home}.{key}")
            if not experience.bullets:
                paths.append(f"{home}.bullets")

    if not cv.projects:
        paths.append("projects")
    else:
        for index, project in enumerate(cv.projects):
            home = f"projects[{index}]"
            for key, value in (
                ("name", project.name),
                ("description", project.description),
                ("role", project.role),
                ("url", project.url),
            ):
                if not value:
                    paths.append(f"{home}.{key}")
            if not project.technologies:
                paths.append(f"{home}.technologies")
            if not project.bullets:
                paths.append(f"{home}.bullets")

    if not cv.education:
        paths.append("education")
    else:
        for index, education in enumerate(cv.education):
            home = f"education[{index}]"
            for key, value in (
                ("degree", education.degree),
                ("field", education.field),
                ("institution", education.institution),
                ("location", education.location),
                ("start_year", education.start_year),
                ("end_year", education.end_year),
            ):
                if not value:
                    paths.append(f"{home}.{key}")

    if not cv.skills:
        paths.append("skills")
    if not cv.languages:
        paths.append("languages")
    if not cv.certifications:
        paths.append("certifications")
    return paths


@register_parser
class RegexBasicParser(CVParser):
    name = "regex_basic"
    version = "0.1.0"

    def parse(self, text: str) -> ParseResult:
        if not isinstance(text, str):
            text = ""

        warnings: list[str] = []
        emails = list(dict.fromkeys(EMAIL_RE.findall(text)))
        phone_raw = _find_phone(EMAIL_RE.sub(" ", text))
        phone_e164 = _normalise_phone_e164(phone_raw) if phone_raw else None

        identity = Identity(
            email=emails[0] if emails else "",
            emails=emails,
            phone_raw=phone_raw or "",
            phone_e164=phone_e164,
        )
        cv = CV(identity=identity)

        source: dict[str, str] = {}
        found = {
            "identity.email": bool(identity.email),
            "identity.emails": bool(identity.emails),
            "identity.phone_raw": bool(identity.phone_raw),
            "identity.phone_e164": bool(identity.phone_e164),
        }
        for field, present in found.items():
            source[field] = "regex" if present else "unknown"

        sections_found = ["contact"] if emails or phone_raw else []
        if not emails and not phone_raw:
            warnings.append("no_contact_details_found")

        meta = Meta(
            sections_found=sections_found,
            llm_calls=0,
            fallback_used=False,
            needs_review=_missing_fields(cv),
            source_by_field=source,  # type: ignore[arg-type]
            warnings=warnings,
            parser_name=self.name,
            parser_version=self.version,
        )
        return {"cv": cv, "meta": meta}
