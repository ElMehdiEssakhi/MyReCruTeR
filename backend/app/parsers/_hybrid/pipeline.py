"""Hybrid pipeline: regex sections + regex fields + LLM only where needed.

    text
      -> splitter.split            regex headers -> canonical sections
      -> regex_fields              identity, skills, languages, education
      -> llm_sections.SectionLLM   experience + (education on regex failure)
      -> postprocess               cleanup -> shared schema
      -> {schema fields} + _meta

The fallback is the same one described in the spec: fewer than two sections,
or a missing ``experience`` section, means the whole text is sent to the LLM
with the full-CV template. Nothing is guessed from a broken split.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from . import config, postprocess, regex_fields, splitter
from .llm_sections import SectionLLM


@dataclass
class HybridResult:
    data: dict
    sections: dict[str, str] = field(default_factory=dict)
    sections_found: list[str] = field(default_factory=list)
    llm_calls: int = 0
    llm_model: str = ""
    fallback_used: bool = False
    needs_review: list[str] = field(default_factory=list)
    source_by_field: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    review_raw: dict[str, str] = field(default_factory=dict)
    llm_raw: str = ""
    latency_ms: float = 0.0
    error: str | None = None


def _identity(regex_identity: dict, llm_identity: dict | None = None) -> dict:
    merged = {key: "" for key in config.FIELD_ORDER if key in
              {"full_name", "email", "phone", "city", "country"}}
    for key, value in (llm_identity or {}).items():
        if key in merged and value:
            merged[key] = str(value)
    for key, value in regex_identity.items():
        if key in merged and value:
            merged[key] = value
    return merged


def _as_rows(payload) -> list[dict]:
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    if isinstance(payload, dict):
        return [payload]
    return []


def _section_sources(*, fallback: bool) -> dict[str, str]:
    source = {}
    for name in config.FIELD_ORDER:
        source[name] = "regex"
    # Experiences are never regex-derived: they always go through the LLM
    # (or stay empty + needs_review when the LLM is disabled).
    source["experiences"] = "llm"
    if fallback:
        for name in ("summary", "experiences", "education", "skills",
                     "languages", "certifications"):
            source[name] = "llm"
        for name in ("full_name", "email", "phone", "city", "country"):
            source[name] = "llm"
    return source


def parse_document(
    text: str,
    *,
    use_llm: bool = True,
    llm=None,
    model: str | None = None,
    llm_certifications: bool = False,
) -> HybridResult:
    started = time.perf_counter()
    text = text or ""
    split = splitter.split(text)
    sections = split.sections

    warnings = list(split.warnings)
    needs_review: list[str] = []
    review_raw: dict[str, str] = {}
    llm_raw_parts: list[str] = []
    llm_calls = 0

    if llm is None and use_llm:
        llm = SectionLLM(model=model or config.DEFAULT_MODEL)

    # Tag the parser was configured with, stored in ``_meta.llm_model`` so a
    # stored parse records which model produced it. Empty when no LLM is used.
    llm_model = (getattr(llm, "model", "") if llm is not None else "") or ""

    # --- regex-only fields ---------------------------------------------------
    name, name_ok = regex_fields.full_name(sections.get(config.IDENTITY, ""))
    regex_identity = {
        "full_name": name,
        "email": regex_fields.email(text),
        "phone": regex_fields.phone(text),
        "city": regex_fields.city(text),
        "country": "",
    }
    if not name_ok:
        needs_review.append("full_name")

    summary = postprocess.clean_text(sections.get("summary", ""))
    skill_list = regex_fields.skills(sections.get("skills", ""))
    language_list = regex_fields.languages(sections.get("languages", ""))
    cert_list = regex_fields.certifications(sections.get("certifications", ""))
    cert_source = "regex"

    # --- experience: one LLM call per candidate block ------------------------
    experience_rows: list[dict] = []
    experience_text = sections.get("experience", "").strip()
    if experience_text:
        blocks = regex_fields.experience_blocks(experience_text)
        if not blocks:
            needs_review.append("experiences")
            review_raw["experiences"] = experience_text
        elif llm is None:
            needs_review.append("experiences")
            review_raw["experiences"] = experience_text
        else:
            failed: list[str] = []
            errors: list[str] = []
            for block in blocks:
                outcome = llm.extract("experience", block)
                llm_calls += outcome.calls
                if outcome.body or outcome.raw:
                    llm_raw_parts.append(outcome.body or outcome.raw)
                if not outcome.ok:
                    failed.append(block)
                    if outcome.error:
                        errors.append(outcome.error)
                    continue
                rows = _as_rows(outcome.payload)
                if not rows or not any(any(row.values()) for row in rows):
                    failed.append(block)
                    continue
                experience_rows.extend(rows)
            if failed:
                needs_review.append("experiences")
                review_raw["experiences"] = "\n\n".join(failed)
                detail = errors[0] if errors else "empty answer"
                warnings.append(
                    f"experience LLM failed for {len(failed)} block(s): {detail}"
                )

    # --- education: regex first, LLM only when it fails ----------------------
    education_text = sections.get("education", "").strip()
    education_rows: list[dict] = []
    education_source = "regex"
    if education_text:
        extraction = regex_fields.education(education_text)
        if extraction.ok:
            education_rows = extraction.entries
        else:
            education_source = "llm"
            if llm is None:
                needs_review.append("education")
                review_raw["education"] = education_text
                warnings.append(f"education regex failed: {extraction.reason}")
            else:
                outcome = llm.extract("education", education_text)
                llm_calls += outcome.calls
                if outcome.body or outcome.raw:
                    llm_raw_parts.append(outcome.body or outcome.raw)
                if outcome.ok:
                    education_rows = _as_rows(outcome.payload)
                else:
                    needs_review.append("education")
                    review_raw["education"] = education_text
                    warnings.append(
                        f"education LLM failed: {outcome.error or 'invalid JSON'}"
                    )

    # --- certifications: regex by default, optional per-section LLM call ----
    certificates_text = sections.get("certifications", "").strip()
    if llm_certifications and certificates_text and llm is not None:
        outcome = llm.extract("certifications", certificates_text)
        llm_calls += outcome.calls
        if outcome.body or outcome.raw:
            llm_raw_parts.append(outcome.body or outcome.raw)
        if outcome.ok:
            payload = outcome.payload
            cert_list = payload if isinstance(payload, list) else []
            cert_source = "llm"
        else:
            needs_review.append("certifications")
            review_raw["certifications"] = certificates_text
            warnings.append(
                f"certifications LLM failed: {outcome.error or 'invalid JSON'}"
            )

    # --- assemble ------------------------------------------------------------
    fallback_used = split.fallback
    source = _section_sources(fallback=False)
    data = {
        "identity": _identity(regex_identity),
        "summary": summary,
        "experiences": experience_rows,
        "education": education_rows,
        "skills": skill_list,
        "languages": language_list,
        "certifications": cert_list,
    }
    source["education"] = education_source
    source["certifications"] = cert_source

    if fallback_used:
        full = None
        if llm is not None:
            full = llm.extract_full(text)
            llm_calls += full.calls
            if full.raw:
                llm_raw_parts.append(full.raw)
        source = _section_sources(fallback=True)

        if full is not None and full.ok and isinstance(full.data, dict):
            data = {
                key: full.data.get(key)
                for key in ("identity", "summary", "experiences", "education",
                            "skills", "languages", "certifications")
            }
            data["identity"] = _identity(
                regex_identity, full.data.get("identity") or {}
            )
            # The whole CV was re-parsed successfully: clear review flags from
            # the section path, then keep only a still-empty name.
            needs_review = []
            # Regex contact fields win when present; the rest comes from the
            # full-CV LLM answer.
            for key, value in regex_identity.items():
                if value:
                    source[key] = "regex"
                else:
                    source[key] = "llm"
        else:
            reason = "LLM unavailable" if llm is None else (
                (full.error if full else None) or "invalid JSON"
            )
            warnings.append(f"fallback full-CV LLM failed: {reason}")
            for field_name in ("experiences", "education"):
                if field_name not in needs_review:
                    needs_review.append(field_name)
            if sections.get("experience"):
                review_raw.setdefault("experiences", sections["experience"])
            if sections.get("education"):
                review_raw.setdefault("education", sections["education"])

    data = postprocess.document(data)

    if experience_text and not data["experiences"] and "experiences" not in needs_review:
        needs_review.append("experiences")
    if education_text and not data["education"] and "education" not in needs_review:
        needs_review.append("education")
    if not data["identity"]["full_name"] and "full_name" not in needs_review:
        needs_review.append("full_name")

    meta: dict = {
        "sections_found": split.found,
        "llm_calls": llm_calls,
        "llm_model": llm_model,
        "fallback_used": fallback_used,
        "needs_review": sorted(set(needs_review)),
        "source_by_field": source,
    }
    if warnings:
        meta["warnings"] = warnings
    if review_raw:
        meta["review_raw"] = review_raw
    links = regex_fields.links(text)
    if links:
        meta["links"] = links
    data["_meta"] = meta

    return HybridResult(
        data=data,
        sections=sections,
        sections_found=split.found,
        llm_calls=llm_calls,
        llm_model=llm_model,
        fallback_used=fallback_used,
        needs_review=meta["needs_review"],
        source_by_field=source,
        warnings=warnings,
        review_raw=review_raw,
        llm_raw="\n\n".join(part for part in llm_raw_parts if part),
        latency_ms=(time.perf_counter() - started) * 1000,
        error=None,
    )


def parse(
    text: str,
    *,
    use_llm: bool = True,
    llm=None,
    model: str | None = None,
    llm_certifications: bool = False,
) -> dict:
    """Text -> JSON dict with the shared schema plus ``_meta``."""
    return parse_document(
        text, use_llm=use_llm, llm=llm, model=model,
        llm_certifications=llm_certifications,
    ).data


def parse_file(
    path: str | Path,
    *,
    use_llm: bool = True,
    llm=None,
    model: str | None = None,
    llm_certifications: bool = False,
) -> dict:
    text = Path(path).read_text(encoding="utf-8")
    return parse(
        text, use_llm=use_llm, llm=llm, model=model,
        llm_certifications=llm_certifications,
    )
