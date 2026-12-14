"""Frozen job-offer contract (schema version 1) plus offer parse metadata.

The JSON shape mirrors what the deterministic offer parser produces
(``app.parsers.offer_parser``): the backend port of the embedding
prototype's offer dict. Parsers may return any JSON-like value;
:func:`coerce_offer` never raises for malformed data — it drops what it
cannot use and records a warning containing a field path and a type
name, never the value itself (same rule as ``app.schemas.cv``).
"""

from __future__ import annotations

import re
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field

OFFER_SCHEMA_VERSION = "1"


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)


class ExperienceRequirement(ContractModel):
    min_years: int | None = None
    max_years: int | None = None


class EducationLevel(ContractModel):
    min: str = ""
    max: str = ""


class LanguageRequirement(ContractModel):
    language: str = ""
    level: str = ""
    level_source: str = ""
    requirement: str = "unspecified"
    raw: str = ""


class JobOffer(ContractModel):
    """Structured job offer. Unknown skills stay visible here (folded)."""

    schema_version: ClassVar[str] = OFFER_SCHEMA_VERSION

    id: str = ""
    title: str = ""
    company: str = ""
    description: str = ""
    location: str = ""
    contract: str = ""
    # All canonical contract terms detected (e.g. ["full-time", "permanent"]).
    contract_terms: list[str] = Field(default_factory=list)
    seniority: str = ""
    # Derived from the experience range only; "" on older stored offers.
    seniority_inferred: str = ""
    remote: str = ""
    salary: str = ""
    responsibilities: list[str] = Field(default_factory=list)
    benefits: list[str] = Field(default_factory=list)
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    other_skills: list[str] = Field(default_factory=list)
    unknown_skills: list[str] = Field(default_factory=list)
    experience: ExperienceRequirement = Field(default_factory=ExperienceRequirement)
    education: list[str] = Field(default_factory=list)
    education_level: EducationLevel = Field(default_factory=EducationLevel)
    languages: list[LanguageRequirement] = Field(default_factory=list)
    raw_text: str = ""
    source: str = "parsed"
    parser_version: str = ""
    warnings: list[str] = Field(default_factory=list)
    evidence: dict[str, Any] = Field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class OfferMeta(BaseModel):
    model_config = ConfigDict(extra="ignore")

    parser_name: str = ""
    parser_version: str = ""
    schema_version: str = OFFER_SCHEMA_VERSION
    # Identity of the model/prompt that produced an LLM-assisted parse.
    model: str = ""
    prompt_version: str = ""
    # Raw model answer, kept only when debug capture was enabled.
    llm_raw: str = ""
    warnings: list[str] = Field(default_factory=list)
    needs_review: list[str] = Field(default_factory=list)
    sections_found: list[str] = Field(default_factory=list)
    # Per-field provenance for the hybrid parser: "regex" | "llm" | "both"
    # | "unknown". Empty for the deterministic parser.
    source_by_field: dict[str, str] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Coercion helpers (same never-raises contract as app.schemas.cv)
# ---------------------------------------------------------------------------


def _warn(warnings: list[str], path: str, expected: str, value: Any) -> None:
    warnings.append(f"{path}: expected {expected}, got {type(value).__name__}")


def _as_str(value: Any, path: str, warnings: list[str], default: str = "") -> str:
    if value is None:
        return default
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    _warn(warnings, path, "string", value)
    return default


def _as_optional_int(value: Any, path: str, warnings: list[str]) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        _warn(warnings, path, "integer or null", value)
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and re.fullmatch(r"[+-]?\d+", value.strip()):
        return int(value.strip())
    _warn(warnings, path, "integer or null", value)
    return None


def _as_str_list(value: Any, path: str, warnings: list[str]) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value != "" else []
    if isinstance(value, dict):
        return [value]  # type: ignore[list-item]
    if isinstance(value, (list, tuple, set)):
        result: list[str] = []
        for index, item in enumerate(value):
            if isinstance(item, str):
                result.append(item)
            else:
                _warn(warnings, f"{path}[{index}]", "string", item)
        return result
    _warn(warnings, path, "list", value)
    return []


def _as_experience(value: Any, path: str, warnings: list[str]) -> ExperienceRequirement:
    if value is None:
        return ExperienceRequirement()
    if isinstance(value, ExperienceRequirement):
        return value.model_copy(deep=True)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return ExperienceRequirement(min_years=_as_optional_int(value, path, warnings))
    if not isinstance(value, dict):
        _warn(warnings, path, "object", value)
        return ExperienceRequirement()
    return ExperienceRequirement(
        min_years=_as_optional_int(value.get("min_years"), f"{path}.min_years", warnings),
        max_years=_as_optional_int(value.get("max_years"), f"{path}.max_years", warnings),
    )


def _as_education_level(value: Any, path: str, warnings: list[str]) -> EducationLevel:
    if value is None:
        return EducationLevel()
    if isinstance(value, EducationLevel):
        return value.model_copy(deep=True)
    if isinstance(value, str):
        return EducationLevel(min=value, max=value)
    if not isinstance(value, dict):
        _warn(warnings, path, "object or string", value)
        return EducationLevel()
    return EducationLevel(
        min=_as_str(value.get("min"), f"{path}.min", warnings),
        max=_as_str(value.get("max"), f"{path}.max", warnings),
    )


def _as_languages(value: Any, path: str, warnings: list[str]) -> list[LanguageRequirement]:
    result: list[LanguageRequirement] = []
    for index, item in enumerate(_as_str_list(value, path, warnings) if isinstance(value, str) else (value if isinstance(value, (list, tuple)) else [])):
        item_path = f"{path}[{index}]"
        if isinstance(item, str):
            result.append(LanguageRequirement(language=item))
        elif isinstance(item, dict):
            result.append(
                LanguageRequirement(
                    language=_as_str(item.get("language"), f"{item_path}.language", warnings),
                    level=_as_str(item.get("level"), f"{item_path}.level", warnings),
                    level_source=_as_str(
                        item.get("level_source"), f"{item_path}.level_source", warnings
                    ),
                    requirement=_as_str(
                        item.get("requirement"), f"{item_path}.requirement", warnings,
                        default="unspecified",
                    )
                    or "unspecified",
                    raw=_as_str(item.get("raw"), f"{item_path}.raw", warnings),
                )
            )
        else:
            _warn(warnings, item_path, "object or string", item)
    return result


def coerce_offer(raw: Any, warnings: list[str] | None = None) -> JobOffer:
    """Build a valid :class:`JobOffer` from arbitrary parser output."""
    collected: list[str] = warnings if warnings is not None else []

    if isinstance(raw, JobOffer):
        return raw.model_copy(deep=True)
    if not isinstance(raw, dict):
        _warn(collected, "offer", "object", raw)
        return JobOffer()

    evidence = raw.get("evidence")
    if evidence is None:
        evidence = {}
    elif not isinstance(evidence, dict):
        _warn(collected, "offer.evidence", "object", evidence)
        evidence = {}

    try:
        return JobOffer.model_validate(
            {
                "id": _as_str(raw.get("id"), "offer.id", collected),
                "title": _as_str(raw.get("title"), "offer.title", collected),
                "company": _as_str(raw.get("company"), "offer.company", collected),
                "description": _as_str(
                    raw.get("description"), "offer.description", collected
                ),
                "location": _as_str(raw.get("location"), "offer.location", collected),
                "contract": _as_str(raw.get("contract"), "offer.contract", collected),
                "contract_terms": _as_str_list(
                    raw.get("contract_terms"), "offer.contract_terms", collected
                ),
                "seniority": _as_str(raw.get("seniority"), "offer.seniority", collected),
                "seniority_inferred": _as_str(
                    raw.get("seniority_inferred"), "offer.seniority_inferred", collected
                ),
                "remote": _as_str(raw.get("remote"), "offer.remote", collected),
                "salary": _as_str(raw.get("salary"), "offer.salary", collected),
                "responsibilities": _as_str_list(
                    raw.get("responsibilities"), "offer.responsibilities", collected
                ),
                "benefits": _as_str_list(
                    raw.get("benefits"), "offer.benefits", collected
                ),
                "required_skills": _as_str_list(
                    raw.get("required_skills"), "offer.required_skills", collected
                ),
                "preferred_skills": _as_str_list(
                    raw.get("preferred_skills"), "offer.preferred_skills", collected
                ),
                "other_skills": _as_str_list(
                    raw.get("other_skills"), "offer.other_skills", collected
                ),
                "unknown_skills": _as_str_list(
                    raw.get("unknown_skills"), "offer.unknown_skills", collected
                ),
                "experience": _as_experience(
                    raw.get("experience"), "offer.experience", collected
                ),
                "education": _as_str_list(raw.get("education"), "offer.education", collected),
                "education_level": _as_education_level(
                    raw.get("education_level"), "offer.education_level", collected
                ),
                "languages": _as_languages(raw.get("languages"), "offer.languages", collected),
                "raw_text": _as_str(raw.get("raw_text"), "offer.raw_text", collected),
                "source": _as_str(raw.get("source"), "offer.source", collected, default="parsed")
                or "parsed",
                "parser_version": _as_str(
                    raw.get("parser_version"), "offer.parser_version", collected
                ),
                "warnings": _as_str_list(raw.get("warnings"), "offer.warnings", collected),
                "evidence": evidence,
            }
        )
    except Exception:
        collected.append("offer: invalid payload, returned empty offer")
        return JobOffer()


def coerce_offer_meta(raw: Any, warnings: list[str] | None = None) -> OfferMeta:
    """Build a valid :class:`OfferMeta` from arbitrary parser output."""
    collected: list[str] = warnings if warnings is not None else []
    if isinstance(raw, OfferMeta):
        return raw.model_copy(deep=True)
    if raw is None:
        return OfferMeta()
    if not isinstance(raw, dict):
        _warn(collected, "meta", "object", raw)
        return OfferMeta()
    sources: dict[str, str] = {}
    raw_sources = raw.get("source_by_field")
    if isinstance(raw_sources, dict):
        for key, value in raw_sources.items():
            if not isinstance(key, str):
                collected.append("meta.source_by_field: dropped non-string key")
                continue
            sources[key] = (
                value if value in {"regex", "llm", "both", "unknown"} else "unknown"
            )

    return OfferMeta(
        parser_name=_as_str(raw.get("parser_name"), "meta.parser_name", collected),
        parser_version=_as_str(raw.get("parser_version"), "meta.parser_version", collected),
        model=_as_str(raw.get("model"), "meta.model", collected),
        prompt_version=_as_str(
            raw.get("prompt_version"), "meta.prompt_version", collected
        ),
        llm_raw=_as_str(raw.get("llm_raw"), "meta.llm_raw", collected),
        schema_version=_as_str(
            raw.get("schema_version"), "meta.schema_version", collected,
            default=OFFER_SCHEMA_VERSION,
        )
        or OFFER_SCHEMA_VERSION,
        warnings=_as_str_list(raw.get("warnings"), "meta.warnings", collected),
        needs_review=_as_str_list(raw.get("needs_review"), "meta.needs_review", collected),
        sections_found=_as_str_list(
            raw.get("sections_found"), "meta.sections_found", collected
        ),
        source_by_field=sources,
    )


__all__ = [
    "OFFER_SCHEMA_VERSION",
    "EducationLevel",
    "ExperienceRequirement",
    "JobOffer",
    "LanguageRequirement",
    "OfferMeta",
    "coerce_offer",
    "coerce_offer_meta",
]
