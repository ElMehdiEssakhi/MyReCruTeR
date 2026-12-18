"""Offer-agent draft schema, merging, grounding and review payloads.

The endpoint schema in :mod:`app.schemas.offer` is the source of truth. The
draft variant below inherits every field and constraint from ``OfferFields``
and only relaxes ``title`` so an incomplete draft can exist while HR answers
questions. Strict ``OfferFields`` validation is always run before a draft can
reach the approval interrupt and again before it is saved.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.parsers._offer_norm import fold
from app.schemas.offer import OfferFields

GENERATED_TEXT_FIELDS = ("description", "responsibilities")
FIELD_NAMES = tuple(OfferFields.model_fields.keys())
LIST_FIELDS = frozenset(
    {
        "responsibilities",
        "benefits",
        "required_skills",
        "preferred_skills",
        "other_skills",
        "unknown_skills",
        "education",
        "languages",
    }
)
NESTED_FIELDS = frozenset({"experience", "education_level"})


class OfferFieldsDraft(OfferFields):
    """Endpoint fields with an optional/empty title for incomplete drafts."""

    title: str = Field(default="", max_length=500)


class DraftOfferToolInput(BaseModel):
    """Arguments of the model-facing ``draft_offer`` tool."""

    model_config = ConfigDict(extra="forbid")

    fields: OfferFieldsDraft
    generated_fields: list[Literal["description", "responsibilities"]] = Field(
        default_factory=list
    )


def empty_draft() -> dict[str, Any]:
    return OfferFieldsDraft().model_dump()


def empty_field_sources() -> dict[str, str]:
    return {name: "empty" for name in FIELD_NAMES}


def is_empty_value(key: str, value: Any) -> bool:
    if key == "experience":
        if not isinstance(value, dict):
            return True
        return value.get("min_years") is None and value.get("max_years") is None
    if key == "education_level":
        if not isinstance(value, dict):
            return True
        return not (str(value.get("min") or "").strip() or str(value.get("max") or "").strip())
    if key in LIST_FIELDS:
        return not value
    if isinstance(value, str):
        return value.strip() == ""
    return value is None


def _ground_text(value: str) -> str:
    folded = fold(value)
    return re.sub(r"[^a-z0-9]+", " ", folded).strip()


def is_grounded(value: str, hr_norm: str) -> bool:
    """True when ``value`` can be traced to the HR conversation text.

    The check is deliberately deterministic: a value must appear verbatim
    (after folding accents/case/punctuation) or every token must be present in
    the HR input. A small prefix allowance handles obvious morphological
    variants such as ``postgres``/``PostgreSQL`` without letting a model invent
    a salary, company, contract or date.
    """
    normalized = _ground_text(value)
    if not normalized:
        return True
    if normalized in hr_norm:
        return True
    value_tokens = normalized.split()
    hr_tokens = hr_norm.split()
    if not value_tokens:
        return False
    # Very long pasted text is already covered by the substring check; the
    # token fallback would be needlessly expensive there.
    if len(value_tokens) > 500:
        return False
    for token in value_tokens:
        if token in hr_tokens:
            continue
        matched = False
        if len(token) >= 4:
            for candidate in hr_tokens:
                if len(candidate) < 4:
                    continue
                if token.startswith(candidate) or candidate.startswith(token):
                    matched = True
                    break
        if not matched:
            return False
    return True


def _grounding_values(key: str, value: Any) -> list[str]:
    if key == "experience":
        if not isinstance(value, dict):
            return []
        return [
            str(value.get(name))
            for name in ("min_years", "max_years")
            if value.get(name) is not None
        ]
    if key == "education_level":
        if not isinstance(value, dict):
            return []
        return [
            str(value.get(name))
            for name in ("min", "max")
            if str(value.get(name) or "").strip()
        ]
    if key == "languages":
        if not isinstance(value, list):
            return []
        values: list[str] = []
        for item in value:
            if not isinstance(item, dict):
                continue
            language = str(item.get("language") or "").strip()
            level = str(item.get("level") or "").strip()
            if language:
                values.append(language)
            if level:
                values.append(level)
        return values
    if key in LIST_FIELDS:
        if not isinstance(value, list):
            return []
        return [str(item) for item in value if str(item).strip()]
    if isinstance(value, str):
        return [value] if value.strip() else []
    return []


def _validation_errors(exc: ValidationError) -> tuple[list[str], list[str]]:
    missing: list[str] = []
    errors: list[str] = []
    for error in exc.errors():
        location = ".".join(str(item) for item in error.get("loc", ()))
        error_type = str(error.get("type") or "")
        message = str(error.get("msg") or "invalid value")
        if location == "title" and error_type in {"string_too_short", "missing"}:
            missing.append("title")
            continue
        errors.append(f"{location}: {message}" if location else message)
    return missing, errors


@dataclass
class DraftApplyResult:
    draft: dict[str, Any]
    field_sources: dict[str, str]
    generated_fields: list[str]
    overrides: list[str]
    missing_fields: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    strict_fields: dict[str, Any] | None = None

    @property
    def valid(self) -> bool:
        return not self.errors and not self.missing_fields

    @property
    def applied(self) -> bool:
        return not self.errors


def apply_draft_tool(
    base_draft: dict[str, Any] | None,
    base_sources: dict[str, str] | None,
    base_generated: list[str] | None,
    tool_input: DraftOfferToolInput,
    hr_text: str,
) -> DraftApplyResult:
    """Merge one ``draft_offer`` tool call into the current draft.

    Only explicitly supplied fields are patched, so a revision request can
    change one field without the model having to repeat the whole draft. Every
    new factual value must be grounded in the HR conversation; only
    ``description`` and ``responsibilities`` may be marked generated.
    """
    base = empty_draft()
    if base_draft:
        for key in FIELD_NAMES:
            if key in base_draft:
                base[key] = copy.deepcopy(base_draft[key])

    overrides_raw = tool_input.fields.model_dump(exclude_unset=True)
    overrides = list(overrides_raw.keys())
    merged = copy.deepcopy(base)
    for key, value in overrides_raw.items():
        if key in NESTED_FIELDS and isinstance(value, dict):
            current = merged.get(key)
            if not isinstance(current, dict):
                current = {}
            else:
                current = dict(current)
            current.update(value)
            merged[key] = current
        else:
            merged[key] = copy.deepcopy(value)

    generated_set = {
        name for name in (base_generated or []) if name in GENERATED_TEXT_FIELDS
    }
    generated_set.difference_update(overrides)
    for name in tool_input.generated_fields:
        if name in overrides:
            generated_set.add(name)
    new_generated = [name for name in GENERATED_TEXT_FIELDS if name in generated_set]

    sources = empty_field_sources()
    if base_sources:
        for key in FIELD_NAMES:
            if key in base_sources:
                sources[key] = base_sources[key]

    errors: list[str] = []
    hr_norm = _ground_text(hr_text)
    for key in overrides:
        value = merged.get(key)
        if is_empty_value(key, value):
            continue
        if key in new_generated:
            continue
        for candidate in _grounding_values(key, value):
            if not is_grounded(candidate, hr_norm):
                errors.append(
                    f"{key}: value is not grounded in the HR input; "
                    "ask HR instead of inventing it"
                )
                break

    missing: list[str] = []
    strict_fields: dict[str, Any] | None = None
    if not errors:
        try:
            strict = OfferFields.model_validate(merged)
        except ValidationError as exc:
            missing, errors = _validation_errors(exc)
        else:
            strict_fields = strict.model_dump()

    for key in overrides:
        if is_empty_value(key, merged.get(key)):
            sources[key] = "empty"
        elif key in new_generated:
            sources[key] = "generated"
        else:
            sources[key] = "hr"

    return DraftApplyResult(
        draft=merged,
        field_sources=sources,
        generated_fields=new_generated,
        overrides=overrides,
        missing_fields=missing,
        errors=errors,
        strict_fields=strict_fields,
    )


def build_review(
    draft: dict[str, Any] | None,
    field_sources: dict[str, str] | None,
    generated_fields: list[str] | None,
    draft_version: int,
    status: str = "published",
) -> dict[str, Any]:
    """Complete review payload: every endpoint field is always present."""
    fields = empty_draft()
    if draft:
        for key in FIELD_NAMES:
            if key in draft:
                fields[key] = draft[key]
    sources = empty_field_sources()
    if field_sources:
        for key in FIELD_NAMES:
            if key in field_sources:
                sources[key] = field_sources[key]
    return {
        "draft_version": int(draft_version),
        "status": status,
        "fields": fields,
        "field_sources": sources,
        "generated_fields": [
            name for name in GENERATED_TEXT_FIELDS if name in (generated_fields or [])
        ],
    }
