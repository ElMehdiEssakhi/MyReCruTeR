"""Parse metadata. Stored outside the CV object."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Source = Literal["regex", "llm", "unknown"]
_SOURCES = frozenset({"regex", "llm", "unknown"})


class Meta(BaseModel):
    model_config = ConfigDict(extra="ignore")

    sections_found: list[str] = Field(default_factory=list)
    llm_calls: int = 0
    # LLM tag the parse was configured with ("" when no model was used).
    llm_model: str = ""
    fallback_used: bool = False
    needs_review: list[str] = Field(default_factory=list)
    source_by_field: dict[str, Source] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    parser_name: str = ""
    parser_version: str = ""


def _as_str_list(value: Any, path: str, warnings: list[str]) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, (list, tuple, set)):
        warnings.append(f"{path}: expected list, got {type(value).__name__}")
        return []
    result: list[str] = []
    for item in value:
        if isinstance(item, str):
            result.append(item)
        elif isinstance(item, bool):
            result.append("true" if item else "false")
        elif isinstance(item, (int, float)):
            result.append(str(item))
        else:
            warnings.append(f"{path}: dropped non-string item ({type(item).__name__})")
    return result


def _as_int(value: Any, path: str, warnings: list[str], default: int = 0) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and re.fullmatch(r"[+-]?\d+", value.strip()):
        return int(value.strip())
    warnings.append(f"{path}: expected integer, got {type(value).__name__}")
    return default


def _as_bool(value: Any, path: str, warnings: list[str], default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "1", "oui"}:
            return True
        if lowered in {"false", "no", "0", "non", ""}:
            return False
    warnings.append(f"{path}: expected boolean, got {type(value).__name__}")
    return default


def coerce_meta(raw: Any, warnings: list[str] | None = None) -> Meta:
    """Build a valid :class:`Meta` from arbitrary parser output."""
    collected: list[str] = warnings if warnings is not None else []
    if isinstance(raw, Meta):
        return raw.model_copy(deep=True)
    if raw is None:
        return Meta()
    if not isinstance(raw, dict):
        collected.append(f"meta: expected object, got {type(raw).__name__}")
        return Meta()

    sources: dict[str, Source] = {}
    raw_sources = raw.get("source_by_field")
    if isinstance(raw_sources, dict):
        for key, value in raw_sources.items():
            if not isinstance(key, str):
                collected.append("meta.source_by_field: dropped non-string key")
                continue
            sources[key] = value if value in _SOURCES else "unknown"  # type: ignore[assignment]
    elif raw_sources is not None:
        collected.append(
            "meta.source_by_field: expected object, "
            f"got {type(raw_sources).__name__}"
        )

    return Meta(
        sections_found=_as_str_list(
            raw.get("sections_found"), "meta.sections_found", collected
        ),
        llm_calls=_as_int(raw.get("llm_calls"), "meta.llm_calls", collected),
        llm_model=(
            raw.get("llm_model") if isinstance(raw.get("llm_model"), str) else ""
        ),
        fallback_used=_as_bool(
            raw.get("fallback_used"), "meta.fallback_used", collected
        ),
        needs_review=_as_str_list(
            raw.get("needs_review"), "meta.needs_review", collected
        ),
        source_by_field=sources,
        warnings=_as_str_list(raw.get("warnings"), "meta.warnings", collected),
        parser_name=(
            raw.get("parser_name")
            if isinstance(raw.get("parser_name"), str)
            else ""
        ),
        parser_version=(
            raw.get("parser_version")
            if isinstance(raw.get("parser_version"), str)
            else ""
        ),
    )


__all__ = ["Meta", "Source", "coerce_meta"]
