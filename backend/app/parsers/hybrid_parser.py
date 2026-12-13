"""Hybrid parser adapter: vendored ``hybrid`` pipeline behind the frozen contract.

Regex sections/fields first (splitter in ``app.parsers._hybrid``), then the
LLM — NuExtract 3 by default, NuExtract 1.x and chat models selectable by
model tag — only for experience blocks, education when the regex path fails,
and the full-CV fallback. The adapter maps the hybrid output onto the backend
``CV``/``Meta`` dicts; the pipeline coerces them through the frozen schema and
stores the CV as plain JSONB, with the model tag recorded in ``meta.llm_model``.

Deliberately not populated (the hybrid/syntax shape has no such fields):
``projects``, experience ``start_iso``/``end_iso`` and ``is_current`` stay at
their schema defaults (``[]`` / ``None`` / ``False``).

Model tag and Ollama URL come from the backend environment
(``PARSER_MODEL`` / ``OLLAMA_BASE_URL``, see ``app.config.Settings``); the
``none`` model disables LLM calls entirely. Ollama being unreachable degrades
to regex fields plus ``needs_review`` — this parser never raises into the
pipeline for model failures.
"""

from __future__ import annotations

import os

from app.contracts.parser import CVParser, ParseResult
from app.contracts.registry import register_parser
from app.schemas.cv import CV
from app.schemas.meta import Meta

from ._hybrid import config as hybrid_config
from ._hybrid.llm_sections import SectionLLM
from ._hybrid.pipeline import parse_document
from .regex_parser import _normalise_phone_e164

_NEEDS_REVIEW_MAP = {
    "full_name": "identity.full_name",
    "email": "identity.email",
    "phone": "identity.phone_raw",
    "city": "identity.city",
    "country": "identity.country",
}

_SOURCE_MAP = {
    "full_name": "identity.full_name",
    "email": "identity.email",
    "phone": "identity.phone_raw",
    "city": "identity.city",
    "country": "identity.country",
}

_DISABLED_MODELS = {"", "none", "off", "disabled"}


def _settings_values() -> tuple[str, str]:
    """(parser_model, ollama_base_url) from backend settings, else defaults."""
    try:
        from app.config import get_settings

        settings = get_settings()
        return settings.parser_model, settings.ollama_base_url
    except Exception:  # noqa: BLE001 - settings are optional here
        return hybrid_config.DEFAULT_MODEL, hybrid_config.OLLAMA_BASE_URL


def _map_needs_review(values, cv: dict) -> list[str]:
    """Hybrid short names -> backend dotted paths, plus missing-field flags."""
    mapped: list[str] = []
    for value in values or []:
        if not isinstance(value, str):
            continue
        name = _NEEDS_REVIEW_MAP.get(value, value)
        if name not in mapped:
            mapped.append(name)

    identity = cv.get("identity") or {}
    checks = [
        ("identity.full_name", identity.get("full_name")),
        ("identity.email", identity.get("email") or identity.get("emails")),
        ("identity.phone_raw", identity.get("phone_raw")),
        ("identity.city", identity.get("city")),
        ("identity.country", identity.get("country")),
        ("summary", cv.get("summary")),
        ("experiences", cv.get("experiences")),
        ("education", cv.get("education")),
        ("skills", cv.get("skills")),
        ("languages", cv.get("languages")),
        ("certifications", cv.get("certifications")),
    ]
    for name, value in checks:
        if not value and name not in mapped:
            mapped.append(name)
    return mapped


def _map_sources(sources) -> dict[str, str]:
    mapped: dict[str, str] = {}
    if not isinstance(sources, dict):
        return mapped
    for key, value in sources.items():
        if not isinstance(key, str):
            continue
        mapped[_SOURCE_MAP.get(key, key)] = (
            value if value in {"regex", "llm", "unknown"} else "unknown"
        )
    return mapped


def _sanitize_warnings(warnings) -> list[str]:
    """Drop CV-line snippets from hybrid warnings (codes only, like the rest)."""
    clean: list[str] = []
    for warning in warnings or []:
        if not isinstance(warning, str):
            continue
        if warning.startswith("education regex failed:"):
            clean.append("education_regex_failed")
        else:
            clean.append(warning)
    return clean


def _enrich_identity(cv: dict, meta_raw: dict) -> None:
    """Add emails/links/phone_e164 the hybrid shape does not carry as such."""
    identity = cv.get("identity")
    if not isinstance(identity, dict):
        identity = {}
        cv["identity"] = identity

    if not identity.get("emails") and identity.get("email"):
        identity["emails"] = [identity["email"]]

    if not identity.get("links"):
        links: list[dict] = []
        raw_links = meta_raw.get("links") or {}
        if isinstance(raw_links, dict):
            for kind, urls in raw_links.items():
                if not isinstance(urls, (list, tuple)):
                    urls = [urls]
                for url in urls:
                    if url:
                        links.append({"kind": kind, "url": str(url)})
        identity["links"] = links

    if not identity.get("phone_e164"):
        phone_raw = identity.get("phone_raw") or identity.get("phone") or ""
        identity["phone_e164"] = _normalise_phone_e164(phone_raw) if phone_raw else None


@register_parser
class HybridParser(CVParser):
    name = "hybrid"
    version = "0.1.0"

    def __init__(
        self,
        *,
        model: str | None = None,
        ollama_base_url: str | None = None,
        llm=None,
        use_llm: bool | None = None,
    ) -> None:
        settings_model, settings_url = _settings_values()
        self.model = (
            model
            or os.environ.get("PARSER_MODEL")
            or settings_model
            or hybrid_config.DEFAULT_MODEL
        )
        self.ollama_base_url = (
            ollama_base_url
            or os.environ.get("OLLAMA_BASE_URL")
            or settings_url
            or "http://localhost:11434"
        )
        self._llm_arg = llm
        if llm is not None:
            self.use_llm = True
        elif use_llm is not None:
            self.use_llm = use_llm
        else:
            self.use_llm = self.model.strip().lower() not in _DISABLED_MODELS

    def parse(self, text: str) -> ParseResult:
        if not isinstance(text, str) or not text.strip():
            return {
                "cv": CV(),
                "meta": Meta(
                    sections_found=[],
                    llm_calls=0,
                    fallback_used=False,
                    needs_review=[
                        "identity.full_name",
                        "identity.email",
                        "identity.phone_raw",
                        "experiences",
                        "education",
                    ],
                    source_by_field={},
                    warnings=["empty_text"],
                    llm_model=self.model if self.use_llm else "",
                    parser_name=self.name,
                    parser_version=self.version,
                ),
            }

        llm = self._llm_arg
        if llm is None and self.use_llm:
            llm = SectionLLM(model=self.model, base_url=self.ollama_base_url)

        result = parse_document(text, use_llm=self.use_llm, llm=llm)
        data = dict(result.data)
        meta_raw = data.pop("_meta", None) or {}
        cv_dict = data
        _enrich_identity(cv_dict, meta_raw)

        warnings = _sanitize_warnings(meta_raw.get("warnings"))
        if not self.use_llm and not warnings:
            warnings.append("hybrid_llm_disabled")

        meta = {
            "sections_found": list(meta_raw.get("sections_found") or []),
            "llm_calls": int(meta_raw.get("llm_calls") or 0),
            "llm_model": (
                meta_raw.get("llm_model") if self.use_llm else ""
            ) or "",
            "fallback_used": bool(meta_raw.get("fallback_used", False)),
            "needs_review": _map_needs_review(
                meta_raw.get("needs_review"), cv_dict
            ),
            "source_by_field": _map_sources(meta_raw.get("source_by_field")),
            "warnings": warnings,
            "parser_name": self.name,
            "parser_version": self.version,
        }
        return {"cv": cv_dict, "meta": meta}
