"""Hybrid CV parser: regex sections and fields, LLM only for complex sections.

    from hybrid import parse

    cv = parse(open("cv.txt", encoding="utf-8").read())
    cv["identity"]["email"]
    cv["_meta"]["sections_found"]

The output follows ``syntax.schema`` (the same contract as ``syntax`` and
``llm_parse``) and adds a ``_meta`` block with section provenance.
"""
from __future__ import annotations

from .llm_sections import (
    ExtractionOutcome,
    FullOutcome,
    OllamaGenerateClient,
    SectionLLM,
    apply_experience_guards,
    build_messages,
    build_prompt,
    build_repair_messages,
    experience_bullets,
    load_template,
    output_body,
    verbatim_mismatches,
)
from .pipeline import HybridResult, parse, parse_document, parse_file
from .splitter import SplitResult, split

__all__ = [
    "HybridResult",
    "SplitResult",
    "ExtractionOutcome",
    "FullOutcome",
    "OllamaGenerateClient",
    "SectionLLM",
    "apply_experience_guards",
    "build_messages",
    "build_prompt",
    "build_repair_messages",
    "experience_bullets",
    "load_template",
    "output_body",
    "verbatim_mismatches",
    "parse",
    "parse_document",
    "parse_file",
    "split",
]
