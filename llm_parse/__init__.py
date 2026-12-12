"""Local LLM text parsing (any Ollama model).

This package only handles text -> JSON. PDF extraction and OCR remain in
``cv_pipeline``; the rule-based parser remains in ``syntax``.
"""
from .ollama import ChatResponse, OllamaClient, OllamaError
from .parser import (
    LLMParseResult,
    batch_parse,
    compare_to_rules,
    extract_json,
    parse_file,
    parse_text,
    parse_cv_by_section,
    score,
)
from .prompts import (
    CV_JSON_SCHEMA,
    CV_TEMPLATE,
    NUEXTRACT_STOP,
    SCHEMA_TEXT,
    SYSTEM_PROMPT,
    TEMPLATE_TEXT,
    build_messages,
    build_messages_for,
    build_nuextract_messages,
    build_repair_messages,
    build_repair_messages_for,
    prompt_style_for,
    stop_for,
    CV_SECTIONS,
    SECTION_KEYS,
)

__all__ = [
    "ChatResponse",
    "OllamaClient",
    "OllamaError",
    "LLMParseResult",
    "batch_parse",
    "compare_to_rules",
    "extract_json",
    "parse_file",
    "parse_text",
    "parse_cv_by_section",
    "score",
    "CV_JSON_SCHEMA",
    "CV_TEMPLATE",
    "NUEXTRACT_STOP",
    "SCHEMA_TEXT",
    "SYSTEM_PROMPT",
    "TEMPLATE_TEXT",
    "build_messages",
    "build_messages_for",
    "build_nuextract_messages",
    "build_repair_messages",
    "build_repair_messages_for",
    "prompt_style_for",
    "stop_for",
    "CV_SECTIONS",
    "SECTION_KEYS",
]
