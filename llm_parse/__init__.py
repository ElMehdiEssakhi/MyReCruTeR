"""Local LLM text parsing (Gemma via Ollama).

This package only handles text -> JSON. PDF extraction and OCR remain in
``cv_pipeline``; the rule-based parser remains in ``syntax``.
"""
from .gemma import ChatResponse, OllamaClient, OllamaError
from .parser import (
    LLMParseResult,
    batch_parse,
    compare_to_rules,
    extract_json,
    parse_file,
    parse_text,
    score,
)
from .prompts import (
    CV_JSON_SCHEMA,
    SCHEMA_TEXT,
    SYSTEM_PROMPT,
    build_messages,
    build_repair_messages,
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
    "score",
    "CV_JSON_SCHEMA",
    "SCHEMA_TEXT",
    "SYSTEM_PROMPT",
    "build_messages",
    "build_repair_messages",
]
