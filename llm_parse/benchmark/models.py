"""One model call = the existing ``llm_parse.parser`` pipeline.

No prompt or parsing logic is duplicated here: the benchmark only builds a
client with the model's settings and lets :func:`llm_parse.parse_text` do the
same call -> extract -> sanitize -> repair -> ``from_dict`` work used elsewhere.
"""
from __future__ import annotations

from ..ollama import OllamaClient
from ..parser import LLMParseResult, parse_text
from .config import ModelSpec


def parse_with(spec: ModelSpec, text: str, *, json_schema: bool = False) -> LLMParseResult:
    """Parse ``text`` with ``spec`` using the library defaults."""
    client = OllamaClient(
        model=spec.name,
        temperature=spec.temperature,
        num_ctx=spec.num_ctx,
        num_predict=spec.num_predict,
        timeout=spec.timeout,
        think=spec.think,
    )
    return parse_text(
        text,
        client=client,
        model=spec.name,
        json_schema=json_schema,
    )
