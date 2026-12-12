"""Extractor errors with a stable, non-PII error code."""

from __future__ import annotations


class ExtractionError(RuntimeError):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code
