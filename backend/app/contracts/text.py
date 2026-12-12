"""TextExtractor contract (frozen)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar, TypedDict


class TextExtractionResult(TypedDict):
    text: str
    method: str
    warnings: list[str]


class TextExtractor(ABC):
    """Turn PDF bytes into text.

    Implementations must expose a stable ``name`` and ``version``. Both are
    persisted on every extraction.
    """

    name: ClassVar[str]
    version: ClassVar[str]

    @abstractmethod
    def extract(self, pdf_bytes: bytes) -> TextExtractionResult:
        """Return ``{"text", "method", "warnings"}``.

        Unreadable files may raise. Missing/short text must be reported through
        the ``empty_or_short_text`` warning rather than raised.
        """
        raise NotImplementedError
