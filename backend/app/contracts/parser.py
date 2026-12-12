"""CVParser contract (frozen)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar, TypedDict

from app.schemas.cv import CV
from app.schemas.meta import Meta


class ParseResult(TypedDict):
    cv: CV
    meta: Meta


class CVParser(ABC):
    """Turn extracted text into a CV plus parse metadata.

    Implementations must expose a stable ``name`` and ``version``. Both are
    persisted on every parse. ``parse`` may return plain dicts instead of the
    Pydantic objects; the pipeline coerces them through the frozen schema.
    """

    name: ClassVar[str]
    version: ClassVar[str]

    @abstractmethod
    def parse(self, text: str) -> ParseResult | dict[str, Any]:
        raise NotImplementedError
