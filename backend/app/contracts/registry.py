"""Name-based registries for extractors, parsers and repositories.

A new implementation is a module under ``app/extractors``, ``app/parsers`` or
``app/repositories`` that is decorated with the matching ``register_*``
function. ``app.plugins.load_plugins`` imports every module in those packages,
so adding a class does not require editing a registry. Selecting it requires
one configuration line (``EXTRACTOR``, ``PARSER`` or ``REPOSITORY``).
"""

from __future__ import annotations

from typing import Any, Callable, Generic, TypeVar

from app.contracts.parser import CVParser
from app.contracts.repository import Repository
from app.contracts.text import TextExtractor

T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: dict[str, type[T]] = {}

    def register(self, implementation: type[T]) -> type[T]:
        name = getattr(implementation, "name", "")
        version = getattr(implementation, "version", "")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{self.kind} implementation must define name")
        if not isinstance(version, str) or not version.strip():
            raise ValueError(f"{self.kind} implementation must define version")
        existing = self._items.get(name)
        if existing is not None and existing is not implementation:
            raise ValueError(
                f"duplicate {self.kind} name {name!r}: "
                f"{existing.__module__}.{existing.__qualname__}"
            )
        self._items[name] = implementation
        return implementation

    def get(self, name: str) -> type[T]:
        try:
            return self._items[name]
        except KeyError as exc:
            available = ", ".join(sorted(self._items)) or "<none>"
            raise KeyError(
                f"unknown {self.kind} {name!r}; registered: {available}"
            ) from exc

    def names(self) -> list[str]:
        return sorted(self._items)

    def implementations(self) -> list[type[T]]:
        return [self._items[name] for name in self.names()]


EXTRACTORS: Registry[TextExtractor] = Registry("extractor")
PARSERS: Registry[CVParser] = Registry("parser")
REPOSITORIES: Registry[Repository] = Registry("repository")


def register_extractor(cls: type[TextExtractor]) -> type[TextExtractor]:
    return EXTRACTORS.register(cls)


def register_parser(cls: type[CVParser]) -> type[CVParser]:
    return PARSERS.register(cls)


def register_repository(cls: type[Repository]) -> type[Repository]:
    return REPOSITORIES.register(cls)


def _build(registry: Registry[Any], name: str) -> Any:
    from app.plugins import load_plugins

    load_plugins()
    implementation = registry.get(name)
    return implementation()


def build_extractor(name: str) -> TextExtractor:
    return _build(EXTRACTORS, name)


def build_parser(name: str) -> CVParser:
    return _build(PARSERS, name)


def build_repository(name: str) -> Repository:
    return _build(REPOSITORIES, name)


def available_extractors() -> list[str]:
    from app.plugins import load_plugins

    load_plugins()
    return EXTRACTORS.names()


def available_parsers() -> list[str]:
    from app.plugins import load_plugins

    load_plugins()
    return PARSERS.names()


def available_repositories() -> list[str]:
    from app.plugins import load_plugins

    load_plugins()
    return REPOSITORIES.names()
