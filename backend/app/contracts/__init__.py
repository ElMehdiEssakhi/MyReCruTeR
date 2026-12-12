"""Frozen interfaces and registries for the three swappable parts."""

from app.contracts.parser import CVParser, ParseResult
from app.contracts.registry import (
    EXTRACTORS,
    PARSERS,
    REPOSITORIES,
    build_extractor,
    build_parser,
    build_repository,
    register_extractor,
    register_parser,
    register_repository,
)
from app.contracts.repository import Repository
from app.contracts.text import TextExtractionResult, TextExtractor

__all__ = [
    "CVParser",
    "EXTRACTORS",
    "PARSERS",
    "REPOSITORIES",
    "ParseResult",
    "Repository",
    "TextExtractionResult",
    "TextExtractor",
    "build_extractor",
    "build_parser",
    "build_repository",
    "register_extractor",
    "register_parser",
    "register_repository",
]
