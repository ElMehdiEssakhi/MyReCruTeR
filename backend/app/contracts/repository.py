"""Repository contract (frozen).

The SQLAlchemy implementation is only one possible backend. Selection happens
by name through ``REPOSITORY``.
"""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from typing import Any

from app.models import Document, Parse, TextExtraction


class Repository(ABC):
    @abstractmethod
    def create_document(
        self, *, sha256: str, original_filename: str, source_path: str
    ) -> Document:
        raise NotImplementedError

    @abstractmethod
    def get_document(self, document_id: uuid.UUID) -> Document | None:
        raise NotImplementedError

    @abstractmethod
    def get_document_by_sha256(self, sha256: str) -> Document | None:
        raise NotImplementedError

    @abstractmethod
    def list_documents(
        self, *, status: str | None, limit: int, offset: int
    ) -> tuple[list[Document], int]:
        raise NotImplementedError

    @abstractmethod
    def set_status(
        self,
        document: Document,
        status: str,
        *,
        error_code: str | None = None,
        error_detail: str | None = None,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def set_source_path(self, document: Document, source_path: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def add_extraction(
        self,
        *,
        document_id: uuid.UUID,
        extractor_name: str,
        extractor_version: str,
        text: str,
        method: str,
        warnings: list[str],
    ) -> TextExtraction:
        """Store the document's text, replacing any previous extraction."""
        raise NotImplementedError

    @abstractmethod
    def get_latest_extraction(self, document_id: uuid.UUID) -> TextExtraction | None:
        raise NotImplementedError

    @abstractmethod
    def get_extraction(
        self, extraction_id: uuid.UUID
    ) -> TextExtraction | None:
        raise NotImplementedError

    @abstractmethod
    def add_parse(
        self,
        *,
        document_id: uuid.UUID,
        extraction_id: uuid.UUID,
        parser_name: str,
        parser_version: str,
        schema_version: str,
        cv: dict[str, Any],
        meta: dict[str, Any],
    ) -> Parse:
        """Store the document's parse, replacing any previous parse."""
        raise NotImplementedError

    @abstractmethod
    def get_current_parse(self, document_id: uuid.UUID) -> Parse | None:
        raise NotImplementedError

    @abstractmethod
    def list_parses(self, document_id: uuid.UUID) -> list[Parse]:
        raise NotImplementedError

    @abstractmethod
    def delete_document(self, document: Document) -> str:
        """Delete all database rows and return the stored source path."""
        raise NotImplementedError
