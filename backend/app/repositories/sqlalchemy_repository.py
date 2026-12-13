"""SQLAlchemy implementation of the Repository contract."""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.contracts.registry import register_repository
from app.contracts.repository import Repository
from app.models import Document, Parse, TextExtraction, utcnow

_VALID_TRANSITIONS: dict[str, set[str]] = {
    "new": {"text_extracted", "failed"},
    "text_extracted": {"parsed", "needs_review", "failed"},
    "parsed": {"parsed", "needs_review", "failed"},
    "needs_review": {"parsed", "needs_review", "failed"},
    "failed": {"parsed", "needs_review", "failed"},
}


@register_repository
class SqlAlchemyRepository(Repository):
    name = "sqlalchemy"
    version = "1.0.0"

    def __init__(self, session: Session | None = None) -> None:
        # The registry builds with no arguments; bind a session afterwards when
        # using the generic factory.
        self.session = session

    def _session(self) -> Session:
        if self.session is None:
            raise RuntimeError("repository is not bound to a session")
        return self.session

    def bind(self, session: Session) -> "SqlAlchemyRepository":
        self.session = session
        return self

    def create_document(
        self, *, sha256: str, original_filename: str, source_path: str
    ) -> Document:
        document = Document(
            sha256=sha256,
            original_filename=original_filename,
            source_path=source_path,
            status="new",
        )
        session = self._session()
        session.add(document)
        session.flush()
        return document

    def get_document(self, document_id: uuid.UUID) -> Document | None:
        session = self._session()
        return session.scalar(
            select(Document).where(
                Document.id == document_id, Document.deleted_at.is_(None)
            )
        )

    def get_document_by_sha256(self, sha256: str) -> Document | None:
        session = self._session()
        return session.scalar(
            select(Document).where(
                Document.sha256 == sha256, Document.deleted_at.is_(None)
            )
        )

    def list_documents(
        self, *, status: str | None, limit: int, offset: int
    ) -> tuple[list[Document], int]:
        session = self._session()
        conditions = [Document.deleted_at.is_(None)]
        if status is not None:
            conditions.append(Document.status == status)

        total = session.scalar(
            select(func.count()).select_from(Document).where(*conditions)
        ) or 0
        rows = session.scalars(
            select(Document)
            .where(*conditions)
            .order_by(Document.received_at.desc(), Document.id.desc())
            .limit(limit)
            .offset(offset)
        ).all()
        return list(rows), int(total)

    def set_status(
        self,
        document: Document,
        status: str,
        *,
        error_code: str | None = None,
        error_detail: str | None = None,
    ) -> None:
        allowed = _VALID_TRANSITIONS.get(document.status)
        if allowed is not None and status not in allowed:
            raise ValueError(f"invalid status transition {document.status} -> {status}")
        document.status = status
        document.error_code = error_code
        document.error_detail = error_detail
        self._session().flush()

    def set_source_path(self, document: Document, source_path: str) -> None:
        document.source_path = source_path
        self._session().flush()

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
        session = self._session()
        # One extraction per document: the previous text (and the parse that
        # hangs off it, via ON DELETE CASCADE) is replaced, not versioned.
        session.execute(
            delete(TextExtraction)
            .where(TextExtraction.document_id == document_id)
            .execution_options(synchronize_session=False)
        )
        extraction = TextExtraction(
            document_id=document_id,
            extractor_name=extractor_name,
            extractor_version=extractor_version,
            text=text,
            method=method,
            warnings=list(warnings),
            char_count=len(text),
        )
        session.add(extraction)
        session.flush()
        return extraction

    def get_latest_extraction(self, document_id: uuid.UUID) -> TextExtraction | None:
        session = self._session()
        return session.scalar(
            select(TextExtraction)
            .where(TextExtraction.document_id == document_id)
            .order_by(TextExtraction.created_at.desc(), TextExtraction.id.desc())
            .limit(1)
        )

    def get_extraction(self, extraction_id: uuid.UUID) -> TextExtraction | None:
        return self._session().get(TextExtraction, extraction_id)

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
        session = self._session()
        # One parse per document: only the latest version is kept.
        session.execute(
            delete(Parse)
            .where(Parse.document_id == document_id)
            .execution_options(synchronize_session=False)
        )
        session.flush()
        parse = Parse(
            document_id=document_id,
            extraction_id=extraction_id,
            parser_name=parser_name,
            parser_version=parser_version,
            schema_version=schema_version,
            cv=cv,
            meta=meta,
            is_current=True,
        )
        session.add(parse)
        session.flush()
        return parse

    def get_current_parse(self, document_id: uuid.UUID) -> Parse | None:
        session = self._session()
        return session.scalar(
            select(Parse).where(
                Parse.document_id == document_id, Parse.is_current.is_(True)
            )
        )

    def list_parses(self, document_id: uuid.UUID) -> list[Parse]:
        session = self._session()
        rows = session.scalars(
            select(Parse)
            .where(Parse.document_id == document_id)
            .order_by(Parse.created_at.desc(), Parse.id.desc())
        ).all()
        return list(rows)

    def delete_document(self, document: Document) -> str:
        source_path = document.source_path
        session = self._session()
        # A bulk delete relies on database-level ON DELETE CASCADE, so text,
        # parses and the derived profile tables go in the same transaction.
        session.execute(delete(Document).where(Document.id == document.id))
        session.flush()
        return source_path

    def purge_before(self, cutoff) -> list[Document]:
        """Internal helper used by the retention command, not the API."""
        session = self._session()
        rows = session.scalars(
            select(Document).where(
                Document.received_at < cutoff, Document.deleted_at.is_(None)
            )
        ).all()
        documents = list(rows)
        for document in documents:
            self.delete_document(document)
        return documents

    def count_current_parses(self) -> int:
        return int(
            self._session().scalar(
                select(func.count()).select_from(Parse).where(Parse.is_current.is_(True))
            )
            or 0
        )

    def now(self):
        return utcnow()
