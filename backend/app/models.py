"""SQLAlchemy 2.x ORM models.

The migration in ``alembic/versions`` is the source of truth for PostgreSQL
objects; keep these models in sync with it.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Computed,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text as sql_text,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

DOCUMENT_STATUSES = (
    "new",
    "text_extracted",
    "parsed",
    "needs_review",
    "failed",
)

# The benchmark contract uses these keys; the extra columns are defaults.
EMBEDDING_DIMENSIONS = 768


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint("sha256", name="uq_documents_sha256"),
        CheckConstraint(
            "status IN ('new','text_extracted','parsed','needs_review','failed')",
            name="ck_documents_status",
        ),
        Index("ix_documents_status", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    original_filename: Mapped[str] = mapped_column(Text, nullable=False)
    source_path: Mapped[str] = mapped_column(Text, nullable=False)
    received_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, server_default=sql_text("now()")
    )
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="new", server_default="new"
    )
    error_code: Mapped[str | None] = mapped_column(String(64))
    # Only error class/code. Never CV text or extracted values.
    error_detail: Mapped[str | None] = mapped_column(Text)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    extractions: Mapped[list["TextExtraction"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    parses: Mapped[list["Parse"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class TextExtraction(Base):
    __tablename__ = "text_extractions"
    __table_args__ = (
        Index("ix_text_extractions_document", "document_id"),
        Index(
            "ix_text_extractions_search",
            "search_vector",
            postgresql_using="gin",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    extractor_name: Mapped[str] = mapped_column(String(64), nullable=False)
    extractor_version: Mapped[str] = mapped_column(String(32), nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    method: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    warnings: Mapped[list[str]] = mapped_column(
        JSONB, nullable=False, default=list, server_default=sql_text("'[]'::jsonb")
    )
    char_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, server_default=sql_text("now()")
    )
    # French + English stemmers combined. See README for the documented choice.
    search_vector: Mapped[Any] = mapped_column(
        TSVECTOR,
        Computed(
            "to_tsvector('french', coalesce(text, '')) || "
            "to_tsvector('english', coalesce(text, ''))",
            persisted=True,
        ),
    )

    document: Mapped[Document] = relationship(back_populates="extractions")
    parses: Mapped[list["Parse"]] = relationship(back_populates="extraction")


class Parse(Base):
    __tablename__ = "parses"
    __table_args__ = (
        Index(
            "uq_parses_one_current",
            "document_id",
            unique=True,
            postgresql_where=sql_text("is_current"),
        ),
        Index("ix_parses_document", "document_id"),
        Index("ix_parses_cv", "cv", postgresql_using="gin"),
        Index("ix_parses_skills", sql_text("(cv -> 'skills')"), postgresql_using="gin"),
        Index("ix_parses_city", sql_text("(cv #>> '{identity,city}')")),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    extraction_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("text_extractions.id", ondelete="CASCADE"),
        nullable=False,
    )
    parser_name: Mapped[str] = mapped_column(String(64), nullable=False)
    parser_version: Mapped[str] = mapped_column(String(32), nullable=False)
    schema_version: Mapped[str] = mapped_column(String(16), nullable=False, default="1")
    cv: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=sql_text("'{}'::jsonb")
    )
    meta: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=sql_text("'{}'::jsonb")
    )
    is_current: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=sql_text("true")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, server_default=sql_text("now()")
    )

    document: Mapped[Document] = relationship(back_populates="parses")
    extraction: Mapped[TextExtraction] = relationship(back_populates="parses")
    embeddings: Mapped[list["Embedding"]] = relationship(
        back_populates="parse", cascade="all, delete-orphan", passive_deletes=True
    )


class Embedding(Base):
    """Reserved for v2. No embedding code exists in this version."""

    __tablename__ = "embeddings"
    __table_args__ = (
        UniqueConstraint("parse_id", "model_name", name="uq_embeddings_parse_model"),
        Index("ix_embeddings_parse", "parse_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    parse_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("parses.id", ondelete="CASCADE"),
        nullable=False,
    )
    model_name: Mapped[str] = mapped_column(String(255), nullable=False)
    vector: Mapped[list[float]] = mapped_column(
        Vector(EMBEDDING_DIMENSIONS), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, server_default=sql_text("now()")
    )

    parse: Mapped[Parse] = relationship(back_populates="embeddings")


__all__ = [
    "Base",
    "DOCUMENT_STATUSES",
    "Document",
    "Embedding",
    "Parse",
    "TextExtraction",
    "utcnow",
]
