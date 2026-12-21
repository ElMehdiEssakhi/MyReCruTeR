"""SQLAlchemy 2.x ORM models.

The migration in ``alembic/versions`` is the source of truth for PostgreSQL
objects; keep these models in sync with it.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime, timezone
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Computed,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text as sql_text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSVECTOR, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

DOCUMENT_STATUSES = (
    "new",
    "text_extracted",
    "parsed",
    "needs_review",
    "failed",
)

# The benchmark contract uses these keys; the extra columns are defaults.
# Dimension of ``BAAI/bge-m3`` (dense CLS embedding). The column is sized from
# this constant, so changing the model means changing the dimension in a
# migration too (see ``0009_bge_m3_embeddings``). ``embedding/`` still uses
# MiniLM: that space is separate and marked legacy in its README.
EMBEDDING_DIMENSIONS = 1024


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
        # One extraction per document: a re-extraction replaces the old text.
        UniqueConstraint("document_id", name="uq_text_extractions_document"),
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
        # One parse per document: only the latest version is kept.
        UniqueConstraint("document_id", name="uq_parses_document"),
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


class Profile(Base):
    """Derived, queryable view of one parse (deterministic, no LLM).

    One row per parse, which is one row per document. It is replaced by
    ``normalize_parse`` and cascades from ``parses``/``documents``.
    """

    __tablename__ = "profiles"
    __table_args__ = (
        Index("ix_profiles_document", "document_id"),
        Index("ix_profiles_email", "email"),
        Index("ix_profiles_phone", "phone_e164"),
        Index("ix_profiles_country_city", "country_iso", "city_norm"),
        Index(
            "ix_profiles_name_trgm",
            "name_search",
            postgresql_using="gin",
            postgresql_ops={"name_search": "gin_trgm_ops"},
        ),
    )

    parse_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("parses.id", ondelete="CASCADE"),
        primary_key=True,
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    full_name: Mapped[str] = mapped_column(
        Text, nullable=False, default="", server_default=sql_text("''")
    )
    name_search: Mapped[str] = mapped_column(
        Text, nullable=False, default="", server_default=sql_text("''")
    )
    email: Mapped[str | None] = mapped_column(Text)
    phone_e164: Mapped[str | None] = mapped_column(Text)
    city_norm: Mapped[str | None] = mapped_column(Text)
    country_iso: Mapped[str | None] = mapped_column(String(2))
    country_inferred: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=sql_text("false")
    )
    linkedin_url: Mapped[str | None] = mapped_column(Text)
    github_url: Mapped[str | None] = mapped_column(Text)
    exp_months_total: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=sql_text("0")
    )
    exp_months_internship: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=sql_text("0")
    )
    exp_months_fulltime: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=sql_text("0")
    )
    last_end_date: Mapped[date | None] = mapped_column(Date)
    availability_date: Mapped[date | None] = mapped_column(Date)
    is_currently_employed: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=sql_text("false")
    )
    gap_months_max: Mapped[int | None] = mapped_column(Integer)
    field: Mapped[str | None] = mapped_column(String(32))
    field_score: Mapped[float | None] = mapped_column(Float)
    gaps: Mapped[list[dict[str, Any]] | None] = mapped_column(JSONB)
    quality: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
        server_default=sql_text("'{}'::jsonb"),
    )
    normalizer_version: Mapped[str] = mapped_column(String(16), nullable=False)


class ProfileExperience(Base):
    """One experience interval, normalised for filtering and metrics."""

    __tablename__ = "profile_experiences"
    __table_args__ = (
        Index("ix_profile_experiences_kind", "kind"),
        CheckConstraint(
            "date_precision IN ('month','year','unknown')",
            name="ck_profile_experiences_precision",
        ),
        CheckConstraint(
            "kind IN ('internship','fulltime','alternance','unknown')",
            name="ck_profile_experiences_kind",
        ),
    )

    parse_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("profiles.parse_id", ondelete="CASCADE"),
        primary_key=True,
    )
    position: Mapped[int] = mapped_column(Integer, primary_key=True)
    title_raw: Mapped[str] = mapped_column(
        Text, nullable=False, default="", server_default=sql_text("''")
    )
    title_norm: Mapped[str] = mapped_column(
        Text, nullable=False, default="", server_default=sql_text("''")
    )
    company_raw: Mapped[str] = mapped_column(
        Text, nullable=False, default="", server_default=sql_text("''")
    )
    company_norm: Mapped[str] = mapped_column(
        Text, nullable=False, default="", server_default=sql_text("''")
    )
    start_date: Mapped[date | None] = mapped_column(Date)
    end_date: Mapped[date | None] = mapped_column(Date)
    date_precision: Mapped[str] = mapped_column(
        String(8), nullable=False, default="unknown", server_default=sql_text("'unknown'")
    )
    is_current: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=sql_text("false")
    )
    kind: Mapped[str] = mapped_column(
        String(16), nullable=False, default="unknown", server_default=sql_text("'unknown'")
    )
    kind_rule: Mapped[str | None] = mapped_column(Text)
    months: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=sql_text("0")
    )
    bullets: Mapped[list[str]] = mapped_column(
        ARRAY(Text),
        nullable=False,
        default=list,
        server_default=sql_text("'{}'::text[]"),
    )
    normalizer_version: Mapped[str] = mapped_column(String(16), nullable=False)


class ProfileEducation(Base):
    """One education entry with a coarse degree level."""

    __tablename__ = "profile_education"
    __table_args__ = (
        Index("ix_profile_education_level", "degree_level"),
        CheckConstraint(
            "degree_level IN ('bac','bac+2','bac+3','bac+5','phd','unknown')",
            name="ck_profile_education_level",
        ),
    )

    parse_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("profiles.parse_id", ondelete="CASCADE"),
        primary_key=True,
    )
    position: Mapped[int] = mapped_column(Integer, primary_key=True)
    degree_raw: Mapped[str] = mapped_column(
        Text, nullable=False, default="", server_default=sql_text("''")
    )
    degree_level: Mapped[str] = mapped_column(
        String(8), nullable=False, default="unknown", server_default=sql_text("'unknown'")
    )
    field: Mapped[str] = mapped_column(
        Text, nullable=False, default="", server_default=sql_text("''")
    )
    institution_norm: Mapped[str] = mapped_column(
        Text, nullable=False, default="", server_default=sql_text("''")
    )
    start_year: Mapped[int | None] = mapped_column(Integer)
    end_year: Mapped[int | None] = mapped_column(Integer)
    normalizer_version: Mapped[str] = mapped_column(String(16), nullable=False)


class EducationDegreeMap(Base):
    """Alias -> coarse degree level. Seeded by migration 0003."""

    __tablename__ = "education_degree_map"

    alias: Mapped[str] = mapped_column(Text, primary_key=True)
    degree_level: Mapped[str] = mapped_column(String(8), nullable=False)
    priority: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=sql_text("0")
    )


class Skill(Base):
    """Canonical skill dictionary. Seeded by migration 0003."""

    __tablename__ = "skills"
    __table_args__ = (UniqueConstraint("canonical", name="uq_skills_canonical"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    canonical: Mapped[str] = mapped_column(Text, nullable=False)
    aliases: Mapped[list[str]] = mapped_column(
        ARRAY(Text), nullable=False, default=list, server_default=sql_text("'{}'::text[]")
    )


class ProfileSkill(Base):
    """Canonical skill attached to a profile."""

    __tablename__ = "profile_skills"
    __table_args__ = (Index("ix_profile_skills_skill", "skill_id"),)

    parse_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("profiles.parse_id", ondelete="CASCADE"),
        primary_key=True,
    )
    skill_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("skills.id", ondelete="CASCADE"),
        primary_key=True,
    )
    normalizer_version: Mapped[str] = mapped_column(String(16), nullable=False)


class SkillReview(Base):
    """Raw skill that is not in the dictionary yet."""

    __tablename__ = "skill_review"

    parse_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("profiles.parse_id", ondelete="CASCADE"),
        primary_key=True,
    )
    raw: Mapped[str] = mapped_column(Text, primary_key=True)
    normalizer_version: Mapped[str] = mapped_column(String(16), nullable=False)


class ProfileLanguage(Base):
    """Language with an optional CEFR level."""

    __tablename__ = "profile_languages"
    __table_args__ = (
        Index("ix_profile_languages_iso", "lang_iso", "cefr"),
        CheckConstraint(
            "cefr IS NULL OR cefr IN ('A1','A2','B1','B2','C1','C2')",
            name="ck_profile_languages_cefr",
        ),
    )

    parse_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("profiles.parse_id", ondelete="CASCADE"),
        primary_key=True,
    )
    position: Mapped[int] = mapped_column(Integer, primary_key=True)
    lang_iso: Mapped[str | None] = mapped_column(String(2))
    cefr: Mapped[str | None] = mapped_column(String(2))
    level_raw: Mapped[str] = mapped_column(
        Text, nullable=False, default="", server_default=sql_text("''")
    )
    normalizer_version: Mapped[str] = mapped_column(String(16), nullable=False)


class Chunk(Base):
    """Text unit for retrieval. ``embedding`` stays NULL until an embed job."""

    __tablename__ = "chunks"
    __table_args__ = (
        CheckConstraint(
            "kind IN ('summary','experience','education','skills','bullet')",
            name="ck_chunks_kind",
        ),
        UniqueConstraint(
            "parse_id", "kind", "source_ref", name="uq_chunks_parse_kind_ref"
        ),
        Index("ix_chunks_parse", "parse_id"),
        Index("ix_chunks_kind", "kind"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    parse_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("profiles.parse_id", ondelete="CASCADE"),
        nullable=False,
    )
    kind: Mapped[str] = mapped_column(String(16), nullable=False)
    source_ref: Mapped[str] = mapped_column(Text, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    text_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(EMBEDDING_DIMENSIONS)
    )
    model_name: Mapped[str | None] = mapped_column(String(255))
    embedded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    normalizer_version: Mapped[str] = mapped_column(String(16), nullable=False)


class Offer(Base):
    """One parsed job offer (deterministic parser, no LLM).

    ``offer`` holds the coerced ``JobOffer`` JSON and ``meta`` the parse
    metadata. ``text_hash`` (sha256 of the normalised raw text)
    deduplicates reposted ads the same way ``documents.sha256`` does.
    Unknown skills have no ``offer_skills`` row; they stay visible in the
    ``unknown_skills`` list of the JSON.
    """

    __tablename__ = "offers"
    __table_args__ = (
        UniqueConstraint("text_hash", name="uq_offers_text_hash"),
        CheckConstraint(
            "status IN ('draft','published')", name="ck_offers_status"
        ),
        Index("ix_offers_contract", "contract"),
        Index("ix_offers_offer", "offer", postgresql_using="gin"),
        Index("ix_offers_created", "created_at"),
        Index("ix_offers_status", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    text_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    title: Mapped[str] = mapped_column(
        Text, nullable=False, default="", server_default=sql_text("''")
    )
    company: Mapped[str] = mapped_column(
        Text, nullable=False, default="", server_default=sql_text("''")
    )
    contract: Mapped[str] = mapped_column(
        Text, nullable=False, default="", server_default=sql_text("''")
    )
    location: Mapped[str] = mapped_column(
        Text, nullable=False, default="", server_default=sql_text("''")
    )
    min_years: Mapped[int | None] = mapped_column(Integer)
    max_years: Mapped[int | None] = mapped_column(Integer)
    education_level_min: Mapped[str] = mapped_column(
        String(16), nullable=False, default="", server_default=sql_text("''")
    )
    education_level_max: Mapped[str] = mapped_column(
        String(16), nullable=False, default="", server_default=sql_text("''")
    )
    raw_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    offer: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=sql_text("'{}'::jsonb")
    )
    meta: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=sql_text("'{}'::jsonb")
    )
    parser_name: Mapped[str] = mapped_column(String(64), nullable=False)
    parser_version: Mapped[str] = mapped_column(String(32), nullable=False)
    schema_version: Mapped[str] = mapped_column(
        String(16), nullable=False, default="1", server_default="1"
    )
    status: Mapped[str] = mapped_column(
        String(16), nullable=False, default="published", server_default="published"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, server_default=sql_text("now()")
    )

    skills: Mapped[list["OfferSkill"]] = relationship(
        back_populates="offer",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    chunks: Mapped[list["OfferChunk"]] = relationship(
        back_populates="offer",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class OfferChunk(Base):
    """One requirement unit of an offer, embedded for semantic matching.

    The offer side of ``chunks``: ``title``, one ``summary`` per description
    sentence and one ``responsibility`` per parsed duty. Required and
    preferred skills are *not* here: they are matched exactly through
    ``offer_skills`` and never by vector similarity.

    ``text_hash`` lets ``services.offers.sync_offer_chunks`` re-embed only
    the units whose text actually changed.
    """

    __tablename__ = "offer_chunks"
    __table_args__ = (
        CheckConstraint(
            "kind IN ('title','summary','responsibility')",
            name="ck_offer_chunks_kind",
        ),
        UniqueConstraint(
            "offer_id", "kind", "source_ref", name="uq_offer_chunks_offer_kind_ref"
        ),
        Index("ix_offer_chunks_offer", "offer_id"),
        Index("ix_offer_chunks_kind", "kind"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    offer_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("offers.id", ondelete="CASCADE"),
        nullable=False,
    )
    kind: Mapped[str] = mapped_column(String(16), nullable=False)
    source_ref: Mapped[str] = mapped_column(Text, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    text_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(EMBEDDING_DIMENSIONS)
    )
    model_name: Mapped[str | None] = mapped_column(String(255))
    embedded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    offer: Mapped["Offer"] = relationship(back_populates="chunks")


class OfferSkill(Base):
    """Canonical skill attached to an offer, with its requirement kind."""

    __tablename__ = "offer_skills"
    __table_args__ = (
        CheckConstraint(
            "kind IN ('required','preferred','other')", name="ck_offer_skills_kind"
        ),
        Index("ix_offer_skills_offer", "offer_id"),
        Index("ix_offer_skills_skill", "skill_id"),
        Index("ix_offer_skills_kind", "kind"),
    )

    offer_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("offers.id", ondelete="CASCADE"),
        primary_key=True,
    )
    skill_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("skills.id", ondelete="CASCADE"),
        primary_key=True,
    )
    kind: Mapped[str] = mapped_column(String(16), nullable=False)
    parser_version: Mapped[str] = mapped_column(String(16), nullable=False)

    offer: Mapped["Offer"] = relationship(back_populates="skills")


__all__ = [
    "Base",
    "Chunk",
    "DOCUMENT_STATUSES",
    "Document",
    "EducationDegreeMap",
    "Offer",
    "OfferChunk",
    "OfferSkill",
    "Parse",
    "Profile",
    "ProfileEducation",
    "ProfileExperience",
    "ProfileLanguage",
    "ProfileSkill",
    "Skill",
    "SkillReview",
    "TextExtraction",
    "utcnow",
]
