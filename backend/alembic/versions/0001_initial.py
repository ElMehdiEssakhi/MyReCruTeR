"""Initial schema: documents, text, parses, search indexes, pgvector.

Revision ID: 0001_initial
Revises:
Create Date: 2026-12-12
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "documents",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("original_filename", sa.Text(), nullable=False),
        sa.Column("source_path", sa.Text(), nullable=False),
        sa.Column(
            "received_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column(
            "status",
            sa.String(length=32),
            nullable=False,
            server_default="new",
        ),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column("error_detail", sa.Text(), nullable=True),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
        sa.UniqueConstraint("sha256", name="uq_documents_sha256"),
        sa.CheckConstraint(
            "status IN ('new','text_extracted','parsed','needs_review','failed')",
            name="ck_documents_status",
        ),
    )
    op.create_index("ix_documents_status", "documents", ["status"])

    op.create_table(
        "text_extractions",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "document_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("extractor_name", sa.String(length=64), nullable=False),
        sa.Column("extractor_version", sa.String(length=32), nullable=False),
        sa.Column("text", sa.Text(), nullable=False, server_default=""),
        sa.Column("method", sa.String(length=64), nullable=False, server_default=""),
        sa.Column(
            "warnings",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
        sa.Column("char_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column(
            "search_vector",
            postgresql.TSVECTOR(),
            sa.Computed(
                "to_tsvector('french', coalesce(text, '')) || "
                "to_tsvector('english', coalesce(text, ''))",
                persisted=True,
            ),
            nullable=False,
        ),
    )
    op.create_index(
        "ix_text_extractions_document", "text_extractions", ["document_id"]
    )
    op.create_index(
        "ix_text_extractions_search",
        "text_extractions",
        ["search_vector"],
        postgresql_using="gin",
    )

    op.create_table(
        "parses",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "document_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "extraction_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("text_extractions.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("parser_name", sa.String(length=64), nullable=False),
        sa.Column("parser_version", sa.String(length=32), nullable=False),
        sa.Column(
            "schema_version", sa.String(length=16), nullable=False, server_default="1"
        ),
        sa.Column(
            "cv",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column(
            "meta",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column(
            "is_current", sa.Boolean(), nullable=False, server_default=sa.text("true")
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
    )
    op.create_index("ix_parses_document", "parses", ["document_id"])
    op.create_index(
        "uq_parses_one_current",
        "parses",
        ["document_id"],
        unique=True,
        postgresql_where=sa.text("is_current"),
    )
    op.create_index(
        "ix_parses_cv", "parses", ["cv"], postgresql_using="gin"
    )
    op.create_index(
        "ix_parses_skills",
        "parses",
        [sa.text("(cv -> 'skills')")],
        postgresql_using="gin",
    )
    op.create_index(
        "ix_parses_city",
        "parses",
        [sa.text("(cv #>> '{identity,city}')")],
    )

    op.create_table(
        "embeddings",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "parse_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("parses.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("model_name", sa.String(length=255), nullable=False),
        sa.Column("vector", Vector(768), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.UniqueConstraint(
            "parse_id", "model_name", name="uq_embeddings_parse_model"
        ),
    )
    op.create_index("ix_embeddings_parse", "embeddings", ["parse_id"])


def downgrade() -> None:
    op.drop_index("ix_embeddings_parse", table_name="embeddings")
    op.drop_table("embeddings")

    op.drop_index("ix_parses_city", table_name="parses")
    op.drop_index("ix_parses_skills", table_name="parses")
    op.drop_index("ix_parses_cv", table_name="parses")
    op.drop_index("uq_parses_one_current", table_name="parses")
    op.drop_index("ix_parses_document", table_name="parses")
    op.drop_table("parses")

    op.drop_index("ix_text_extractions_search", table_name="text_extractions")
    op.drop_index("ix_text_extractions_document", table_name="text_extractions")
    op.drop_table("text_extractions")

    op.drop_index("ix_documents_status", table_name="documents")
    op.drop_table("documents")

    op.execute("DROP EXTENSION IF EXISTS vector")
