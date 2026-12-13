"""Job offers: offers plus canonical offer skills.

An offer is ingested as raw text, parsed deterministically (no LLM) by
``app.parsers.offer_parser`` and stored as coerced JSON (``offer``) plus
parse metadata (``meta``), mirroring ``parses``. The structured fields
(title, contract, years, education levels) are denormalised columns for
filtering, and canonical skills are linked through ``offer_skills`` with
their requirement kind. ``text_hash`` (sha256 of the normalised raw
text) deduplicates reposted ads. Unknown skills have no link row; they
stay visible in the JSON ``unknown_skills`` list.

Revision ID: 0005_offers
Revises: 0004_chunk_embedding_384
Create Date: 2026-12-13
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0005_offers"
down_revision: Union[str, None] = "0004_chunk_embedding_384"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "offers",
        sa.Column(
            "id", postgresql.UUID(as_uuid=True), primary_key=True
        ),
        sa.Column("text_hash", sa.String(length=64), nullable=False),
        sa.Column("title", sa.Text(), nullable=False, server_default=sa.text("''")),
        sa.Column("company", sa.Text(), nullable=False, server_default=sa.text("''")),
        sa.Column("contract", sa.Text(), nullable=False, server_default=sa.text("''")),
        sa.Column("location", sa.Text(), nullable=False, server_default=sa.text("''")),
        sa.Column("min_years", sa.Integer()),
        sa.Column("max_years", sa.Integer()),
        sa.Column(
            "education_level_min",
            sa.String(length=16),
            nullable=False,
            server_default=sa.text("''"),
        ),
        sa.Column(
            "education_level_max",
            sa.String(length=16),
            nullable=False,
            server_default=sa.text("''"),
        ),
        sa.Column("raw_text", sa.Text(), nullable=False, server_default=sa.text("''")),
        sa.Column(
            "offer",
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
        sa.Column("parser_name", sa.String(length=64), nullable=False),
        sa.Column("parser_version", sa.String(length=32), nullable=False),
        sa.Column(
            "schema_version",
            sa.String(length=16),
            nullable=False,
            server_default="1",
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.UniqueConstraint("text_hash", name="uq_offers_text_hash"),
    )
    op.create_index("ix_offers_contract", "offers", ["contract"])
    op.create_index(
        "ix_offers_offer", "offers", ["offer"], postgresql_using="gin"
    )
    op.create_index("ix_offers_created", "offers", ["created_at"])

    op.create_table(
        "offer_skills",
        sa.Column(
            "offer_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("offers.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column(
            "skill_id",
            sa.Integer(),
            sa.ForeignKey("skills.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("kind", sa.String(length=16), nullable=False),
        sa.Column("parser_version", sa.String(length=16), nullable=False),
        sa.CheckConstraint(
            "kind IN ('required','preferred','other')", name="ck_offer_skills_kind"
        ),
    )
    op.create_index("ix_offer_skills_offer", "offer_skills", ["offer_id"])
    op.create_index("ix_offer_skills_skill", "offer_skills", ["skill_id"])
    op.create_index("ix_offer_skills_kind", "offer_skills", ["kind"])


def downgrade() -> None:
    op.drop_table("offer_skills")
    op.drop_table("offers")
