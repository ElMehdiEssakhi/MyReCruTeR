"""Offer requirement units for semantic matching.

The offer side of ``chunks``: one row per embeddable requirement unit
(``title``, each description sentence as ``summary``, each parsed duty as
``responsibility``). Required and preferred skills stay in ``offer_skills``:
they are matched exactly and never by vector similarity.

``text_hash`` lets ``services.offers.sync_offer_chunks`` re-embed only the
units whose text changed when an offer is rebuilt.

Revision ID: 0010_offer_chunks
Revises: 0009_bge_m3_embeddings
Create Date: 2026-12-15
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

revision: str = "0010_offer_chunks"
down_revision: Union[str, None] = "0009_bge_m3_embeddings"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

EMBEDDING_DIMENSIONS = 1024


def upgrade() -> None:
    op.create_table(
        "offer_chunks",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "offer_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("offers.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("kind", sa.String(length=16), nullable=False),
        sa.Column("source_ref", sa.Text(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("text_hash", sa.String(length=64), nullable=False),
        sa.Column("embedding", Vector(EMBEDDING_DIMENSIONS)),
        sa.Column("model_name", sa.String(length=255)),
        sa.Column("embedded_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint(
            "kind IN ('title','summary','responsibility')",
            name="ck_offer_chunks_kind",
        ),
        sa.UniqueConstraint(
            "offer_id", "kind", "source_ref", name="uq_offer_chunks_offer_kind_ref"
        ),
    )
    op.create_index("ix_offer_chunks_offer", "offer_chunks", ["offer_id"])
    op.create_index("ix_offer_chunks_kind", "offer_chunks", ["kind"])


def downgrade() -> None:
    op.drop_index("ix_offer_chunks_kind", table_name="offer_chunks")
    op.drop_index("ix_offer_chunks_offer", table_name="offer_chunks")
    op.drop_table("offer_chunks")
