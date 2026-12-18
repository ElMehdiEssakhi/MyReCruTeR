"""Offer publication status (draft or published).

Manual offers (structured fields from the UI or an agent) can be stored as
drafts, edited, and published later. Parsed offers and all pre-existing rows
default to ``published``; drafts are excluded from matching until published.

Revision ID: 0011_offer_status
Revises: 0010_offer_chunks
Create Date: 2026-12-16
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0011_offer_status"
down_revision: Union[str, None] = "0010_offer_chunks"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "offers",
        sa.Column(
            "status",
            sa.String(length=16),
            nullable=False,
            server_default="published",
        ),
    )
    op.create_check_constraint(
        "ck_offers_status", "offers", "status IN ('draft','published')"
    )
    op.create_index("ix_offers_status", "offers", ["status"])


def downgrade() -> None:
    op.drop_index("ix_offers_status", table_name="offers")
    op.drop_constraint("ck_offers_status", "offers", type_="check")
    op.drop_column("offers", "status")
