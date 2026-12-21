"""CV domain classification (field + score) on derived profiles.

Revision ID: 0012_profile_field
Revises: 0011_offer_status
Create Date: 2026-12-21
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0012_profile_field"
down_revision: Union[str, None] = "0011_offer_status"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "profiles", sa.Column("field", sa.String(length=32), nullable=True)
    )
    op.add_column(
        "profiles", sa.Column("field_score", sa.Float(), nullable=True)
    )


def downgrade() -> None:
    op.drop_column("profiles", "field_score")
    op.drop_column("profiles", "field")
