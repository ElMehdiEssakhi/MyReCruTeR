"""One extraction and one parse per document.

`documents` is the unit of storage: a re-extraction or reparse replaces the
previous text and parse instead of appending history. This migration keeps the
newest row per document, then enforces it with unique constraints so the rule
holds even for a direct SQL insert.

Revision ID: 0002_one_row_per_document
Revises: 0001_initial
Create Date: 2026-12-13
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0002_one_row_per_document"
down_revision: Union[str, None] = "0001_initial"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # 1. Keep the newest parse per document.
    op.execute(
        """
        DELETE FROM parses p
        USING parses q
        WHERE p.document_id = q.document_id
          AND p.id <> q.id
          AND (p.created_at, p.id) < (q.created_at, q.id)
        """
    )

    # 2. Keep exactly one extraction per document: the one the surviving parse
    #    points at, otherwise the newest one. Older parses are already gone, so
    #    no cascade is needed here.
    op.execute(
        """
        DELETE FROM text_extractions e
        WHERE e.id <> COALESCE(
            (SELECT p.extraction_id FROM parses p
             WHERE p.document_id = e.document_id),
            (SELECT x.id FROM text_extractions x
             WHERE x.document_id = e.document_id
             ORDER BY x.created_at DESC, x.id DESC
             LIMIT 1)
        )
        """
    )

    # 3. Enforce it. `is_current` stays (always true) for API compatibility; the
    #    partial unique index it used to need is now redundant.
    op.drop_index("uq_parses_one_current", table_name="parses")
    op.drop_index("ix_parses_document", table_name="parses")
    op.drop_index("ix_text_extractions_document", table_name="text_extractions")
    op.create_unique_constraint(
        "uq_parses_document", "parses", ["document_id"]
    )
    op.create_unique_constraint(
        "uq_text_extractions_document", "text_extractions", ["document_id"]
    )


def downgrade() -> None:
    op.drop_constraint("uq_text_extractions_document", "text_extractions", type_="unique")
    op.drop_constraint("uq_parses_document", "parses", type_="unique")
    op.create_index(
        "ix_text_extractions_document", "text_extractions", ["document_id"]
    )
    op.create_index("ix_parses_document", "parses", ["document_id"])
    op.create_index(
        "uq_parses_one_current",
        "parses",
        ["document_id"],
        unique=True,
        postgresql_where=sa.text("is_current"),
    )
