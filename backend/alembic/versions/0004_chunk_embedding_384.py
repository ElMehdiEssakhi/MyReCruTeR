"""Chunk embeddings are 384-d, matching the multilingual MiniLM model.

The column was reserved at 768 dimensions while no code produced vectors.
``paraphrase-multilingual-MiniLM-L12-v2`` (used by ``embedding/`` and by
``app.services.embeddings``) returns 384, so the column is resized before the
embed job ever runs. Existing rows are NULL, which PostgreSQL accepts without
data loss.

Revision ID: 0004_chunk_embedding_384
Revises: 0003_derived_tables
Create Date: 2026-12-13
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op

revision: str = "0004_chunk_embedding_384"
down_revision: Union[str, None] = "0003_derived_tables"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # All existing values are NULL: no embedding job has run yet. Any non-NULL
    # 768-d vector could not belong to this model and could not be compared to
    # query vectors anyway.
    op.execute(
        "ALTER TABLE chunks ALTER COLUMN embedding TYPE vector(384) "
        "USING NULL::vector(384)"
    )


def downgrade() -> None:
    op.execute("UPDATE chunks SET embedding = NULL, model_name = NULL, "
               "embedded_at = NULL")
    op.execute(
        "ALTER TABLE chunks ALTER COLUMN embedding TYPE vector(768) "
        "USING NULL::vector(768)"
    )
