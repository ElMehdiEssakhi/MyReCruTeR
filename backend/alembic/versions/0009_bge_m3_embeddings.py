"""bge-m3 embeddings: 1024 dimensions and per-bullet chunks.

The encoder moves from ``paraphrase-multilingual-MiniLM-L12-v2`` (384-d) to
``BAAI/bge-m3`` (1024-d, CLS pooling). A 384-d vector is not comparable to a
1024-d one, and no existing vector can be reused, so the column is emptied:
the next ``python -m app.cli embed`` rebuilds every row. That also makes the
change honest about its cost - there is no silent mix of two spaces.

The chunk check constraint gains ``bullet``: normalisation now stores one
row per experience bullet (in addition to the experience block) so a single
requirement can match a single piece of evidence.

Revision ID: 0009_bge_m3_embeddings
Revises: 0008_data_skills
Create Date: 2026-12-15
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op

revision: str = "0009_bge_m3_embeddings"
down_revision: Union[str, None] = "0008_data_skills"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_OLD_KINDS = "('summary','experience','education','skills')"
_NEW_KINDS = "('summary','experience','education','skills','bullet')"


def upgrade() -> None:
    # Every stored vector belongs to the old model. Null them first so the
    # dimension change never has to reinterpret a vector as another space.
    op.execute(
        "UPDATE chunks SET embedding = NULL, model_name = NULL, embedded_at = NULL"
    )
    op.execute(
        "ALTER TABLE chunks ALTER COLUMN embedding TYPE vector(1024) "
        "USING NULL::vector(1024)"
    )
    op.drop_constraint("ck_chunks_kind", "chunks", type_="check")
    op.create_check_constraint("ck_chunks_kind", "chunks", f"kind IN {_NEW_KINDS}")


def downgrade() -> None:
    # Per-bullet rows have no representation under the old constraint.
    op.execute("DELETE FROM chunks WHERE kind = 'bullet'")
    op.drop_constraint("ck_chunks_kind", "chunks", type_="check")
    op.create_check_constraint("ck_chunks_kind", "chunks", f"kind IN {_OLD_KINDS}")
    op.execute(
        "UPDATE chunks SET embedding = NULL, model_name = NULL, embedded_at = NULL"
    )
    op.execute(
        "ALTER TABLE chunks ALTER COLUMN embedding TYPE vector(384) "
        "USING NULL::vector(384)"
    )
