"""Seed dbt / Looker / Dataiku into the canonical skills dictionary.

Real ads require these three tools, but the 0003 seed (and the widened
embedding copy, which already had Looker) missed dbt and Dataiku, so
they landed in ``unknown_skills`` instead of canonical
``profile_skills`` / ``offer_skills`` links. Idempotent: re-running on a
database that already has any of them is a no-op.

Revision ID: 0006_seed_offer_skills
Revises: 0005_offers
Create Date: 2026-12-13
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op

revision: str = "0006_seed_offer_skills"
down_revision: Union[str, None] = "0005_offers"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_SKILLS: list[tuple[str, list[str]]] = [
    ("dbt", ["data build tool"]),
    ("Looker", []),
    ("Dataiku", []),
]


def _sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def upgrade() -> None:
    for canonical, aliases in _SKILLS:
        if aliases:
            aliases_sql = "ARRAY[" + ", ".join(_sql_literal(a) for a in aliases) + "]"
        else:
            aliases_sql = "ARRAY[]::text[]"
        op.execute(
            "INSERT INTO skills (canonical, aliases) VALUES "
            f"({_sql_literal(canonical)}, {aliases_sql}) "
            "ON CONFLICT (canonical) DO NOTHING"
        )


def downgrade() -> None:
    names = ", ".join(_sql_literal(canonical) for canonical, _ in _SKILLS)
    op.execute(f"DELETE FROM skills WHERE canonical IN ({names})")
