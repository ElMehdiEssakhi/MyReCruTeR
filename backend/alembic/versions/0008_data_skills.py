"""Seed data-engineering skills missing from the canonical dictionary.

The 0003/0007 seeds covered general tech and office/HR skills, so common
data-engineering terms from real ads (Hadoop, ETL/ELT, data warehousing,
dimensional modeling, ...) landed in ``unknown_skills`` as fragments and
created no ``offer_skills`` links. Adding them here keeps canonical
values in the database, same as 0006/0007. Idempotent.

Revision ID: 0008_data_skills
Revises: 0007_seed_office_skills
Create Date: 2026-12-14
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op

revision: str = "0008_data_skills"
down_revision: Union[str, None] = "0007_seed_office_skills"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_SKILLS: list[tuple[str, list[str]]] = [
    ("Hadoop", []),
    ("HDFS", ["hadoop distributed file system"]),
    ("Cassandra", ["apache cassandra"]),
    ("NoSQL", ["nosql databases", "nosql database"]),
    ("ETL/ELT", ["etl", "elt", "etl/elt pipelines", "extract transform load"]),
    ("Data Warehousing", ["data warehouse", "data warehousing", "data warehouses"]),
    ("Dimensional Modeling", ["dimensional modelling", "dimensional modeling"]),
    ("Data Pipeline", ["data pipelines", "data pipeline"]),
    ("Data Lake", ["data lakes", "data lake"]),
    ("Data Orchestration", ["data orchestration"]),
    (
        "Real-time Streaming",
        ["real-time data streaming", "real time data streaming", "real-time streaming"],
    ),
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
