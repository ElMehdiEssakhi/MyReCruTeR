"""Seed common office / HR / finance skills into the canonical dictionary.

The 0003 seed is engineering-only, so business ads (paie, comptabilité,
RH, bureautique) put ordinary, well-known skills into ``unknown_skills``
and create no ``offer_skills`` links. Adding them here keeps canonical
values in the database — the parser still extracts raw wording and never
canonicalises on its own. Idempotent, like 0006.

Revision ID: 0007_seed_office_skills
Revises: 0006_seed_offer_skills
Create Date: 2026-12-14
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op

revision: str = "0007_seed_office_skills"
down_revision: Union[str, None] = "0006_seed_offer_skills"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# Canonical label, aliases. Matching folds case/accents and requires whole
# words, so aliases are kept short and unambiguous.
_SKILLS: list[tuple[str, list[str]]] = [
    ("Excel", ["microsoft excel", "ms excel", "tableur"]),
    ("Word", ["microsoft word", "ms word", "traitement de texte"]),
    ("PowerPoint", ["microsoft powerpoint", "ms powerpoint"]),
    ("Outlook", ["microsoft outlook", "ms outlook"]),
    ("Sage Paie", ["sage payroll"]),
    ("SIRH", ["hr information system", "hris"]),
    ("ERP", ["enterprise resource planning"]),
    ("SAP", ["sap erp"]),
    ("Paie", ["gestion de la paie", "payroll", "bulletins de paie", "fiches de paie"]),
    ("Comptabilité", ["comptabilite", "accounting", "comptable"]),
    ("Comptabilité générale", ["comptabilite generale", "general accounting"]),
    ("Comptabilité analytique", ["comptabilite analytique", "cost accounting"]),
    ("Contrôle de gestion", ["controle de gestion", "controlling"]),
    ("Analyse financière", ["analyse financiere", "financial analysis"]),
    ("Fiscalité", ["fiscalite", "tax"]),
    ("Audit", ["auditing"]),
    ("Budget", ["budgeting", "budgets"]),
    ("Reporting", ["reporting financier", "financial reporting"]),
    ("CNSS", ["caisse nationale de securite sociale"]),
    ("AMO", ["assurance maladie obligatoire"]),
    ("Droit du travail", ["droit social", "labor law", "labour law"]),
    ("Ressources humaines", ["ressources humaines", "human resources", "rh", "hr"]),
    ("Recrutement", ["recruitment", "recruiting"]),
    ("Gestion administrative", ["gestion administrative", "administration du personnel"]),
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
