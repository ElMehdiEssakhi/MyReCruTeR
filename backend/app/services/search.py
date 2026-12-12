"""Candidate search over current parses and stored extracted text.

City and language filters are case-insensitive. Skills accept ``any`` or
``all``. Free text uses the combined French+English tsvector stored on
``text_extractions``.
"""

from __future__ import annotations

import re
from typing import Any

from sqlalchemy import Text, bindparam, func, select, text
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.orm import Session

from app.models import Document, Parse, TextExtraction

_WHITESPACE = re.compile(r"\s+")


def _clean_snippet(value: str | None) -> str:
    if not value:
        return ""
    return _WHITESPACE.sub(" ", value).strip()[:400]


def search_candidates(
    session: Session,
    *,
    city: str | None = None,
    skills: list[str] | None = None,
    skills_mode: str = "any",
    languages: list[str] | None = None,
    query: str | None = None,
    page: int = 1,
    page_size: int = 20,
) -> dict[str, Any]:
    conditions = [
        Parse.is_current.is_(True),
        Document.deleted_at.is_(None),
    ]
    params: dict[str, Any] = {}

    if city and city.strip():
        conditions.append(
            func.lower(Parse.cv["identity"]["city"].astext)
            == city.strip().lower()
        )

    skill_values = sorted(
        {item.strip().lower() for item in (skills or []) if item.strip()}
    )
    if skill_values:
        skill_param = bindparam(
            "skills", value=skill_values, type_=ARRAY(Text), expanding=False
        )
        if skills_mode == "all":
            conditions.append(
                text(
                    "(SELECT count(DISTINCT lower(s.value)) "
                    "FROM jsonb_array_elements_text(parses.cv -> 'skills') "
                    "AS s(value) WHERE lower(s.value) = ANY(:skills)) = :skill_count"
                ).bindparams(skill_param, bindparam("skill_count", value=len(skill_values)))
            )
            params["skill_count"] = len(skill_values)
        else:
            conditions.append(
                text(
                    "EXISTS (SELECT 1 FROM "
                    "jsonb_array_elements_text(parses.cv -> 'skills') AS s(value) "
                    "WHERE lower(s.value) = ANY(:skills))"
                ).bindparams(skill_param)
            )
        params["skills"] = skill_values

    language_values = sorted(
        {item.strip().lower() for item in (languages or []) if item.strip()}
    )
    if language_values:
        conditions.append(
            text(
                "EXISTS (SELECT 1 FROM jsonb_array_elements("
                "parses.cv -> 'languages') AS l "
                "WHERE lower(l ->> 'name') = ANY(:languages))"
            ).bindparams(
                bindparam(
                    "languages",
                    value=language_values,
                    type_=ARRAY(Text),
                    expanding=False,
                )
            )
        )
        params["languages"] = language_values

    q = (query or "").strip()
    if q:
        tsquery = func.plainto_tsquery("french", q).op("||")(
            func.plainto_tsquery("english", q)
        )
        conditions.append(TextExtraction.search_vector.op("@@")(tsquery))
        snippet_expression = func.ts_headline(
            "french",
            TextExtraction.text,
            tsquery,
            "MaxFragments=1,MaxWords=24,MinWords=4,StartSel=«,StopSel=»",
        ).label("snippet")
        order_by = func.ts_rank_cd(
            TextExtraction.search_vector, tsquery
        ).desc()
    else:
        snippet_expression = func.left(TextExtraction.text, 240).label("snippet")
        order_by = Document.received_at.desc()

    city_expression = Parse.cv["identity"]["city"].astext
    base = (
        select(
            Document.id.label("document_id"),
            Parse.id.label("parse_id"),
            city_expression.label("city"),
            Document.received_at.label("received_at"),
            snippet_expression,
        )
        .join(Parse, Parse.document_id == Document.id)
        .join(TextExtraction, TextExtraction.id == Parse.extraction_id)
        .where(*conditions)
    )

    count_statement = select(func.count()).select_from(base.subquery())
    total = int(session.execute(count_statement, params).scalar_one())

    offset = (page - 1) * page_size
    statement = base.order_by(order_by).limit(page_size).offset(offset)
    rows = session.execute(statement, params).all()

    items = [
        {
            "document_id": str(row.document_id),
            "parse_id": str(row.parse_id),
            "city": row.city,
            "received_at": row.received_at.isoformat() if row.received_at else None,
            "snippet": _clean_snippet(row.snippet),
        }
        for row in rows
    ]
    return {
        "items": items,
        "total": total,
        "page": page,
        "page_size": page_size,
    }
