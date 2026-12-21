"""JSON representations used by the API. No logging happens here."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from app.models import Document, Offer, Parse, Profile, TextExtraction


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def extraction_payload(extraction: TextExtraction | None) -> dict[str, Any] | None:
    if extraction is None:
        return None
    return {
        "id": str(extraction.id),
        "extractor_name": extraction.extractor_name,
        "extractor_version": extraction.extractor_version,
        "method": extraction.method,
        "warnings": extraction.warnings,
        "char_count": extraction.char_count,
        "created_at": _iso(extraction.created_at),
    }


def parse_payload(parse: Parse | None) -> dict[str, Any] | None:
    if parse is None:
        return None
    return {
        "id": str(parse.id),
        "document_id": str(parse.document_id),
        "extraction_id": str(parse.extraction_id),
        "parser_name": parse.parser_name,
        "parser_version": parse.parser_version,
        "schema_version": parse.schema_version,
        "cv": parse.cv,
        "meta": parse.meta,
        "is_current": parse.is_current,
        "created_at": _iso(parse.created_at),
    }


def document_summary(document: Document) -> dict[str, Any]:
    return {
        "id": str(document.id),
        "sha256": document.sha256,
        "original_filename": document.original_filename,
        "status": document.status,
        "received_at": _iso(document.received_at),
        "error_code": document.error_code,
    }


def document_detail(
    document: Document,
    extraction: TextExtraction | None,
    parse: Parse | None,
    profile: Profile | None = None,
) -> dict[str, Any]:
    payload = document_summary(document)
    payload.update(
        {
            "source_path": document.source_path,
            "error_detail": document.error_detail,
            "extraction": extraction_payload(extraction),
            "current_parse": parse_payload(parse),
            "field": profile.field if profile is not None else None,
            "field_score": profile.field_score if profile is not None else None,
        }
    )
    return payload


def offer_summary(offer: Offer) -> dict[str, Any]:
    return {
        "id": str(offer.id),
        "stable_id": (offer.offer or {}).get("id", ""),
        "text_hash": offer.text_hash,
        "title": offer.title,
        "company": offer.company,
        "contract": offer.contract,
        "location": offer.location,
        "min_years": offer.min_years,
        "max_years": offer.max_years,
        "education_level_min": offer.education_level_min,
        "education_level_max": offer.education_level_max,
        "parser_name": offer.parser_name,
        "parser_version": offer.parser_version,
        "schema_version": offer.schema_version,
        "status": offer.status,
        "created_at": _iso(offer.created_at),
    }


def offer_detail(offer: Offer) -> dict[str, Any]:
    payload = offer_summary(offer)
    payload.update(
        {
            "raw_text": offer.raw_text,
            "offer": offer.offer,
            "meta": offer.meta,
        }
    )
    return payload
