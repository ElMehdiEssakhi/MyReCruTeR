"""HTTP API. Every route requires auth (see ``auth.require_auth``)."""

from __future__ import annotations

import logging
import uuid
from typing import Literal

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Query,
    Request,
    Response,
    Security,
    UploadFile,
    status,
)
from sqlalchemy.orm import Session

from app.api.auth import require_route_auth
from app.api.deps import get_repository, get_session, get_settings
from app.config import Settings
from app.contracts.registry import available_parsers, build_parser
from app.contracts.repository import Repository
from app.models import DOCUMENT_STATUSES
from app.services.deletion import hard_delete_document
from app.services.embeddings import EmbeddingError, embed_chunks
from app.services.files import FileStore
from app.services.matching import match_offer_candidates, match_profile_offers
from app.parsers.offer_hybrid import build_offer_parser
from app.schemas.offer import (
    CreateOfferRequest,
    OfferStatus,
    UpdateOfferRequest,
)
from app.schemas.offer_agent import (
    ApproveOfferAgentDraftRequest,
    SendOfferAgentMessageRequest,
)
from app.services.offer_agent.llm import OfferAgentConfigError
from app.services.offer_agent.service import (
    OfferAgentService,
    OfferAgentStateError,
    StaleApprovalError,
)
from app.services.offers import (
    DuplicateOfferError,
    OfferValidationError,
    create_manual_offer,
    update_offer as update_offer_record,
)
from app.services.offers import create_offer as create_offer_record
from app.services.offers import delete_offer as delete_offer_record
from app.services.offers import get_offer as get_offer_record
from app.services.offers import list_offers as list_offer_records
from app.services.pipeline import DocumentPipeline, EmbeddingOutcome, PipelineError
from app.services.profiles import find_duplicates, get_profile, search_profiles
from app.services.search import search_candidates
from app.services.serialization import (
    document_detail,
    document_summary,
    offer_detail,
    offer_summary,
)

logger = logging.getLogger(__name__)

router = APIRouter(dependencies=[Security(require_route_auth)])

DocumentStatus = Literal["new", "text_extracted", "parsed", "needs_review", "failed"]
ExperienceKind = Literal["internship", "fulltime", "alternance", "unknown"]
DegreeLevel = Literal["bac", "bac+2", "bac+3", "bac+5", "phd", "unknown"]
CefrLevel = Literal["A1", "A2", "B1", "B2", "C1", "C2"]


def _detail(
    session: Session, repository: Repository, document
) -> dict:
    extraction = repository.get_latest_extraction(document.id)
    parse = repository.get_current_parse(document.id)
    profile = get_profile(session, parse.id) if parse is not None else None
    return document_detail(document, extraction, parse, profile)


def _embedding_payload(outcome: EmbeddingOutcome | None) -> dict:
    """Embedding result of a reparse, so the UI can show success or failure."""
    if outcome is None:
        return {"status": "skipped"}
    if outcome.error is not None:
        return {"status": "failed", "error": outcome.error}
    if outcome.skipped or outcome.stats is None:
        return {"status": "skipped"}
    return {
        "status": "ok",
        "selected": outcome.stats.selected,
        "embedded": outcome.stats.embedded,
        "skipped": outcome.stats.skipped,
    }


@router.post("/documents", status_code=status.HTTP_201_CREATED)
def upload_document(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
    session: Session = Depends(get_session),
    repository: Repository = Depends(get_repository),
) -> dict:
    data = file.file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="File too large")
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")

    pipeline = DocumentPipeline(
        settings=settings, session=session, repository=repository
    )
    outcome = pipeline.process_upload(data, file.filename or "upload.pdf")
    payload = _detail(session, repository, outcome.document)
    payload["duplicate"] = outcome.skipped_duplicate
    return payload


@router.get("/documents")
def list_documents(
    document_status: DocumentStatus | None = Query(default=None, alias="status"),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    repository: Repository = Depends(get_repository),
) -> dict:
    documents, total = repository.list_documents(
        status=document_status, limit=limit, offset=offset
    )
    return {
        "items": [document_summary(document) for document in documents],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@router.get("/documents/{document_id}")
def get_document(
    document_id: uuid.UUID,
    session: Session = Depends(get_session),
    repository: Repository = Depends(get_repository),
) -> dict:
    document = repository.get_document(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return _detail(session, repository, document)


@router.get("/documents/{document_id}/duplicates")
def document_duplicates(
    document_id: uuid.UUID,
    session: Session = Depends(get_session),
    repository: Repository = Depends(get_repository),
) -> dict:
    """Other documents with the same email or phone. Never merges anything."""
    document = repository.get_document(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return find_duplicates(session, document_id)


@router.post("/documents/{document_id}/reparse")
def reparse_document(
    document_id: uuid.UUID,
    parser: str | None = Query(default=None),
    embed: bool = Query(default=True),
    settings: Settings = Depends(get_settings),
    session: Session = Depends(get_session),
    repository: Repository = Depends(get_repository),
) -> dict:
    document = repository.get_document(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")

    parser_name = parser or settings.parser
    try:
        parser_impl = build_parser(parser_name)
    except KeyError as exc:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "unknown_parser",
                "available": available_parsers(),
            },
        ) from exc

    pipeline = DocumentPipeline(
        settings=settings,
        session=session,
        repository=repository,
        parser=parser_impl,
    )
    try:
        outcome = pipeline.reparse(document, parser=parser_impl, embed=embed)
    except PipelineError as exc:
        if exc.code == "NO_TEXT_EXTRACTION":
            raise HTTPException(
                status_code=409,
                detail="This document has no stored text extraction",
            ) from exc
        raise HTTPException(
            status_code=422,
            detail={"error": exc.code, "parser": parser_name},
        ) from exc

    document = repository.get_document(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    payload = _detail(session, repository, document)
    payload["embedding"] = _embedding_payload(outcome.embedding)
    return payload


@router.post("/documents/{document_id}/embed")
def embed_document(
    document_id: uuid.UUID,
    force: bool = Query(default=False),
    session: Session = Depends(get_session),
    repository: Repository = Depends(get_repository),
) -> dict:
    """Compute the chunk embeddings of the current parse (separate job)."""
    document = repository.get_document(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    parse = repository.get_current_parse(document_id)
    if parse is None:
        raise HTTPException(
            status_code=409,
            detail="This document has no current parse",
        )

    try:
        stats = embed_chunks(session, parse_id=parse.id, force=force)
        session.commit()
    except EmbeddingError as exc:
        session.rollback()
        raise HTTPException(
            status_code=503,
            detail={"error": "embedding_unavailable"},
        ) from exc

    return {
        "parse_id": str(parse.id),
        "selected": stats.selected,
        "embedded": stats.embedded,
        "skipped": stats.skipped,
    }


@router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(
    document_id: uuid.UUID,
    settings: Settings = Depends(get_settings),
    session: Session = Depends(get_session),
    repository: Repository = Depends(get_repository),
) -> Response:
    document = repository.get_document(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    hard_delete_document(
        session=session,
        repository=repository,
        files=FileStore(settings),
        document=document,
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/offers", status_code=status.HTTP_201_CREATED)
def create_offer(
    payload: CreateOfferRequest,
    settings: Settings = Depends(get_settings),
    session: Session = Depends(get_session),
) -> dict:
    if payload.fields is not None:
        try:
            outcome = create_manual_offer(
                session,
                payload.fields.model_dump(),
                status=payload.status,
                embed=settings.embed_after_parse,
            )
        except OfferValidationError as exc:
            raise HTTPException(
                status_code=422,
                detail={"error": "invalid_offer", "message": str(exc)},
            ) from exc
        result = offer_detail(outcome.offer)
        result["duplicate"] = outcome.duplicate
        return result

    assert payload.text is not None
    if not payload.text.strip():
        raise HTTPException(status_code=400, detail="Empty offer text")
    if payload.status != "published":
        raise HTTPException(
            status_code=400,
            detail="Parsed offers are published immediately; create drafts from structured fields",
        )
    try:
        offer_parser = build_offer_parser(
            settings.offer_parser,
            model=settings.offer_model or settings.parser_model,
            base_url=settings.ollama_base_url,
            capture_raw=settings.offer_debug_raw,
        )
    except KeyError as exc:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "unknown_offer_parser",
                "available": ["offer_regex", "offer_hybrid"],
            },
        ) from exc
    outcome = create_offer_record(
        session,
        payload.text,
        parser=offer_parser,
        embed=settings.embed_after_parse,
    )
    result = offer_detail(outcome.offer)
    result["duplicate"] = outcome.duplicate
    return result


def _offer_agent_service(request: Request) -> OfferAgentService:
    return request.app.state.offer_agent_service


def _forwarded_auth_headers(request: Request) -> dict[str, str]:
    """Transient caller credentials for the save endpoint; never stored."""
    headers: dict[str, str] = {}
    if request.headers.get("x-api-key"):
        headers["X-API-Key"] = request.headers["x-api-key"]
    if request.headers.get("authorization"):
        headers["Authorization"] = request.headers["authorization"]
    return headers


@router.post("/offers/agent/sessions", status_code=status.HTTP_201_CREATED)
def create_offer_agent_session(request: Request) -> dict:
    return _offer_agent_service(request).create_session()


@router.get("/offers/agent/sessions/{thread_id}")
def get_offer_agent_session(thread_id: str, request: Request) -> dict:
    try:
        return _offer_agent_service(request).get_session(thread_id)
    except OfferAgentConfigError as exc:
        raise HTTPException(
            status_code=503,
            detail={"error": "offer_agent_not_configured", "message": str(exc)},
        ) from exc


@router.post("/offers/agent/sessions/{thread_id}/messages")
def send_offer_agent_message(
    thread_id: str,
    payload: SendOfferAgentMessageRequest,
    request: Request,
) -> dict:
    service = _offer_agent_service(request)
    try:
        return service.send_message(
            thread_id,
            payload.message,
            auth_headers=_forwarded_auth_headers(request),
        )
    except OfferAgentStateError as exc:
        raise HTTPException(
            status_code=409,
            detail={"error": "invalid_agent_state", "message": str(exc)},
        ) from exc
    except OfferAgentConfigError as exc:
        raise HTTPException(
            status_code=503,
            detail={"error": "offer_agent_not_configured", "message": str(exc)},
        ) from exc
    except StaleApprovalError as exc:
        raise HTTPException(
            status_code=409,
            detail={"error": "stale_approval", "message": str(exc)},
        ) from exc


@router.post("/offers/agent/sessions/{thread_id}/approve")
def approve_offer_agent_draft(
    thread_id: str,
    payload: ApproveOfferAgentDraftRequest,
    request: Request,
) -> dict:
    service = _offer_agent_service(request)
    try:
        return service.approve(
            thread_id,
            payload.draft_version,
            auth_headers=_forwarded_auth_headers(request),
        )
    except StaleApprovalError as exc:
        raise HTTPException(
            status_code=409,
            detail={"error": "stale_approval", "message": str(exc)},
        ) from exc
    except OfferAgentStateError as exc:
        raise HTTPException(
            status_code=409,
            detail={"error": "invalid_agent_state", "message": str(exc)},
        ) from exc
    except OfferAgentConfigError as exc:
        raise HTTPException(
            status_code=503,
            detail={"error": "offer_agent_not_configured", "message": str(exc)},
        ) from exc


@router.get("/offers")
def list_offers(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    offer_status: OfferStatus | None = Query(default=None, alias="status"),
    session: Session = Depends(get_session),
) -> dict:
    offers, total = list_offer_records(
        session, limit=limit, offset=offset, status=offer_status
    )
    return {
        "items": [offer_summary(offer) for offer in offers],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@router.get("/offers/{offer_id}")
def get_offer(
    offer_id: uuid.UUID,
    session: Session = Depends(get_session),
) -> dict:
    offer = get_offer_record(session, offer_id)
    if offer is None:
        raise HTTPException(status_code=404, detail="Offer not found")
    return offer_detail(offer)


@router.patch("/offers/{offer_id}")
def update_offer(
    offer_id: uuid.UUID,
    payload: UpdateOfferRequest,
    settings: Settings = Depends(get_settings),
    session: Session = Depends(get_session),
) -> dict:
    offer = get_offer_record(session, offer_id)
    if offer is None:
        raise HTTPException(status_code=404, detail="Offer not found")
    fields = (
        payload.fields.model_dump(exclude_unset=True)
        if payload.fields is not None
        else None
    )
    try:
        outcome = update_offer_record(
            session,
            offer,
            fields=fields,
            status=payload.status,
            embed=settings.embed_after_parse,
        )
    except OfferValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail={"error": "invalid_offer", "message": str(exc)},
        ) from exc
    except DuplicateOfferError as exc:
        detail: dict[str, str] = {"error": "duplicate_offer"}
        if exc.offer_id is not None:
            detail["offer_id"] = str(exc.offer_id)
        raise HTTPException(status_code=409, detail=detail) from exc
    return offer_detail(outcome.offer)


@router.delete("/offers/{offer_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_offer(
    offer_id: uuid.UUID,
    session: Session = Depends(get_session),
) -> Response:
    offer = get_offer_record(session, offer_id)
    if offer is None:
        raise HTTPException(status_code=404, detail="Offer not found")
    delete_offer_record(session, offer)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/offers/{offer_id}/matches")
def get_offer_matches(
    offer_id: uuid.UUID,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    min_score: float | None = Query(default=None, ge=0, le=100),
    session: Session = Depends(get_session),
) -> dict:
    offer = get_offer_record(session, offer_id)
    if offer is None:
        raise HTTPException(status_code=404, detail="Offer not found")
    if offer.status != "published":
        raise HTTPException(
            status_code=409,
            detail="Offer is a draft; publish it before matching",
        )
    return match_offer_candidates(
        session, offer, limit=limit, offset=offset, min_score=min_score
    )


@router.get("/candidates/search")
def candidates_search(
    city: str | None = Query(default=None),
    skills: list[str] | None = Query(default=None),
    skills_mode: Literal["any", "all"] = Query(default="any"),
    languages: list[str] | None = Query(default=None),
    q: str | None = Query(default=None, max_length=500),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    session: Session = Depends(get_session),
) -> dict:
    if skills is not None and len(skills) > 50:
        raise HTTPException(status_code=400, detail="Too many skills")
    if languages is not None and len(languages) > 50:
        raise HTTPException(status_code=400, detail="Too many languages")
    return search_candidates(
        session,
        city=city,
        skills=skills,
        skills_mode=skills_mode.lower(),
        languages=languages,
        query=q,
        page=page,
        page_size=page_size,
    )


@router.get("/profiles")
def list_profiles(
    country: str | None = Query(default=None),
    city: str | None = Query(default=None),
    min_exp_months: int | None = Query(default=None, ge=0),
    kind: ExperienceKind | None = Query(default=None),
    skills: list[str] | None = Query(default=None),
    skills_mode: Literal["any", "all"] = Query(default="any"),
    degree_level: DegreeLevel | None = Query(default=None),
    language: str | None = Query(default=None),
    min_cefr: CefrLevel | None = Query(default=None),
    q: str | None = Query(default=None, max_length=500),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    session: Session = Depends(get_session),
) -> dict:
    if skills is not None and len(skills) > 50:
        raise HTTPException(status_code=400, detail="Too many skills")
    return search_profiles(
        session,
        country=country,
        city=city,
        min_exp_months=min_exp_months,
        kind=kind,
        skills=skills,
        skills_mode=skills_mode.lower(),
        degree_level=degree_level,
        language=language,
        min_cefr=min_cefr,
        query=q,
        page=page,
        page_size=page_size,
    )


@router.get("/profiles/{parse_id}/matches")
def get_profile_matches(
    parse_id: uuid.UUID,
    limit: int = Query(default=5, ge=1, le=20),
    offset: int = Query(default=0, ge=0),
    min_score: float | None = Query(default=None, ge=0, le=100),
    session: Session = Depends(get_session),
) -> dict:
    profile = get_profile(session, parse_id)
    if profile is None:
        raise HTTPException(status_code=404, detail="Profile not found")
    return match_profile_offers(
        session, profile, limit=limit, offset=offset, min_score=min_score
    )


@router.get("/meta/registries")
def registries() -> dict:
    """Small diagnostic endpoint; no document data is returned."""
    from app.contracts.registry import available_extractors, available_repositories

    return {
        "extractors": available_extractors(),
        "parsers": available_parsers(),
        "repositories": available_repositories(),
        "document_statuses": list(DOCUMENT_STATUSES),
    }
