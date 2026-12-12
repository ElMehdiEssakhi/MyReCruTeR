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
from app.services.files import FileStore
from app.services.pipeline import DocumentPipeline, PipelineError
from app.services.search import search_candidates
from app.services.serialization import (
    document_detail,
    document_summary,
)

logger = logging.getLogger(__name__)

router = APIRouter(dependencies=[Security(require_route_auth)])

DocumentStatus = Literal["new", "text_extracted", "parsed", "needs_review", "failed"]


def _detail(
    session: Session, repository: Repository, document
) -> dict:
    extraction = repository.get_latest_extraction(document.id)
    parse = repository.get_current_parse(document.id)
    return document_detail(document, extraction, parse)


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


@router.post("/documents/{document_id}/reparse")
def reparse_document(
    document_id: uuid.UUID,
    parser: str | None = Query(default=None),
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
        pipeline.reparse(document, parser=parser_impl)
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
    return _detail(session, repository, document)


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
