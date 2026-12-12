"""Document pipeline: extraction -> parse -> persistence.

One document is isolated: errors become a status and an error code; they never
stop a worker loop.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import Settings
from app.contracts.parser import CVParser
from app.contracts.registry import build_parser
from app.contracts.repository import Repository
from app.contracts.text import TextExtractor
from app.extractors.errors import ExtractionError
from app.models import Document, Parse, TextExtraction
from app.schemas.cv import SCHEMA_VERSION, CV, coerce_cv
from app.schemas.meta import Meta, coerce_meta
from app.services.files import FileStore, sha256_bytes

logger = logging.getLogger(__name__)


@dataclass
class IngestOutcome:
    document: Document
    skipped_duplicate: bool
    current_parse: Parse | None = None


class PipelineError(RuntimeError):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def normalise_extraction(result: Any) -> tuple[str, str, list[str]]:
    if not isinstance(result, dict):
        raise PipelineError("INVALID_EXTRACTOR_RESULT")
    text = result.get("text")
    if text is None:
        text = ""
    elif not isinstance(text, str):
        text = str(text)
    method = result.get("method")
    method = method if isinstance(method, str) else "unknown"
    raw_warnings = result.get("warnings")
    if raw_warnings is None:
        warnings: list[str] = []
    elif isinstance(raw_warnings, str):
        warnings = [raw_warnings]
    elif isinstance(raw_warnings, (list, tuple, set)):
        warnings = [str(item) for item in raw_warnings]
    else:
        warnings = [f"invalid_warnings:{type(raw_warnings).__name__}"]
    return text, method, warnings


def normalise_parse(
    parser: CVParser, result: Any
) -> tuple[CV, Meta, list[str]]:
    coercion_warnings: list[str] = []
    if not isinstance(result, dict):
        coercion_warnings.append(
            f"parser_result: expected object, got {type(result).__name__}"
        )
        cv = CV()
        meta = Meta()
    else:
        cv = coerce_cv(result.get("cv"), coercion_warnings)
        meta = coerce_meta(result.get("meta"), coercion_warnings)

    # Registry identity always wins; this is what gets stored.
    meta.parser_name = parser.name
    meta.parser_version = parser.version
    if coercion_warnings:
        meta.warnings.extend(
            warning for warning in coercion_warnings if warning not in meta.warnings
        )
        if "cv" not in meta.needs_review:
            meta.needs_review.append("cv")
    return cv, meta, coercion_warnings


class DocumentPipeline:
    def __init__(
        self,
        *,
        settings: Settings,
        session: Session,
        repository: Repository,
        extractor: TextExtractor | None = None,
        parser: CVParser | None = None,
    ) -> None:
        self.settings = settings
        self.session = session
        self.repository = repository
        self.extractor = extractor or _build_extractor(settings.extractor)
        self.parser = parser or build_parser(settings.parser)
        self.files = FileStore(settings)

    # -- ingestion ---------------------------------------------------------

    def process_file(
        self, path: Path, *, original_filename: str | None = None
    ) -> IngestOutcome:
        data = path.read_bytes()
        sha256 = sha256_bytes(data)
        outcome = self.process_bytes(
            data,
            filename=original_filename or path.name,
            source_path=str(path),
            sha256=sha256,
        )

        failed = (
            outcome.document.status == "failed" and not outcome.skipped_duplicate
        )
        destination = (
            self.files.settings.failed_dir
            if failed
            else self.files.settings.processed_dir
        )
        if path.exists():
            moved = self.files.move(path, destination, sha256)
            # A duplicate belongs to the row that already existed; do not
            # repoint that row at the new copy.
            if not outcome.skipped_duplicate:
                self.repository.set_source_path(outcome.document, str(moved))
                self.session.commit()
        return outcome

    def process_upload(self, data: bytes, filename: str) -> IngestOutcome:
        path = self.files.write_upload(data, filename)
        return self.process_file(path, original_filename=filename)

    def process_bytes(
        self,
        data: bytes,
        *,
        filename: str,
        source_path: str,
        sha256: str | None = None,
    ) -> IngestOutcome:
        sha256 = sha256 or sha256_bytes(data)

        existing = self.repository.get_document_by_sha256(sha256)
        if existing is not None:
            logger.info("duplicate_skipped sha=%s doc_id=%s", sha256[:12], existing.id)
            return IngestOutcome(existing, skipped_duplicate=True)

        try:
            document = self.repository.create_document(
                sha256=sha256,
                original_filename=filename,
                source_path=source_path,
            )
            self.session.commit()
        except IntegrityError:
            self.session.rollback()
            existing = self.repository.get_document_by_sha256(sha256)
            if existing is None:
                raise
            logger.info("duplicate_race_skipped sha=%s doc_id=%s", sha256[:12], existing.id)
            return IngestOutcome(existing, skipped_duplicate=True)

        return self._extract_and_parse(document, data)

    def _extract_and_parse(self, document: Document, data: bytes) -> IngestOutcome:
        started = time.monotonic()

        try:
            raw = self.extractor.extract(data)
            text, method, warnings = normalise_extraction(raw)
            extraction = self.repository.add_extraction(
                document_id=document.id,
                extractor_name=self.extractor.name,
                extractor_version=self.extractor.version,
                text=text,
                method=method,
                warnings=warnings,
            )
            self.repository.set_status(document, "text_extracted")
            self.session.commit()
        except ExtractionError as exc:
            self.session.rollback()
            document = self.repository.get_document(document.id) or document
            self.repository.set_status(
                document, "failed", error_code=exc.code, error_detail="ExtractionError"
            )
            self.session.commit()
            logger.warning(
                "extraction_failed doc_id=%s code=%s", document.id, exc.code
            )
            return IngestOutcome(document, skipped_duplicate=False)
        except Exception as exc:
            self.session.rollback()
            document = self.repository.get_document(document.id) or document
            self.repository.set_status(
                document,
                "failed",
                error_code="EXTRACTION_FAILED",
                error_detail=type(exc).__name__,
            )
            self.session.commit()
            logger.error("extraction_error doc_id=%s class=%s", document.id, type(exc).__name__)
            return IngestOutcome(document, skipped_duplicate=False)

        short = (
            "empty_or_short_text" in warnings
            or len(text) < self.settings.min_text_chars
        )
        if short:
            try:
                self.repository.set_status(document, "needs_review")
                self.session.commit()
            except Exception:
                self.session.rollback()
                raise
            logger.info(
                "empty_or_short_text doc_id=%s chars=%d duration_ms=%d",
                document.id,
                len(text),
                int((time.monotonic() - started) * 1000),
            )
            return IngestOutcome(document, skipped_duplicate=False)

        try:
            parse = self._store_parse(document, extraction, self.parser, text)
            logger.info(
                "document_parsed doc_id=%s parser=%s chars=%d review_items=%d "
                "duration_ms=%d",
                document.id,
                self.parser.name,
                len(text),
                len(parse.meta.get("needs_review", [])),
                int((time.monotonic() - started) * 1000),
            )
            return IngestOutcome(
                document, skipped_duplicate=False, current_parse=parse
            )
        except Exception as exc:
            self.session.rollback()
            document = self.repository.get_document(document.id) or document
            self.repository.set_status(
                document,
                "failed",
                error_code="PARSE_FAILED",
                error_detail=type(exc).__name__,
            )
            self.session.commit()
            logger.error("parse_failed doc_id=%s parser=%s class=%s", document.id, self.parser.name, type(exc).__name__)
            return IngestOutcome(document, skipped_duplicate=False)

    def _store_parse(
        self,
        document: Document,
        extraction: TextExtraction,
        parser: CVParser,
        text: str,
    ) -> Parse:
        raw = parser.parse(text)
        cv, meta, _ = normalise_parse(parser, raw)
        parse = self.repository.add_parse(
            document_id=document.id,
            extraction_id=extraction.id,
            parser_name=parser.name,
            parser_version=parser.version,
            schema_version=SCHEMA_VERSION,
            cv=cv.to_dict(),
            meta=meta.model_dump(mode="json"),
        )
        status = "needs_review" if meta.needs_review else "parsed"
        self.repository.set_status(document, status)
        self.session.commit()
        return parse

    # -- reparse -----------------------------------------------------------

    def reparse(
        self, document: Document, parser: CVParser | None = None
    ) -> Parse:
        parser = parser or self.parser
        extraction = self.repository.get_latest_extraction(document.id)
        if extraction is None:
            raise PipelineError("NO_TEXT_EXTRACTION")

        try:
            parse = self._store_parse(document, extraction, parser, extraction.text)
            logger.info(
                "document_reparsed doc_id=%s parser=%s version=%s",
                document.id,
                parser.name,
                parser.version,
            )
            return parse
        except Exception as exc:
            self.session.rollback()
            document = self.repository.get_document(document.id) or document
            self.repository.set_status(
                document,
                "failed",
                error_code="PARSE_FAILED",
                error_detail=type(exc).__name__,
            )
            self.session.commit()
            logger.error("reparse_failed doc_id=%s parser=%s class=%s", document.id, parser.name, type(exc).__name__)
            raise PipelineError("PARSE_FAILED") from exc


def _build_extractor(name: str) -> TextExtractor:
    from app.contracts.registry import build_extractor

    return build_extractor(name)

