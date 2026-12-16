"""Small operator CLI.

    python -m app.cli ingest PATH...
    python -m app.cli reextract DOCUMENT_ID
    python -m app.cli backfill-derived
    python -m app.cli embed [--parse-id ID] [--offers] [--offer-id ID] [--force]
    python -m app.cli purge [--days N] [--yes]
    python -m app.cli worker
    python -m app.cli mail-fetch [--dry-run|--loop|--status] [--backfill]
"""

from __future__ import annotations

import argparse
import logging
import sys
import uuid
from datetime import timedelta
from pathlib import Path

from sqlalchemy import select

from app.config import Settings, get_settings
from app.db import build_engine, build_session_factory
from app.models import Document, Parse, utcnow
from app.services.deletion import hard_delete_document
from app.services.embeddings import (
    EMBEDDING_MODEL,
    EmbeddingError,
    embed_chunks,
    embed_offer_chunks,
)
from app.services.files import FileStore
from app.services.normalize import normalize_parse
from app.services.pipeline import DocumentPipeline
from app.worker import bind_repository

logger = logging.getLogger(__name__)


def _session_factory():
    settings = get_settings()
    return settings, build_session_factory(build_engine(settings.database_url))


def cmd_ingest(paths: list[str]) -> int:
    settings, factory = _session_factory()
    files: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            files.extend(sorted(p for p in path.iterdir() if p.is_file()))
        else:
            files.append(path)

    failures = 0
    for path in files:
        with factory() as session:
            repository = bind_repository(settings, session)
            pipeline = DocumentPipeline(
                settings=settings, session=session, repository=repository
            )
            try:
                outcome = pipeline.process_file(path)
                print(
                    f"{outcome.document.id}\t{outcome.document.status}\t"
                    f"duplicate={str(outcome.skipped_duplicate).lower()}"
                )
            except Exception as exc:
                failures += 1
                logger.error(
                    "ingest_failed class=%s", type(exc).__name__
                )
    return 1 if failures else 0


def cmd_reextract(
    document_id: uuid.UUID,
    *,
    settings: Settings | None = None,
    factory=None,
) -> int:
    if settings is None or factory is None:
        settings, factory = _session_factory()

    with factory() as session:
        repository = bind_repository(settings, session)
        document = repository.get_document(document_id)
        if document is None:
            print(f"Document {document_id} not found.")
            return 1

        pipeline = DocumentPipeline(
            settings=settings, session=session, repository=repository
        )
        outcome = pipeline.reextract(document)
        document = outcome.document
        location = document.source_path or "no source path recorded"

        if outcome.error == "source_file_missing":
            print(
                f"Document {document_id} cannot be re-extracted: "
                f"source file is no longer on disk ({location})."
            )
            return 1
        if outcome.error == "source_file_unreadable":
            print(
                f"Document {document_id} cannot be re-extracted: "
                f"source file could not be read ({location})."
            )
            return 1
        if outcome.extraction is None:
            print(
                f"Document {document_id} re-extraction failed: "
                f"{outcome.error}."
            )
            return 1

        extraction = outcome.extraction
        parse_id = str(outcome.parse.id) if outcome.parse is not None else "none"
        warnings = ",".join(extraction.warnings) or "-"
        print(
            f"{document_id}\t{document.status}\t"
            f"extraction={extraction.id}\tparse={parse_id}\t"
            f"method={extraction.method}\tchars={extraction.char_count}\t"
            f"warnings={warnings}"
        )
        if outcome.error:
            print(
                f"Parse failed with {outcome.error}; "
                "the new extraction and all old rows were kept."
            )
            return 1
        return 0


def cmd_backfill_derived(
    *,
    settings: Settings | None = None,
    factory=None,
) -> int:
    """Rebuild the derived tables of every current parse. Idempotent."""
    if settings is None or factory is None:
        settings, factory = _session_factory()

    with factory() as session:
        rows = session.execute(
            select(Parse.id, Parse.document_id, Parse.cv)
            .join(Document, Document.id == Parse.document_id)
            .where(Parse.is_current.is_(True), Document.deleted_at.is_(None))
        ).all()

    normalized = 0
    failed = 0
    for parse_id, document_id, cv in rows:
        with factory() as session:
            try:
                normalize_parse(
                    session,
                    parse_id=parse_id,
                    document_id=document_id,
                    cv=cv or {},
                    settings=settings,
                )
                session.commit()
                normalized += 1
            except Exception:
                session.rollback()
                failed += 1
                logger.error(
                    "backfill_failed parse_id=%s class=%s",
                    parse_id,
                    "normalize",
                )
    print(f"normalized={normalized}\tfailed={failed}")
    return 1 if failed else 0


def cmd_embed(
    *,
    parse_id: uuid.UUID | None = None,
    offer_id: uuid.UUID | None = None,
    offers: bool = False,
    force: bool = False,
    limit: int | None = None,
    factory=None,
    encoder=None,
) -> int:
    """Fill ``chunks.embedding`` and ``offer_chunks.embedding`` with bge-m3.

    ``--offers`` embeds offer requirement units only, ``--parse-id`` one
    candidate's chunks only; with neither flag both sides are filled, which is
    what matching-2.0 needs before it can score anything. Embeddings are left
    NULL by ingestion: this is the only thing that fills them.
    """
    if factory is None:
        factory = _session_factory()[1]

    embed_profiles = not offers
    embed_offers = offers or offer_id is not None or parse_id is None

    with factory() as session:
        try:
            if embed_profiles:
                stats = embed_chunks(
                    session,
                    parse_id=parse_id,
                    force=force,
                    limit=limit,
                    encoder=encoder,
                )
                print(
                    f"profiles selected={stats.selected}\tembedded={stats.embedded}\t"
                    f"skipped={stats.skipped}"
                )
            if embed_offers:
                offer_stats = embed_offer_chunks(
                    session,
                    offer_id=offer_id,
                    force=force,
                    limit=limit,
                    encoder=encoder,
                )
                print(
                    f"offers selected={offer_stats.selected}\t"
                    f"embedded={offer_stats.embedded}\tskipped={offer_stats.skipped}"
                )
        except EmbeddingError as exc:
            session.rollback()
            print(f"Embedding unavailable: {exc}")
            return 1
        session.commit()
    print(f"model={EMBEDDING_MODEL}")
    return 0


def cmd_mail_fetch(
    *,
    settings: Settings | None = None,
    connection_factory=None,
    dry_run: bool = False,
    loop: bool = False,
    backfill: bool = False,
    backfill_days: int | None = None,
    status_only: bool = False,
) -> int:
    """Fetch CV attachments from the configured IMAP folder into the inbox.

    ``--dry-run`` logs in and lists what would be ingested without writing
    files, marking mail or touching state. ``--status`` prints the local
    counters (written/skipped/failed, reasons, pipeline ``failed/`` mail
    files) without connecting.
    """
    from app.services.mail_inbox import MailFetcher

    if settings is None:
        settings = get_settings()
    fetcher = MailFetcher(settings, connection_factory=connection_factory)

    if status_only:
        status = fetcher.get_status()
        totals = status["totals"]
        reasons = ",".join(
            f"{code}={count}" for code, count in sorted(status["by_reason"].items())
        )
        print(
            f"folder={status['folder']}\tmail_enabled={str(status['mail_enabled']).lower()}\t"
            f"written={totals['written']}\tskipped={totals['skipped']}\t"
            f"failed={totals['failed']}\tpipeline_failed_mail={status['pipeline_failed_mail_files']}\t"
            f"last_fetch_at={status['last_fetch_at'] or '-'}\t"
            f"last_error={status['last_error'] or '-'}\treasons={reasons or '-'}"
        )
        return 0

    if loop:
        try:
            fetcher.run_forever()
        except KeyboardInterrupt:
            pass
        return 0

    report = fetcher.fetch_once(
        dry_run=dry_run, backfill=backfill, backfill_days=backfill_days
    )
    if report.disabled:
        print(
            "Mail fetch is disabled (MAIL_ENABLED=false). "
            "Set MAIL_ENABLED=true in .env, or use --dry-run to test login."
        )
        return 2
    print(report.summary())
    for path in report.written_files:
        print(f"written\t{path.name}")
    return 1 if report.failed and report.errors and report.failed == sum(
        count for code, count in report.errors.items()
        if code in {"connect_failed", "login_failed", "select_failed", "search_failed", "uidvalidity_failed", "config_missing_host", "config_missing_username", "config_missing_password"}
    ) and report.written == 0 and report.messages_seen == 0 else 0


def cmd_purge(days: int | None, confirmed: bool) -> int:
    settings, factory = _session_factory()
    retention = days if days is not None else settings.retention_days
    if retention <= 0:
        print("Retention purge is disabled (RETENTION_DAYS=0). Nothing deleted.")
        return 2
    if not confirmed:
        print(
            f"This will permanently delete documents older than {retention} days, "
            "their files, text, parses, chunks and profiles. Re-run with --yes."
        )
        return 2

    cutoff = utcnow() - timedelta(days=retention)
    deleted = 0
    with factory() as session:
        repository = bind_repository(settings, session)
        files = FileStore(settings)
        rows = session.scalars(
            select(Document).where(
                Document.received_at < cutoff, Document.deleted_at.is_(None)
            )
        ).all()
        for document in list(rows):
            hard_delete_document(
                session=session,
                repository=repository,
                files=files,
                document=document,
            )
            deleted += 1
    print(f"Purged {deleted} document(s) older than {retention} days.")
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(prog="app.cli")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="ingest files or folders once")
    ingest.add_argument("paths", nargs="+")

    reextract = sub.add_parser(
        "reextract",
        help="re-extract a stored document with the configured extractor",
    )
    reextract.add_argument("document_id", type=uuid.UUID)

    purge = sub.add_parser("purge", help="delete documents older than retention")
    purge.add_argument("--days", type=int, default=None)
    purge.add_argument("--yes", action="store_true")

    sub.add_parser(
        "backfill-derived",
        help="rebuild derived profile tables from current parses",
    )

    embed = sub.add_parser(
        "embed",
        help="compute bge-m3 chunk embeddings (separate job; needs transformers+torch)",
    )
    embed.add_argument("--parse-id", type=uuid.UUID, default=None)
    embed.add_argument(
        "--offers",
        action="store_true",
        help="embed offer requirement units instead of candidate chunks",
    )
    embed.add_argument("--offer-id", type=uuid.UUID, default=None)
    embed.add_argument(
        "--force",
        action="store_true",
        help="re-embed rows already on the current model",
    )
    embed.add_argument("--limit", type=int, default=None)

    sub.add_parser("worker", help="run the inbox poller")

    mail = sub.add_parser(
        "mail-fetch",
        help="fetch CV attachments from IMAP into the inbox (--dry-run first)",
    )
    mail.add_argument("--once", action="store_true", help="one poll (default)")
    mail.add_argument("--loop", action="store_true", help="poll forever")
    mail.add_argument(
        "--dry-run",
        action="store_true",
        help="login and report what would be ingested; write nothing",
    )
    mail.add_argument(
        "--status",
        action="store_true",
        help="print written/skipped/failed counters; do not connect",
    )
    mail.add_argument(
        "--backfill",
        action="store_true",
        help="ingest existing folder history instead of seeding a baseline",
    )
    mail.add_argument(
        "--backfill-days",
        type=int,
        default=None,
        help="with --backfill: only mail newer than N days (IMAP SINCE)",
    )

    args = parser.parse_args(argv)
    if args.command == "ingest":
        return cmd_ingest(args.paths)
    if args.command == "reextract":
        return cmd_reextract(args.document_id)
    if args.command == "backfill-derived":
        return cmd_backfill_derived()
    if args.command == "embed":
        return cmd_embed(
            parse_id=args.parse_id,
            offer_id=args.offer_id,
            offers=args.offers,
            force=args.force,
            limit=args.limit,
        )
    if args.command == "purge":
        return cmd_purge(args.days, args.yes)
    if args.command == "worker":
        from app.worker import main as worker_main

        worker_main()
        return 0
    if args.command == "mail-fetch":
        return cmd_mail_fetch(
            dry_run=args.dry_run,
            loop=args.loop,
            backfill=args.backfill or args.backfill_days is not None,
            backfill_days=args.backfill_days,
            status_only=args.status,
        )
    return 2


if __name__ == "__main__":
    sys.exit(main())
