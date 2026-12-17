"""Single-worker inbox poller.

A file is processed only after its size has been stable for ``STABLE_POLLS``
polls (default 2). Each document gets its own session and error boundary.
"""

from __future__ import annotations

import logging
import signal
import threading
import time
from pathlib import Path

from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings, get_settings
from app.contracts.registry import build_repository
from app.db import build_engine, build_session_factory
from app.services.files import FileStore, is_visible_file
from app.services.pipeline import DocumentPipeline

logger = logging.getLogger(__name__)


def bind_repository(settings: Settings, session: Session):
    repository = build_repository(settings.repository)
    binder = getattr(repository, "bind", None)
    if binder is not None:
        binder(session)
    else:
        setattr(repository, "session", session)
    return repository


class InboxWorker:
    def __init__(
        self,
        *,
        settings: Settings,
        session_factory: sessionmaker,
    ) -> None:
        self.settings = settings
        self.session_factory = session_factory
        self.files = FileStore(settings)
        self._stability: dict[Path, tuple[int, int]] = {}

    def scan_once(self) -> int:
        processed = 0
        seen: set[Path] = set()
        for path in sorted(self.settings.inbox_dir.iterdir()):
            if not is_visible_file(path):
                continue
            seen.add(path)
            try:
                size = path.stat().st_size
            except OSError:
                continue

            previous = self._stability.get(path)
            if previous is None or previous[0] != size:
                self._stability[path] = (size, 1)
                continue
            count = previous[1] + 1
            self._stability[path] = (size, count)
            if count < self.settings.stable_polls:
                continue

            self._stability.pop(path, None)
            self._process(path)
            processed += 1

        # Forget files that disappeared while waiting for stability.
        for path in list(self._stability):
            if path not in seen:
                self._stability.pop(path, None)
        return processed

    def _process(self, path: Path) -> None:
        with self.session_factory() as session:
            repository = bind_repository(self.settings, session)
            pipeline = DocumentPipeline(
                settings=self.settings,
                session=session,
                repository=repository,
            )
            try:
                outcome = pipeline.process_file(path)
                logger.info(
                    "file_processed doc_id=%s status=%s duplicate=%s",
                    outcome.document.id,
                    outcome.document.status,
                    outcome.skipped_duplicate,
                )
            except Exception as exc:
                # File-level failure: no silent skip. The document, if it was
                # created, has already been marked failed by the pipeline.
                logger.error("file_processing_error class=%s", type(exc).__name__)
                try:
                    if path.exists():
                        self.files.move_failed(path, "unreadable")
                except Exception:
                    logger.error("failed_to_move_unreadable_file")

    def run_forever(self, stop_event: threading.Event | None = None) -> None:
        stop_event = stop_event or threading.Event()
        self.settings.ensure_directories()
        logger.info(
            "worker_started poll_seconds=%s stable_polls=%s",
            self.settings.poll_interval_seconds,
            self.settings.stable_polls,
        )
        while not stop_event.is_set():
            started = time.monotonic()
            try:
                count = self.scan_once()
                if count:
                    logger.info("worker_scan documents=%d", count)
            except Exception:
                logger.error("worker_scan_failed class=scan")
            elapsed = time.monotonic() - started
            stop_event.wait(max(0.1, self.settings.poll_interval_seconds - elapsed))
        logger.info("worker_stopped")


def start_mail_poller(
    settings: Settings,
    stop_event: threading.Event,
    *,
    fetcher_factory=None,
) -> threading.Thread | None:
    """Run the IMAP mail poller next to the inbox loop, when enabled.

    ``python -m app.cli worker`` is then the single long-running process:
    dropping files in ``inbox/`` and sending CV mail to the labelled
    mailbox both flow into the pipeline with no extra commands. The mail
    poller runs in its own thread with its own error boundary and backoff,
    so a hung mail server cannot stall folder ingestion. Returns ``None``
    (and never connects) when ``mail_enabled`` is false.
    """
    if not settings.mail_enabled:
        return None
    if fetcher_factory is None:
        from app.services.mail_inbox import MailFetcher

        fetcher_factory = MailFetcher
    fetcher = fetcher_factory(settings)
    thread = threading.Thread(
        target=fetcher.run_forever,
        args=(stop_event,),
        name="mail-poller",
        daemon=True,
    )
    thread.start()
    logger.info(
        "mail_poller_started folder=%s poll_seconds=%s",
        settings.mail_folder,
        settings.mail_poll_seconds,
    )
    return thread


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    settings = get_settings()
    factory = build_session_factory(build_engine(settings.database_url))
    worker = InboxWorker(settings=settings, session_factory=factory)
    stop = threading.Event()

    def _stop(_signum, _frame):
        stop.set()

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    mail_thread = start_mail_poller(settings, stop)
    try:
        worker.run_forever(stop)
    finally:
        stop.set()
        if mail_thread is not None:
            mail_thread.join(timeout=10)


if __name__ == "__main__":
    main()

