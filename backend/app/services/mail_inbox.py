"""Email inbox ingestion: IMAP label -> ``data/inbox`` -> existing worker.

The recruiter mailbox is the front door, not a new parser. This module polls
one IMAP folder (a Gmail label such as ``CV`` fed by a filter), downloads CV
attachments and writes them into the configured ``inbox_dir`` with an atomic
rename. The existing :class:`~app.worker.InboxWorker` then extracts, parses
and profiles them exactly like folder drops and UI uploads.

Selection is by UID state, never by the ``\\Seen`` flag: the fetcher asks for
every UID in the folder and skips UIDs already recorded in
``mail_state_dir/state.json`` (keyed by folder + UIDVALIDITY). A CV email a
human already opened in Gmail is therefore still ingested, and ``\\Seen`` is
set only as a courtesy after a successful write. The first run against a
folder seeds a baseline (records the current UIDs, fetches nothing) unless
``--backfill`` is requested, so enabling the fetcher never pulls years of
history into the pipeline.

Attachments are untrusted input. PDFs are accepted by ``%PDF-`` magic (not
by filename) under the same ``max_upload_bytes`` cap as uploads. Everything
else is skipped with a reason: DOCX/ZIP/HEIC/unknown types, oversize files,
inline parts, and images while ``mail_allow_images`` is off. Images are off
by default because in a recruiting mailbox they are far more likely to be
ID scans, diplomas or logos than CVs; when enabled they are EXIF-rotated,
pixel/size capped, converted to a byte-deterministic one-page PDF and gated
on looking like a CV before anything is written.

Skipped/failed outcomes are counted in ``status.json`` and (for skips) in
``skipped.jsonl`` inside ``mail_state_dir``. That folder is local runtime
data (gitignored via ``data/``) and holds sender/subject personal data; the
audit log is pruned after ``mail_audit_retention_days``. Logs carry UIDs,
counts and reason codes only — never bodies, passwords or raw server text.
"""

from __future__ import annotations

import email
import email.policy
import hashlib
import imaplib
import io
import json
import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Callable

from app.config import Settings
from app.services.files import sanitize_filename

logger = logging.getLogger(__name__)

# Fixed PDF metadata: Pillow otherwise embeds the current CreationDate, so
# converting the same image twice yields different bytes (and hashes) and
# the pipeline SHA-256 dedupe misses the re-download.
_FIXED_PDF_DATE = "D:20000101000000Z"
_MAX_STATE_UIDS = 10_000
_IMAGE_MAGICS: tuple[tuple[bytes, int], ...] = (
    (b"\x89PNG\r\n\x1a\n", 0),
    (b"\xff\xd8\xff", 0),
    (b"GIF87a", 0),
    (b"GIF89a", 0),
    (b"BM", 0),
    (b"II*\x00", 0),
    (b"MM\x00*", 0),
    (b"RIFF", 8),  # WEBP: also check the WEBP tag at offset 8.
)


class MailFetchError(RuntimeError):
    """Sanitized fetch failure; ``code`` is safe to log and persist."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass
class FetchReport:
    folder: str = ""
    uidvalidity: str = ""
    dry_run: bool = False
    disabled: bool = False
    seeded: bool = False
    messages_seen: int = 0
    written: int = 0
    skipped: int = 0
    failed: int = 0
    errors: dict[str, int] = field(default_factory=dict)
    written_files: list[Path] = field(default_factory=list)

    def count_error(self, code: str) -> None:
        self.errors[code] = self.errors.get(code, 0) + 1

    def summary(self) -> str:
        reasons = ",".join(
            f"{code}={count}" for code, count in sorted(self.errors.items())
        )
        return (
            f"folder={self.folder} uidvalidity={self.uidvalidity or '-'} "
            f"messages={self.messages_seen} written={self.written} "
            f"skipped={self.skipped} failed={self.failed} "
            f"seeded={str(self.seeded).lower()} "
            f"dry_run={str(self.dry_run).lower()} reasons={reasons or '-'}"
        )


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _is_pdf(data: bytes) -> bool:
    return data[:5] == b"%PDF-"


def _image_kind(data: bytes) -> str | None:
    for magic, offset in _IMAGE_MAGICS:
        if data[offset : offset + len(magic)] == magic:
            if offset == 8 and data[12:16] != b"WEBP":
                return None
            return magic[:4].decode("ascii", "ignore").lower()
    # HEIC/HEIF: ISO-BMFF ``ftyp`` brand. Pillow cannot open it without the
    # optional pillow-heif plugin, so it gets its own honest reason.
    if len(data) >= 12 and data[4:8] == b"ftyp" and data[8:12] in (
        b"heic",
        b"heix",
        b"heif",
        b"mif1",
        b"msf1",
    ):
        return "heic"
    return None


def _cv_looks_like_cv(parse_result: Any) -> bool:
    """Name plus (skills or experiences) — the converted-image gate."""
    cv = parse_result
    if isinstance(parse_result, dict):
        cv = parse_result.get("cv", parse_result)

    def _field(obj: Any, name: str) -> Any:
        if isinstance(obj, dict):
            return obj.get(name)
        return getattr(obj, name, None)

    identity = _field(cv, "identity")
    name = _field(identity, "full_name") if identity is not None else None
    if not isinstance(name, str) or not name.strip():
        return False
    return bool(_field(cv, "skills") or _field(cv, "experiences"))


class MailFetcher:
    """Poll one IMAP folder and drop accepted attachments into the inbox."""

    def __init__(
        self,
        settings: Settings,
        *,
        connection_factory: Callable[..., Any] | None = None,
        image_extractor: Any = None,
        image_parser: Any = None,
    ) -> None:
        self.settings = settings
        self._factory = connection_factory or imaplib.IMAP4_SSL
        self._image_extractor = image_extractor
        self._image_parser = image_parser

    # -- paths ---------------------------------------------------------

    @property
    def state_dir(self) -> Path:
        return self.settings.mail_state_dir

    @property
    def _state_path(self) -> Path:
        return self.state_dir / "state.json"

    @property
    def _status_path(self) -> Path:
        return self.state_dir / "status.json"

    @property
    def _audit_path(self) -> Path:
        return self.state_dir / "skipped.jsonl"

    def _ensure_state_dir(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.settings.inbox_dir.mkdir(parents=True, exist_ok=True)

    # -- persistent state ----------------------------------------------

    def _load_state(self) -> dict[str, Any]:
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"folders": {}}
        if not isinstance(raw, dict) or not isinstance(raw.get("folders"), dict):
            return {"folders": {}}
        return raw

    def _save_json(self, path: Path, payload: dict[str, Any]) -> None:
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.part")
        try:
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def _load_status(self) -> dict[str, Any]:
        try:
            raw = json.loads(self._status_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw = {}
        if not isinstance(raw, dict):
            raw = {}
        totals = raw.get("totals") if isinstance(raw.get("totals"), dict) else {}
        by_reason = (
            raw.get("by_reason") if isinstance(raw.get("by_reason"), dict) else {}
        )
        return {
            "last_fetch_at": raw.get("last_fetch_at"),
            "last_error": raw.get("last_error"),
            "totals": {
                "written": int(totals.get("written", 0)),
                "skipped": int(totals.get("skipped", 0)),
                "failed": int(totals.get("failed", 0)),
            },
            "by_reason": {
                str(key): int(value) for key, value in by_reason.items()
            },
        }

    def _save_status(
        self, report: FetchReport, *, last_error: str | None
    ) -> dict[str, Any]:
        status = self._load_status()
        for key in ("written", "skipped", "failed"):
            status["totals"][key] += int(getattr(report, key))
        for code, count in report.errors.items():
            status["by_reason"][code] = status["by_reason"].get(code, 0) + count
        status["last_fetch_at"] = _utc_now().isoformat()
        status["last_error"] = last_error
        self._save_json(self._status_path, status)
        return status

    def _folder_entry(self, state: dict[str, Any], uidvalidity: str) -> dict[str, Any] | None:
        entry = state.get("folders", {}).get(self.settings.mail_folder)
        if not isinstance(entry, dict):
            return None
        if str(entry.get("uidvalidity", "")) != uidvalidity:
            return None
        return entry

    def _record_uids(
        self,
        state: dict[str, Any],
        uidvalidity: str,
        uids: set[int],
        *,
        seeded: bool = False,
    ) -> None:
        folders = state.setdefault("folders", {})
        entry = folders.get(self.settings.mail_folder)
        if not isinstance(entry, dict) or str(entry.get("uidvalidity")) != uidvalidity:
            entry = {
                "uidvalidity": uidvalidity,
                "uids": [],
                "seeded_at": _utc_now().isoformat(),
            }
            folders[self.settings.mail_folder] = entry
        current = {int(uid) for uid in entry.get("uids", [])}
        current |= uids
        if len(current) > _MAX_STATE_UIDS:
            current = set(sorted(current)[-_MAX_STATE_UIDS:])
        entry["uids"] = sorted(current)
        if seeded:
            entry["seeded_at"] = _utc_now().isoformat()

    # -- audit -----------------------------------------------------------

    def _audit_skip(
        self,
        *,
        uid: int,
        sender: str,
        subject: str,
        filename: str,
        size: int,
        reason: str,
    ) -> None:
        row = {
            "ts": _utc_now().isoformat(),
            "folder": self.settings.mail_folder,
            "uid": uid,
            "sender": sender[:200],
            "subject": subject[:200],
            "filename": filename[:200],
            "size": size,
            "reason": reason,
        }
        try:
            with self._audit_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError:
            logger.error("mail_audit_write_failed")

    def _prune_audit(self) -> None:
        days = self.settings.mail_audit_retention_days
        if days <= 0 or not self._audit_path.exists():
            return
        cutoff = _utc_now() - timedelta(days=days)
        kept: list[str] = []
        try:
            lines = self._audit_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return
        for line in lines:
            try:
                row = json.loads(line)
                ts = datetime.fromisoformat(str(row.get("ts", "")).replace("Z", "+00:00"))
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=UTC)
            except (ValueError, TypeError):
                keep = True
            else:
                keep = ts >= cutoff
            if keep and line.strip():
                kept.append(line)
        temporary = self._audit_path.with_name(
            f".skipped.jsonl.{uuid.uuid4().hex}.part"
        )
        try:
            with temporary.open("w", encoding="utf-8") as handle:
                for line in kept:
                    handle.write(line + "\n")
            os.replace(temporary, self._audit_path)
        except OSError:
            pass
        finally:
            temporary.unlink(missing_ok=True)

    # -- status ------------------------------------------------------------

    def get_status(self) -> dict[str, Any]:
        status = self._load_status()
        failed_dir = self.settings.failed_dir
        pipeline_failed = 0
        if failed_dir.exists():
            pipeline_failed = sum(
                1
                for path in failed_dir.iterdir()
                if path.is_file()
                and path.name.startswith("mail-")
                and not path.name.startswith(".")
            )
        return {
            **status,
            "mail_enabled": self.settings.mail_enabled,
            "folder": self.settings.mail_folder,
            "pipeline_failed_mail_files": pipeline_failed,
        }

    # -- image conversion ----------------------------------------------------

    def _image_to_pdf(self, data: bytes) -> bytes | None:
        """Convert one image to a byte-deterministic one-page PDF.

        Returns ``None`` with the reason recorded by the caller via the
        raised :class:`MailFetchError` codes (``image_too_large`` on the
        pixel cap is checked by the caller before this runs).
        """
        from PIL import Image, ImageOps

        try:
            with Image.open(io.BytesIO(data)) as opened:
                opened.load()
                image = ImageOps.exif_transpose(opened)
                if image.mode not in ("RGB", "L"):
                    image = image.convert("RGB")
                buffer = io.BytesIO()
                image.save(
                    buffer,
                    "PDF",
                    resolution=150.0,
                    creationDate=_FIXED_PDF_DATE,
                    modDate=_FIXED_PDF_DATE,
                )
                return buffer.getvalue()
        except MailFetchError:
            raise
        except Exception as exc:
            raise MailFetchError("image_decode_failed") from exc

    def _image_looks_like_cv(self, pdf_bytes: bytes) -> bool:
        extractor = self._image_extractor
        parser = self._image_parser
        if extractor is None or parser is None:
            from app.contracts.registry import build_extractor, build_parser

            extractor = extractor or build_extractor(self.settings.extractor)
            parser = parser or build_parser(self.settings.parser)
        try:
            result = extractor.extract(pdf_bytes)
            text = result.get("text", "") if isinstance(result, dict) else ""
            if not isinstance(text, str) or not text.strip():
                return False
            return _cv_looks_like_cv(parser.parse(text))
        except Exception:
            return False

    # -- file writes ---------------------------------------------------------

    def _atomic_write(self, destination: Path, data: bytes) -> Path:
        self.settings.inbox_dir.mkdir(parents=True, exist_ok=True)
        temporary = self.settings.inbox_dir / f".mail-{uuid.uuid4().hex}.part"
        try:
            with temporary.open("wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
            return destination
        finally:
            temporary.unlink(missing_ok=True)

    def _destination(self, uid: int, filename: str, *, pdf: bool) -> Path:
        safe = sanitize_filename(filename)
        stem = safe.rsplit(".", 1)[0] if "." in safe else safe
        name = f"mail-{uid}-{stem}.pdf" if pdf else f"mail-{uid}-{safe}"
        candidate = self.settings.inbox_dir / name
        counter = 2
        while candidate.exists():
            suffix = ".pdf" if pdf else ""
            base = name[: -len(suffix)] if suffix else name
            candidate = self.settings.inbox_dir / f"{base}-{counter}{suffix}"
            counter += 1
        return candidate

    # -- IMAP helpers ----------------------------------------------------------

    def _password_value(self) -> str:
        password = self.settings.mail_password
        getter = getattr(password, "get_secret_value", None)
        return str(getter()) if callable(getter) else str(password or "")

    def _check_config(self) -> str | None:
        settings = self.settings
        if not settings.mail_host.strip():
            return "config_missing_host"
        if not settings.mail_username.strip():
            return "config_missing_username"
        if not self._password_value():
            return "config_missing_password"
        return None

    @staticmethod
    def _parse_uids(data: Any) -> list[int]:
        if not data:
            return []
        raw = data[0]
        if isinstance(raw, bytes):
            raw = raw.decode("ascii", "ignore")
        return sorted(int(part) for part in str(raw).split() if part.isdigit())

    @staticmethod
    def _fetch_raw(data: Any) -> bytes:
        for item in data or []:
            if isinstance(item, tuple) and len(item) >= 2 and isinstance(item[1], bytes):
                return item[1]
        raise MailFetchError("fetch_empty")

    def _connect(self) -> Any:
        settings = self.settings
        try:
            connection = self._factory(settings.mail_host, settings.mail_port)
        except Exception as exc:
            raise MailFetchError("connect_failed") from exc
        try:
            connection.login(settings.mail_username, self._password_value())
        except Exception as exc:
            try:
                connection.logout()
            except Exception:
                pass
            raise MailFetchError("login_failed") from exc
        return connection

    def _select_folder(self, connection: Any) -> str:
        try:
            typ, _data = connection.select(self.settings.mail_folder)
        except Exception as exc:
            raise MailFetchError("select_failed") from exc
        if typ != "OK":
            raise MailFetchError("select_failed")
        try:
            _typ, data = connection.response("UIDVALIDITY")
            uidvalidity = (
                data[0].decode("ascii", "ignore").strip()
                if data and isinstance(data[0], bytes)
                else str(data[0]).strip()
                if data
                else ""
            )
        except MailFetchError:
            raise
        except Exception as exc:
            raise MailFetchError("uidvalidity_failed") from exc
        if not uidvalidity:
            raise MailFetchError("uidvalidity_failed")
        return uidvalidity

    def _search_uids(
        self, connection: Any, *, backfill_days: int | None
    ) -> list[int]:
        try:
            if backfill_days:
                since = (_utc_now() - timedelta(days=backfill_days)).strftime(
                    "%d-%b-%Y"
                )
                typ, data = connection.uid("SEARCH", None, "SINCE", since)
            else:
                typ, data = connection.uid("SEARCH", None, "ALL")
        except Exception as exc:
            raise MailFetchError("search_failed") from exc
        if typ != "OK":
            raise MailFetchError("search_failed")
        return self._parse_uids(data)

    # -- one poll ---------------------------------------------------------------

    def fetch_once(
        self,
        *,
        dry_run: bool = False,
        backfill: bool = False,
        backfill_days: int | None = None,
    ) -> FetchReport:
        settings = self.settings
        report = FetchReport(folder=settings.mail_folder, dry_run=dry_run)
        if not settings.mail_enabled and not dry_run:
            report.disabled = True
            logger.info("mail_fetch_disabled folder=%s", settings.mail_folder)
            return report

        config_error = self._check_config()
        if config_error is not None:
            report.failed += 1
            report.count_error(config_error)
            self._ensure_state_dir()
            if not dry_run:
                self._save_status(report, last_error=config_error)
            logger.error("mail_fetch_failed folder=%s reason=%s", settings.mail_folder, config_error)
            return report

        self._ensure_state_dir()
        if not dry_run:
            self._prune_audit()

        connection = None
        try:
            connection = self._connect()
            uidvalidity = self._select_folder(connection)
            report.uidvalidity = uidvalidity
            all_uids = self._search_uids(connection, backfill_days=backfill_days)

            state = self._load_state()
            entry = self._folder_entry(state, uidvalidity)
            processed: set[int] = (
                {int(uid) for uid in entry.get("uids", [])} if entry else set()
            )
            first_run = entry is None

            if first_run and not backfill and not dry_run:
                self._record_uids(state, uidvalidity, set(all_uids), seeded=True)
                self._save_json(self._state_path, state)
                report.seeded = True
                self._save_status(report, last_error=None)
                logger.info("mail_fetch_seeded %s", report.summary())
                return report

            if first_run and not backfill and dry_run:
                # Report what seeding would do; write no state.
                report.seeded = True
                candidates: list[int] = []
            elif backfill:
                candidates = all_uids
            else:
                candidates = [uid for uid in all_uids if uid not in processed]

            for uid in candidates:
                self._process_message(
                    connection, uid, report, state=state, uidvalidity=uidvalidity
                )
            if not dry_run:
                self._save_json(self._state_path, state)
                self._save_status(report, last_error=self._report_error(report))
            logger.info("mail_fetch_done %s", report.summary())
            return report
        except MailFetchError as exc:
            report.failed += 1
            report.count_error(exc.code)
            if not dry_run:
                self._save_status(report, last_error=exc.code)
            logger.error(
                "mail_fetch_failed folder=%s reason=%s", settings.mail_folder, exc.code
            )
            return report
        finally:
            if connection is not None:
                try:
                    connection.logout()
                except Exception:
                    pass

    @staticmethod
    def _report_error(report: FetchReport) -> str | None:
        for code in sorted(report.errors):
            if code in {
                "connect_failed",
                "login_failed",
                "select_failed",
                "search_failed",
                "uidvalidity_failed",
            }:
                return code
        return None

    def _process_message(
        self,
        connection: Any,
        uid: int,
        report: FetchReport,
        * ,
        state: dict[str, Any],
        uidvalidity: str,
    ) -> None:
        settings = self.settings
        sender = ""
        subject = ""
        try:
            typ, data = connection.uid("FETCH", str(uid), "(RFC822)")
            if typ != "OK":
                raise MailFetchError("fetch_failed")
            raw = self._fetch_raw(data)
            message = email.message_from_bytes(raw, policy=email.policy.default)
            sender = " ".join(str(message.get("From", "")).split())[:200]
            subject = " ".join(str(message.get("Subject", "")).split())[:200]

            attachments: list[tuple[str, bytes]] = []
            inline_skipped = 0
            for part in message.walk():
                if part.is_multipart():
                    continue
                disposition = (part.get_content_disposition() or "").lower()
                filename = part.get_filename()
                if disposition == "inline":
                    inline_skipped += 1
                    continue
                if disposition != "attachment":
                    continue
                payload = part.get_payload(decode=True)
                if payload is None:
                    report.skipped += 1
                    report.count_error("decode_failed")
                    if not report.dry_run:
                        self._audit_skip(
                            uid=uid,
                            sender=sender,
                            subject=subject,
                            filename=filename or "attachment",
                            size=0,
                            reason="decode_failed",
                        )
                    continue
                attachments.append((filename or "attachment.pdf", payload))

            if inline_skipped:
                report.skipped += inline_skipped
                report.count_error("inline_skipped")

            if not attachments:
                if inline_skipped == 0:
                    report.skipped += 1
                    report.count_error("no_attachment")
                    if not report.dry_run:
                        self._audit_skip(
                            uid=uid,
                            sender=sender,
                            subject=subject,
                            filename="",
                            size=0,
                            reason="no_attachment",
                        )
            else:
                excess = attachments[settings.mail_max_attachments_per_message :]
                kept = attachments[: settings.mail_max_attachments_per_message]
                for _name, _payload in excess:
                    report.skipped += 1
                    report.count_error("too_many_attachments")
                    if not report.dry_run:
                        self._audit_skip(
                            uid=uid,
                            sender=sender,
                            subject=subject,
                            filename=_name,
                            size=len(_payload),
                            reason="too_many_attachments",
                        )
                for filename, payload in kept:
                    self._handle_attachment(
                        uid=uid,
                        sender=sender,
                        subject=subject,
                        filename=filename,
                        payload=payload,
                        report=report,
                    )

            if not report.dry_run:
                try:
                    connection.uid("STORE", str(uid), "+FLAGS", "(\\Seen)")
                except Exception:
                    pass
                self._record_uids(state, uidvalidity, {uid})
                self._save_json(self._state_path, state)
            report.messages_seen += 1
        except MailFetchError as exc:
            report.failed += 1
            report.count_error(exc.code)
            if not report.dry_run:
                self._audit_skip(
                    uid=uid,
                    sender=sender,
                    subject=subject,
                    filename="",
                    size=0,
                    reason=exc.code,
                )
                logger.error("mail_message_failed uid=%s reason=%s", uid, exc.code)
        except Exception as exc:
            report.failed += 1
            report.count_error("parse_failed")
            if not report.dry_run:
                self._audit_skip(
                    uid=uid,
                    sender=sender,
                    subject=subject,
                    filename="",
                    size=0,
                    reason="parse_failed",
                )
                logger.error(
                    "mail_message_failed uid=%s reason=parse_failed class=%s",
                    uid,
                    type(exc).__name__,
                )

    def _skip(
        self,
        report: FetchReport,
        *,
        uid: int,
        sender: str,
        subject: str,
        filename: str,
        size: int,
        reason: str,
    ) -> None:
        report.skipped += 1
        report.count_error(reason)
        if not report.dry_run:
            self._audit_skip(
                uid=uid,
                sender=sender,
                subject=subject,
                filename=filename,
                size=size,
                reason=reason,
            )
        logger.info("mail_attachment_skipped uid=%s reason=%s", uid, reason)

    def _handle_attachment(
        self,
        *,
        uid: int,
        sender: str,
        subject: str,
        filename: str,
        payload: bytes,
        report: FetchReport,
    ) -> None:
        settings = self.settings
        size = len(payload)
        if size > settings.max_upload_bytes:
            self._skip(
                report,
                uid=uid,
                sender=sender,
                subject=subject,
                filename=filename,
                size=size,
                reason="too_large",
            )
            return

        if _is_pdf(payload):
            destination = self._destination(uid, filename, pdf=True)
            self._write(report, destination, payload)
            return

        kind = _image_kind(payload)
        if kind == "heic":
            self._skip(
                report,
                uid=uid,
                sender=sender,
                subject=subject,
                filename=filename,
                size=size,
                reason="heic_unsupported",
            )
            return
        if kind is None:
            self._skip(
                report,
                uid=uid,
                sender=sender,
                subject=subject,
                filename=filename,
                size=size,
                reason="unsupported_type",
            )
            return

        # Image attachment.
        if not settings.mail_allow_images:
            self._skip(
                report,
                uid=uid,
                sender=sender,
                subject=subject,
                filename=filename,
                size=size,
                reason="images_disabled",
            )
            return
        if size < settings.mail_min_image_kb * 1024:
            self._skip(
                report,
                uid=uid,
                sender=sender,
                subject=subject,
                filename=filename,
                size=size,
                reason="image_too_small",
            )
            return
        try:
            from PIL import Image

            with Image.open(io.BytesIO(payload)) as opened:
                width, height = opened.size
        except Exception:
            self._skip(
                report,
                uid=uid,
                sender=sender,
                subject=subject,
                filename=filename,
                size=size,
                reason="image_decode_failed",
            )
            return
        if width * height > settings.mail_max_image_pixels:
            self._skip(
                report,
                uid=uid,
                sender=sender,
                subject=subject,
                filename=filename,
                size=size,
                reason="image_too_large",
            )
            return
        try:
            pdf_bytes = self._image_to_pdf(payload)
        except MailFetchError as exc:
            self._skip(
                report,
                uid=uid,
                sender=sender,
                subject=subject,
                filename=filename,
                size=size,
                reason=exc.code,
            )
            return
        if pdf_bytes is None:
            self._skip(
                report,
                uid=uid,
                sender=sender,
                subject=subject,
                filename=filename,
                size=size,
                reason="image_decode_failed",
            )
            return
        if not self._image_looks_like_cv(pdf_bytes):
            self._skip(
                report,
                uid=uid,
                sender=sender,
                subject=subject,
                filename=filename,
                size=size,
                reason="not_a_cv",
            )
            return
        destination = self._destination(uid, filename, pdf=True)
        self._write(report, destination, pdf_bytes)

    def _write(self, report: FetchReport, destination: Path, data: bytes) -> None:
        if report.dry_run:
            report.written += 1
            return
        try:
            written = self._atomic_write(destination, data)
        except OSError:
            report.failed += 1
            report.count_error("write_failed")
            logger.error("mail_write_failed uid_file=%s", destination.name[:60])
            return
        report.written += 1
        report.written_files.append(written)

    # -- loop ---------------------------------------------------------------------

    def run_forever(self, stop_event: threading.Event | None = None) -> None:
        stop_event = stop_event or threading.Event()
        logger.info(
            "mail_fetch_loop_started folder=%s poll_seconds=%s",
            self.settings.mail_folder,
            self.settings.mail_poll_seconds,
        )
        consecutive_errors = 0
        while not stop_event.is_set():
            started = time.monotonic()
            try:
                report = self.fetch_once()
            except Exception as exc:  # keep the long-running poller alive
                consecutive_errors += 1
                logger.error("mail_fetch_loop_failed class=%s", type(exc).__name__)
                report = None
            else:
                if self._report_error(report) or report.disabled:
                    consecutive_errors += 1
                else:
                    consecutive_errors = 0
            elapsed = time.monotonic() - started
            wait = max(0.1, self.settings.mail_poll_seconds - elapsed)
            if consecutive_errors:
                wait = max(wait, min(self.settings.mail_poll_seconds * (2**min(consecutive_errors, 3)), 300.0))
            stop_event.wait(wait)
        logger.info("mail_fetch_loop_stopped")


__all__ = ["FetchReport", "MailFetchError", "MailFetcher"]
