"""Email inbox ingestion: fake IMAP, no network, no database."""

from __future__ import annotations

import email
import email.message
import email.policy
import hashlib
import imaplib
import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

from app.cli import cmd_mail_fetch
from app.config import Settings
from app.services.mail_inbox import MailFetcher

PDF_BYTES = b"%PDF-1.4\n% fake cv bytes for mail tests\n%%EOF\n"
DOCX_BYTES = b"PK\x03\x04 fake docx"


def build_raw(
    *,
    sender: str = "candidate@example.fr",
    subject: str = "CV - Sara",
    attachments: list[tuple[str, bytes, str]] | None = None,
    body: str = "Please find my CV attached.",
) -> bytes:
    message = email.message.EmailMessage()
    message["From"] = sender
    message["Subject"] = subject
    message.set_content(body)
    for filename, payload, maintype in attachments or []:
        subtype = maintype.split("/", 1)[1] if "/" in maintype else "octet-stream"
        message.add_attachment(
            payload, maintype=maintype.split("/")[0], subtype=subtype, filename=filename
        )
    return message.as_bytes()


def make_png(text: str = "Sara Fassi CV") -> bytes:
    image = Image.new("RGB", (600, 400), "white")
    ImageDraw.Draw(image).text((20, 20), text, fill="black")
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


class FakeIMAP:
    """In-memory IMAP client exposing only what MailFetcher uses."""

    def __init__(self, messages: dict[int, bytes], *, fail_login: bool = False, fail_fetch_uids: set[int] | None = None):
        self.messages = dict(messages)
        self.fail_login = fail_login
        self.fail_fetch_uids = fail_fetch_uids or set()
        self.seen: set[int] = set()
        self.logged_in = False
        self.selected: str | None = None
        self.logout_called = False

    def login(self, user: str, password: str) -> tuple[str, list[bytes]]:
        if self.fail_login or password != "app-password":
            raise imaplib.IMAP4.error("login failed")
        self.logged_in = True
        return ("OK", [b"logged in"])

    def select(self, mailbox: str) -> tuple[str, list[bytes]]:
        self.selected = mailbox
        return ("OK", [str(len(self.messages)).encode()])

    def response(self, code: str) -> tuple[str, list[bytes]]:
        if code == "UIDVALIDITY":
            return ("OK", [b"777"])
        return ("NO", [b""])

    def uid(self, command: str, *args: object) -> tuple[str, list[object]]:
        if command == "SEARCH":
            uids = sorted(self.messages)
            return ("OK", [" ".join(str(uid) for uid in uids).encode()])
        if command == "FETCH":
            uid = int(str(args[0]))
            if uid in self.fail_fetch_uids:
                raise ConnectionError("fetch boom")
            raw = self.messages[uid]
            header = f"{uid} (UID {uid} RFC822 {{{len(raw)}}}".encode()
            return ("OK", [(header, raw), b")"])
        if command == "STORE":
            self.seen.add(int(str(args[0])))
            return ("OK", [b"stored"])
        return ("NO", [b"unsupported"])

    def noop(self) -> tuple[str, list[bytes]]:
        return ("OK", [b""])

    def logout(self) -> tuple[str, list[bytes]]:
        self.logout_called = True
        return ("OK", [b"bye"])


class FakeExtractor:
    def __init__(self, text: str) -> None:
        self.text = text

    def extract(self, pdf_bytes: bytes) -> dict[str, object]:
        return {"text": self.text, "method": "fake", "warnings": []}


class FakeParser:
    def __init__(self, cv: dict) -> None:
        self.cv = cv

    def parse(self, text: str) -> dict:
        return {"cv": self.cv, "meta": {}}


def cv_dict(*, name: str = "Sara Fassi", skills: list[str] | None = None) -> dict:
    return {
        "identity": {"full_name": name},
        "skills": skills if skills is not None else ["Python"],
        "experiences": [],
    }


class MailInboxTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory(prefix="ats-mail-test-")
        self.root = Path(self._tmp.name)
        self.settings = Settings(
            inbox_dir=self.root / "inbox",
            processed_dir=self.root / "processed",
            failed_dir=self.root / "failed",
            mail_enabled=True,
            mail_host="imap.example.test",
            mail_port=993,
            mail_username="cv-intake@example.test",
            mail_password="app-password",
            mail_folder="CV-TEST",
            mail_state_dir=self.root / "mail",
            mail_poll_seconds=0.01,
            max_upload_bytes=1024 * 1024,
        )
        self.settings.ensure_directories()
        (self.root / "mail").mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def fetcher(self, fake: FakeIMAP, **kwargs: object) -> MailFetcher:
        return MailFetcher(
            self.settings, connection_factory=lambda host, port: fake, **kwargs  # type: ignore[arg-type]
        )

    def inbox_files(self) -> list[Path]:
        return sorted(p for p in self.settings.inbox_dir.iterdir() if p.is_file())

    def seed_state_with(self, uids: set[int]) -> None:
        import json

        state_dir = self.root / "mail"
        state_dir.mkdir(parents=True, exist_ok=True)
        (state_dir / "state.json").write_text(
            json.dumps(
                {
                    "folders": {
                        "CV-TEST": {
                            "uidvalidity": "777",
                            "uids": sorted(uids),
                            "seeded_at": "2026-01-01T00:00:00+00:00",
                        }
                    }
                }
            ),
            encoding="utf-8",
        )

    def test_pdf_written_byte_identical_marked_seen_and_recorded(self) -> None:
        raw = build_raw(attachments=[("cv.pdf", PDF_BYTES, "application/pdf")])
        fake = FakeIMAP({1: raw})
        self.seed_state_with(set())

        report = self.fetcher(fake).fetch_once()

        self.assertEqual(report.written, 1)
        self.assertEqual(report.failed, 0)
        files = self.inbox_files()
        self.assertEqual(len(files), 1)
        self.assertTrue(files[0].name.startswith("mail-1-"))
        self.assertEqual(files[0].read_bytes(), PDF_BYTES)
        self.assertIn(1, fake.seen)
        state = (self.root / "mail" / "state.json").read_text(encoding="utf-8")
        self.assertIn("1", state)

    def test_read_mail_still_fetched(self) -> None:
        raw = build_raw(attachments=[("cv.pdf", PDF_BYTES, "application/pdf")])
        fake = FakeIMAP({7: raw})
        fake.seen.add(7)  # already read in Gmail — must still be ingested
        self.seed_state_with(set())

        report = self.fetcher(fake).fetch_once()

        self.assertEqual(report.written, 1)
        self.assertEqual(len(self.inbox_files()), 1)

    def test_second_run_noop_even_if_seen_reset(self) -> None:
        raw = build_raw(attachments=[("cv.pdf", PDF_BYTES, "application/pdf")])
        fake = FakeIMAP({3: raw})
        self.seed_state_with(set())
        fetcher = self.fetcher(fake)
        self.assertEqual(fetcher.fetch_once().written, 1)

        fake.seen.clear()  # human un-read it in Gmail
        second = fetcher.fetch_once()

        self.assertEqual(second.written, 0)
        self.assertEqual(second.messages_seen, 0)
        self.assertEqual(len(self.inbox_files()), 1)

    def test_first_run_seeds_baseline_without_backfill(self) -> None:
        raw = build_raw(attachments=[("cv.pdf", PDF_BYTES, "application/pdf")])
        fake = FakeIMAP({1: raw})
        fetcher = self.fetcher(fake)

        first = fetcher.fetch_once()

        self.assertTrue(first.seeded)
        self.assertEqual(first.written, 0)
        self.assertEqual(self.inbox_files(), [])

        fake.messages[2] = build_raw(
            subject="CV - new", attachments=[("cv2.pdf", PDF_BYTES, "application/pdf")]
        )
        second = fetcher.fetch_once()
        self.assertEqual(second.written, 1)
        self.assertEqual(len(self.inbox_files()), 1)

    def test_backfill_fetches_existing_history(self) -> None:
        raw = build_raw(attachments=[("cv.pdf", PDF_BYTES, "application/pdf")])
        fake = FakeIMAP({1: raw})

        report = self.fetcher(fake).fetch_once(backfill=True)

        self.assertEqual(report.written, 1)
        self.assertEqual(len(self.inbox_files()), 1)

    def test_docx_and_oversize_skipped_and_audited(self) -> None:
        small = Settings(
            inbox_dir=self.root / "inbox",
            processed_dir=self.root / "processed",
            failed_dir=self.root / "failed",
            mail_enabled=True,
            mail_host="imap.example.test",
            mail_username="cv-intake@example.test",
            mail_password="app-password",
            mail_folder="CV-TEST",
            mail_state_dir=self.root / "mail",
            mail_poll_seconds=0.01,
            max_upload_bytes=len(PDF_BYTES) - 1,
        )
        self.settings = small
        raw = build_raw(
            attachments=[
                ("cv.docx", DOCX_BYTES, "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
                ("big.pdf", PDF_BYTES, "application/pdf"),
            ]
        )
        fake = FakeIMAP({5: raw})
        self.seed_state_with(set())

        report = self.fetcher(fake).fetch_once()

        self.assertEqual(report.written, 0)
        self.assertEqual(report.skipped, 2)
        self.assertEqual(report.errors.get("unsupported_type"), 1)
        self.assertEqual(report.errors.get("too_large"), 1)
        self.assertEqual(self.inbox_files(), [])
        audit = (self.root / "mail" / "skipped.jsonl").read_text(encoding="utf-8")
        self.assertIn("unsupported_type", audit)
        self.assertIn("too_large", audit)
        # Consumed: a second poll does not retry the same mail.
        self.assertEqual(self.fetcher(fake).fetch_once().skipped, 0)

    def test_no_attachment_consumed(self) -> None:
        fake = FakeIMAP({9: build_raw()})
        self.seed_state_with(set())

        report = self.fetcher(fake).fetch_once()

        self.assertEqual(report.written, 0)
        self.assertEqual(report.errors.get("no_attachment"), 1)
        self.assertIn(9, fake.seen)

    def test_atomic_write_leaves_no_partial_files(self) -> None:
        raw = build_raw(attachments=[("cv.pdf", PDF_BYTES, "application/pdf")])
        fake = FakeIMAP({1: raw})
        self.seed_state_with(set())

        self.fetcher(fake).fetch_once()

        names = [p.name for p in self.inbox_files()]
        self.assertEqual(len(names), 1)
        self.assertFalse(any(name.startswith(".") or name.endswith(".part") for name in names))

    def test_disabled_is_noop_no_connection(self) -> None:
        self.settings.mail_enabled = False

        def boom(host: object, port: object) -> object:
            raise AssertionError("must not connect when disabled")

        report = MailFetcher(self.settings, connection_factory=boom).fetch_once()  # type: ignore[arg-type]

        self.assertTrue(report.disabled)
        self.assertEqual(report.written, 0)

    def test_malformed_message_does_not_stop_rest(self) -> None:
        good = build_raw(attachments=[("cv.pdf", PDF_BYTES, "application/pdf")])
        fake = FakeIMAP({1: good, 2: good}, fail_fetch_uids={1})
        self.seed_state_with(set())

        report = self.fetcher(fake).fetch_once()

        self.assertEqual(report.failed, 1)
        self.assertEqual(report.written, 1)
        self.assertEqual(len(self.inbox_files()), 1)
        # Failed UID is not recorded, so it can be retried next poll.
        fake.fail_fetch_uids.clear()
        retry = self.fetcher(fake).fetch_once()
        self.assertEqual(retry.written, 1)

    def test_image_disabled_by_default(self) -> None:
        raw = build_raw(attachments=[("cv.png", make_png(), "image/png")])
        fake = FakeIMAP({4: raw})
        self.seed_state_with(set())

        report = self.fetcher(fake).fetch_once()

        self.assertEqual(report.written, 0)
        self.assertEqual(report.errors.get("images_disabled"), 1)
        self.assertEqual(self.inbox_files(), [])

    def test_image_enabled_deterministic_and_gated(self) -> None:
        self.settings.mail_allow_images = True
        self.settings.mail_min_image_kb = 0
        png = make_png()
        fake = FakeIMAP(
            {
                1: build_raw(attachments=[("a.png", png, "image/png")]),
                2: build_raw(attachments=[("b.png", png, "image/png")]),
            }
        )
        self.seed_state_with(set())
        fetcher = self.fetcher(
            fake,
            image_extractor=FakeExtractor("Sara Fassi ... Python"),
            image_parser=FakeParser(cv_dict()),
        )

        report = fetcher.fetch_once()

        self.assertEqual(report.written, 2)
        files = self.inbox_files()
        self.assertEqual(len(files), 2)
        hashes = {hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        self.assertEqual(len(hashes), 1)  # deterministic PDF bytes
        for path in files:
            self.assertTrue(path.read_bytes().startswith(b"%PDF-"))

        # Gate: an ID-scan-like parse (no skills/experiences) is rejected.
        fake2 = FakeIMAP({8: build_raw(attachments=[("id.png", png, "image/png")])})
        self.seed_state_with({1, 2})
        rejecting = self.fetcher(
            FakeIMAP({8: fake2.messages[8]}),
            image_extractor=FakeExtractor("Carte nationale ..."),
            image_parser=FakeParser(cv_dict(name="", skills=[])),
        )
        rejected = rejecting.fetch_once()
        self.assertEqual(rejected.written, 0)
        self.assertEqual(rejected.errors.get("not_a_cv"), 1)

    def test_dry_run_writes_nothing(self) -> None:
        raw = build_raw(attachments=[("cv.pdf", PDF_BYTES, "application/pdf")])
        fake = FakeIMAP({1: raw})
        self.seed_state_with(set())
        before = (self.root / "mail" / "state.json").read_text(encoding="utf-8")

        report = self.fetcher(fake).fetch_once(dry_run=True)

        self.assertEqual(report.written, 1)  # would-write count
        self.assertEqual(self.inbox_files(), [])
        self.assertEqual(fake.seen, set())
        self.assertEqual(
            (self.root / "mail" / "state.json").read_text(encoding="utf-8"), before
        )
        self.assertFalse((self.root / "mail" / "status.json").exists())
        self.assertFalse((self.root / "mail" / "skipped.jsonl").exists())

    def test_login_failure_reported_not_raised_and_sanitized(self) -> None:
        fake = FakeIMAP({}, fail_login=True)

        report = self.fetcher(fake).fetch_once()

        self.assertEqual(report.failed, 1)
        self.assertEqual(report.errors.get("login_failed"), 1)
        status = (self.root / "mail" / "status.json").read_text(encoding="utf-8")
        self.assertIn("login_failed", status)
        self.assertNotIn("app-password", status)

    def test_status_counts_pipeline_failed_mail_files(self) -> None:
        failed = self.settings.failed_dir
        failed.mkdir(parents=True, exist_ok=True)
        (failed / "mail-12-cv.pdf").write_bytes(b"%PDF-broken")
        (failed / "other.pdf").write_bytes(b"%PDF-other")

        status = self.fetcher(FakeIMAP({})).get_status()

        self.assertEqual(status["pipeline_failed_mail_files"], 1)

    def test_cli_status_and_disabled(self) -> None:
        code = cmd_mail_fetch(settings=self.settings, status_only=True)
        self.assertEqual(code, 0)

        self.settings.mail_enabled = False
        code = cmd_mail_fetch(settings=self.settings)
        self.assertEqual(code, 2)


class WorkerMailPollerTests(unittest.TestCase):
    """``app.cli worker`` runs the mail poller thread when mail is enabled."""

    def _settings(self, root: Path, *, enabled: bool) -> Settings:
        return Settings(
            inbox_dir=root / "inbox",
            processed_dir=root / "processed",
            failed_dir=root / "failed",
            mail_enabled=enabled,
            mail_host="imap.example.test",
            mail_username="cv-intake@example.test",
            mail_password="app-password",
            mail_folder="CV-TEST",
            mail_state_dir=root / "mail",
            mail_poll_seconds=0.01,
        )

    def test_disabled_worker_never_starts_poller(self) -> None:
        import threading

        from app.worker import start_mail_poller

        def boom(settings: object) -> object:
            raise AssertionError("must not build a fetcher when disabled")

        with TemporaryDirectory() as tmp:
            thread = start_mail_poller(
                self._settings(Path(tmp), enabled=False),
                threading.Event(),
                fetcher_factory=boom,
            )
        self.assertIsNone(thread)

    def test_enabled_worker_starts_poller_thread(self) -> None:
        import threading
        import time

        from app.worker import start_mail_poller

        started = threading.Event()

        class FakeFetcher:
            def __init__(self, settings: object) -> None:
                self.settings = settings

            def run_forever(self, stop_event: threading.Event) -> None:
                started.set()
                stop_event.wait(timeout=5)

        with TemporaryDirectory() as tmp:
            stop = threading.Event()
            thread = start_mail_poller(
                self._settings(Path(tmp), enabled=True),
                stop,
                fetcher_factory=FakeFetcher,
            )
            self.assertIsNotNone(thread)
            self.assertTrue(started.wait(timeout=2))
            stop.set()
            thread.join(timeout=2)  # type: ignore[union-attr]
            self.assertFalse(thread.is_alive())  # type: ignore[union-attr]


if __name__ == "__main__":
    unittest.main()
