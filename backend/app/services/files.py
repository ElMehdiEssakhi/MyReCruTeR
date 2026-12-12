"""Host-filesystem inbox / processed / failed handling.

The inbox, processed and failed folders stay on the host. A container only
mounts them when the optional ``app`` profile is used.
"""

from __future__ import annotations

import hashlib
import logging
import re
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path

from app.config import Settings

logger = logging.getLogger(__name__)

_SAFE_NAME = re.compile(r"[^\w.\- ]+", re.UNICODE)

# Dotfiles are in-progress uploads / tombstones and are never ingested.
def is_visible_file(path: Path) -> bool:
    return path.is_file() and not path.name.startswith(".")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sanitize_filename(name: str) -> str:
    base = Path(name or "document.pdf").name
    base = _SAFE_NAME.sub("_", base).strip(" .")
    if not base:
        base = "document.pdf"
    return base[:120]


@dataclass(frozen=True)
class Tombstone:
    original: Path
    temporary: Path


class FileStore:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.settings.ensure_directories()

    @property
    def managed_roots(self) -> tuple[Path, ...]:
        return (
            self.settings.inbox_dir.resolve(),
            self.settings.processed_dir.resolve(),
            self.settings.failed_dir.resolve(),
        )

    def _managed(self, path: Path) -> bool:
        try:
            resolved = path.resolve()
        except OSError:
            return False
        for root in self.managed_roots:
            try:
                resolved.relative_to(root)
            except ValueError:
                continue
            return True
        return False

    def _unique_destination(self, directory: Path, sha256: str, filename: str) -> Path:
        safe = sanitize_filename(filename)
        stem = safe.rsplit(".", 1)[0][:80] if "." in safe else safe[:80]
        suffix = "." + safe.rsplit(".", 1)[1] if "." in safe else ""
        candidate = directory / f"{sha256[:12]}_{stem}{suffix}"
        counter = 1
        while candidate.exists():
            candidate = directory / f"{sha256[:12]}_{stem}_{counter}{suffix}"
            counter += 1
        return candidate

    def write_upload(self, data: bytes, filename: str) -> Path:
        safe = sanitize_filename(filename)
        path = self.settings.inbox_dir / f"upload-{uuid.uuid4().hex[:12]}-{safe}"
        with path.open("wb") as handle:
            handle.write(data)
        return path

    def move(self, source: Path, target_dir: Path, sha256: str) -> Path:
        destination = self._unique_destination(
            target_dir, sha256, source.name
        )
        shutil.move(str(source), str(destination))
        return destination

    def move_processed(self, source: Path, sha256: str) -> Path:
        return self.move(source, self.settings.processed_dir, sha256)

    def move_failed(self, source: Path, sha256: str) -> Path:
        return self.move(source, self.settings.failed_dir, sha256)

    def tombstone(self, source_path: str) -> Tombstone | None:
        """Rename a managed file out of the way before a DB transaction.

        If the transaction fails, call :meth:`restore`. The temporary name is a
        dotfile, so the inbox worker ignores it.
        """
        path = Path(source_path)
        if not path.exists():
            return None
        if not self._managed(path):
            logger.warning("refusing to delete a file outside managed folders")
            return None
        temporary = path.with_name(f".deleting-{uuid.uuid4().hex}-{path.name}")
        path.rename(temporary)
        return Tombstone(original=path, temporary=temporary)

    def restore(self, tombstone: Tombstone) -> None:
        if tombstone.temporary.exists():
            tombstone.temporary.rename(tombstone.original)

    def unlink(self, tombstone: Tombstone) -> None:
        try:
            tombstone.temporary.unlink(missing_ok=True)
        except OSError:
            # The path may be PII, so only the document id is logged upstream.
            logger.error("could not remove a tombstoned candidate file")

    def delete_managed_file(self, source_path: str) -> None:
        tombstone = self.tombstone(source_path)
        if tombstone is not None:
            self.unlink(tombstone)
