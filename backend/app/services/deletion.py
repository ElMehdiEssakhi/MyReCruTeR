"""Hard-delete a document and every derivative row/file."""

from __future__ import annotations

import logging

from sqlalchemy.orm import Session

from app.contracts.repository import Repository
from app.models import Document
from app.services.files import FileStore

logger = logging.getLogger(__name__)


def hard_delete_document(
    *,
    session: Session,
    repository: Repository,
    files: FileStore,
    document: Document,
) -> None:
    """Delete file + text + parses + derived profile tables.

    The file is tombstoned before the transaction. If the transaction fails the
    file is restored; after a successful commit the tombstone is unlinked.
    """
    document_id = document.id
    tombstone = files.tombstone(document.source_path)
    try:
        repository.delete_document(document)
        session.commit()
    except Exception:
        session.rollback()
        if tombstone is not None:
            files.restore(tombstone)
        logger.error("delete_failed doc_id=%s", document_id)
        raise

    if tombstone is not None:
        files.unlink(tombstone)
    logger.info("document_deleted doc_id=%s", document_id)

