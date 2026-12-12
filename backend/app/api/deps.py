"""FastAPI dependencies."""

from __future__ import annotations

from collections.abc import Iterator

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from app.config import Settings
from app.contracts.registry import build_repository
from app.contracts.repository import Repository


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_session(request: Request) -> Iterator[Session]:
    factory = request.app.state.session_factory
    with factory() as session:
        yield session


def get_repository(
    request: Request,
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> Repository:
    repository = build_repository(settings.repository)
    binder = getattr(repository, "bind", None)
    if binder is not None:
        binder(session)
    else:
        setattr(repository, "session", session)
    return repository
