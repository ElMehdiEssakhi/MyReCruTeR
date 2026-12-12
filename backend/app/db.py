"""SQLAlchemy engine and session helpers."""

from __future__ import annotations

from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings


def build_engine(database_url: str, *, echo: bool = False) -> Engine:
    return create_engine(
        database_url,
        echo=echo,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
    )


def build_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(
        bind=engine,
        class_=Session,
        autoflush=False,
        expire_on_commit=False,
    )


@lru_cache(maxsize=4)
def engine_for_url(database_url: str) -> Engine:
    return build_engine(database_url)


def get_engine() -> Engine:
    return engine_for_url(get_settings().database_url)


def get_session_factory() -> sessionmaker[Session]:
    return build_session_factory(get_engine())
