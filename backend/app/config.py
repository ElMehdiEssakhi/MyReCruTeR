"""Environment-based configuration.

Nothing in this module talks to the database or to a queue. Settings are read
from environment variables and, when running from ``backend/``, from ``.env``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    database_url: str = (
        "postgresql+psycopg://ats:change-me@127.0.0.1:5432/ats_cv"
    )
    test_database_url: str = (
        "postgresql+psycopg://ats:change-me@127.0.0.1:5432/ats_cv_test"
    )

    inbox_dir: Path = BACKEND_ROOT / "data" / "inbox"
    processed_dir: Path = BACKEND_ROOT / "data" / "processed"
    failed_dir: Path = BACKEND_ROOT / "data" / "failed"

    extractor: str = "pypdf"
    parser: str = "regex_basic"
    repository: str = "sqlalchemy"

    poll_interval_seconds: float = Field(default=2.0, gt=0)
    stable_polls: int = Field(default=2, ge=2)
    min_text_chars: int = Field(default=50, ge=0)

    auth_mode: Literal["api_key", "basic", "none"] = "api_key"
    api_key: SecretStr = SecretStr("")
    basic_auth_username: str = ""
    basic_auth_password: SecretStr = SecretStr("")

    # Local-development convenience only. When true, /docs, /redoc and
    # /openapi.json are readable without a key; every data route stays guarded.
    docs_enabled: bool = False

    max_upload_bytes: int = Field(default=20 * 1024 * 1024, gt=0)

    # 0 means retention is disabled; purge refuses to run.
    retention_days: int = Field(default=0, ge=0)

    def ensure_directories(self) -> None:
        for directory in (self.inbox_dir, self.processed_dir, self.failed_dir):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
