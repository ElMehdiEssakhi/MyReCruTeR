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

    extractor: str = "pymupdf_router"
    parser: str = "regex_basic"
    repository: str = "sqlalchemy"

    # CV domain classification on stored parse text. "auto" uses the trained
    # model when it loads and falls back to the keyword baseline; "baseline"
    # and "model" force one path; "off" skips. Empty model path means
    # field_classifier/model.joblib at the repository root.
    field_classifier_method: Literal["auto", "baseline", "model", "off"] = "auto"
    field_classifier_model: str = ""

    # Embed the chunks right after a parse is stored (ingest, reextract and
    # reparse). The parse is committed first: an unavailable embedding model
    # records EMBEDDING_FAILED but never loses the parse. Tests and batch
    # backfills can turn it off and use ``python -m app.cli embed`` instead.
    embed_after_parse: bool = True

    # Hybrid parser only: LLM tag and Ollama endpoint. ``none`` disables hybrid
    # LLM calls (regex fields only, experiences need review). The tag decides
    # the transport: ``nuextract3`` -> chat with template roles, ``nuextract``
    # -> raw generate, anything else -> chat with extraction rules.
    parser_model: str = "numind/nuextract3:Q4_K_M"
    ollama_base_url: str = "http://localhost:11434"

    # Offer parser: "offer_regex" (deterministic, offline default) or
    # "offer_hybrid" (LLM extraction, deterministic validation; disagreements
    # are flagged in meta.needs_review). ``offer_model`` is the chat model for
    # the hybrid parser; "" falls back to ``parser_model``. The offer prompt
    # relies on instruction following (excluded languages, skill buckets), so
    # the default is an instruct model rather than NuExtract's template mode.
    offer_parser: str = "offer_regex"
    offer_model: str = "qwen2.5:3b"
    # Hybrid only: store the raw model answer in meta.llm_raw for debugging.
    offer_debug_raw: bool = False

    # Job-offer drafting agent. It talks to an OpenAI-compatible freellmapi
    # endpoint; FREELM_MODEL must name a fixed tool-calling model (never auto).
    freelm_api_base: str = ""
    freelm_api_key: SecretStr = SecretStr("")
    freelm_model: str = ""
    # The agent saves approved drafts by calling the existing POST /offers
    # endpoint on this API base URL with the caller's credentials.
    offer_agent_api_base_url: str = "http://127.0.0.1:8000"
    offer_agent_llm_timeout_seconds: float = Field(default=60.0, gt=0)
    offer_agent_http_timeout_seconds: float = Field(default=15.0, gt=0)
    offer_agent_max_tool_steps: int = Field(default=4, ge=1, le=20)
    offer_agent_retry_delay_seconds: float = Field(default=0.5, ge=0, le=10)

    poll_interval_seconds: float = Field(default=2.0, gt=0)
    stable_polls: int = Field(default=2, ge=2)
    min_text_chars: int = Field(default=50, ge=0)

    # Email inbox ingestion (``python -m app.cli mail-fetch``). Disabled by
    # default: the fetcher polls one IMAP label/folder and writes CV
    # attachments into ``inbox_dir`` for the existing folder worker. The
    # password is an app password in the gitignored ``.env``, never code.
    # Selection is by UID state (see services/mail_inbox.py), not by the
    # ``\Seen`` flag, so mail a human already opened is still ingested.
    mail_enabled: bool = False
    mail_host: str = ""
    mail_port: int = Field(default=993, gt=0)
    mail_username: str = ""
    mail_password: SecretStr = SecretStr("")
    mail_folder: str = "CV"
    mail_poll_seconds: float = Field(default=60.0, gt=0)
    mail_state_dir: Path = BACKEND_ROOT / "data" / "mail"
    mail_allow_images: bool = False
    mail_max_image_pixels: int = Field(default=25_000_000, gt=0)
    mail_min_image_kb: int = Field(default=20, ge=0)
    mail_max_attachments_per_message: int = Field(default=10, gt=0)
    # 0 disables pruning of the local audit log (skipped.jsonl).
    mail_audit_retention_days: int = Field(default=30, ge=0)

    # Offer web import (``python -m app.cli scrape-offers|import-offer``).
    # CLI-only: Rekrute auto-import plus manual text/URL import for other
    # sites. Fetched/cleaned text lands in ``offers_raw_dir`` (gitignored
    # runtime data, like ``data/mail``); rows go through the existing offer
    # parser/storage path, so matching is unchanged.
    offers_raw_dir: Path = BACKEND_ROOT / "data" / "offers_raw"
    scrape_delay_seconds: float = Field(default=2.0, ge=0)
    scrape_timeout_seconds: float = Field(default=20.0, gt=0)
    scrape_max_bytes: int = Field(default=2 * 1024 * 1024, gt=0)

    # Derived profile tables (deterministic normalisation, no LLM).
    # Numbers written without a country prefix use this region. ``MA`` or ``FR``
    # are the expected values; a ``+`` prefix always overrides it.
    default_phone_region: str = "MA"
    # A gap between the union of work and education intervals is recorded only
    # when it is longer than this many months.
    gap_threshold_months: int = Field(default=3, ge=0)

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
