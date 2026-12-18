"""FastAPI application factory."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker

from app import __version__
from app.api.auth import require_auth
from app.api.routes import router
from app.config import Settings, get_settings
from app.db import build_engine, build_session_factory
from app.plugins import load_plugins
from app.services.offer_agent.service import OfferAgentService

_DOCS_PATHS = frozenset({"/docs", "/redoc", "/openapi.json"})


def _is_docs_path(path: str) -> bool:
    return path in _DOCS_PATHS or path.startswith("/docs/")


def create_app(
    settings: Settings | None = None,
    session_factory: sessionmaker | None = None,
    *,
    engine: Engine | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    settings.ensure_directories()
    load_plugins()

    if session_factory is None:
        session_factory = build_session_factory(
            engine or build_engine(settings.database_url)
        )

    docs_url = "/docs" if settings.docs_enabled else None
    redoc_url = "/redoc" if settings.docs_enabled else None
    openapi_url = "/openapi.json" if settings.docs_enabled else None

    app = FastAPI(
        title="ATS CV backend",
        version=__version__,
        docs_url=docs_url,
        redoc_url=redoc_url,
        openapi_url=openapi_url,
    )
    app.state.settings = settings
    app.state.session_factory = session_factory
    app.state.offer_agent_service = OfferAgentService(
        settings=settings,
        session_factory=session_factory,
    )

    @app.middleware("http")
    async def protect_every_route(request: Request, call_next):
        """Protect every path; optionally exempt only the docs endpoints.

        The router dependency protects data routes as well. This middleware
        makes the default deny cover unknown paths and the docs endpoints when
        ``DOCS_ENABLED`` is false.
        """
        if settings.docs_enabled and _is_docs_path(request.url.path):
            return await call_next(request)
        try:
            require_auth(
                request,
                x_api_key=request.headers.get("x-api-key"),
                authorization=request.headers.get("authorization"),
            )
        except HTTPException as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content={"detail": exc.detail},
                headers=exc.headers,
            )
        return await call_next(request)

    # Added last on purpose: add_middleware prepends, so CORS ends up
    # outermost and answers the OPTIONS preflight before auth runs.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router)
    return app
