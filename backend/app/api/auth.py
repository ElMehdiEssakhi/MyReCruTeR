"""Auth dependency for every API route.

Modes: ``api_key`` (X-API-Key), ``basic`` (HTTP Basic) or ``none``. The default
is ``api_key``; production must set a real secret. Protected routes fail closed
when the selected secret is not configured.
"""

from __future__ import annotations

import base64
import binascii
import secrets

from fastapi import Header, HTTPException, Request, Security
from fastapi.security import APIKeyHeader

# Declared so FastAPI puts a security scheme in OpenAPI and Swagger shows the
# Authorize button. ``auto_error=False`` lets the mode-specific code below
# decide between 401/503 and keeps Basic/none modes working unchanged.
api_key_scheme = APIKeyHeader(
    name="X-API-Key",
    scheme_name="ApiKeyAuth",
    auto_error=False,
)


def _unauthorized(detail: str, scheme: str) -> HTTPException:
    return HTTPException(
        status_code=401,
        detail=detail,
        headers={"WWW-Authenticate": scheme},
    )


def require_auth(
    request: Request,
    x_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> None:
    settings = request.app.state.settings

    if settings.auth_mode == "none":
        return

    if settings.auth_mode == "api_key":
        configured = settings.api_key.get_secret_value()
        if not configured:
            raise HTTPException(status_code=503, detail="API key is not configured")
        if not x_api_key or not secrets.compare_digest(x_api_key, configured):
            raise _unauthorized("Invalid or missing API key", "ApiKey")
        return

    # basic
    username = settings.basic_auth_username
    password = settings.basic_auth_password.get_secret_value()
    if not username or not password:
        raise HTTPException(status_code=503, detail="Basic auth is not configured")
    if not authorization or not authorization.lower().startswith("basic "):
        raise _unauthorized("Invalid or missing credentials", 'Basic realm="ats"')
    try:
        decoded = base64.b64decode(
            authorization.split(" ", 1)[1], validate=True
        ).decode("utf-8")
    except (ValueError, UnicodeDecodeError, binascii.Error):
        raise _unauthorized("Invalid or missing credentials", 'Basic realm="ats"')
    supplied_user, separator, supplied_password = decoded.partition(":")
    if not separator:
        raise _unauthorized("Invalid or missing credentials", 'Basic realm="ats"')
    user_ok = secrets.compare_digest(supplied_user, username)
    password_ok = secrets.compare_digest(supplied_password, password)
    if not (user_ok and password_ok):
        raise _unauthorized("Invalid or missing credentials", 'Basic realm="ats"')


def require_route_auth(
    request: Request,
    x_api_key: str | None = Security(api_key_scheme),
    authorization: str | None = Header(default=None),
) -> None:
    """Router dependency that also declares the API-key scheme in OpenAPI."""
    require_auth(
        request,
        x_api_key=x_api_key,
        authorization=authorization,
    )
