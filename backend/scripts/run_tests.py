"""Migrate the test database and run the unittest suite against PostgreSQL.

Never accepts a database whose name does not contain ``test``.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from sqlalchemy.engine import make_url

BACKEND_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_ROOT))

from app.config import Settings  # noqa: E402


def main() -> int:
    test_url = os.environ.get("TEST_DATABASE_URL") or Settings().test_database_url
    if not test_url:
        print("TEST_DATABASE_URL is required", file=sys.stderr)
        return 2
    parsed = make_url(test_url)
    if not parsed.database or "test" not in parsed.database.lower():
        print(
            "refusing to run: test database name must contain 'test'",
            file=sys.stderr,
        )
        return 2
    dev_url = os.environ.get("DATABASE_URL")
    if dev_url and make_url(dev_url) == parsed:
        print("refusing to run: test URL equals DATABASE_URL", file=sys.stderr)
        return 2

    migration = subprocess.call(
        [
            sys.executable,
            "-m",
            "alembic",
            "-x",
            f"db_url={test_url}",
            "upgrade",
            "head",
        ],
        cwd=BACKEND_ROOT,
    )
    if migration:
        return migration

    env = dict(os.environ)
    env["TEST_DATABASE_URL"] = test_url
    # Tests must not accidentally read the development URL.
    env.pop("DATABASE_URL", None)
    return subprocess.call(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=BACKEND_ROOT,
        env=env,
    )


if __name__ == "__main__":
    sys.exit(main())
