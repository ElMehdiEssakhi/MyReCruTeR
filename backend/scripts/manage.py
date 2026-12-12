"""Cross-platform helpers behind the Makefile.

Run from ``backend/``.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str], *, env: dict[str, str] | None = None) -> int:
    print("+", " ".join(command))
    return subprocess.call(command, cwd=BACKEND_ROOT, env=env)


def compose(*args: str) -> int:
    return run(["docker", "compose", *args])


def cmd_migrate() -> int:
    return run([sys.executable, "-m", "alembic", "upgrade", "head"])


def cmd_migrate_test() -> int:
    from app.config import Settings

    url = os.environ.get("TEST_DATABASE_URL") or Settings().test_database_url
    return run(
        [sys.executable, "-m", "alembic", "-x", f"db_url={url}", "upgrade", "head"]
    )


def cmd_db_reset() -> int:
    print(
        "This deletes the Docker volume (database and all candidate data). "
        "Files under data/ are not removed."
    )
    answer = input("Type 'delete' to continue: ").strip()
    if answer != "delete":
        print("Cancelled.")
        return 2
    code = compose("down", "-v")
    if code:
        return code
    code = compose("up", "-d", "--wait", "db")
    if code:
        return code
    return cmd_migrate()


def cmd_purge(days: int | None) -> int:
    command = [sys.executable, "-m", "app.cli", "purge", "--yes"]
    if days is not None:
        command.extend(["--days", str(days)])
    return run(command)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="manage")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("migrate")
    sub.add_parser("migrate-test")
    sub.add_parser("db-reset")
    purge = sub.add_parser("purge")
    purge.add_argument("--days", type=int, default=None)
    args = parser.parse_args(argv)
    if args.command == "migrate":
        return cmd_migrate()
    if args.command == "migrate-test":
        return cmd_migrate_test()
    if args.command == "db-reset":
        return cmd_db_reset()
    if args.command == "purge":
        return cmd_purge(args.days)
    return 2


if __name__ == "__main__":
    sys.path.insert(0, str(BACKEND_ROOT))
    sys.exit(main())
