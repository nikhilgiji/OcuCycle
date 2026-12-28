"""Programmatic Alembic schema migration runner for SQLite WAL and PostgreSQL 16."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, event

MIGRATIONS_DIR = Path(__file__).resolve().parent.parent / "migrations"


def _build_alembic_config(database_url: str) -> Config:
    cfg = Config()
    cfg.set_main_option("script_location", str(MIGRATIONS_DIR))
    cfg.set_main_option("sqlalchemy.url", database_url)
    return cfg


def _make_engine(database_url: str):
    is_sqlite = database_url.startswith("sqlite")
    if is_sqlite and database_url.startswith("sqlite:///"):
        db_file = Path(database_url.replace("sqlite:///", "", 1))
        db_file.parent.mkdir(parents=True, exist_ok=True)
    connect_args = {"check_same_thread": False, "timeout": 30} if is_sqlite else {}
    engine = create_engine(database_url, future=True, connect_args=connect_args)
    if is_sqlite:
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_conn, _rec) -> None:
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute("PRAGMA busy_timeout=30000;")
            cur.close()
    return engine


def get_migration_status(database_url: str) -> dict[str, Any]:
    """Return current revision, head revision, dialect, and pending migrations."""
    cfg = _build_alembic_config(database_url)
    script = ScriptDirectory.from_config(cfg)
    head_rev = script.get_current_head()
    revisions = [r.revision for r in script.walk_revisions()]
    revisions.reverse()

    engine = _make_engine(database_url)
    try:
        with engine.connect() as conn:
            dialect = conn.dialect.name
            ctx = MigrationContext.configure(conn)
            current_rev = ctx.get_current_revision()
    finally:
        engine.dispose()

    if current_rev is None:
        pending = list(revisions)
    elif current_rev in revisions:
        pending = revisions[revisions.index(current_rev) + 1 :]
    else:
        pending = []

    return {
        "dialect": dialect,
        "current_revision": current_rev,
        "head_revision": head_rev,
        "up_to_date": current_rev == head_rev,
        "revisions": revisions,
        "pending_revisions": pending,
    }


def run_migrations(database_url: str, *, revision: str = "head") -> dict[str, Any]:
    """Losslessly migrate an existing or brand-new SQLite WAL / PostgreSQL database to target revision."""
    before = get_migration_status(database_url)
    cfg = _build_alembic_config(database_url)
    engine = _make_engine(database_url)
    try:
        with engine.begin() as conn:
            cfg.attributes["connection"] = conn
            command.upgrade(cfg, revision)
    finally:
        engine.dispose()
    after = get_migration_status(database_url)
    return {
        "action": "upgrade",
        "target_revision": revision,
        "previous_revision": before["current_revision"],
        **after,
    }


def downgrade_migrations(database_url: str, revision: str) -> dict[str, Any]:
    """Safely downgrade schema to a prior Alembic revision (preserving table data)."""
    before = get_migration_status(database_url)
    cfg = _build_alembic_config(database_url)
    engine = _make_engine(database_url)
    try:
        with engine.begin() as conn:
            cfg.attributes["connection"] = conn
            command.downgrade(cfg, revision)
    finally:
        engine.dispose()
    after = get_migration_status(database_url)
    return {
        "action": "downgrade",
        "target_revision": revision,
        "previous_revision": before["current_revision"],
        **after,
    }
