"""Alembic migration environment supporting both SQLite WAL (batch mode) and PostgreSQL 16."""

from __future__ import annotations

from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

from visionops.config import Settings
from visionops.core.similarity import engine as _sim_models  # noqa: F401  (registers v3_asset_embeddings)
from visionops.jobs.store import Base as JobsBase
from visionops.storage import analytics_models as _analytics_models  # noqa: F401
from visionops.storage import collab_models as _collab_models  # noqa: F401
from visionops.storage import versioning as _ver_models  # noqa: F401  (registers v3_datasets / v3_pipeline_*)
from visionops.storage.auth import AuthBase
from visionops.storage.catalog import V3Base
from visionops.storage.sql_sink import MetadataBase

config = context.config
if config.config_file_name is not None:
    try:
        fileConfig(config.config_file_name, disable_existing_loggers=False)
    except Exception:
        pass

target_metadata = [
    JobsBase.metadata,
    V3Base.metadata,
    AuthBase.metadata,
    MetadataBase.metadata,
]


def _resolve_database_url() -> str:
    configured = (config.get_main_option("sqlalchemy.url") or "").strip()
    if configured:
        return configured
    settings = Settings()
    settings.state_dir.resolve().mkdir(parents=True, exist_ok=True)
    return settings.effective_database_url


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode (SQL script generation)."""
    url = _resolve_database_url()
    is_sqlite = url.startswith("sqlite")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        render_as_batch=is_sqlite,
        compare_type=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode against SQLite WAL or PostgreSQL 16."""
    existing_conn = config.attributes.get("connection")
    if existing_conn is not None:
        is_sqlite = existing_conn.dialect.name == "sqlite"
        context.configure(
            connection=existing_conn,
            target_metadata=target_metadata,
            render_as_batch=is_sqlite,
            compare_type=True,
        )
        with context.begin_transaction():
            context.run_migrations()
        return

    url = _resolve_database_url()
    section = config.get_section(config.config_ini_section, {}) or {}
    section["sqlalchemy.url"] = url
    connectable = engine_from_config(section, prefix="sqlalchemy.", poolclass=pool.NullPool)
    with connectable.connect() as connection:
        is_sqlite = connection.dialect.name == "sqlite"
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            render_as_batch=is_sqlite,
            compare_type=True,
        )
        with context.begin_transaction():
            context.run_migrations()
    connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
