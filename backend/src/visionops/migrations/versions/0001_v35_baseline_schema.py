"""Baseline OcuCycle V3.5 schema (lossless idempotent adoption for SQLite WAL & PostgreSQL 16).

Revision ID: 0001_v35_baseline
Revises:
Create Date: 2026-12-27
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

from visionops.core.similarity import engine as _sim_models  # noqa: F401
from visionops.jobs.store import Base as JobsBase
from visionops.storage import versioning as _ver_models  # noqa: F401
from visionops.storage.auth import AuthBase
from visionops.storage.catalog import V3Base
from visionops.storage.sql_sink import MetadataBase

revision = "0001_v35_baseline"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    # Create all baseline V3.5 tables idempotently (preserves existing data on pre-Alembic databases)
    for meta in (JobsBase.metadata, V3Base.metadata, AuthBase.metadata, MetadataBase.metadata):
        meta.create_all(bind=bind, checkfirst=True)

    # Lossless column upgrade for legacy V1/V2 databases missing jobs.project_id
    insp = sa.inspect(bind)
    if "jobs" in insp.get_table_names():
        cols = {c["name"] for c in insp.get_columns("jobs")}
        if "project_id" not in cols:
            with op.batch_alter_table("jobs") as batch_op:
                batch_op.add_column(
                    sa.Column("project_id", sa.String(length=64), nullable=False, server_default="default")
                )


def downgrade() -> None:
    # Intentionally preserve baseline tables on downgrade to protect user workspace data.
    pass
