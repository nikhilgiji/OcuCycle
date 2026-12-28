"""Stage 1 schema polish: composite folder-facet index & catalog scan notes column.

Revision ID: 0002_v36_stage1
Revises: 0001_v35_baseline
Create Date: 2026-12-27
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0002_v36_stage1"
down_revision = "0001_v35_baseline"
branch_labels = None
depends_on = None

INDEX_NAME = "ix_v3_assets_proj_root_type_dir"


def upgrade() -> None:
    bind = op.get_bind()
    insp = sa.inspect(bind)
    tables = set(insp.get_table_names())

    if "v3_media_assets" in tables:
        existing_indexes = {idx["name"] for idx in insp.get_indexes("v3_media_assets")}
        if INDEX_NAME not in existing_indexes:
            op.create_index(
                INDEX_NAME,
                "v3_media_assets",
                ["project_id", "root_alias", "media_type", "parent_dir"],
                unique=False,
            )

    if "v3_catalog_scans" in tables:
        cols = {c["name"] for c in insp.get_columns("v3_catalog_scans")}
        if "notes" not in cols:
            with op.batch_alter_table("v3_catalog_scans") as batch_op:
                batch_op.add_column(sa.Column("notes", sa.Text(), nullable=True))


def downgrade() -> None:
    bind = op.get_bind()
    insp = sa.inspect(bind)
    tables = set(insp.get_table_names())

    if "v3_catalog_scans" in tables:
        cols = {c["name"] for c in insp.get_columns("v3_catalog_scans")}
        if "notes" in cols:
            with op.batch_alter_table("v3_catalog_scans") as batch_op:
                batch_op.drop_column("notes")

    if "v3_media_assets" in tables:
        existing_indexes = {idx["name"] for idx in insp.get_indexes("v3_media_assets")}
        if INDEX_NAME in existing_indexes:
            op.drop_index(INDEX_NAME, table_name="v3_media_assets")
