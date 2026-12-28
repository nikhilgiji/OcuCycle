"""Stage 3 schema: Maker-Checker Team Review Queues, Comments, Judgments & External Training Dispatches.

Revision ID: 0004_v41_stage3_collab
Revises: 0003_v40_stage2_analytics
Create Date: 2026-12-27 23:58:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0004_v41_stage3_collab"
down_revision = "0003_v40_stage2_analytics"
branch_labels = None
depends_on = None


def _has_table(conn, name: str) -> bool:
    return name in sa.inspect(conn).get_table_names()


def upgrade() -> None:
    bind = op.get_bind()

    if not _has_table(bind, "v3_review_items"):
        op.create_table(
            "v3_review_items",
            sa.Column("id", sa.String(64), primary_key=True),
            sa.Column("project_id", sa.String(64), nullable=False, server_default="default"),
            sa.Column("root_alias", sa.String(64), nullable=False, server_default="output"),
            sa.Column("relative_path", sa.Text(), nullable=False),
            sa.Column("status", sa.String(32), nullable=False, server_default="needs_review"),
            sa.Column("assignee", sa.String(120), nullable=True),
            sa.Column("reviewer", sa.String(120), nullable=True),
            sa.Column("priority", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("labels_json", sa.Text(), nullable=False, server_default="[]"),
            sa.Column("history_json", sa.Text(), nullable=False, server_default="[]"),
            sa.Column("redo_json", sa.Text(), nullable=False, server_default="[]"),
            sa.Column("updated_by", sa.String(120), nullable=False, server_default="local"),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
            sa.UniqueConstraint("project_id", "root_alias", "relative_path", name="uq_v3_review_sample"),
        )
        op.create_index("ix_v3_review_proj_status", "v3_review_items", ["project_id", "status", "priority"])

    if not _has_table(bind, "v3_review_comments"):
        op.create_table(
            "v3_review_comments",
            sa.Column("id", sa.String(64), primary_key=True),
            sa.Column("project_id", sa.String(64), nullable=False, server_default="default"),
            sa.Column("review_item_id", sa.String(64), nullable=False),
            sa.Column("parent_comment_id", sa.String(64), nullable=True),
            sa.Column("author", sa.String(120), nullable=False, server_default="local"),
            sa.Column("body", sa.Text(), nullable=False),
            sa.Column("anchor_box_xyxy_json", sa.Text(), nullable=True),
            sa.Column("resolved", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        )
        op.create_index("ix_v3_review_comments_item", "v3_review_comments", ["project_id", "review_item_id", "created_at"])

    if not _has_table(bind, "v3_review_judgments"):
        op.create_table(
            "v3_review_judgments",
            sa.Column("id", sa.String(64), primary_key=True),
            sa.Column("project_id", sa.String(64), nullable=False, server_default="default"),
            sa.Column("review_item_id", sa.String(64), nullable=False),
            sa.Column("reviewer", sa.String(120), nullable=False),
            sa.Column("decision", sa.String(32), nullable=False),
            sa.Column("label_class", sa.String(120), nullable=True),
            sa.Column("notes", sa.Text(), nullable=False, server_default=""),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.UniqueConstraint("review_item_id", "reviewer", name="uq_v3_review_judgment_per_reviewer"),
        )
        op.create_index("ix_v3_review_judgments_proj", "v3_review_judgments", ["project_id", "review_item_id"])

    if not _has_table(bind, "v3_training_dispatches"):
        op.create_table(
            "v3_training_dispatches",
            sa.Column("id", sa.String(64), primary_key=True),
            sa.Column("project_id", sa.String(64), nullable=False, server_default="default"),
            sa.Column("name", sa.String(160), nullable=False),
            sa.Column("provider", sa.String(32), nullable=False, server_default="local_cli"),
            sa.Column("vcs_ref", sa.String(120), nullable=False, server_default="HEAD"),
            sa.Column("vcs_commit_id", sa.String(80), nullable=True),
            sa.Column("model_arch", sa.String(120), nullable=False, server_default="rtdetr_l"),
            sa.Column("hyperparams_json", sa.Text(), nullable=False, server_default="{}"),
            sa.Column("generated_spec", sa.Text(), nullable=False, server_default=""),
            sa.Column("webhook_url", sa.Text(), nullable=True),
            sa.Column("status", sa.String(32), nullable=False, server_default="queued"),
            sa.Column("external_job_id", sa.String(128), nullable=True),
            sa.Column("eval_run_id", sa.String(64), nullable=True),
            sa.Column("baseline_run_id", sa.String(64), nullable=True),
            sa.Column("diff_summary_json", sa.Text(), nullable=True),
            sa.Column("created_by", sa.String(120), nullable=False, server_default="local"),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        )
        op.create_index("ix_v3_train_dispatch_proj", "v3_training_dispatches", ["project_id", "created_at"])


def downgrade() -> None:
    bind = op.get_bind()
    for tbl in ("v3_training_dispatches", "v3_review_judgments", "v3_review_comments", "v3_review_items"):
        if _has_table(bind, tbl):
            op.drop_table(tbl)
