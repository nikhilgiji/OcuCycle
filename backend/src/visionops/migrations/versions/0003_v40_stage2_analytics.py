"""Stage 2 analytics schema: versioned model runs, per-sample predictions & Brain quality scores.

Revision ID: 0003_v40_stage2_analytics
Revises: 0002_v36_stage1
Create Date: 2026-12-27
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

from visionops.storage.analytics_models import (
    ModelEvalRunRow,
    SamplePredictionRow,
    SampleQualityRow,
)

revision = "0003_v40_stage2_analytics"
down_revision = "0002_v36_stage1"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    for model in (ModelEvalRunRow, SamplePredictionRow, SampleQualityRow):
        model.__table__.create(bind=bind, checkfirst=True)


def downgrade() -> None:
    bind = op.get_bind()
    insp = sa.inspect(bind)
    existing = set(insp.get_table_names())
    for tbl in ("v3_sample_quality", "v3_sample_predictions", "v3_model_runs"):
        if tbl in existing:
            op.drop_table(tbl)
