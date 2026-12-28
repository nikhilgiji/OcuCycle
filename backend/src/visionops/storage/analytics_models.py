"""SQLAlchemy ORM models for Stage 2 versioned model runs, per-sample predictions & Brain quality scores."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import DateTime, Float, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from visionops.storage.catalog import DEFAULT_PROJECT_ID, V3Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class ModelEvalRunRow(V3Base):
    """Versioned model evaluation / inference run linked to a project (enables SQL run-vs-run diffs)."""

    __tablename__ = "v3_model_runs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), default=DEFAULT_PROJECT_ID, nullable=False, index=True)
    run_name: Mapped[str] = mapped_column(String(160), nullable=False)
    model_name: Mapped[str] = mapped_column(String(160), default="custom-model", nullable=False)
    task_type: Mapped[str] = mapped_column(String(32), default="detection", nullable=False)
    source_commit_id: Mapped[str | None] = mapped_column(String(80), nullable=True)
    iou_threshold: Mapped[float] = mapped_column(Float, default=0.5, nullable=False)
    summary_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "project_id": self.project_id,
            "run_name": self.run_name,
            "model_name": self.model_name,
            "task_type": self.task_type,
            "source_commit_id": self.source_commit_id,
            "iou_threshold": self.iou_threshold,
            "summary": json.loads(self.summary_json or "{}"),
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class SamplePredictionRow(V3Base):
    """Per-sample predictions, GT boxes/polygons, and TP/FP/FN + TIDE error tags for fast Catalog overlays & drill-down."""

    __tablename__ = "v3_sample_predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[str] = mapped_column(String(64), default=DEFAULT_PROJECT_ID, nullable=False)
    run_id: Mapped[str] = mapped_column(String(64), nullable=False)
    root_alias: Mapped[str] = mapped_column(String(64), default="output", nullable=False)
    relative_path: Mapped[str] = mapped_column(Text, nullable=False)
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    tp_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    fp_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    fn_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    avg_confidence: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    error_types_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    gt_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    predictions_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    slices_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    __table_args__ = (
        UniqueConstraint("project_id", "run_id", "relative_path", name="uq_v3_sample_pred_key"),
        Index("ix_v3_sample_pred_run", "project_id", "run_id"),
        Index("ix_v3_sample_pred_errors", "project_id", "run_id", "fp_count", "fn_count"),
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "project_id": self.project_id,
            "run_id": self.run_id,
            "root_alias": self.root_alias,
            "relative_path": self.relative_path,
            "width": self.width,
            "height": self.height,
            "tp_count": self.tp_count,
            "fp_count": self.fp_count,
            "fn_count": self.fn_count,
            "avg_confidence": self.avg_confidence,
            "error_types": json.loads(self.error_types_json or "[]"),
            "gt": json.loads(self.gt_json or "[]"),
            "predictions": json.loads(self.predictions_json or "[]"),
            "slices": json.loads(self.slices_json or "[]"),
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class SampleQualityRow(V3Base):
    """Auto-computed per-sample Brain Quality & visual metadata for DuckDB live facets and sorting."""

    __tablename__ = "v3_sample_quality"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[str] = mapped_column(String(64), default=DEFAULT_PROJECT_ID, nullable=False)
    root_alias: Mapped[str] = mapped_column(String(64), default="output", nullable=False)
    relative_path: Mapped[str] = mapped_column(Text, nullable=False)
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    aspect_ratio: Mapped[float | None] = mapped_column(Float, nullable=True)
    blur_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    brightness: Mapped[float | None] = mapped_column(Float, nullable=True)
    uniqueness: Mapped[float | None] = mapped_column(Float, nullable=True)
    representativeness: Mapped[float | None] = mapped_column(Float, nullable=True)
    hardness: Mapped[float | None] = mapped_column(Float, nullable=True)
    mistakenness: Mapped[float | None] = mapped_column(Float, nullable=True)
    box_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    label_state: Mapped[str] = mapped_column(String(24), default="unlabeled", nullable=False)
    split: Mapped[str] = mapped_column(String(24), default="unassigned", nullable=False)
    classes_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    duplicate_cluster_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    __table_args__ = (
        UniqueConstraint("project_id", "root_alias", "relative_path", name="uq_v3_sample_quality_key"),
        Index("ix_v3_quality_proj_root", "project_id", "root_alias"),
        Index("ix_v3_quality_scores", "project_id", "uniqueness", "hardness", "mistakenness"),
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "project_id": self.project_id,
            "root_alias": self.root_alias,
            "relative_path": self.relative_path,
            "width": self.width,
            "height": self.height,
            "aspect_ratio": self.aspect_ratio,
            "blur_score": self.blur_score,
            "brightness": self.brightness,
            "uniqueness": self.uniqueness,
            "representativeness": self.representativeness,
            "hardness": self.hardness,
            "mistakenness": self.mistakenness,
            "box_count": self.box_count,
            "label_state": self.label_state,
            "split": self.split,
            "classes": json.loads(self.classes_json or "[]"),
            "duplicate_cluster_id": self.duplicate_cluster_id,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }
