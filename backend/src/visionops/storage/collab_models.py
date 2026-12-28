"""SQLAlchemy ORM models for Stage 3: Maker-Checker Team Review Queues, Comments,
Multi-Reviewer Cohen's κ Consensus & Closed-Loop External Training Dispatches (Apache-2.0)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import Boolean, DateTime, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from visionops.storage.catalog import DEFAULT_PROJECT_ID, V3Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


VALID_REVIEW_STATUSES = (
    "unlabeled",
    "auto_labeled",
    "needs_review",
    "approved",
    "changes_requested",
)


class ReviewItemRow(V3Base):
    """Maker-Checker review workflow item with full undo/redo state stack."""

    __tablename__ = "v3_review_items"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), default=DEFAULT_PROJECT_ID, nullable=False)
    root_alias: Mapped[str] = mapped_column(String(64), default="output", nullable=False)
    relative_path: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="needs_review", nullable=False)
    assignee: Mapped[str | None] = mapped_column(String(120), nullable=True)
    reviewer: Mapped[str | None] = mapped_column(String(120), nullable=True)
    priority: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    labels_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    history_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    redo_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    updated_by: Mapped[str] = mapped_column(String(120), default="local", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    __table_args__ = (
        UniqueConstraint("project_id", "root_alias", "relative_path", name="uq_v3_review_sample"),
        Index("ix_v3_review_proj_status", "project_id", "status", "priority"),
    )

    def to_dict(self, comment_count: int = 0) -> dict[str, Any]:
        hist = json.loads(self.history_json or "[]")
        redo = json.loads(self.redo_json or "[]")
        return {
            "id": self.id,
            "project_id": self.project_id,
            "root_alias": self.root_alias,
            "relative_path": self.relative_path,
            "status": self.status,
            "assignee": self.assignee,
            "reviewer": self.reviewer,
            "priority": self.priority,
            "labels": json.loads(self.labels_json or "[]"),
            "can_undo": len(hist) > 0,
            "can_redo": len(redo) > 0,
            "history_depth": len(hist),
            "redo_depth": len(redo),
            "comment_count": comment_count,
            "updated_by": self.updated_by,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class ReviewCommentRow(V3Base):
    """Sample-level or bounding-box-anchored threaded review comments."""

    __tablename__ = "v3_review_comments"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), default=DEFAULT_PROJECT_ID, nullable=False)
    review_item_id: Mapped[str] = mapped_column(String(64), nullable=False)
    parent_comment_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    author: Mapped[str] = mapped_column(String(120), default="local", nullable=False)
    body: Mapped[str] = mapped_column(Text, nullable=False)
    anchor_box_xyxy_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    resolved: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    __table_args__ = (Index("ix_v3_review_comments_item", "project_id", "review_item_id", "created_at"),)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "project_id": self.project_id,
            "review_item_id": self.review_item_id,
            "parent_comment_id": self.parent_comment_id,
            "author": self.author,
            "body": self.body,
            "anchor_box_xyxy": json.loads(self.anchor_box_xyxy_json) if self.anchor_box_xyxy_json else None,
            "resolved": self.resolved,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class ReviewJudgmentRow(V3Base):
    """Per-reviewer independent judgments enabling exact multi-reviewer Cohen's κ consensus."""

    __tablename__ = "v3_review_judgments"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), default=DEFAULT_PROJECT_ID, nullable=False)
    review_item_id: Mapped[str] = mapped_column(String(64), nullable=False)
    reviewer: Mapped[str] = mapped_column(String(120), nullable=False)
    decision: Mapped[str] = mapped_column(String(32), nullable=False)  # approved | changes_requested | rejected
    label_class: Mapped[str | None] = mapped_column(String(120), nullable=True)
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    __table_args__ = (
        UniqueConstraint("review_item_id", "reviewer", name="uq_v3_review_judgment_per_reviewer"),
        Index("ix_v3_review_judgments_proj", "project_id", "review_item_id"),
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "project_id": self.project_id,
            "review_item_id": self.review_item_id,
            "reviewer": self.reviewer,
            "decision": self.decision,
            "label_class": self.label_class,
            "notes": self.notes,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class TrainingDispatchRow(V3Base):
    """Closed-loop external training run manifest pinned to a VisionVCS ref (inference-only preserved)."""

    __tablename__ = "v3_training_dispatches"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), default=DEFAULT_PROJECT_ID, nullable=False)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    provider: Mapped[str] = mapped_column(String(32), default="local_cli", nullable=False)
    vcs_ref: Mapped[str] = mapped_column(String(120), default="HEAD", nullable=False)
    vcs_commit_id: Mapped[str | None] = mapped_column(String(80), nullable=True)
    model_arch: Mapped[str] = mapped_column(String(120), default="rtdetr_l", nullable=False)
    hyperparams_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    generated_spec: Mapped[str] = mapped_column(Text, default="", nullable=False)
    webhook_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="queued", nullable=False)
    external_job_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    eval_run_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    baseline_run_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    diff_summary_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_by: Mapped[str] = mapped_column(String(120), default="local", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    __table_args__ = (Index("ix_v3_train_dispatch_proj", "project_id", "created_at"),)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "project_id": self.project_id,
            "name": self.name,
            "provider": self.provider,
            "vcs_ref": self.vcs_ref,
            "vcs_commit_id": self.vcs_commit_id,
            "model_arch": self.model_arch,
            "hyperparams": json.loads(self.hyperparams_json or "{}"),
            "generated_spec": self.generated_spec,
            "webhook_url": self.webhook_url,
            "status": self.status,
            "external_job_id": self.external_job_id,
            "eval_run_id": self.eval_run_id,
            "baseline_run_id": self.baseline_run_id,
            "diff_summary": json.loads(self.diff_summary_json) if self.diff_summary_json else None,
            "created_by": self.created_by,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }
