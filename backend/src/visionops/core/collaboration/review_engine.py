"""Native Maker-Checker Team Review Queues, Sample/Box Comments, Undo/Redo & Cohen's κ Consensus (Apache-2.0)."""

from __future__ import annotations

import json
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from visionops.storage.catalog import DEFAULT_PROJECT_ID, MediaCatalog, V3Base, configure_sqlite_pragmas
from visionops.storage.collab_models import (
    VALID_REVIEW_STATUSES,
    ReviewCommentRow,
    ReviewItemRow,
    ReviewJudgmentRow,
)

MAX_UNDO_DEPTH = 50


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def compute_cohens_kappa(ratings_a: list[str], ratings_b: list[str]) -> dict[str, Any]:
    """Compute exact unweighted Cohen's κ between two equal-length categorical judgment lists."""
    n = min(len(ratings_a), len(ratings_b))
    if n == 0:
        return {"n_shared": 0, "observed_agreement": 0.0, "chance_agreement": 0.0, "cohens_kappa": None}
    a = ratings_a[:n]
    b = ratings_b[:n]
    p_o = sum(1 for x, y in zip(a, b) if x == y) / n
    ca = Counter(a)
    cb = Counter(b)
    cats = set(ca.keys()) | set(cb.keys())
    p_e = sum((ca[c] / n) * (cb[c] / n) for c in cats)
    if abs(1.0 - p_e) < 1e-12:
        kappa = 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    else:
        kappa = (p_o - p_e) / (1.0 - p_e)
    return {
        "n_shared": n,
        "observed_agreement": round(p_o, 4),
        "chance_agreement": round(p_e, 4),
        "cohens_kappa": round(kappa, 4),
    }


class MakerCheckerReviewStore:
    """SQLite WAL / PostgreSQL backed Maker-Checker review queue with undo/redo & consensus metrics."""

    def __init__(self, catalog: MediaCatalog) -> None:
        self.catalog = catalog
        self.engine = catalog.engine
        configure_sqlite_pragmas(self.engine)
        V3Base.metadata.create_all(self.engine)

    def get_item_project_id(self, item_id: str) -> str | None:
        with Session(self.engine) as session:
            row = session.get(ReviewItemRow, item_id)
            return row.project_id if row is not None else None

    def get_comment_project_id(self, comment_id: str) -> str | None:
        with Session(self.engine) as session:
            row = session.get(ReviewCommentRow, comment_id)
            return row.project_id if row is not None else None

    def enqueue_samples(
        self,
        *,
        project_id: str = DEFAULT_PROJECT_ID,
        root_alias: str = "output",
        relative_paths: list[str],
        initial_status: str = "needs_review",
        assignee: str | None = None,
        priority: int = 0,
        labels_by_path: dict[str, list[dict[str, Any]]] | None = None,
        actor: str = "local",
    ) -> dict[str, Any]:
        st = initial_status.strip().lower()
        if st not in VALID_REVIEW_STATUSES:
            raise ValueError(f"Invalid review status: {initial_status!r}. Allowed: {VALID_REVIEW_STATUSES}")
        cleaned = list(dict.fromkeys(p.replace("\\", "/").strip() for p in relative_paths if p.strip()))
        if not cleaned:
            raise ValueError("Provide at least one relative_path to enqueue")

        now = _utcnow()
        created = 0
        updated = 0
        items_out: list[dict[str, Any]] = []
        with Session(self.engine) as session:
            existing = session.scalars(
                select(ReviewItemRow).where(
                    ReviewItemRow.project_id == project_id,
                    ReviewItemRow.root_alias == root_alias,
                    ReviewItemRow.relative_path.in_(cleaned),
                )
            ).all()
            by_path = {r.relative_path: r for r in existing}
            for rel in cleaned:
                row = by_path.get(rel)
                lbls = (labels_by_path or {}).get(rel)
                if row is None:
                    row = ReviewItemRow(
                        id=f"rev_{uuid.uuid4().hex[:14]}",
                        project_id=project_id,
                        root_alias=root_alias,
                        relative_path=rel,
                        status=st,
                        assignee=assignee,
                        priority=priority,
                        labels_json=json.dumps(lbls or []),
                        history_json="[]",
                        redo_json="[]",
                        updated_by=actor,
                        created_at=now,
                        updated_at=now,
                    )
                    session.add(row)
                    created += 1
                else:
                    if assignee is not None:
                        row.assignee = assignee
                    if priority:
                        row.priority = priority
                    if lbls is not None:
                        self._push_history(row, actor=actor, action="labels_enqueued")
                        row.labels_json = json.dumps(lbls)
                    row.updated_by = actor
                    row.updated_at = now
                    updated += 1
                items_out.append(row.to_dict())
            session.commit()
        return {"project_id": project_id, "created": created, "updated": updated, "items": items_out}

    @staticmethod
    def _push_history(row: ReviewItemRow, *, actor: str, action: str) -> None:
        hist: list[dict[str, Any]] = json.loads(row.history_json or "[]")
        hist.append(
            {
                "status": row.status,
                "assignee": row.assignee,
                "reviewer": row.reviewer,
                "labels": json.loads(row.labels_json or "[]"),
                "actor": actor,
                "action": action,
                "ts": _utcnow().isoformat(),
            }
        )
        if len(hist) > MAX_UNDO_DEPTH:
            hist = hist[-MAX_UNDO_DEPTH:]
        row.history_json = json.dumps(hist)
        row.redo_json = "[]"

    def list_queue(
        self,
        *,
        project_id: str = DEFAULT_PROJECT_ID,
        status: str | None = None,
        assignee: str | None = None,
        limit: int = 200,
    ) -> dict[str, Any]:
        with Session(self.engine) as session:
            q = select(ReviewItemRow).where(ReviewItemRow.project_id == project_id)
            if status and status != "all":
                q = q.where(ReviewItemRow.status == status)
            if assignee:
                q = q.where(ReviewItemRow.assignee == assignee)
            rows = session.scalars(
                q.order_by(ReviewItemRow.priority.desc(), ReviewItemRow.updated_at.desc()).limit(max(1, min(limit, 1000)))
            ).all()

            # Status summary counts across project
            counts_raw = session.execute(
                select(ReviewItemRow.status, func.count(ReviewItemRow.id))
                .where(ReviewItemRow.project_id == project_id)
                .group_by(ReviewItemRow.status)
            ).all()
            status_counts = {s: 0 for s in VALID_REVIEW_STATUSES}
            for st_k, cnt in counts_raw:
                status_counts[str(st_k)] = int(cnt)

            item_ids = [r.id for r in rows]
            c_counts: dict[str, int] = {}
            if item_ids:
                cc_raw = session.execute(
                    select(ReviewCommentRow.review_item_id, func.count(ReviewCommentRow.id))
                    .where(ReviewCommentRow.review_item_id.in_(item_ids))
                    .group_by(ReviewCommentRow.review_item_id)
                ).all()
                c_counts = {str(k): int(v) for k, v in cc_raw}

            return {
                "project_id": project_id,
                "status_counts": status_counts,
                "total": sum(status_counts.values()),
                "items": [r.to_dict(comment_count=c_counts.get(r.id, 0)) for r in rows],
            }

    def update_item(
        self,
        review_item_id: str,
        *,
        status: str | None = None,
        assignee: str | None = None,
        reviewer: str | None = None,
        labels: list[dict[str, Any]] | None = None,
        priority: int | None = None,
        actor: str = "local",
    ) -> dict[str, Any]:
        with Session(self.engine) as session:
            row = session.get(ReviewItemRow, review_item_id)
            if row is None:
                raise KeyError(f"Review item not found: {review_item_id!r}")
            if status is not None and status not in VALID_REVIEW_STATUSES:
                raise ValueError(f"Invalid status: {status!r}. Allowed: {VALID_REVIEW_STATUSES}")

            self._push_history(row, actor=actor, action=f"update:{status or 'edit'}")
            if status is not None:
                row.status = status
                if status in {"approved", "changes_requested"} and not reviewer:
                    row.reviewer = actor
            if assignee is not None:
                row.assignee = assignee.strip() or None
            if reviewer is not None:
                row.reviewer = reviewer.strip() or None
            if labels is not None:
                row.labels_json = json.dumps(labels)
            if priority is not None:
                row.priority = int(priority)
            row.updated_by = actor
            row.updated_at = _utcnow()
            session.commit()
            session.refresh(row)
            return row.to_dict()

    def undo(self, review_item_id: str, *, actor: str = "local") -> dict[str, Any]:
        with Session(self.engine) as session:
            row = session.get(ReviewItemRow, review_item_id)
            if row is None:
                raise KeyError(f"Review item not found: {review_item_id!r}")
            hist: list[dict[str, Any]] = json.loads(row.history_json or "[]")
            if not hist:
                raise ValueError("Nothing to undo on this review item")
            redo: list[dict[str, Any]] = json.loads(row.redo_json or "[]")
            redo.append(
                {
                    "status": row.status,
                    "assignee": row.assignee,
                    "reviewer": row.reviewer,
                    "labels": json.loads(row.labels_json or "[]"),
                    "actor": actor,
                    "ts": _utcnow().isoformat(),
                }
            )
            prev = hist.pop()
            row.status = str(prev.get("status") or row.status)
            row.assignee = prev.get("assignee")
            row.reviewer = prev.get("reviewer")
            row.labels_json = json.dumps(prev.get("labels") or [])
            row.history_json = json.dumps(hist)
            row.redo_json = json.dumps(redo[-MAX_UNDO_DEPTH:])
            row.updated_by = actor
            row.updated_at = _utcnow()
            session.commit()
            session.refresh(row)
            return row.to_dict()

    def redo(self, review_item_id: str, *, actor: str = "local") -> dict[str, Any]:
        with Session(self.engine) as session:
            row = session.get(ReviewItemRow, review_item_id)
            if row is None:
                raise KeyError(f"Review item not found: {review_item_id!r}")
            redo: list[dict[str, Any]] = json.loads(row.redo_json or "[]")
            if not redo:
                raise ValueError("Nothing to redo on this review item")
            hist: list[dict[str, Any]] = json.loads(row.history_json or "[]")
            hist.append(
                {
                    "status": row.status,
                    "assignee": row.assignee,
                    "reviewer": row.reviewer,
                    "labels": json.loads(row.labels_json or "[]"),
                    "actor": actor,
                    "ts": _utcnow().isoformat(),
                }
            )
            nxt = redo.pop()
            row.status = str(nxt.get("status") or row.status)
            row.assignee = nxt.get("assignee")
            row.reviewer = nxt.get("reviewer")
            row.labels_json = json.dumps(nxt.get("labels") or [])
            row.history_json = json.dumps(hist[-MAX_UNDO_DEPTH:])
            row.redo_json = json.dumps(redo)
            row.updated_by = actor
            row.updated_at = _utcnow()
            session.commit()
            session.refresh(row)
            return row.to_dict()

    def add_comment(
        self,
        *,
        project_id: str,
        review_item_id: str,
        author: str,
        body: str,
        parent_comment_id: str | None = None,
        anchor_box_xyxy: list[float] | None = None,
    ) -> dict[str, Any]:
        clean_body = body.strip()
        if not clean_body:
            raise ValueError("Comment body cannot be empty")
        with Session(self.engine) as session:
            item = session.get(ReviewItemRow, review_item_id)
            if item is None:
                raise KeyError(f"Review item not found: {review_item_id!r}")
            c = ReviewCommentRow(
                id=f"cmt_{uuid.uuid4().hex[:14]}",
                project_id=project_id,
                review_item_id=review_item_id,
                parent_comment_id=parent_comment_id,
                author=author,
                body=clean_body,
                anchor_box_xyxy_json=json.dumps([float(v) for v in anchor_box_xyxy]) if anchor_box_xyxy else None,
                resolved=False,
                created_at=_utcnow(),
            )
            session.add(c)
            session.commit()
            session.refresh(c)
            return c.to_dict()

    def list_comments(self, review_item_id: str) -> list[dict[str, Any]]:
        with Session(self.engine) as session:
            rows = session.scalars(
                select(ReviewCommentRow)
                .where(ReviewCommentRow.review_item_id == review_item_id)
                .order_by(ReviewCommentRow.created_at.asc())
            ).all()
            return [r.to_dict() for r in rows]

    def resolve_comment(self, comment_id: str, *, resolved: bool = True) -> dict[str, Any]:
        with Session(self.engine) as session:
            row = session.get(ReviewCommentRow, comment_id)
            if row is None:
                raise KeyError(f"Comment not found: {comment_id!r}")
            row.resolved = bool(resolved)
            session.commit()
            session.refresh(row)
            return row.to_dict()

    def record_judgment(
        self,
        *,
        project_id: str,
        review_item_id: str,
        reviewer: str,
        decision: str,
        label_class: str | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        dec = decision.strip().lower()
        if dec not in {"approved", "changes_requested", "rejected"}:
            raise ValueError("decision must be one of: approved, changes_requested, rejected")
        rev_name = reviewer.strip() or "local"
        with Session(self.engine) as session:
            item = session.get(ReviewItemRow, review_item_id)
            if item is None:
                raise KeyError(f"Review item not found: {review_item_id!r}")
            existing = session.scalar(
                select(ReviewJudgmentRow).where(
                    ReviewJudgmentRow.review_item_id == review_item_id,
                    ReviewJudgmentRow.reviewer == rev_name,
                )
            )
            if existing is None:
                existing = ReviewJudgmentRow(
                    id=f"jdg_{uuid.uuid4().hex[:14]}",
                    project_id=project_id,
                    review_item_id=review_item_id,
                    reviewer=rev_name,
                    decision=dec,
                    label_class=label_class,
                    notes=notes,
                    created_at=_utcnow(),
                )
                session.add(existing)
            else:
                existing.decision = dec
                existing.label_class = label_class
                existing.notes = notes
                existing.created_at = _utcnow()
            session.commit()
            session.refresh(existing)
            return existing.to_dict()

    def compute_consensus(self, *, project_id: str = DEFAULT_PROJECT_ID) -> dict[str, Any]:
        """Compute multi-reviewer pairwise Cohen's κ matrix, overall agreement & disagreement list."""
        with Session(self.engine) as session:
            rows = session.scalars(
                select(ReviewJudgmentRow).where(ReviewJudgmentRow.project_id == project_id)
            ).all()
            item_rows = session.scalars(
                select(ReviewItemRow).where(ReviewItemRow.project_id == project_id)
            ).all()
        path_by_id = {r.id: r.relative_path for r in item_rows}

        by_item: dict[str, dict[str, str]] = defaultdict(dict)
        reviewers_set: set[str] = set()
        for r in rows:
            by_item[r.review_item_id][r.reviewer] = r.decision
            reviewers_set.add(r.reviewer)

        reviewers = sorted(reviewers_set)
        pairwise: list[dict[str, Any]] = []
        kappas: list[float] = []
        for ra, rb in combinations(reviewers, 2):
            vals_a: list[str] = []
            vals_b: list[str] = []
            for _iid, decs in by_item.items():
                if ra in decs and rb in decs:
                    vals_a.append(decs[ra])
                    vals_b.append(decs[rb])
            if vals_a:
                stats = compute_cohens_kappa(vals_a, vals_b)
                pairwise.append({"reviewer_a": ra, "reviewer_b": rb, **stats})
                if stats["cohens_kappa"] is not None:
                    kappas.append(float(stats["cohens_kappa"]))

        disagreements: list[dict[str, Any]] = []
        multi_reviewed = 0
        unanimous = 0
        for iid, decs in by_item.items():
            if len(decs) >= 2:
                multi_reviewed += 1
                if len(set(decs.values())) == 1:
                    unanimous += 1
                else:
                    disagreements.append(
                        {
                            "review_item_id": iid,
                            "relative_path": path_by_id.get(iid, iid),
                            "judgments": decs,
                        }
                    )

        mean_kappa = round(sum(kappas) / len(kappas), 4) if kappas else None
        interpretation = (
            "Insufficient overlapping judgments (need >= 2 reviewers on shared items)"
            if mean_kappa is None
            else (
                "Almost perfect agreement"
                if mean_kappa >= 0.81
                else "Substantial agreement"
                if mean_kappa >= 0.61
                else "Moderate agreement"
                if mean_kappa >= 0.41
                else "Fair / Low agreement — review guidelines recommended"
            )
        )
        return {
            "project_id": project_id,
            "total_judgments": len(rows),
            "reviewers": reviewers,
            "multi_reviewed_items": multi_reviewed,
            "unanimous_items": unanimous,
            "unanimous_rate": round(unanimous / multi_reviewed, 4) if multi_reviewed else None,
            "mean_cohens_kappa": mean_kappa,
            "interpretation": interpretation,
            "pairwise_kappa": pairwise,
            "disagreements": disagreements[:50],
        }
