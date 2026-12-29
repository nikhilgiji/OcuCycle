"""V3.0 Phase 3B — Immutable Dataset Split Versioning & Pipeline DAG Versioning Store.

Built for million-scale reproducibility:
- Independent train / val / test split versioning (train@vN, val@vM, test@vK)
- Streaming chunked ingestion from MediaCatalog filters (O(chunk_size) RAM, no path caps)
- SQL-native set diffs between any two split versions without loading millions of paths into RAM
- Immutable composite Dataset Snapshots with deterministic SHA-256 content hashes & 1-click export
- Immutable Pipeline DAG Definition Versions capturing resolved runtime dependency versions,
  full execution lineage (linked to dataset snapshot hash), version diffing, and 1-click rollback
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import random
import re
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import (
    BigInteger,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    select,
)
from sqlalchemy.orm import Mapped, Session, mapped_column

from visionops import __version__ as VISIONOPS_VERSION
from visionops.config import Settings
from visionops.storage.catalog import (
    DEFAULT_PROJECT_ID,
    AssetQueryFilter,
    MediaCatalog,
    V3Base,
    configure_sqlite_pragmas,
    decode_cursor,
    encode_cursor,
)

VALID_SPLITS = ("train", "val", "test")
_SLUG_RE = re.compile(r"[^a-z0-9-]+")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _slugify(name: str, fallback_prefix: str = "item") -> str:
    slug = _SLUG_RE.sub("-", name.strip().lower()).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    return (slug or f"{fallback_prefix}-{uuid.uuid4().hex[:8]}")[:64]


def _sha256_json(data: Any) -> str:
    raw = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def capture_runtime_dependencies() -> dict[str, Any]:
    """Capture resolved runtime & library versions for reproducible pipeline lineage."""
    pkgs = [
        "fastapi",
        "pydantic",
        "sqlalchemy",
        "pillow",
        "numpy",
        "opencv-python",
        "torch",
        "transformers",
        "onnx",
        "onnxruntime",
    ]
    resolved: dict[str, str | None] = {
        "visionops": VISIONOPS_VERSION,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "ffmpeg_available": "yes" if shutil.which("ffmpeg") else "no",
    }
    for pkg in pkgs:
        try:
            resolved[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            resolved[pkg] = None
    return resolved


# ==========================================================================
# ORM Models (Shared V3Base -> SQLite WAL or PostgreSQL)
# ==========================================================================
class DatasetRow(V3Base):
    __tablename__ = "v3_datasets"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), default=DEFAULT_PROJECT_ID, nullable=False, index=True)
    slug: Mapped[str] = mapped_column(String(64), nullable=False)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    __table_args__ = (UniqueConstraint("project_id", "slug", name="uq_v3_dataset_slug"),)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "project_id": self.project_id,
            "slug": self.slug,
            "name": self.name,
            "description": self.description,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class SplitVersionRow(V3Base):
    __tablename__ = "v3_split_versions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    dataset_id: Mapped[str] = mapped_column(String(36), ForeignKey("v3_datasets.id", ondelete="CASCADE"), nullable=False)
    split_name: Mapped[str] = mapped_column(String(16), nullable=False)  # train | val | test
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    parent_version_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    item_count: Mapped[int] = mapped_column(BigInteger, default=0, nullable=False)
    total_bytes: Mapped[int] = mapped_column(BigInteger, default=0, nullable=False)
    source_filter_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    __table_args__ = (
        UniqueConstraint("dataset_id", "split_name", "version_number", name="uq_v3_split_ver"),
        Index("ix_v3_split_ver_lookup", "dataset_id", "split_name", "version_number"),
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "dataset_id": self.dataset_id,
            "split_name": self.split_name,
            "version_number": self.version_number,
            "ref": f"{self.split_name}@v{self.version_number}",
            "parent_version_id": self.parent_version_id,
            "content_hash": self.content_hash,
            "item_count": self.item_count,
            "total_bytes": self.total_bytes,
            "source_filter": json.loads(self.source_filter_json or "{}"),
            "notes": self.notes,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class SplitItemRow(V3Base):
    __tablename__ = "v3_split_items"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    split_version_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("v3_split_versions.id", ondelete="CASCADE"), nullable=False
    )
    asset_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    root_alias: Mapped[str] = mapped_column(String(32), default="output", nullable=False)
    relative_path: Mapped[str] = mapped_column(Text, nullable=False)
    size_bytes: Mapped[int] = mapped_column(BigInteger, default=0, nullable=False)
    mtime_ns: Mapped[int] = mapped_column(BigInteger, default=0, nullable=False)
    item_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    annotation_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    annotation_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)

    __table_args__ = (
        Index("ix_v3_split_items_ver_id", "split_version_id", "id"),
        Index("ix_v3_split_items_ver_path", "split_version_id", "relative_path"),
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "split_version_id": self.split_version_id,
            "asset_id": self.asset_id,
            "root_alias": self.root_alias,
            "relative_path": self.relative_path,
            "size_bytes": self.size_bytes,
            "mtime_ns": self.mtime_ns,
            "item_hash": self.item_hash,
            "annotation": json.loads(self.annotation_json) if self.annotation_json else None,
            "annotation_hash": self.annotation_hash,
        }


class DatasetSnapshotRow(V3Base):
    __tablename__ = "v3_dataset_snapshots"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    dataset_id: Mapped[str] = mapped_column(String(36), ForeignKey("v3_datasets.id", ondelete="CASCADE"), nullable=False)
    tag: Mapped[str] = mapped_column(String(80), nullable=False)
    train_split_version_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    val_split_version_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    test_split_version_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    snapshot_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    __table_args__ = (UniqueConstraint("dataset_id", "tag", name="uq_v3_snapshot_tag"),)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "dataset_id": self.dataset_id,
            "tag": self.tag,
            "train_split_version_id": self.train_split_version_id,
            "val_split_version_id": self.val_split_version_id,
            "test_split_version_id": self.test_split_version_id,
            "snapshot_hash": self.snapshot_hash,
            "notes": self.notes,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class PipelineDefinitionRow(V3Base):
    __tablename__ = "v3_pipeline_definitions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), default=DEFAULT_PROJECT_ID, nullable=False, index=True)
    slug: Mapped[str] = mapped_column(String(64), nullable=False)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    active_version_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    __table_args__ = (UniqueConstraint("project_id", "slug", name="uq_v3_pipeline_slug"),)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "project_id": self.project_id,
            "slug": self.slug,
            "name": self.name,
            "description": self.description,
            "active_version_id": self.active_version_id,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class PipelineVersionRow(V3Base):
    __tablename__ = "v3_pipeline_versions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    pipeline_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("v3_pipeline_definitions.id", ondelete="CASCADE"), nullable=False
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    spec_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    stages_json: Mapped[str] = mapped_column(Text, nullable=False)
    config_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    dependencies_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    __table_args__ = (
        UniqueConstraint("pipeline_id", "version_number", name="uq_v3_pipeline_ver"),
        Index("ix_v3_pipeline_ver_lookup", "pipeline_id", "version_number"),
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "pipeline_id": self.pipeline_id,
            "version_number": self.version_number,
            "ref": f"v{self.version_number}",
            "spec_hash": self.spec_hash,
            "stages": json.loads(self.stages_json or "[]"),
            "config": json.loads(self.config_json or "{}"),
            "dependencies": json.loads(self.dependencies_json or "{}"),
            "notes": self.notes,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class PipelineRunRow(V3Base):
    __tablename__ = "v3_pipeline_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), default=DEFAULT_PROJECT_ID, nullable=False, index=True)
    pipeline_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("v3_pipeline_definitions.id", ondelete="CASCADE"), nullable=False
    )
    pipeline_version_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("v3_pipeline_versions.id", ondelete="CASCADE"), nullable=False
    )
    dataset_snapshot_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    input_hash: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="completed", nullable=False)
    output_root_alias: Mapped[str] = mapped_column(String(32), default="output", nullable=False)
    output_relative_dir: Mapped[str] = mapped_column(Text, default="", nullable=False)
    artifacts_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    stage_metrics_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    elapsed_seconds: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (Index("ix_v3_pipeline_runs_lookup", "pipeline_id", "started_at"),)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "project_id": self.project_id,
            "pipeline_id": self.pipeline_id,
            "pipeline_version_id": self.pipeline_version_id,
            "dataset_snapshot_id": self.dataset_snapshot_id,
            "input_hash": self.input_hash,
            "status": self.status,
            "output_root_alias": self.output_root_alias,
            "output_relative_dir": self.output_relative_dir,
            "artifacts": json.loads(self.artifacts_json or "[]"),
            "stage_metrics": json.loads(self.stage_metrics_json or "[]"),
            "elapsed_seconds": round(self.elapsed_seconds, 4),
            "error_message": self.error_message,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
        }


# ==========================================================================
# Store Service
# ==========================================================================
class VersioningStore:
    """Durable store for independent dataset split versioning and pipeline DAG versioning."""

    def __init__(self, settings: Settings, catalog: MediaCatalog) -> None:
        self.settings = settings
        self.catalog = catalog
        self.engine = catalog.engine
        configure_sqlite_pragmas(self.engine)
        V3Base.metadata.create_all(self.engine)

    # Ownership lookup helpers for object-level RBAC (S01)
    def get_split_version_project_id(self, split_version_id: str) -> str | None:
        with Session(self.engine) as session:
            sv = session.get(SplitVersionRow, split_version_id)
            if sv is None:
                return None
            ds = session.get(DatasetRow, sv.dataset_id)
            return ds.project_id if ds is not None else None

    def get_snapshot_project_id(self, snapshot_id: str) -> str | None:
        with Session(self.engine) as session:
            snap = session.get(DatasetSnapshotRow, snapshot_id)
            if snap is None:
                return None
            ds = session.get(DatasetRow, snap.dataset_id)
            return ds.project_id if ds is not None else None

    def get_pipeline_project_id(self, pipeline_id: str) -> str | None:
        with Session(self.engine) as session:
            p = session.get(PipelineDefinitionRow, pipeline_id)
            return p.project_id if p is not None else None

    def get_pipeline_version_project_id(self, version_id: str) -> str | None:
        with Session(self.engine) as session:
            pv = session.get(PipelineVersionRow, version_id)
            if pv is None:
                return None
            p = session.get(PipelineDefinitionRow, pv.pipeline_id)
            return p.project_id if p is not None else None

    # ------------------------------------------------------------------
    # Dataset & Independent Split Versioning (Area 4)
    # ------------------------------------------------------------------
    def create_dataset(self, project_id: str, name: str, *, slug: str | None = None, description: str = "") -> dict[str, Any]:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Dataset name must not be empty")
        clean_slug = _slugify(slug or clean_name, "dataset")
        with Session(self.engine) as session:
            existing = session.scalar(
                select(DatasetRow).where(DatasetRow.project_id == project_id, DatasetRow.slug == clean_slug)
            )
            if existing:
                raise ValueError(f"Dataset {clean_slug!r} already exists in project {project_id!r}")
            row = DatasetRow(
                id=str(uuid.uuid4()),
                project_id=project_id,
                slug=clean_slug,
                name=clean_name,
                description=description.strip(),
            )
            session.add(row)
            session.commit()
            session.refresh(row)
            return self._enrich_dataset(session, row)

    def _enrich_dataset(self, session: Session, row: DatasetRow) -> dict[str, Any]:
        d = row.to_dict()
        latest_splits: dict[str, dict[str, Any] | None] = {s: None for s in VALID_SPLITS}
        for s in VALID_SPLITS:
            sv = session.scalar(
                select(SplitVersionRow)
                .where(SplitVersionRow.dataset_id == row.id, SplitVersionRow.split_name == s)
                .order_by(SplitVersionRow.version_number.desc())
                .limit(1)
            )
            if sv:
                latest_splits[s] = sv.to_dict()
        snap_count = int(
            session.scalar(select(func.count(DatasetSnapshotRow.id)).where(DatasetSnapshotRow.dataset_id == row.id)) or 0
        )
        d["latest_splits"] = latest_splits
        d["snapshot_count"] = snap_count
        return d

    def list_datasets(self, project_id: str = DEFAULT_PROJECT_ID) -> list[dict[str, Any]]:
        with Session(self.engine) as session:
            rows = session.scalars(
                select(DatasetRow).where(DatasetRow.project_id == project_id).order_by(DatasetRow.created_at.desc())
            ).all()
            return [self._enrich_dataset(session, r) for r in rows]

    def get_dataset(self, dataset_id: str) -> dict[str, Any] | None:
        with Session(self.engine) as session:
            row = session.get(DatasetRow, dataset_id)
            return self._enrich_dataset(session, row) if row else None

    def create_split_version(
        self,
        dataset_id: str,
        split_name: str,
        *,
        items: list[dict[str, Any]] | None = None,
        catalog_filter: AssetQueryFilter | None = None,
        annotations_by_path: dict[str, Any] | None = None,
        notes: str = "",
        batch_size: int = 2500,
    ) -> dict[str, Any]:
        """Mint a new immutable version for a single split (train@vN / val@vM / test@vK).

        Accepts either explicit items OR a streaming MediaCatalog filter (for million-scale splits).
        """
        if split_name not in VALID_SPLITS:
            raise ValueError(f"split_name must be one of {VALID_SPLITS}")

        ann_map = annotations_by_path or {}
        with Session(self.engine) as session:
            ds = session.get(DatasetRow, dataset_id)
            if not ds:
                raise ValueError(f"Unknown dataset: {dataset_id!r}")
            prev = session.scalar(
                select(SplitVersionRow)
                .where(SplitVersionRow.dataset_id == dataset_id, SplitVersionRow.split_name == split_name)
                .order_by(SplitVersionRow.version_number.desc())
                .limit(1)
            )
            next_ver = (prev.version_number + 1) if prev else 1
            parent_id = prev.id if prev else None
            ver_id = str(uuid.uuid4())

            # Reserve header row first
            sv = SplitVersionRow(
                id=ver_id,
                dataset_id=dataset_id,
                split_name=split_name,
                version_number=next_ver,
                parent_version_id=parent_id,
                content_hash="pending",
                item_count=0,
                total_bytes=0,
                source_filter_json=json.dumps(
                    {
                        "root_alias": catalog_filter.root_alias,
                        "media_type": catalog_filter.media_type,
                        "parent_dir": catalog_filter.parent_dir,
                        "q": catalog_filter.q,
                    }
                    if catalog_filter
                    else {"mode": "explicit_items"},
                    sort_keys=True,
                ),
                notes=notes.strip(),
            )
            session.add(sv)
            session.commit()

        # Stream-insert membership rows in O(batch_size) RAM and compute deterministic content hash
        hasher = hashlib.sha256()
        total_items = 0
        total_bytes = 0

        def _flush(chunk_dicts: list[dict[str, Any]]) -> None:
            nonlocal total_items, total_bytes
            if not chunk_dicts:
                return
            rows_to_insert: list[dict[str, Any]] = []
            for it in chunk_dicts:
                rel = str(it["relative_path"]).replace("\\", "/")
                sz = int(it.get("size_bytes", 0))
                mt = int(it.get("mtime_ns", 0))
                ann_obj = it.get("annotation", ann_map.get(rel))
                ann_json = json.dumps(ann_obj, sort_keys=True, separators=(",", ":")) if ann_obj is not None else None
                ann_hash = hashlib.sha256(ann_json.encode("utf-8")).hexdigest() if ann_json else None
                item_hash = hashlib.sha256(f"{rel}|{sz}|{mt}|{ann_hash or ''}".encode("utf-8")).hexdigest()
                hasher.update(item_hash.encode("ascii"))
                total_items += 1
                total_bytes += sz
                rows_to_insert.append(
                    {
                        "split_version_id": ver_id,
                        "asset_id": it.get("id") or it.get("asset_id"),
                        "root_alias": str(it.get("root_alias") or (catalog_filter.root_alias if catalog_filter else "output")),
                        "relative_path": rel,
                        "size_bytes": sz,
                        "mtime_ns": mt,
                        "item_hash": item_hash,
                        "annotation_json": ann_json,
                        "annotation_hash": ann_hash,
                    }
                )
            with Session(self.engine) as session:
                session.bulk_insert_mappings(SplitItemRow, rows_to_insert)
                session.commit()

        if catalog_filter is not None:
            for chunk in self.catalog.iter_asset_chunks(catalog_filter, chunk_size=batch_size):
                _flush(chunk)
        elif items is not None:
            sorted_items = sorted(items, key=lambda x: str(x["relative_path"]))
            for idx in range(0, len(sorted_items), batch_size):
                _flush(sorted_items[idx : idx + batch_size])

        content_hash = hasher.hexdigest()
        with Session(self.engine) as session:
            sv = session.get(SplitVersionRow, ver_id)
            assert sv is not None
            sv.content_hash = content_hash
            sv.item_count = total_items
            sv.total_bytes = total_bytes
            ds = session.get(DatasetRow, dataset_id)
            if ds:
                ds.updated_at = _utcnow()
            session.commit()
            session.refresh(sv)
            return sv.to_dict()

    def auto_partition_dataset_from_catalog(
        self,
        dataset_id: str,
        catalog_filter: AssetQueryFilter,
        *,
        train_ratio: float = 0.7,
        val_ratio: float = 0.2,
        test_ratio: float = 0.1,
        seed: int = 42,
        group_by_parent_dir: bool = True,
        snapshot_tag: str | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        """Deterministically partition a catalog slice into independent train/val/test split versions & optional snapshot."""
        total_ratio = train_ratio + val_ratio + test_ratio
        if abs(total_ratio - 1.0) > 1e-4:
            raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")

        buckets: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
        t_cut = train_ratio
        v_cut = train_ratio + val_ratio

        for chunk in self.catalog.iter_asset_chunks(catalog_filter, chunk_size=2500):
            for item in chunk:
                # Deterministic hash partitioning (O(1) memory, works cleanly at 1M+ rows!)
                if group_by_parent_dir and item.get("parent_dir"):
                    key = f"{seed}:{item['parent_dir']}"
                else:
                    # Source stem grouping when frame numbering like clip_00001.jpg is present
                    stem = Path(item["relative_path"]).stem
                    grp = re.sub(r"[_-]\d+$", "", stem) or stem
                    key = f"{seed}:{grp}"
                h_val = int(hashlib.blake2b(key.encode("utf-8"), digest_size=8).hexdigest(), 16) / float(2**64)
                if h_val < t_cut:
                    buckets["train"].append(item)
                elif h_val < v_cut:
                    buckets["val"].append(item)
                else:
                    buckets["test"].append(item)

        # Fallback if grouping put everything in one bucket on tiny test datasets
        total_seen = sum(len(v) for v in buckets.values())
        if total_seen >= 3 and sum(1 for v in buckets.values() if len(v) > 0) == 1:
            all_items = buckets["train"] + buckets["val"] + buckets["test"]
            rng = random.Random(seed)
            rng.shuffle(all_items)
            n_train = max(1, int(round(total_seen * train_ratio)))
            n_val = max(1, int(round(total_seen * val_ratio))) if total_seen - n_train >= 2 else max(0, total_seen - n_train)
            buckets = {
                "train": all_items[:n_train],
                "val": all_items[n_train : n_train + n_val],
                "test": all_items[n_train + n_val :],
            }

        created_splits: dict[str, dict[str, Any]] = {}
        for s in VALID_SPLITS:
            created_splits[s] = self.create_split_version(
                dataset_id,
                s,
                items=buckets[s],
                notes=notes or f"Deterministic {s} partition (seed={seed})",
            )

        snapshot = None
        if snapshot_tag:
            snapshot = self.create_snapshot(
                dataset_id,
                tag=snapshot_tag,
                train_split_version_id=created_splits["train"]["id"],
                val_split_version_id=created_splits["val"]["id"],
                test_split_version_id=created_splits["test"]["id"],
                notes=notes,
            )

        return {"splits": created_splits, "snapshot": snapshot}

    def list_split_versions(self, dataset_id: str, split_name: str | None = None) -> list[dict[str, Any]]:
        with Session(self.engine) as session:
            stmt = select(SplitVersionRow).where(SplitVersionRow.dataset_id == dataset_id)
            if split_name:
                stmt = stmt.where(SplitVersionRow.split_name == split_name)
            stmt = stmt.order_by(SplitVersionRow.split_name.asc(), SplitVersionRow.version_number.desc())
            return [r.to_dict() for r in session.scalars(stmt).all()]

    def list_split_items_keyset(
        self,
        split_version_id: str,
        *,
        cursor: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        limit = max(1, min(limit, 500))
        conds = [SplitItemRow.split_version_id == split_version_id]
        if cursor:
            c = decode_cursor(cursor)
            conds.append(SplitItemRow.id > int(c["id"]))
        with Session(self.engine) as session:
            rows = list(
                session.scalars(
                    select(SplitItemRow).where(*conds).order_by(SplitItemRow.id.asc()).limit(limit + 1)
                ).all()
            )
            has_more = len(rows) > limit
            page = rows[:limit]
            next_cursor = encode_cursor({"id": page[-1].id}) if (has_more and page) else None
            return {
                "split_version_id": split_version_id,
                "count": len(page),
                "has_more": has_more,
                "next_cursor": next_cursor,
                "items": [r.to_dict() for r in page],
            }

    def diff_split_versions(
        self,
        version_a_id: str,
        version_b_id: str,
        *,
        sample_limit: int = 50,
    ) -> dict[str, Any]:
        """SQL-native set diff between two split versions (scalable to 1M+ items)."""
        with Session(self.engine) as session:
            va = session.get(SplitVersionRow, version_a_id)
            vb = session.get(SplitVersionRow, version_b_id)
            if not va or not vb:
                raise ValueError("One or both split versions were not found")

            from sqlalchemy.orm import aliased

            A = aliased(SplitItemRow)
            B = aliased(SplitItemRow)

            # Added in B (present in B, absent in A)
            added_sub = (
                select(B.relative_path)
                .outerjoin(A, (A.split_version_id == version_a_id) & (A.relative_path == B.relative_path))
                .where(B.split_version_id == version_b_id, A.id.is_(None))
            )
            added_count = int(session.scalar(select(func.count()).select_from(added_sub.subquery())) or 0)
            added_samples = list(session.scalars(added_sub.order_by(B.relative_path.asc()).limit(sample_limit)).all())

            # Removed from A (present in A, absent in B)
            removed_sub = (
                select(A.relative_path)
                .outerjoin(B, (B.split_version_id == version_b_id) & (B.relative_path == A.relative_path))
                .where(A.split_version_id == version_a_id, B.id.is_(None))
            )
            removed_count = int(session.scalar(select(func.count()).select_from(removed_sub.subquery())) or 0)
            removed_samples = list(session.scalars(removed_sub.order_by(A.relative_path.asc()).limit(sample_limit)).all())

            # Modified (present in both, item_hash changed — e.g., updated annotation or file content)
            mod_sub = (
                select(B.relative_path)
                .join(A, (A.split_version_id == version_a_id) & (A.relative_path == B.relative_path))
                .where(B.split_version_id == version_b_id, A.item_hash != B.item_hash)
            )
            modified_count = int(session.scalar(select(func.count()).select_from(mod_sub.subquery())) or 0)
            modified_samples = list(session.scalars(mod_sub.order_by(B.relative_path.asc()).limit(sample_limit)).all())

            unchanged_count = max(0, vb.item_count - added_count - modified_count)

            return {
                "from_version": va.to_dict(),
                "to_version": vb.to_dict(),
                "summary": {
                    "added_count": added_count,
                    "removed_count": removed_count,
                    "modified_count": modified_count,
                    "unchanged_count": unchanged_count,
                },
                "samples": {
                    "added": added_samples,
                    "removed": removed_samples,
                    "modified": modified_samples,
                },
            }

    def create_snapshot(
        self,
        dataset_id: str,
        *,
        tag: str,
        train_split_version_id: str | None = None,
        val_split_version_id: str | None = None,
        test_split_version_id: str | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        clean_tag = tag.strip()
        if not clean_tag:
            raise ValueError("Snapshot tag must not be empty")
        with Session(self.engine) as session:
            ds = session.get(DatasetRow, dataset_id)
            if not ds:
                raise ValueError(f"Unknown dataset: {dataset_id!r}")
            dup = session.scalar(
                select(DatasetSnapshotRow).where(
                    DatasetSnapshotRow.dataset_id == dataset_id, DatasetSnapshotRow.tag == clean_tag
                )
            )
            if dup:
                raise ValueError(f"Snapshot tag {clean_tag!r} already exists for dataset {ds.slug!r}")

            def _resolve_latest(split_name: str, explicit_id: str | None) -> SplitVersionRow | None:
                if explicit_id:
                    sv = session.get(SplitVersionRow, explicit_id)
                    if not sv or sv.dataset_id != dataset_id or sv.split_name != split_name:
                        raise ValueError(f"Invalid {split_name} split version: {explicit_id!r}")
                    return sv
                return session.scalar(
                    select(SplitVersionRow)
                    .where(SplitVersionRow.dataset_id == dataset_id, SplitVersionRow.split_name == split_name)
                    .order_by(SplitVersionRow.version_number.desc())
                    .limit(1)
                )

            tr = _resolve_latest("train", train_split_version_id)
            va = _resolve_latest("val", val_split_version_id)
            te = _resolve_latest("test", test_split_version_id)
            if not any((tr, va, te)):
                raise ValueError("Dataset has no split versions to snapshot yet")

            snap_hash = _sha256_json(
                {
                    "dataset": ds.slug,
                    "train": tr.content_hash if tr else None,
                    "val": va.content_hash if va else None,
                    "test": te.content_hash if te else None,
                }
            )
            row = DatasetSnapshotRow(
                id=str(uuid.uuid4()),
                dataset_id=dataset_id,
                tag=clean_tag,
                train_split_version_id=tr.id if tr else None,
                val_split_version_id=va.id if va else None,
                test_split_version_id=te.id if te else None,
                snapshot_hash=snap_hash,
                notes=notes.strip(),
            )
            session.add(row)
            session.commit()
            session.refresh(row)
            return self._enrich_snapshot(session, row)

    def _enrich_snapshot(self, session: Session, row: DatasetSnapshotRow) -> dict[str, Any]:
        d = row.to_dict()
        splits_info: dict[str, dict[str, Any] | None] = {}
        for name, sid in (
            ("train", row.train_split_version_id),
            ("val", row.val_split_version_id),
            ("test", row.test_split_version_id),
        ):
            sv = session.get(SplitVersionRow, sid) if sid else None
            splits_info[name] = sv.to_dict() if sv else None
        d["splits"] = splits_info
        d["total_items"] = sum((s["item_count"] if s else 0) for s in splits_info.values())
        return d

    def list_snapshots(self, dataset_id: str) -> list[dict[str, Any]]:
        with Session(self.engine) as session:
            rows = session.scalars(
                select(DatasetSnapshotRow)
                .where(DatasetSnapshotRow.dataset_id == dataset_id)
                .order_by(DatasetSnapshotRow.created_at.desc())
            ).all()
            return [self._enrich_snapshot(session, r) for r in rows]

    def get_snapshot(self, snapshot_id: str) -> dict[str, Any] | None:
        with Session(self.engine) as session:
            row = session.get(DatasetSnapshotRow, snapshot_id)
            return self._enrich_snapshot(session, row) if row else None

    def export_snapshot_manifest(self, snapshot_id: str, output_relative_dir: str) -> dict[str, Any]:
        """Export a reproducible content-addressed snapshot manifest + per-split JSONL files."""
        with Session(self.engine) as session:
            snap = session.get(DatasetSnapshotRow, snapshot_id)
            if not snap:
                raise ValueError(f"Snapshot {snapshot_id!r} not found")
            ds = session.get(DatasetRow, snap.dataset_id)
            assert ds is not None
            enriched = self._enrich_snapshot(session, snap)

        roots = self.catalog.get_root_manager(ds.project_id)
        out_dir = roots.resolve("output", output_relative_dir, require_writable=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        split_files: dict[str, str] = {}
        for split_name in VALID_SPLITS:
            sid = enriched.get(f"{split_name}_split_version_id")
            if not sid:
                continue
            jsonl_path = out_dir / f"{split_name}.jsonl"
            cursor: str | None = None
            with jsonl_path.open("w", encoding="utf-8") as fh:
                while True:
                    page = self.list_split_items_keyset(sid, cursor=cursor, limit=500)
                    for item in page["items"]:
                        fh.write(json.dumps(item, sort_keys=True) + "\n")
                    if not page["has_more"]:
                        break
                    cursor = page["next_cursor"]
            split_files[split_name] = jsonl_path.name

        manifest_path = out_dir / "snapshot_manifest.json"
        manifest = {
            "schema": "visionops.dataset_snapshot.v3",
            "dataset": ds.to_dict(),
            "snapshot": enriched,
            "split_files": split_files,
            "exported_at_utc": _utcnow().isoformat(),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return {
            "snapshot_id": snapshot_id,
            "snapshot_hash": enriched["snapshot_hash"],
            "output_dir": str(out_dir),
            "manifest_file": str(manifest_path),
            "split_files": split_files,
            "total_items": enriched["total_items"],
        }

    # ------------------------------------------------------------------
    # Pipeline DAG Versioning, Execution Lineage & Rollback (Area 6)
    # ------------------------------------------------------------------
    def create_or_version_pipeline(
        self,
        *,
        project_id: str = DEFAULT_PROJECT_ID,
        name: str,
        slug: str | None = None,
        description: str = "",
        stages: list[dict[str, Any]],
        config: dict[str, Any] | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        """Create a new pipeline definition or append a new immutable version to an existing one."""
        if not stages:
            raise ValueError("Pipeline must define at least one stage")
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Pipeline name must not be empty")
        clean_slug = _slugify(slug or clean_name, "pipeline")
        cfg = config or {}
        deps = capture_runtime_dependencies()
        spec_hash = _sha256_json({"stages": stages, "config": cfg})

        with Session(self.engine) as session:
            pdef = session.scalar(
                select(PipelineDefinitionRow).where(
                    PipelineDefinitionRow.project_id == project_id,
                    PipelineDefinitionRow.slug == clean_slug,
                )
            )
            if pdef is None:
                pdef = PipelineDefinitionRow(
                    id=str(uuid.uuid4()),
                    project_id=project_id,
                    slug=clean_slug,
                    name=clean_name,
                    description=description.strip(),
                )
                session.add(pdef)
                session.flush()
                next_ver = 1
            else:
                last_ver = session.scalar(
                    select(func.max(PipelineVersionRow.version_number)).where(
                        PipelineVersionRow.pipeline_id == pdef.id
                    )
                )
                next_ver = int(last_ver or 0) + 1
                if description.strip():
                    pdef.description = description.strip()
                pdef.updated_at = _utcnow()

            pver = PipelineVersionRow(
                id=str(uuid.uuid4()),
                pipeline_id=pdef.id,
                version_number=next_ver,
                spec_hash=spec_hash,
                stages_json=json.dumps(stages, sort_keys=True),
                config_json=json.dumps(cfg, sort_keys=True),
                dependencies_json=json.dumps(deps, sort_keys=True),
                notes=notes.strip(),
            )
            session.add(pver)
            pdef.active_version_id = pver.id
            session.commit()
            session.refresh(pdef)
            session.refresh(pver)
            return {
                "pipeline": self._enrich_pipeline(session, pdef),
                "version": pver.to_dict(),
            }

    def _enrich_pipeline(self, session: Session, pdef: PipelineDefinitionRow) -> dict[str, Any]:
        d = pdef.to_dict()
        ver_count = int(
            session.scalar(select(func.count(PipelineVersionRow.id)).where(PipelineVersionRow.pipeline_id == pdef.id))
            or 0
        )
        run_count = int(
            session.scalar(select(func.count(PipelineRunRow.id)).where(PipelineRunRow.pipeline_id == pdef.id)) or 0
        )
        active_ver = session.get(PipelineVersionRow, pdef.active_version_id) if pdef.active_version_id else None
        d["version_count"] = ver_count
        d["run_count"] = run_count
        d["active_version"] = active_ver.to_dict() if active_ver else None
        return d

    def list_pipelines(self, project_id: str = DEFAULT_PROJECT_ID) -> list[dict[str, Any]]:
        with Session(self.engine) as session:
            rows = session.scalars(
                select(PipelineDefinitionRow)
                .where(PipelineDefinitionRow.project_id == project_id)
                .order_by(PipelineDefinitionRow.updated_at.desc())
            ).all()
            return [self._enrich_pipeline(session, r) for r in rows]

    def list_pipeline_versions(self, pipeline_id: str) -> list[dict[str, Any]]:
        with Session(self.engine) as session:
            rows = session.scalars(
                select(PipelineVersionRow)
                .where(PipelineVersionRow.pipeline_id == pipeline_id)
                .order_by(PipelineVersionRow.version_number.desc())
            ).all()
            return [r.to_dict() for r in rows]

    def rollback_pipeline(self, pipeline_id: str, target_version_number: int) -> dict[str, Any]:
        """Instant safe rollback of a pipeline's active pointer to any prior immutable version."""
        with Session(self.engine) as session:
            pdef = session.get(PipelineDefinitionRow, pipeline_id)
            if not pdef:
                raise ValueError(f"Pipeline {pipeline_id!r} not found")
            target = session.scalar(
                select(PipelineVersionRow).where(
                    PipelineVersionRow.pipeline_id == pipeline_id,
                    PipelineVersionRow.version_number == target_version_number,
                )
            )
            if not target:
                raise ValueError(f"Version v{target_version_number} not found for pipeline {pdef.slug!r}")
            prev_ver_id = pdef.active_version_id
            pdef.active_version_id = target.id
            pdef.updated_at = _utcnow()
            session.commit()
            session.refresh(pdef)
            return {
                "rolled_back": True,
                "previous_version_id": prev_ver_id,
                "active_version": target.to_dict(),
                "pipeline": self._enrich_pipeline(session, pdef),
            }

    def diff_pipeline_versions(self, version_a_id: str, version_b_id: str) -> dict[str, Any]:
        with Session(self.engine) as session:
            va = session.get(PipelineVersionRow, version_a_id)
            vb = session.get(PipelineVersionRow, version_b_id)
            if not va or not vb:
                raise ValueError("One or both pipeline versions were not found")
            stages_a = json.loads(va.stages_json or "[]")
            stages_b = json.loads(vb.stages_json or "[]")
            cfg_a = json.loads(va.config_json or "{}")
            cfg_b = json.loads(vb.config_json or "{}")
            deps_a = json.loads(va.dependencies_json or "{}")
            deps_b = json.loads(vb.dependencies_json or "{}")

            stage_changes: list[dict[str, Any]] = []
            max_len = max(len(stages_a), len(stages_b))
            for i in range(max_len):
                sa = stages_a[i] if i < len(stages_a) else None
                sb = stages_b[i] if i < len(stages_b) else None
                if sa != sb:
                    stage_changes.append({"stage_index": i, "before": sa, "after": sb})

            config_changes = {
                k: {"before": cfg_a.get(k), "after": cfg_b.get(k)}
                for k in sorted(set(cfg_a) | set(cfg_b))
                if cfg_a.get(k) != cfg_b.get(k)
            }
            dep_changes = {
                k: {"before": deps_a.get(k), "after": deps_b.get(k)}
                for k in sorted(set(deps_a) | set(deps_b))
                if deps_a.get(k) != deps_b.get(k)
            }
            return {
                "from_version": va.to_dict(),
                "to_version": vb.to_dict(),
                "spec_changed": va.spec_hash != vb.spec_hash,
                "stage_changes": stage_changes,
                "config_changes": config_changes,
                "dependency_changes": dep_changes,
            }

    def record_pipeline_run(
        self,
        *,
        project_id: str,
        pipeline_id: str,
        pipeline_version_id: str,
        dataset_snapshot_id: str | None = None,
        input_hash: str = "",
        status: str = "completed",
        output_root_alias: str = "output",
        output_relative_dir: str = "",
        artifacts: list[dict[str, Any]] | None = None,
        stage_metrics: list[dict[str, Any]] | None = None,
        elapsed_seconds: float = 0.0,
        error_message: str | None = None,
    ) -> dict[str, Any]:
        with Session(self.engine) as session:
            row = PipelineRunRow(
                id=str(uuid.uuid4()),
                project_id=project_id,
                pipeline_id=pipeline_id,
                pipeline_version_id=pipeline_version_id,
                dataset_snapshot_id=dataset_snapshot_id,
                input_hash=input_hash,
                status=status,
                output_root_alias=output_root_alias,
                output_relative_dir=output_relative_dir,
                artifacts_json=json.dumps(artifacts or [], sort_keys=True),
                stage_metrics_json=json.dumps(stage_metrics or [], sort_keys=True),
                elapsed_seconds=elapsed_seconds,
                error_message=error_message,
                completed_at=_utcnow(),
            )
            session.add(row)
            session.commit()
            session.refresh(row)
            return row.to_dict()

    def list_pipeline_runs(self, pipeline_id: str, limit: int = 50) -> list[dict[str, Any]]:
        with Session(self.engine) as session:
            rows = session.scalars(
                select(PipelineRunRow)
                .where(PipelineRunRow.pipeline_id == pipeline_id)
                .order_by(PipelineRunRow.started_at.desc())
                .limit(limit)
            ).all()
            return [r.to_dict() for r in rows]
