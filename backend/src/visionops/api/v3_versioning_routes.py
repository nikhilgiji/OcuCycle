"""FastAPI V3.0 Phase 3B Router — Dataset Split Versioning & Pipeline DAG Versioning."""

from __future__ import annotations

import hashlib
import time
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from visionops.api.auth_helpers import ensure_project_object_access
from visionops.config import Settings
from visionops.storage.auth import TeamAuthStore
from visionops.core.pipelines.runner import run_sequential_pipeline
from visionops.storage.catalog import DEFAULT_PROJECT_ID, AssetQueryFilter, MediaCatalog
from visionops.storage.roots import PathSafetyError
from visionops.storage.versioning import VersioningStore


class DatasetCreatePayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    name: str = Field(min_length=1, max_length=120)
    slug: str | None = Field(default=None, max_length=64)
    description: str = Field(default="", max_length=500)


class SplitVersionCreatePayload(BaseModel):
    split_name: Literal["train", "val", "test"]
    # Either stream from catalog filter OR pass explicit items
    root_alias: str = "output"
    media_type: Literal["image", "video", "all"] = "image"
    parent_dir: str = ""
    include_subfolders: bool = True
    q: str = ""
    extension: str = ""
    items: list[dict[str, Any]] | None = None
    annotations_by_path: dict[str, Any] = Field(default_factory=dict)
    notes: str = ""


class AutoPartitionPayload(BaseModel):
    root_alias: str = "output"
    media_type: Literal["image", "video", "all"] = "image"
    parent_dir: str = ""
    include_subfolders: bool = True
    q: str = ""
    extension: str = ""
    train_ratio: float = Field(default=0.7, ge=0.0, le=1.0)
    val_ratio: float = Field(default=0.2, ge=0.0, le=1.0)
    test_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    seed: int = 42
    group_by_parent_dir: bool = True
    snapshot_tag: str | None = Field(default=None, max_length=80)
    notes: str = ""


class SnapshotCreatePayload(BaseModel):
    tag: str = Field(min_length=1, max_length=80)
    train_split_version_id: str | None = None
    val_split_version_id: str | None = None
    test_split_version_id: str | None = None
    notes: str = ""


class SnapshotExportPayload(BaseModel):
    output_relative_dir: str = Field(min_length=1, max_length=512)


class PipelineVersionCreatePayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    name: str = Field(min_length=1, max_length=120)
    slug: str | None = Field(default=None, max_length=64)
    description: str = Field(default="", max_length=500)
    stages: list[dict[str, Any]] = Field(min_length=1, max_length=20)
    config: dict[str, Any] = Field(default_factory=dict)
    notes: str = ""


class PipelineRollbackPayload(BaseModel):
    target_version_number: int = Field(ge=1)


class PipelineExecutePayload(BaseModel):
    version_id: str | None = None
    dataset_snapshot_id: str | None = None
    input_root_alias: str = "input"
    source_video_path: str | None = None
    output_root_alias: str = "output"
    output_relative_dir: str = Field(min_length=1, max_length=512)


def create_v3_versioning_router(
    cfg: Settings,
    catalog: MediaCatalog,
    versioning: VersioningStore,
    auth_store: TeamAuthStore | None = None,
) -> APIRouter:
    router = APIRouter()

    def _check_dataset_access(dataset_id: str, min_role: str = "viewer") -> dict:
        ds = versioning.get_dataset(dataset_id)
        if not ds:
            raise HTTPException(status_code=404, detail="Dataset not found")
        ensure_project_object_access(
            auth_store,
            str(ds.get("project_id") or DEFAULT_PROJECT_ID),
            min_role,
            not_found_detail="Dataset not found",
        )
        return ds

    def _check_pipeline_access(pipeline_id: str, min_role: str = "viewer") -> str:
        pid = versioning.get_pipeline_project_id(pipeline_id)
        if pid is None:
            raise HTTPException(status_code=404, detail="Pipeline not found")
        ensure_project_object_access(auth_store, pid, min_role, not_found_detail="Pipeline not found")
        return pid

    # ==================================================================
    # Dataset & Independent Split Versioning (Area 4)
    # ==================================================================
    @router.get("/api/v1/v3/datasets")
    def list_datasets(project_id: str = Query(default=DEFAULT_PROJECT_ID)) -> dict:
        items = versioning.list_datasets(project_id=project_id)
        return {"project_id": project_id, "count": len(items), "items": items}

    @router.post("/api/v1/v3/datasets", status_code=201)
    def create_dataset(req: DatasetCreatePayload) -> dict:
        try:
            ds = versioning.create_dataset(
                req.project_id,
                req.name,
                slug=req.slug,
                description=req.description,
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"dataset": ds}

    @router.get("/api/v1/v3/datasets/{dataset_id}")
    def get_dataset(dataset_id: str) -> dict:
        ds = _check_dataset_access(dataset_id, "viewer")
        splits = versioning.list_split_versions(dataset_id)
        snapshots = versioning.list_snapshots(dataset_id)
        return {"dataset": ds, "split_versions": splits, "snapshots": snapshots}

    @router.post("/api/v1/v3/datasets/{dataset_id}/splits", status_code=201)
    def create_split_version(dataset_id: str, req: SplitVersionCreatePayload) -> dict:
        ds = _check_dataset_access(dataset_id, "editor")
        flt = (
            None
            if req.items is not None
            else AssetQueryFilter(
                project_id=ds["project_id"],
                root_alias=req.root_alias,
                media_type=req.media_type,
                parent_dir=req.parent_dir,
                include_subfolders=req.include_subfolders,
                q=req.q,
                extension=req.extension,
            )
        )
        try:
            sv = versioning.create_split_version(
                dataset_id,
                req.split_name,
                items=req.items,
                catalog_filter=flt,
                annotations_by_path=req.annotations_by_path,
                notes=req.notes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"split_version": sv}

    @router.post("/api/v1/v3/datasets/{dataset_id}/partition", status_code=201)
    def auto_partition_dataset(dataset_id: str, req: AutoPartitionPayload) -> dict:
        ds = _check_dataset_access(dataset_id, "editor")
        flt = AssetQueryFilter(
            project_id=ds["project_id"],
            root_alias=req.root_alias,
            media_type=req.media_type,
            parent_dir=req.parent_dir,
            include_subfolders=req.include_subfolders,
            q=req.q,
            extension=req.extension,
        )
        try:
            res = versioning.auto_partition_dataset_from_catalog(
                dataset_id,
                flt,
                train_ratio=req.train_ratio,
                val_ratio=req.val_ratio,
                test_ratio=req.test_ratio,
                seed=req.seed,
                group_by_parent_dir=req.group_by_parent_dir,
                snapshot_tag=req.snapshot_tag,
                notes=req.notes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return res

    @router.get("/api/v1/v3/datasets/{dataset_id}/splits")
    def list_split_versions(
        dataset_id: str,
        split_name: Literal["train", "val", "test"] | None = Query(default=None),
    ) -> dict:
        _check_dataset_access(dataset_id, "viewer")
        items = versioning.list_split_versions(dataset_id, split_name=split_name)
        return {"dataset_id": dataset_id, "count": len(items), "items": items}

    @router.get("/api/v1/v3/splits/{split_version_id}/items")
    def list_split_items(
        split_version_id: str,
        cursor: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict:
        owner_pid = versioning.get_split_version_project_id(split_version_id)
        if owner_pid is None:
            raise HTTPException(status_code=404, detail="Split version not found")
        ensure_project_object_access(auth_store, owner_pid, "viewer", not_found_detail="Split version not found")
        try:
            return versioning.list_split_items_keyset(split_version_id, cursor=cursor, limit=limit)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/api/v1/v3/splits/diff")
    def diff_splits(
        from_version_id: str = Query(...),
        to_version_id: str = Query(...),
        sample_limit: int = Query(default=50, ge=1, le=500),
    ) -> dict:
        for svid in (from_version_id, to_version_id):
            owner_pid = versioning.get_split_version_project_id(svid)
            if owner_pid is None:
                raise HTTPException(status_code=404, detail="Split version not found")
            ensure_project_object_access(auth_store, owner_pid, "viewer", not_found_detail="Split version not found")
        try:
            return versioning.diff_split_versions(from_version_id, to_version_id, sample_limit=sample_limit)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/api/v1/v3/datasets/{dataset_id}/snapshots", status_code=201)
    def create_snapshot(dataset_id: str, req: SnapshotCreatePayload) -> dict:
        _check_dataset_access(dataset_id, "editor")
        try:
            snap = versioning.create_snapshot(
                dataset_id,
                tag=req.tag,
                train_split_version_id=req.train_split_version_id,
                val_split_version_id=req.val_split_version_id,
                test_split_version_id=req.test_split_version_id,
                notes=req.notes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"snapshot": snap}

    @router.get("/api/v1/v3/datasets/{dataset_id}/snapshots")
    def list_snapshots(dataset_id: str) -> dict:
        _check_dataset_access(dataset_id, "viewer")
        items = versioning.list_snapshots(dataset_id)
        return {"dataset_id": dataset_id, "count": len(items), "items": items}

    @router.post("/api/v1/v3/snapshots/{snapshot_id}/export", status_code=201)
    def export_snapshot(snapshot_id: str, req: SnapshotExportPayload) -> dict:
        owner_pid = versioning.get_snapshot_project_id(snapshot_id)
        if owner_pid is None:
            raise HTTPException(status_code=404, detail="Snapshot not found")
        ensure_project_object_access(auth_store, owner_pid, "editor", not_found_detail="Snapshot not found")
        try:
            return versioning.export_snapshot_manifest(snapshot_id, req.output_relative_dir)
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ==================================================================
    # Pipeline DAG Versioning, Execution Lineage & Rollback (Area 6)
    # ==================================================================
    @router.get("/api/v1/v3/pipelines")
    def list_pipelines(project_id: str = Query(default=DEFAULT_PROJECT_ID)) -> dict:
        items = versioning.list_pipelines(project_id=project_id)
        return {"project_id": project_id, "count": len(items), "items": items}

    @router.post("/api/v1/v3/pipelines", status_code=201)
    def create_or_version_pipeline(req: PipelineVersionCreatePayload) -> dict:
        try:
            return versioning.create_or_version_pipeline(
                project_id=req.project_id,
                name=req.name,
                slug=req.slug,
                description=req.description,
                stages=req.stages,
                config=req.config,
                notes=req.notes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/api/v1/v3/pipelines/{pipeline_id}/versions")
    def list_pipeline_versions(pipeline_id: str) -> dict:
        _check_pipeline_access(pipeline_id, "viewer")
        items = versioning.list_pipeline_versions(pipeline_id)
        return {"pipeline_id": pipeline_id, "count": len(items), "items": items}

    @router.get("/api/v1/v3/pipelines/versions/diff")
    def diff_pipeline_versions(
        from_version_id: str = Query(...),
        to_version_id: str = Query(...),
    ) -> dict:
        for pvid in (from_version_id, to_version_id):
            owner_pid = versioning.get_pipeline_version_project_id(pvid)
            if owner_pid is None:
                raise HTTPException(status_code=404, detail="Pipeline version not found")
            ensure_project_object_access(auth_store, owner_pid, "viewer", not_found_detail="Pipeline version not found")
        try:
            return versioning.diff_pipeline_versions(from_version_id, to_version_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/api/v1/v3/pipelines/{pipeline_id}/rollback")
    def rollback_pipeline(pipeline_id: str, req: PipelineRollbackPayload) -> dict:
        _check_pipeline_access(pipeline_id, "editor")
        try:
            return versioning.rollback_pipeline(pipeline_id, req.target_version_number)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.get("/api/v1/v3/pipelines/{pipeline_id}/runs")
    def list_pipeline_runs(pipeline_id: str, limit: int = Query(default=50, ge=1, le=200)) -> dict:
        _check_pipeline_access(pipeline_id, "viewer")
        items = versioning.list_pipeline_runs(pipeline_id, limit=limit)
        return {"pipeline_id": pipeline_id, "count": len(items), "items": items}

    @router.post("/api/v1/v3/pipelines/{pipeline_id}/execute", status_code=201)
    def execute_versioned_pipeline(pipeline_id: str, req: PipelineExecutePayload) -> dict:
        _check_pipeline_access(pipeline_id, "editor")
        versions = versioning.list_pipeline_versions(pipeline_id)
        if not versions:
            raise HTTPException(status_code=404, detail="Pipeline or versions not found")
        # Resolve exact requested version or active version
        pdefs = [p for p in versioning.list_pipelines(DEFAULT_PROJECT_ID) if p["id"] == pipeline_id]
        target_ver = None
        if req.version_id:
            target_ver = next((v for v in versions if v["id"] == req.version_id), None)
        else:
            # Find pipeline definition across projects to fetch active_version_id
            from sqlalchemy.orm import Session
            from visionops.storage.versioning import PipelineDefinitionRow

            with Session(versioning.engine) as session:
                pdef_row = session.get(PipelineDefinitionRow, pipeline_id)
                if not pdef_row:
                    raise HTTPException(status_code=404, detail="Pipeline not found")
                project_id = pdef_row.project_id
                active_vid = pdef_row.active_version_id
            target_ver = next((v for v in versions if v["id"] == active_vid), versions[0])
        if target_ver is None:
            raise HTTPException(status_code=404, detail="Requested pipeline version not found")

        # Resolve project_id cleanly
        from sqlalchemy.orm import Session
        from visionops.storage.versioning import PipelineDefinitionRow

        with Session(versioning.engine) as session:
            pdef_row = session.get(PipelineDefinitionRow, pipeline_id)
            if not pdef_row:
                raise HTTPException(status_code=404, detail="Pipeline not found")
            project_id = pdef_row.project_id
            pipeline_slug = pdef_row.slug

        roots = catalog.get_root_manager(project_id)
        try:
            out_dir = roots.resolve(req.output_root_alias, req.output_relative_dir, require_writable=True)
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        snap_hash = ""
        if req.dataset_snapshot_id:
            snap = versioning.get_snapshot(req.dataset_snapshot_id)
            if not snap:
                raise HTTPException(status_code=404, detail="Dataset snapshot not found")
            snap_hash = snap["snapshot_hash"]

        t0 = time.perf_counter()
        artifacts: list[dict[str, Any]] = []
        stage_metrics: list[dict[str, Any]] = []
        status = "completed"
        err_msg: str | None = None

        try:
            if req.source_video_path:
                src_vid = roots.resolve(req.input_root_alias, req.source_video_path, require_writable=False)
                if not src_vid.exists() or not src_vid.is_file():
                    raise HTTPException(status_code=404, detail=f"Source video not found: {req.source_video_path}")
                input_hash = hashlib.sha256(
                    f"{req.source_video_path}|{src_vid.stat().st_size}|{src_vid.stat().st_mtime_ns}|{snap_hash}".encode()
                ).hexdigest()
                run_res = run_sequential_pipeline(
                    roots,
                    name=f"{pipeline_slug}_v{target_ver['version_number']}",
                    input_root_alias=req.input_root_alias,
                    source_video_path=req.source_video_path,
                    output_root_alias=req.output_root_alias,
                    output_relative_dir=req.output_relative_dir,
                    stages=target_ver["stages"],
                )
                stage_metrics = run_res.get("stages", [])
                artifacts.append({"type": "pipeline_output_dir", "path": req.output_relative_dir})
            elif req.dataset_snapshot_id:
                input_hash = snap_hash
                exp = versioning.export_snapshot_manifest(req.dataset_snapshot_id, req.output_relative_dir)
                artifacts.append({"type": "snapshot_manifest", "path": exp["manifest_file"], "total_items": exp["total_items"]})
                for idx, stg in enumerate(target_ver["stages"]):
                    stage_metrics.append(
                        {
                            "stage_index": idx,
                            "operation": stg["operation"],
                            "params": stg.get("params", {}),
                            "status": "completed",
                            "snapshot_items": exp["total_items"],
                        }
                    )
            else:
                raise HTTPException(
                    status_code=422,
                    detail="Provide either source_video_path or dataset_snapshot_id to execute a versioned pipeline run.",
                )
        except HTTPException:
            raise
        except Exception as exc:
            status = "failed"
            err_msg = str(exc)
            input_hash = snap_hash or "error"

        elapsed = time.perf_counter() - t0
        run_record = versioning.record_pipeline_run(
            project_id=project_id,
            pipeline_id=pipeline_id,
            pipeline_version_id=target_ver["id"],
            dataset_snapshot_id=req.dataset_snapshot_id,
            input_hash=input_hash,
            status=status,
            output_root_alias=req.output_root_alias,
            output_relative_dir=req.output_relative_dir,
            artifacts=artifacts,
            stage_metrics=stage_metrics,
            elapsed_seconds=elapsed,
            error_message=err_msg,
        )
        if status == "failed":
            raise HTTPException(status_code=500, detail=f"Pipeline run failed: {err_msg}")
        return {"run": run_record, "version": target_ver}

    return router
