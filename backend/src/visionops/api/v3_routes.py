"""FastAPI V3.0 Router — Multi-Project Workspaces, Million-Scale Catalog, & Cached Media Delivery."""

from __future__ import annotations

from dataclasses import asdict
from typing import Literal

from fastapi import APIRouter, Header, HTTPException, Query, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from visionops.api.auth_helpers import ensure_project_object_access
from visionops.config import Settings
from visionops.core.media.thumbnails import ShardedMediaCache
from visionops.core.video.extract import probe_video
from visionops.jobs.store import JobStore
from visionops.storage.auth import TeamAuthStore, get_current_user
from visionops.storage.catalog import (
    DEFAULT_PROJECT_ID,
    AssetQueryFilter,
    MediaCatalog,
)
from visionops.storage.roots import PathSafetyError


class ProjectCreatePayload(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    slug: str | None = Field(default=None, max_length=64)
    description: str = Field(default="", max_length=500)
    root_dir: str | None = Field(default=None, max_length=1024)
    visibility: Literal["private", "team_viewer", "team_editor"] = "private"
    settings: dict = Field(default_factory=dict)


class ProjectRelocatePayload(BaseModel):
    root_dir: str = Field(min_length=1, max_length=1024)
    mode: Literal["point_only", "move", "copy_and_switch"] = "point_only"


class CatalogScanRequest(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    root_alias: str = "output"
    media_type: Literal["image", "video", "all"] = "all"
    relative_dir: str = ""
    prune_deleted: bool = True
    background: bool = False


class CatalogBatchTransformRequest(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    input_root_alias: str = "output"
    output_root_alias: str = "output"
    output_relative_dir: str = Field(min_length=1, max_length=1024)
    parent_dir: str = ""
    include_subfolders: bool = True
    q: str = ""
    extension: str = ""
    chunk_size: int = Field(default=250, ge=10, le=2000)
    resize_mode: Literal["none", "exact", "fit", "letterbox"] = "none"
    width: int | None = Field(default=None, ge=1, le=16384)
    height: int | None = Field(default=None, ge=1, le=16384)
    rotate_deg: Literal[0, 90, 180, 270] = 0
    flip_horizontal: bool = False
    flip_vertical: bool = False
    color_mode: Literal["keep", "rgb", "grayscale"] = "keep"
    output_format: Literal["jpg", "png", "webp"] = "jpg"
    quality: int = Field(default=90, ge=1, le=100)


class CatalogBatchExtractRequest(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    input_root_alias: str = "input"
    output_root_alias: str = "output"
    output_relative_dir: str = Field(min_length=1, max_length=1024)
    parent_dir: str = ""
    include_subfolders: bool = True
    q: str = ""
    extension: str = ""
    mode: Literal["every_nth", "fps"] = "every_nth"
    every_nth: int = Field(default=10, ge=1, le=10000)
    target_fps: float = Field(default=2.0, gt=0.0, le=120.0)
    offset: int = Field(default=0, ge=0)
    image_format: Literal["jpg", "png", "webp"] = "jpg"
    prefix: str = ""
    zero_pad: int = Field(default=5, ge=1, le=10)


class CachedProbeRequest(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    root_alias: str = "input"
    relative_path: str
    force_refresh: bool = False


class CloudMountCreatePayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    alias: str = Field(min_length=1, max_length=40)
    provider: Literal["s3", "minio", "r2", "local_bucket"] = "s3"
    bucket: str = Field(min_length=1, max_length=200)
    prefix: str = ""
    endpoint_url: str = ""
    region_name: str = "us-east-1"
    local_mirror_dir: str | None = None
    access_key_env: str = "AWS_ACCESS_KEY_ID"
    secret_key_env: str = "AWS_SECRET_ACCESS_KEY"


class CloudMountScanPayload(BaseModel):
    media_type: Literal["image", "video", "all"] = "all"
    prune_deleted: bool = True
    access_key: str | None = None
    secret_key: str | None = None


class CacheEvictPayload(BaseModel):
    max_gb: float | None = Field(default=None, gt=0.0, le=10000.0)
    target_ratio: float = Field(default=0.85, ge=0.1, le=1.0)
    clear_all: bool = False


def create_v3_router(
    cfg: Settings,
    store: JobStore,
    catalog: MediaCatalog,
    media_cache: ShardedMediaCache,
    auth_store: TeamAuthStore | None = None,
) -> APIRouter:
    router = APIRouter()

    # ------------------------------------------------------------------
    # Multi-Project Workspace Management (Area 1)
    # ------------------------------------------------------------------
    @router.get("/api/v1/v3/projects")
    def list_projects() -> dict:
        import json
        from pathlib import Path

        items = catalog.list_projects()
        cur_user = get_current_user()
        if auth_store is not None and auth_store.auth_mode != "off" and cur_user is not None:
            visible: list[dict] = []
            for p in items:
                eff_role = auth_store.effective_project_role(cur_user, str(p["id"]))
                if eff_role is not None:
                    p["my_role"] = eff_role
                    visible.append(p)
            items = visible
        else:
            for p in items:
                p["my_role"] = "admin"
        job_counts = store.count_jobs_by_project()
        for p in items:
            pid = str(p["id"])
            p["jobs_count"] = job_counts.get(pid, 0)
            p["visibility"] = str(
                (p.get("settings") or {}).get("visibility")
                or ("team_viewer" if p.get("is_default") else "private")
            )
            # Count local inference runs scoped strictly to this project
            runs_file = (
                cfg.state_dir.resolve() / "inference_runs.json"
                if pid == DEFAULT_PROJECT_ID
                else Path(p["artifacts_root_path"]).resolve() / "inference_runs.json"
            )
            inf_cnt = 0
            if runs_file.exists():
                try:
                    raw = json.loads(runs_file.read_text(encoding="utf-8"))
                    if isinstance(raw, dict) and isinstance(raw.get("runs"), list):
                        inf_cnt = len(raw["runs"])
                    elif isinstance(raw, list):
                        inf_cnt = len(raw)
                except Exception:
                    inf_cnt = 0
            p["inference_runs_count"] = inf_cnt
            # If project has not been scanned into catalog yet, also provide quick bounded disk count
            if p.get("video_count", 0) == 0 and p.get("image_count", 0) == 0:
                try:
                    prm = catalog.get_root_manager(pid)
                    p["video_count"] = len(prm.scan_videos("input", limit=2000))
                    p["image_count"] = len(prm.scan_images("output", limit=5000))
                except Exception:
                    pass
        return {"count": len(items), "items": items}

    @router.post("/api/v1/v3/projects", status_code=201)
    def create_project(req: ProjectCreatePayload) -> dict:
        merged_settings = {**(req.settings or {}), "visibility": req.visibility}
        try:
            proj = catalog.create_project(
                req.name,
                slug=req.slug,
                description=req.description,
                root_dir=req.root_dir,
                settings=merged_settings,
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        cur_user = get_current_user()
        shared_with_count = 0
        if auth_store is not None and cur_user is not None:
            actor = str(cur_user.get("email") or cur_user.get("username") or "system")
            auth_store.set_project_member(
                project_id=str(proj["id"]),
                user_id=str(cur_user["id"]),
                role="admin",
                added_by=actor,
            )
            proj["my_role"] = "admin"
            if auth_store.auth_mode != "off" and req.visibility in {"team_viewer", "team_editor"}:
                shared_role = "editor" if req.visibility == "team_editor" else "viewer"
                for u in auth_store.list_users():
                    if not u.get("is_active"):
                        continue
                    if str(u["id"]) == str(cur_user["id"]) or u.get("global_role") == "admin":
                        continue
                    auth_store.set_project_member(
                        project_id=str(proj["id"]),
                        user_id=str(u["id"]),
                        role=shared_role,
                        added_by=actor,
                    )
                    shared_with_count += 1
        proj["visibility"] = req.visibility
        return {"project": proj, "shared_with_count": shared_with_count}

    @router.get("/api/v1/v3/projects/{project_id}")
    def get_project(project_id: str) -> dict:
        proj = catalog.get_project(project_id)
        if not proj:
            raise HTTPException(status_code=404, detail=f"Project {project_id!r} not found")
        ensure_project_object_access(
            auth_store,
            str(proj["id"]),
            "viewer",
            not_found_detail=f"Project {project_id!r} not found",
        )
        stats = catalog.get_stats(project_id)
        return {"project": proj, "stats": stats}

    @router.patch("/api/v1/v3/projects/{project_id}/root")
    def relocate_project_root(project_id: str, req: ProjectRelocatePayload) -> dict:
        proj = catalog.get_project(project_id)
        if not proj:
            raise HTTPException(status_code=404, detail=f"Project {project_id!r} not found")
        ensure_project_object_access(
            auth_store,
            str(proj["id"]),
            "admin",
            not_found_detail=f"Project {project_id!r} not found",
        )
        try:
            return catalog.relocate_project_root(project_id, req.root_dir, mode=req.mode)
        except ValueError as exc:
            status = 404 if "not found" in str(exc).lower() else 400
            raise HTTPException(status_code=status, detail=str(exc)) from exc
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"Filesystem migration failed: {exc}") from exc

    @router.delete("/api/v1/v3/projects/{project_id}")
    def delete_project(project_id: str) -> dict:
        proj = catalog.get_project(project_id)
        if not proj:
            raise HTTPException(status_code=404, detail=f"Project {project_id!r} not found")
        ensure_project_object_access(
            auth_store,
            str(proj["id"]),
            "admin",
            not_found_detail=f"Project {project_id!r} not found",
        )
        try:
            deleted = catalog.delete_project(project_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Project {project_id!r} not found")
        store.delete_jobs_for_project(project_id)
        return {"deleted": True, "project_id": project_id}

    # ------------------------------------------------------------------
    # Million-Scale Streaming Catalog & O(log N) Keyset Pagination
    # ------------------------------------------------------------------
    @router.post("/api/v1/v3/catalog/scan")
    def trigger_catalog_scan(
        req: CatalogScanRequest,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> dict:
        try:
            roots = catalog.get_root_manager(req.project_id)
            roots.resolve(req.root_alias, req.relative_dir, require_writable=False)
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if req.background:
            job, created = store.create_job(
                "catalog.scan",
                req.model_dump(),
                idempotency_key=idempotency_key,
                project_id=req.project_id,
            )
            return {"mode": "background", "created": created, "job": job}

        scan = catalog.scan_directory_streaming(
            project_id=req.project_id,
            root_alias=req.root_alias,
            media_type=req.media_type,
            relative_dir=req.relative_dir,
            batch_size=cfg.catalog_scan_batch_size,
            prune_deleted=req.prune_deleted,
        )
        return {"mode": "sync", "scan": scan}

    @router.get("/api/v1/v3/catalog/scans")
    def list_catalog_scans(
        project_id: str = Query(default=DEFAULT_PROJECT_ID),
        limit: int = Query(default=20, ge=1, le=100),
    ) -> dict:
        items = catalog.list_scans(project_id=project_id, limit=limit)
        return {"count": len(items), "items": items}

    @router.get("/api/v1/v3/catalog/scans/{scan_id}")
    def get_catalog_scan(scan_id: str) -> dict:
        scan = catalog.get_scan(scan_id)
        if not scan:
            raise HTTPException(status_code=404, detail="Scan record not found")
        ensure_project_object_access(
            auth_store,
            str(scan.get("project_id") or DEFAULT_PROJECT_ID),
            "viewer",
            not_found_detail="Scan record not found",
        )
        return {"scan": scan}

    @router.get("/api/v1/v3/catalog/assets")
    def list_catalog_assets(
        project_id: str = Query(default=DEFAULT_PROJECT_ID),
        root_alias: str = Query(default="output"),
        media_type: Literal["image", "video", "all"] = Query(default="image"),
        parent_dir: str = Query(default=""),
        include_subfolders: bool = Query(default=True),
        q: str = Query(default=""),
        extension: str = Query(default=""),
        sort_by: Literal["id_asc", "mtime_desc", "size_desc", "name_asc"] = Query(default="id_asc"),
        cursor: str | None = Query(default=None),
        limit: int = Query(default=60, ge=1, le=500),
        include_total: bool = Query(default=True),
        auto_scan_if_empty: bool = Query(default=False),
    ) -> dict:
        if not catalog.get_project(project_id):
            raise HTTPException(status_code=404, detail=f"Unknown project: {project_id!r}")

        flt = AssetQueryFilter(
            project_id=project_id,
            root_alias=root_alias,
            media_type=media_type,
            parent_dir=parent_dir,
            include_subfolders=include_subfolders,
            q=q,
            extension=extension,
            sort_by=sort_by,
        )
        try:
            res = catalog.query_assets_keyset(flt, cursor=cursor, limit=limit, include_total=include_total)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        # Optional first-visit convenience: auto-index once if catalog is empty for this root
        if auto_scan_if_empty and not cursor and not q and not extension and res["count"] == 0:
            stats = catalog.get_stats(project_id)
            if stats["total_assets"] == 0:
                catalog.scan_directory_streaming(
                    project_id=project_id,
                    root_alias=root_alias,
                    media_type="all",
                    batch_size=cfg.catalog_scan_batch_size,
                )
                res = catalog.query_assets_keyset(flt, cursor=None, limit=limit, include_total=include_total)

        return res

    @router.get("/api/v1/v3/catalog/folders")
    def list_catalog_folders(
        project_id: str = Query(default=DEFAULT_PROJECT_ID),
        root_alias: str = Query(default="output"),
        media_type: Literal["image", "video", "all"] = Query(default="image"),
        limit: int = Query(default=200, ge=1, le=1000),
    ) -> dict:
        folders = catalog.list_folders(
            project_id=project_id,
            root_alias=root_alias,
            media_type=media_type,
            limit=limit,
        )
        return {"project_id": project_id, "root_alias": root_alias, "count": len(folders), "items": folders}

    @router.get("/api/v1/v3/catalog/stats")
    def get_catalog_stats(project_id: str = Query(default=DEFAULT_PROJECT_ID)) -> dict:
        stats = catalog.get_stats(project_id=project_id)
        cache_stats = media_cache.get_cache_stats()
        return {"catalog": stats, "cache": cache_stats}

    @router.post("/api/v1/v3/catalog/cache/evict")
    def evict_catalog_cache(req: CacheEvictPayload | None = None) -> dict:
        payload = req or CacheEvictPayload()
        max_b = int(payload.max_gb * (1024 ** 3)) if payload.max_gb is not None else None
        eviction = media_cache.enforce_global_quota_lru(
            max_bytes=max_b,
            target_ratio=payload.target_ratio,
            clear_all=payload.clear_all,
        )
        return {"eviction": eviction, "cache": media_cache.get_cache_stats()}

    # ------------------------------------------------------------------
    # Million-Scale Catalog-Backed Streaming Batch Jobs (No Path Cap!)
    # ------------------------------------------------------------------
    @router.post("/api/v1/v3/catalog/jobs/batch-transform", status_code=202)
    def submit_catalog_batch_transform(
        req: CatalogBatchTransformRequest,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> dict:
        try:
            roots = catalog.get_root_manager(req.project_id)
            roots.resolve(req.output_root_alias, req.output_relative_dir, require_writable=True)
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        flt = AssetQueryFilter(
            project_id=req.project_id,
            root_alias=req.input_root_alias,
            media_type="image",
            parent_dir=req.parent_dir,
            include_subfolders=req.include_subfolders,
            q=req.q,
            extension=req.extension,
        )
        matched = catalog.count_matching(flt)
        if matched == 0:
            raise HTTPException(
                status_code=422,
                detail="No indexed images match the catalog filter. Run a catalog scan first.",
            )

        payload = req.model_dump()
        payload["matched_total"] = matched
        try:
            job, created = store.create_job(
                "catalog.batch_transform",
                payload,
                idempotency_key=idempotency_key,
                project_id=req.project_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"created": created, "matched_total": matched, "job": job}

    @router.post("/api/v1/v3/catalog/jobs/batch-extract", status_code=202)
    def submit_catalog_batch_extract(
        req: CatalogBatchExtractRequest,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> dict:
        try:
            roots = catalog.get_root_manager(req.project_id)
            roots.resolve(req.output_root_alias, req.output_relative_dir, require_writable=True)
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        flt = AssetQueryFilter(
            project_id=req.project_id,
            root_alias=req.input_root_alias,
            media_type="video",
            parent_dir=req.parent_dir,
            include_subfolders=req.include_subfolders,
            q=req.q,
            extension=req.extension,
        )
        matched = catalog.count_matching(flt)
        if matched == 0:
            raise HTTPException(
                status_code=422,
                detail="No indexed videos match the catalog filter. Run a catalog scan first.",
            )

        payload = req.model_dump()
        payload["matched_total"] = matched
        try:
            job, created = store.create_job(
                "catalog.batch_extract",
                payload,
                idempotency_key=idempotency_key,
                project_id=req.project_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"created": created, "matched_total": matched, "job": job}

    # ------------------------------------------------------------------
    # Cached FFprobe Video Metadata Lookup
    # ------------------------------------------------------------------
    @router.post("/api/v1/v3/videos/probe-cached")
    def probe_video_cached(req: CachedProbeRequest) -> dict:
        try:
            roots = catalog.get_root_manager(req.project_id)
            path = roots.resolve(req.root_alias, req.relative_path, require_writable=False)
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if not path.exists() or not path.is_file():
            raise HTTPException(status_code=404, detail="Video file not found")

        st = path.stat()
        if not req.force_refresh:
            cached = catalog.get_cached_metadata(
                project_id=req.project_id,
                root_alias=req.root_alias,
                relative_path=req.relative_path.replace("\\", "/"),
                current_mtime_ns=st.st_mtime_ns,
                current_size_bytes=st.st_size,
            )
            if cached is not None:
                return {
                    "project_id": req.project_id,
                    "root_alias": req.root_alias,
                    "relative_path": req.relative_path,
                    "cache_hit": True,
                    "metadata": cached,
                }

        try:
            meta = probe_video(path)
        except RuntimeError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        meta_dict = asdict(meta)
        catalog.upsert_asset_metadata(
            project_id=req.project_id,
            root_alias=req.root_alias,
            media_type="video",
            relative_path=req.relative_path,
            size_bytes=st.st_size,
            mtime_ns=st.st_mtime_ns,
            width=meta.width,
            height=meta.height,
            duration_seconds=meta.duration_seconds,
            avg_fps=meta.avg_fps,
            codec=meta.codec,
            pixel_format=meta.pixel_format,
            nb_frames=meta.nb_frames,
        )
        return {
            "project_id": req.project_id,
            "root_alias": req.root_alias,
            "relative_path": req.relative_path,
            "cache_hit": False,
            "metadata": meta_dict,
        }

    # ------------------------------------------------------------------
    # Virtual S3 / MinIO / R2 Cloud Catalog Mounts (Zero-Copy)
    # ------------------------------------------------------------------
    @router.get("/api/v1/v3/cloud/mounts")
    def list_cloud_mounts(project_id: str = Query(default=DEFAULT_PROJECT_ID)) -> dict:
        items = catalog.list_cloud_mounts(project_id=project_id)
        return {"project_id": project_id, "count": len(items), "items": items}

    @router.post("/api/v1/v3/cloud/mounts", status_code=201)
    def create_cloud_mount(req: CloudMountCreatePayload) -> dict:
        try:
            mount = catalog.create_cloud_mount(
                req.project_id,
                alias=req.alias,
                bucket=req.bucket,
                provider=req.provider,
                prefix=req.prefix,
                endpoint_url=req.endpoint_url,
                region_name=req.region_name,
                local_mirror_dir=req.local_mirror_dir,
                access_key_env=req.access_key_env,
                secret_key_env=req.secret_key_env,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"mount": mount}

    @router.delete("/api/v1/v3/cloud/mounts/{mount_id}")
    def delete_cloud_mount(mount_id: str) -> dict:
        mount = catalog.get_cloud_mount(mount_id)
        if not mount:
            raise HTTPException(status_code=404, detail=f"Cloud mount {mount_id!r} not found")
        ensure_project_object_access(
            auth_store,
            str(mount.get("project_id") or DEFAULT_PROJECT_ID),
            "editor",
            not_found_detail=f"Cloud mount {mount_id!r} not found",
        )
        deleted = catalog.delete_cloud_mount(mount_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Cloud mount {mount_id!r} not found")
        return {"deleted": True, "mount_id": mount_id}

    @router.post("/api/v1/v3/cloud/mounts/{mount_id}/scan")
    def scan_cloud_mount(mount_id: str, req: CloudMountScanPayload | None = None) -> dict:
        mount = catalog.get_cloud_mount(mount_id)
        if not mount:
            raise HTTPException(status_code=404, detail=f"Cloud mount {mount_id!r} not found")
        ensure_project_object_access(
            auth_store,
            str(mount.get("project_id") or DEFAULT_PROJECT_ID),
            "editor",
            not_found_detail=f"Cloud mount {mount_id!r} not found",
        )
        body = req or CloudMountScanPayload()
        try:
            scan = catalog.scan_cloud_mount_streaming(
                mount_id,
                media_type=body.media_type,
                batch_size=cfg.catalog_scan_batch_size,
                prune_deleted=body.prune_deleted,
                access_key=body.access_key,
                secret_key=body.secret_key,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=502, detail=f"Cloud bucket scan failed: {exc}") from exc
        return {"scan": scan}

    # ------------------------------------------------------------------
    # Sharded Thumbnail, Video Poster & On-Demand Web Proxy Endpoints
    # ------------------------------------------------------------------
    @router.get("/api/v1/media/thumbnail")
    def media_thumbnail(
        root_alias: str = Query(default="output"),
        relative_path: str = Query(...),
        project_id: str = Query(default=DEFAULT_PROJECT_ID),
        w: int = Query(default=320, ge=64, le=1024),
        fmt: Literal["webp", "jpeg"] = Query(default="webp"),
        if_none_match: str | None = Header(default=None, alias="If-None-Match"),
    ):
        if root_alias.startswith("s3:"):
            virtual_uri = f"cloud://{project_id}/{root_alias}/{relative_path.replace(chr(92), '/').lstrip('/')}"
            rec = catalog.get_asset_record(project_id, root_alias, relative_path)
            if rec is not None:
                cached = media_cache.get_cached_virtual_thumbnail(
                    virtual_uri,
                    size_bytes=int(rec["size_bytes"]),
                    mtime_ns=int(rec["mtime_ns"]),
                    width=w,
                    fmt=fmt,
                )
                if cached is not None:
                    headers = {
                        "ETag": cached.etag,
                        "Cache-Control": "public, max-age=31536000, immutable",
                        "X-VisionOps-Cache": "HIT",
                        "X-VisionOps-Zero-Copy": "1",
                    }
                    if if_none_match and if_none_match.strip() == cached.etag:
                        return Response(status_code=304, headers=headers)
                    return FileResponse(cached.path, media_type=cached.media_type, headers=headers)
            try:
                raw_bytes, size_bytes, mtime_ns = catalog.resolve_cloud_asset_bytes(project_id, root_alias, relative_path)
                art = media_cache.get_or_create_image_thumbnail_from_bytes(
                    virtual_uri,
                    raw_bytes,
                    size_bytes=size_bytes,
                    mtime_ns=mtime_ns,
                    width=w,
                    fmt=fmt,
                )
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except (ValueError, PathSafetyError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(status_code=422, detail=f"Virtual cloud thumbnail failed: {exc}") from exc

            headers = {
                "ETag": art.etag,
                "Cache-Control": "public, max-age=31536000, immutable",
                "X-VisionOps-Cache": "HIT" if art.cache_hit else "MISS",
                "X-VisionOps-Zero-Copy": "1",
            }
            if if_none_match and if_none_match.strip() == art.etag:
                return Response(status_code=304, headers=headers)
            return FileResponse(art.path, media_type=art.media_type, headers=headers)

        try:
            roots = catalog.get_root_manager(project_id)
            target = roots.resolve(root_alias, relative_path, require_writable=False)
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="Image file not found")

        try:
            art = media_cache.get_or_create_image_thumbnail(target, width=w, fmt=fmt)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Thumbnail generation failed: {exc}") from exc

        headers = {
            "ETag": art.etag,
            "Cache-Control": "public, max-age=31536000, immutable",
            "X-VisionOps-Cache": "HIT" if art.cache_hit else "MISS",
        }
        if if_none_match and if_none_match.strip() == art.etag:
            return Response(status_code=304, headers=headers)
        return FileResponse(art.path, media_type=art.media_type, headers=headers)

    @router.get("/api/v1/media/poster")
    def media_video_poster(
        root_alias: str = Query(default="input"),
        relative_path: str = Query(...),
        project_id: str = Query(default=DEFAULT_PROJECT_ID),
        w: int = Query(default=360, ge=96, le=1280),
        t: float | None = Query(default=None, ge=0.0),
        fmt: Literal["webp", "jpeg"] = Query(default="webp"),
        if_none_match: str | None = Header(default=None, alias="If-None-Match"),
    ):
        try:
            roots = catalog.get_root_manager(project_id)
            target = roots.resolve(root_alias, relative_path, require_writable=False)
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="Video file not found")

        try:
            art = media_cache.get_or_create_video_poster(target, width=w, timestamp_seconds=t, fmt=fmt)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Video poster generation failed: {exc}") from exc

        headers = {
            "ETag": art.etag,
            "Cache-Control": "public, max-age=31536000, immutable",
            "X-VisionOps-Cache": "HIT" if art.cache_hit else "MISS",
        }
        if if_none_match and if_none_match.strip() == art.etag:
            return Response(status_code=304, headers=headers)
        return FileResponse(art.path, media_type=art.media_type, headers=headers)

    @router.get("/api/v1/media/proxy")
    def media_video_proxy(
        root_alias: str = Query(default="input"),
        relative_path: str = Query(...),
        project_id: str = Query(default=DEFAULT_PROJECT_ID),
        max_height: int = Query(default=720, ge=240, le=1080),
        if_none_match: str | None = Header(default=None, alias="If-None-Match"),
    ):
        try:
            roots = catalog.get_root_manager(project_id)
            target = roots.resolve(root_alias, relative_path, require_writable=False)
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="Video file not found")

        try:
            art = media_cache.get_or_create_video_proxy(target, max_height=max_height)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        headers = {
            "ETag": art.etag,
            "Cache-Control": "public, max-age=31536000, immutable",
            "X-VisionOps-Cache": "HIT" if art.cache_hit else "MISS",
        }
        if if_none_match and if_none_match.strip() == art.etag:
            return Response(status_code=304, headers=headers)
        return FileResponse(art.path, media_type=art.media_type, headers=headers)

    return router
