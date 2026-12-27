"""FastAPI application for VisionOps Studio R0."""

from __future__ import annotations

import json
import logging
import shutil
import sys
from contextvars import ContextVar
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from visionops import __version__
from visionops.api.auth_routes import create_auth_router
from visionops.api.v3_frontier_routes import create_v3_frontier_router
from visionops.api.v3_intel_routes import create_v3_intel_router
from visionops.api.v3_routes import create_v3_router
from visionops.api.v3_scale_routes import create_v3_scale_router
from visionops.api.v3_vcs_routes import create_v3_vcs_router
from visionops.api.v3_versioning_routes import create_v3_versioning_router
from visionops.config import Settings
from visionops.core.media.thumbnails import ShardedMediaCache
from visionops.core.similarity.engine import SimilarityEngine
from visionops.storage.auth import (
    SESSION_COOKIE_NAME,
    TeamAuthStore,
    reset_current_user,
    set_current_user,
)
from visionops.storage.catalog import DEFAULT_PROJECT_ID, MediaCatalog
from visionops.storage.versioning import VersioningStore
from visionops.core.advisors.suite import (
    prioritize_active_learning_queue,
    recommend_foundation_model,
    run_agent_eval_arena,
)
from visionops.core.agent.copilot import CopilotPlanner
from visionops.core.conversion.onnx_export import CONVERSION_COMPATIBILITY_MATRIX, get_conversion_capabilities
from visionops.core.datasets.builder import build_dataset_split
from visionops.core.datasets.doctor import run_dataset_doctor
from visionops.core.datasets.qc import run_dataset_qc
from visionops.core.datasets.query import filter_records_by_query
from visionops.core.datasets.search import IncrementalVisualIndex
from visionops.core.depth.estimator import DepthPredictor, get_depth_model_registry, save_depth_visuals
from visionops.core.detection.detector import (
    export_boxes_coco,
    export_boxes_label_studio,
    export_boxes_yolo,
    get_detection_model_registry,
)
from visionops.core.evaluation.auto_optimizer import optimize_autolabel_with_tide
from visionops.core.evaluation.multitask import (
    evaluate_classification,
    evaluate_depth,
    evaluate_segmentation,
)
from visionops.core.evaluation.tide import compute_tide_diagnostics
from visionops.core.files.manager import build_rename_plan, execute_rename_plan
from visionops.core.image.tiling_augment import augment_image_deterministic, tile_image_to_dir
from visionops.core.integrations.hub import push_run_to_mlflow, push_to_label_studio
from visionops.core.inference.runner import (
    SUPPORTED_CONFIG_EXTENSIONS,
    SUPPORTED_MODEL_EXTENSIONS,
    InferenceRunStore,
    export_run_csv,
    export_run_plotly_html,
    list_local_config_files,
    list_local_weight_files,
    run_video_inference_session,
)
from visionops.core.pipelines.runner import run_sequential_pipeline
from visionops.core.segmentation.adapters import (
    PolygonPrediction,
    export_label_studio_predictions,
    get_model_registry,
)
from visionops.core.segmentation.sam2_adapter import SAM2Adapter
from visionops.core.video.compare import extract_hard_frame_at_timestamp
from visionops.core.video.naming import NamingConfig, format_frame_filename, sanitize_filename_component
from visionops.core.video.extract import probe_video
from visionops.jobs.store import JobStore
from visionops.mcp.server import dispatch_mcp_tool, get_mcp_server_manifest
from visionops.core.integrations.hub import push_run_to_mlflow, push_to_label_studio
from visionops.storage.roots import ALLOWED_IMAGE_EXTENSIONS, ALLOWED_VIDEO_EXTENSIONS, PathSafetyError, SafeRootManager
from visionops.storage.s3 import S3Config, S3StorageConnector
from visionops.storage.sql_sink import SQLMetadataSink


class NamingPayload(BaseModel):
    prefix: str = ""
    suffix: str = ""
    zero_pad: int = Field(default=5, ge=1, le=10)
    start_index: int = Field(default=0, ge=0)
    include_source_stem: bool = True
    image_format: Literal["jpg", "png", "webp"] = "jpg"


class ProbeRequest(BaseModel):
    root_alias: str = "input"
    relative_path: str


class NamePreviewRequest(BaseModel):
    source_stem: str = "sample_clip"
    count: int = Field(default=5, ge=1, le=20)
    naming: NamingPayload = Field(default_factory=NamingPayload)


class RenamePlanRequest(BaseModel):
    root_alias: str = "output"
    relative_paths: list[str] = Field(min_length=1, max_length=500)
    prefix: str = ""
    suffix: str = ""
    remove_text: str = ""
    replace_with: str = ""
    sequential: bool = False
    zero_pad: int = Field(default=5, ge=1, le=10)
    start_index: int = Field(default=0, ge=0)


class DatasetSplitRequest(BaseModel):
    input_root_alias: str = "output"
    output_root_alias: str = "output"
    output_relative_dir: str = Field(min_length=1, max_length=1024)
    relative_paths: list[str] = Field(min_length=1, max_length=5000)
    train_ratio: float = Field(default=0.7, ge=0.0, le=1.0)
    val_ratio: float = Field(default=0.2, ge=0.0, le=1.0)
    test_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    seed: int = 42
    group_by_source: bool = True


class DatasetQCRequest(BaseModel):
    input_root_alias: str = "output"
    relative_paths: list[str] = Field(min_length=1, max_length=2000)
    blur_threshold: float = Field(default=15.0, ge=0.0)
    save_report_dir: str | None = None


class PipelineStagePayload(BaseModel):
    operation: Literal["video.extract", "image.transform", "dataset.qc", "dataset.split"]
    params: dict = Field(default_factory=dict)


class PipelineRunRequest(BaseModel):
    name: str = Field(default="visionops_pipeline", min_length=1, max_length=80)
    input_root_alias: str = "input"
    source_video_path: str | None = None
    source_folder: str | None = None
    output_root_alias: str = "output"
    output_relative_dir: str = Field(min_length=1, max_length=1024)
    stages: list[PipelineStagePayload] = Field(min_length=1, max_length=10)


class PresetCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    operation: Literal["video.extract", "image.transform", "dataset.split", "dataset.qc"]
    config: dict = Field(default_factory=dict)


class HardFrameExtractRequest(BaseModel):
    raw_root_alias: str = "input"
    raw_relative_path: str
    pred_root_alias: str = "input"
    pred_relative_path: str | None = None
    timestamp_seconds: float = Field(ge=0.0)
    output_root_alias: str = "output"
    output_folder_name: str = Field(default="hard_frames_raw", min_length=1, max_length=120)
    pred_output_folder_name: str | None = Field(default="hard_frames_seg", max_length=120)
    prefix: str = Field(default="hard", max_length=60)
    image_format: Literal["jpg", "png", "webp"] = "jpg"
    failure_reason: str = Field(default="bad_prediction", max_length=120)


class SQLExportRequest(BaseModel):
    run_name: str = Field(min_length=1, max_length=120)
    output_relative_dir: str = Field(default="sql_exports", min_length=1, max_length=120)
    connection_url: str | None = None
    frame_records: list[dict] = Field(default_factory=list)
    qc_findings: list[dict] = Field(default_factory=list)
    predictions: list[dict] = Field(default_factory=list)
    model_version: str = "visionops-v2"


class TileImageRequest(BaseModel):
    input_root_alias: str = "output"
    relative_path: str
    output_relative_dir: str = Field(default="tiled_output", min_length=1, max_length=120)
    tile_size: int = Field(default=256, ge=32, le=4096)
    overlap: int = Field(default=32, ge=0, le=1024)
    image_format: Literal["jpg", "png", "webp"] = "jpg"


class AugmentImageRequest(BaseModel):
    input_root_alias: str = "output"
    relative_path: str
    output_relative_dir: str = Field(default="augmented_output", min_length=1, max_length=120)
    seed: int = 42
    copies: int = Field(default=2, ge=1, le=20)
    allow_flip_h: bool = True


class DatasetQueryRequest(BaseModel):
    records: list[dict]
    query: str = ""


class DatasetDoctorRequest(BaseModel):
    input_root_alias: str = "output"
    relative_paths: list[str] = Field(min_length=1, max_length=2000)
    splits: dict[str, list[str]] | None = None
    class_counts: dict[str, int] | None = None
    blur_threshold: float = Field(default=15.0, ge=0.0)


class VisualSearchRequest(BaseModel):
    input_root_alias: str = "output"
    index_paths: list[str] = Field(min_length=1, max_length=2000)
    query_relative_path: str
    top_k: int = Field(default=5, ge=1, le=50)


class TideEvalRequest(BaseModel):
    ground_truth: list[dict]
    predictions: list[dict]
    iou_pos: float = Field(default=0.5, gt=0.0, le=1.0)
    iou_bg: float = Field(default=0.1, ge=0.0, lt=1.0)


class SegEvalRequest(BaseModel):
    samples: list[dict]
    class_names: dict[str, str] | list[str] | None = None
    ignore_background: bool = False


class DepthEvalRequest(BaseModel):
    samples: list[dict]
    align_scale: bool = False
    min_depth: float = Field(default=1e-3, gt=0.0)
    max_depth: float = Field(default=100.0, gt=0.0)


class ClsEvalRequest(BaseModel):
    samples: list[dict]


class SimilarExportRequest(BaseModel):
    input_root_alias: str = "output"
    output_relative_dir: str = Field(default="similar_matches", min_length=1, max_length=1024)
    matches: list[dict] = Field(min_length=1, max_length=2000)
    copy_images: bool = True


class AutoOptimizeRequest(BaseModel):
    ground_truth: list[dict]
    predictions: list[dict]
    initial_box_threshold: float = Field(default=0.30, ge=0.05, le=0.95)
    initial_max_boxes: int = Field(default=50, ge=1, le=500)
    initial_text_prompt: str = ""
    iou_pos: float = Field(default=0.50, gt=0.0, le=1.0)
    iou_bg: float = Field(default=0.10, ge=0.0, lt=1.0)
    max_iterations: int = Field(default=6, ge=1, le=15)
    save_preset_name: str | None = None


class JobCreateRequest(BaseModel):
    operation: Literal["video.extract", "image.transform"] = "video.extract"
    input_root_alias: str = "input"
    output_root_alias: str = "output"
    output_relative_dir: str = Field(min_length=1, max_length=1024)
    source_paths: list[str] = Field(min_length=1, max_length=50000)
    # Video extraction fields
    mode: Literal["every_nth", "fps"] = "every_nth"
    every_nth: int = Field(default=10, ge=1, le=10000)
    target_fps: float = Field(default=2.0, gt=0.0, le=120.0)
    offset: int = Field(default=0, ge=0)
    merge_into_single_folder: bool = False
    naming: NamingPayload = Field(default_factory=NamingPayload)
    # Image transform fields
    resize_mode: Literal["none", "exact", "fit", "letterbox"] = "none"
    width: int | None = Field(default=None, ge=1, le=16384)
    height: int | None = Field(default=None, ge=1, le=16384)
    rotate_deg: Literal[0, 90, 180, 270] = 0
    flip_horizontal: bool = False
    flip_vertical: bool = False
    color_mode: Literal["keep", "rgb", "grayscale"] = "keep"
    output_format: Literal["jpg", "png", "webp"] = "jpg"
    quality: int = Field(default=90, ge=1, le=100)


_CURRENT_PROJECT_ID: ContextVar[str] = ContextVar("visionops_project_id", default=DEFAULT_PROJECT_ID)


class _ProjectScopedRootManager:
    """Transparently routes every root operation to the active request's isolated project namespace."""

    def __init__(self, default_roots: SafeRootManager, catalog: MediaCatalog) -> None:
        self._default_roots = default_roots
        self._catalog = catalog

    def _active(self) -> SafeRootManager:
        pid = _CURRENT_PROJECT_ID.get()
        if pid == DEFAULT_PROJECT_ID:
            return self._default_roots
        return self._catalog.get_root_manager(pid)

    def list_roots(self):
        return self._active().list_roots()

    def get_root(self, alias: str):
        return self._active().get_root(alias)

    def resolve(self, alias: str, relative_path: str = "", *, require_writable: bool = False) -> Path:
        return self._active().resolve(alias, relative_path, require_writable=require_writable)

    def scan_videos(self, alias: str, relative_dir: str = "", *, recursive: bool = True, limit: int = 500):
        return self._active().scan_videos(alias, relative_dir, recursive=recursive, limit=limit)

    def scan_images(self, alias: str, relative_dir: str = "", *, recursive: bool = True, limit: int = 500):
        return self._active().scan_images(alias, relative_dir, recursive=recursive, limit=limit)


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings()
    cfg.ensure_local_dirs()
    default_roots = SafeRootManager(
        cfg.get_roots(),
        allow_local_absolute_paths=cfg.allow_local_absolute_paths,
    )
    store = JobStore(database_url=cfg.effective_database_url)
    catalog = MediaCatalog(cfg, engine=store.engine)
    auth_store = TeamAuthStore(cfg, engine=store.engine)
    roots = _ProjectScopedRootManager(default_roots, catalog)
    versioning = VersioningStore(cfg, catalog)
    similarity = SimilarityEngine(cfg, catalog, versioning)
    media_cache = ShardedMediaCache(
        cfg.state_dir.resolve() / "cache",
        max_thumb_bytes=cfg.thumbnail_cache_max_mb * 1024 * 1024,
        max_proxy_bytes=cfg.proxy_cache_max_mb * 1024 * 1024,
    )
    copilot = CopilotPlanner()

    def _project_state_dir() -> Path:
        pid = _CURRENT_PROJECT_ID.get()
        if pid == DEFAULT_PROJECT_ID:
            d = cfg.state_dir.resolve()
        else:
            proj = catalog.get_project(pid)
            if not proj:
                raise HTTPException(status_code=404, detail=f"Unknown project: {pid!r}")
            d = Path(proj["artifacts_root_path"]).resolve()
        d.mkdir(parents=True, exist_ok=True)
        return d

    app = FastAPI(title=cfg.app_name, version=__version__)
    app.include_router(create_auth_router(cfg, auth_store, catalog))
    app.include_router(create_v3_router(cfg, store, catalog, media_cache, auth_store=auth_store))
    app.include_router(create_v3_versioning_router(cfg, catalog, versioning))
    app.include_router(create_v3_intel_router(cfg, store, catalog, similarity))
    app.include_router(create_v3_frontier_router(cfg, catalog, versioning, similarity))
    app.include_router(create_v3_vcs_router(cfg, catalog))
    app.include_router(create_v3_scale_router(cfg, catalog, similarity))
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Persistent diagnostic log file (var/state/visionops_diagnostics.log)
    diag_log_path = cfg.state_dir.resolve() / "visionops_diagnostics.log"
    diag_log_path.parent.mkdir(parents=True, exist_ok=True)
    diag_logger = logging.getLogger("visionops.diagnostics")
    if not any(isinstance(h, logging.FileHandler) and Path(getattr(h, "baseFilename", "")) == diag_log_path for h in diag_logger.handlers):
        fh = logging.FileHandler(diag_log_path, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        diag_logger.addHandler(fh)
        diag_logger.setLevel(logging.INFO)

    _PUBLIC_AUTH_PATHS = {
        "/api/v1/health/live",
        "/api/v1/health/ready",
        "/api/v1/auth/status",
        "/api/v1/auth/bootstrap",
        "/api/v1/auth/login",
        "/api/v1/auth/logout",
    }
    _READ_ONLY_POST_PATHS = {
        "/api/v1/videos/probe",
        "/api/v1/preview/names",
        "/api/v1/datasets/query",
        "/api/v1/search/similar",
        "/api/v1/evaluation/tide",
        "/api/v1/evaluation/segmentation",
        "/api/v1/evaluation/depth",
        "/api/v1/evaluation/classification",
        "/api/v1/advisors/eval-arena",
        "/api/v1/advisors/model-recommend",
        "/api/v1/v3/videos/probe-cached",
        "/api/v1/v3/vcs/diff",
        "/api/v1/v3/similarity/search",
        "/api/v1/v3/similarity/duplicates",
        "/api/v1/v3/similarity/leakage",
        "/api/v1/v3/frontier/eval/label-noise",
        "/api/v1/v3/frontier/eval/slice-regression",
        "/api/v1/v3/frontier/eval/temporal-flicker",
        "/api/v1/v3/frontier/eval/quantization-parity",
        "/api/v1/v3/frontier/curation/slice-histograms",
    }

    @app.middleware("http")
    async def diagnostic_logging_middleware(request: Request, call_next):
        import time as _time
        import traceback as _tb
        from fastapi.responses import JSONResponse

        req_path = request.url.path
        req_pid = (
            request.headers.get("x-visionops-project")
            or request.query_params.get("project_id")
            or DEFAULT_PROJECT_ID
        ).strip() or DEFAULT_PROJECT_ID

        # Team Auth & Project RBAC (strictly opt-in via VISIONOPS_AUTH_MODE=local|proxy)
        resolved_user: dict | None = None
        api_key_scope: str | None = None
        if auth_store.auth_mode == "local":
            auth_header = (request.headers.get("authorization") or "").strip()
            if auth_header.lower().startswith("bearer "):
                bearer = auth_header[7:].strip()
                if bearer.startswith("ocu_live_"):
                    pair = auth_store.resolve_api_key(bearer)
                    if pair is not None:
                        resolved_user, api_key_scope = pair
                else:
                    resolved_user = auth_store.resolve_session_token(bearer)
            if resolved_user is None:
                cookie_tok = request.cookies.get(SESSION_COOKIE_NAME)
                if cookie_tok:
                    resolved_user = auth_store.resolve_session_token(cookie_tok)

            if req_path.startswith("/api/") and req_path not in _PUBLIC_AUTH_PATHS:
                if resolved_user is None:
                    return JSONResponse(status_code=401, content={"detail": "Authentication required. Sign in or supply a Bearer API key."})
        elif auth_store.auth_mode == "proxy":
            p_user = (request.headers.get(cfg.proxy_user_header) or "").strip()
            p_email = (request.headers.get(cfg.proxy_email_header) or "").strip()
            if p_user or p_email:
                resolved_user = auth_store.ensure_proxy_user(p_user or p_email.split("@")[0], p_email or None)
            elif req_path.startswith("/api/") and req_path not in _PUBLIC_AUTH_PATHS:
                return JSONResponse(status_code=401, content={"detail": f"Missing reverse-proxy identity header ({cfg.proxy_user_header})."})

        if (
            req_pid != DEFAULT_PROJECT_ID
            and req_path.startswith("/api/")
            and not req_path.startswith("/api/v1/v3/projects")
            and not req_path.startswith("/api/v1/auth/")
            and catalog.get_project(req_pid) is None
        ):
            return JSONResponse(status_code=404, content={"detail": f"Unknown project: {req_pid!r}"})

        # Enforce Project RBAC for non-auth API calls when auth_mode != off
        if (
            auth_store.auth_mode != "off"
            and resolved_user is not None
            and req_path.startswith("/api/")
            and req_path not in _PUBLIC_AUTH_PATHS
            and not req_path.startswith("/api/v1/auth/")
        ):
            method = request.method.upper()
            is_read = method in {"GET", "HEAD", "OPTIONS"} or req_path in _READ_ONLY_POST_PATHS
            if api_key_scope == "read" and not is_read:
                return JSONResponse(status_code=403, content={"detail": "This Personal API Key is read-only."})

            if req_path.startswith("/api/v1/v3/projects/") and "/members" not in req_path and method == "DELETE":
                target_pid = req_path.split("/api/v1/v3/projects/", 1)[1].split("/", 1)[0]
                if not auth_store.has_project_role(resolved_user, target_pid, "admin"):
                    return JSONResponse(status_code=403, content={"detail": "Project Admin role required to delete a project."})
            elif req_path == "/api/v1/v3/projects" and method == "POST":
                # Creating a project requires at least editor on default or global admin
                if not auth_store.has_project_role(resolved_user, DEFAULT_PROJECT_ID, "editor"):
                    return JSONResponse(status_code=403, content={"detail": "Editor or Admin role required to create projects."})
            elif not req_path.startswith("/api/v1/v3/projects"):
                min_role = "viewer" if is_read else "editor"
                if not auth_store.has_project_role(resolved_user, req_pid, min_role):
                    msg = (
                        "Viewer role is read-only on this project. Request Editor access from a Project Admin."
                        if min_role == "editor" and auth_store.has_project_role(resolved_user, req_pid, "viewer")
                        else f"You do not have {min_role} access to project {req_pid!r}."
                    )
                    return JSONResponse(status_code=403, content={"detail": msg})

        tok = _CURRENT_PROJECT_ID.set(req_pid)
        utok = set_current_user(resolved_user)
        t0 = _time.perf_counter()
        try:
            response = await call_next(request)
            elapsed_ms = round((_time.perf_counter() - t0) * 1000.0, 1)
            if req_path.startswith("/api/"):
                lvl = logging.ERROR if response.status_code >= 500 else (logging.WARNING if response.status_code >= 400 else logging.INFO)
                diag_logger.log(lvl, "%s %s -> %s (%.1f ms)", request.method, req_path, response.status_code, elapsed_ms)
            return response
        except Exception as exc:  # noqa: BLE001
            elapsed_ms = round((_time.perf_counter() - t0) * 1000.0, 1)
            diag_logger.error("UNHANDLED %s %s (%.1f ms): %s\n%s", request.method, req_path, elapsed_ms, exc, _tb.format_exc())
            raise
        finally:
            reset_current_user(utok)
            _CURRENT_PROJECT_ID.reset(tok)

    @app.get("/api/v1/diagnostics/logs/export")
    def export_diagnostic_logs():
        from fastapi.responses import PlainTextResponse

        content = diag_log_path.read_text(encoding="utf-8", errors="replace") if diag_log_path.exists() else "No logs recorded yet.\n"
        return PlainTextResponse(
            content=content,
            media_type="text/plain",
            headers={"Content-Disposition": 'attachment; filename="visionops_diagnostics.log"'},
        )

    @app.get("/api/v1/health/live")
    def health_live() -> dict:
        return {"status": "ok", "version": __version__, "server_mode": cfg.server_mode, "auth_mode": auth_store.auth_mode}

    def _browse_roots_map() -> dict[str, Path]:
        pid = _CURRENT_PROJECT_ID.get()
        proj = catalog.get_project(pid)
        out_root = roots.get_root("output").path.resolve()
        in_root = roots.get_root("input").path.resolve()
        proj_root = Path(proj["root_dir"]).resolve() if proj and proj.get("root_dir") else out_root.parent.resolve()
        data_root = cfg.output_root.resolve().parent.resolve()
        return {
            "output": out_root,
            "input": in_root,
            "project": proj_root,
            "data": data_root,
            "models": cfg.models_dir.resolve(),
        }

    def _native_picker_available() -> bool:
        if cfg.server_mode in {"docker", "team"} or Path("/.dockerenv").exists():
            return False
        if sys.platform == "darwin" or os.name == "nt":
            return True
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))

    @app.get("/api/v1/system/browse-fs")
    def browse_server_fs(
        root: str = Query(default="output"),
        rel: str = Query(default=""),
        include_files: bool = Query(default=False),
    ) -> dict:
        """Docker- and remote-team-safe server directory/file browser scoped strictly inside workspace roots."""
        rmap = _browse_roots_map()
        base = rmap.get(root)
        if base is None:
            raise HTTPException(status_code=400, detail=f"Unknown browse root: {root!r}. Allowed: {sorted(rmap)}")
        base.mkdir(parents=True, exist_ok=True)
        clean_rel = rel.strip().replace("\\", "/").lstrip("/")
        target = (base / clean_rel).resolve() if clean_rel else base
        try:
            target.relative_to(base)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="Path escapes approved workspace root.") from exc
        if not target.exists() or not target.is_dir():
            target = base
            clean_rel = ""

        dirs: list[dict] = []
        files: list[dict] = []
        try:
            for entry in sorted(target.iterdir(), key=lambda p: p.name.lower()):
                if entry.name.startswith("."):
                    continue
                entry_rel = entry.relative_to(base).as_posix()
                if entry.is_dir():
                    dirs.append({"name": entry.name, "rel_path": entry_rel, "abs_path": str(entry.resolve())})
                elif include_files and entry.is_file():
                    files.append(
                        {
                            "name": entry.name,
                            "rel_path": entry_rel,
                            "abs_path": str(entry.resolve()),
                            "size_bytes": entry.stat().st_size,
                        }
                    )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=f"Permission denied reading {target}: {exc}") from exc

        parent_rel = None
        if target != base:
            parent_rel = target.parent.relative_to(base).as_posix()
            if parent_rel == ".":
                parent_rel = ""

        return {
            "root": root,
            "current_rel": target.relative_to(base).as_posix() if target != base else "",
            "current_abs": str(target),
            "parent_rel": parent_rel,
            "native_picker_available": _native_picker_available(),
            "roots": [{"id": k, "path": str(v)} for k, v in rmap.items()],
            "dirs": dirs[:500],
            "files": files[:500],
        }

    @app.post("/api/v1/system/mkdir", status_code=201)
    def create_server_folder(payload: dict) -> dict:
        root = str(payload.get("root") or "output")
        rel = str(payload.get("rel") or "").strip().replace("\\", "/").lstrip("/")
        name = sanitize_filename_component(str(payload.get("name") or "").strip())
        if not name:
            raise HTTPException(status_code=422, detail="Folder name is required.")
        rmap = _browse_roots_map()
        base = rmap.get(root)
        if base is None:
            raise HTTPException(status_code=400, detail=f"Unknown root: {root!r}")
        parent = (base / rel).resolve() if rel else base
        target = (parent / name).resolve()
        try:
            target.relative_to(base)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="Cannot create folder outside approved workspace root.") from exc
        target.mkdir(parents=True, exist_ok=True)
        return {"created": True, "rel_path": target.relative_to(base).as_posix(), "abs_path": str(target)}

    @app.post("/api/v1/system/pick-folder")
    def pick_local_folder(payload: dict | None = None) -> dict:
        import subprocess

        if not _native_picker_available():
            return {"path": "", "cancelled": True, "native_unavailable": True}

        title = str((payload or {}).get("title") or "Select Folder").replace('"', "").replace("'", "")
        selected = ""
        try:
            # Prefer native pywebview dialog when running inside the desktop window (100% reliable on Windows/macOS/Linux)
            try:
                import webview  # type: ignore[import-not-found]

                if getattr(webview, "windows", None):
                    picked = webview.windows[0].create_file_dialog(webview.FOLDER_DIALOG)
                    if picked and len(picked) > 0:
                        return {"path": str(picked[0]), "cancelled": False}
                    return {"path": "", "cancelled": True}
            except Exception:
                pass

            if sys.platform == "darwin":
                res = subprocess.run(
                    ["osascript", "-e", f'POSIX path of (choose folder with prompt "{title}")'],
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                if res.returncode == 0:
                    selected = res.stdout.strip().rstrip("/")
            elif os.name == "nt":
                # Avoid invoking pythonw.exe or a frozen PyInstaller exe with -c (WIN-R08)
                console_py: Path | None = None
                if not getattr(sys, "frozen", False):
                    cur_exe = Path(sys.executable)
                    if cur_exe.name.lower() == "pythonw.exe":
                        sib = cur_exe.with_name("python.exe")
                        if sib.exists():
                            console_py = sib
                    else:
                        console_py = cur_exe
                if console_py is not None:
                    tk_code = (
                        "import tkinter as tk; from tkinter import filedialog; "
                        "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True); "
                        f'p = filedialog.askdirectory(title="{title}"); '
                        "print(p or ''); r.destroy()"
                    )
                    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                    res = subprocess.run(
                        [str(console_py), "-c", tk_code],
                        capture_output=True,
                        text=True,
                        timeout=120,
                        creationflags=creationflags,
                    )
                    if res.returncode == 0 and res.stdout.strip():
                        selected = res.stdout.strip()
                if not selected:
                    ps_script = (
                        "Add-Type -AssemblyName System.Windows.Forms; "
                        "$owner = New-Object System.Windows.Forms.Form; $owner.TopMost = $true; $owner.StartPosition = 'CenterScreen'; "
                        "$dlg = New-Object System.Windows.Forms.FolderBrowserDialog; "
                        f'$dlg.Description = "{title}"; '
                        "$dlg.UseDescriptionForTitle = $true; "
                        "if ($dlg.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $dlg.SelectedPath }"
                    )
                    res2 = subprocess.run(
                        ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-STA", "-Command", ps_script],
                        capture_output=True,
                        text=True,
                        timeout=120,
                    )
                    if res2.returncode == 0:
                        selected = res2.stdout.strip()
            else:
                if shutil.which("zenity"):
                    res = subprocess.run(
                        ["zenity", "--file-selection", "--directory", f"--title={title}"],
                        capture_output=True,
                        text=True,
                        timeout=120,
                    )
                    if res.returncode == 0:
                        selected = res.stdout.strip()
                elif shutil.which("kdialog"):
                    res = subprocess.run(
                        ["kdialog", "--getexistingdirectory", str(Path.home()), "--title", title],
                        capture_output=True,
                        text=True,
                        timeout=120,
                    )
                    if res.returncode == 0:
                        selected = res.stdout.strip()
                else:
                    tk_code = f'import tkinter as tk; from tkinter import filedialog; r=tk.Tk(); r.withdraw(); print(filedialog.askdirectory(title="{title}") or "")'
                    res = subprocess.run([sys.executable, "-c", tk_code], capture_output=True, text=True, timeout=120)
                    if res.returncode == 0:
                        selected = res.stdout.strip()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"Folder picker failed: {exc}") from exc

        return {"path": selected, "cancelled": not bool(selected)}

    @app.post("/api/v1/system/pick-file")
    def pick_local_file(payload: dict | None = None) -> dict:
        import subprocess

        if not _native_picker_available():
            return {"path": "", "cancelled": True, "native_unavailable": True}

        title = str((payload or {}).get("title") or "Select Image File").replace('"', "").replace("'", "")
        selected = ""
        try:
            try:
                import webview  # type: ignore[import-not-found]

                if getattr(webview, "windows", None):
                    file_types = ("Image Files (*.jpg;*.jpeg;*.png;*.webp;*.bmp;*.tif;*.tiff)", "All files (*.*)")
                    picked = webview.windows[0].create_file_dialog(webview.OPEN_DIALOG, allow_multiple=False, file_types=file_types)
                    if picked and len(picked) > 0:
                        return {"path": str(picked[0]), "cancelled": False}
                    return {"path": "", "cancelled": True}
            except Exception:
                pass

            if sys.platform == "darwin":
                res = subprocess.run(
                    ["osascript", "-e", f'POSIX path of (choose file with prompt "{title}" of type {{"public.image"}})'],
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                if res.returncode == 0:
                    selected = res.stdout.strip()
            elif os.name == "nt":
                # Avoid invoking pythonw.exe or a frozen exe with -c; add PowerShell OpenFileDialog fallback (WIN-R08)
                console_py: Path | None = None
                if not getattr(sys, "frozen", False):
                    cur_exe = Path(sys.executable)
                    if cur_exe.name.lower() == "pythonw.exe":
                        sib = cur_exe.with_name("python.exe")
                        if sib.exists():
                            console_py = sib
                    else:
                        console_py = cur_exe
                if console_py is not None:
                    tk_code = (
                        "import tkinter as tk; from tkinter import filedialog; "
                        "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True); "
                        f'p = filedialog.askopenfilename(title="{title}", filetypes=[("Images", "*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff"), ("All files", "*.*")]); '
                        "print(p or ''); r.destroy()"
                    )
                    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                    res = subprocess.run(
                        [str(console_py), "-c", tk_code],
                        capture_output=True,
                        text=True,
                        timeout=120,
                        creationflags=creationflags,
                    )
                    if res.returncode == 0 and res.stdout.strip():
                        selected = res.stdout.strip()
                if not selected:
                    ps_script = (
                        "Add-Type -AssemblyName System.Windows.Forms; "
                        "$owner = New-Object System.Windows.Forms.Form; $owner.TopMost = $true; $owner.StartPosition = 'CenterScreen'; "
                        "$dlg = New-Object System.Windows.Forms.OpenFileDialog; "
                        f'$dlg.Title = "{title}"; '
                        "$dlg.Filter = 'Image Files|*.jpg;*.jpeg;*.png;*.webp;*.bmp;*.tif;*.tiff|All Files|*.*'; "
                        "if ($dlg.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $dlg.FileName }"
                    )
                    res2 = subprocess.run(
                        ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-STA", "-Command", ps_script],
                        capture_output=True,
                        text=True,
                        timeout=120,
                    )
                    if res2.returncode == 0:
                        selected = res2.stdout.strip()
            else:
                if shutil.which("zenity"):
                    res = subprocess.run(
                        ["zenity", "--file-selection", f"--title={title}"],
                        capture_output=True,
                        text=True,
                        timeout=120,
                    )
                    if res.returncode == 0:
                        selected = res.stdout.strip()
                else:
                    tk_code = f'import tkinter as tk; from tkinter import filedialog; r=tk.Tk(); r.withdraw(); print(filedialog.askopenfilename(title="{title}") or "")'
                    res = subprocess.run([sys.executable, "-c", tk_code], capture_output=True, text=True, timeout=120)
                    if res.returncode == 0:
                        selected = res.stdout.strip()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"File picker failed: {exc}") from exc

        return {"path": selected, "cancelled": not bool(selected)}

    @app.get("/api/v1/health/ready")
    def health_ready() -> dict:
        ffmpeg_ok = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
        roots_ok = all(r.path.exists() for r in roots.list_roots())
        ready = ffmpeg_ok and roots_ok
        return {
            "ready": ready,
            "ffmpeg_available": ffmpeg_ok,
            "roots_mounted": roots_ok,
            "db_path_exists": cfg.db_path.exists(),
        }

    @app.get("/api/v1/devices")
    def list_devices() -> dict:
        cuda_ok = False
        mps_ok = False
        try:
            import torch  # type: ignore[import-not-found]
            cuda_ok = bool(torch.cuda.is_available())
            mps_ok = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        except ImportError:
            pass

        if cuda_ok:
            return {"gpu_available": True, "mode": "cuda", "devices": ["cuda:0"], "note": "NVIDIA CUDA GPU detected."}
        if mps_ok:
            return {"gpu_available": True, "mode": "apple_mps", "devices": ["mps"], "note": "Apple Silicon Metal (MPS) GPU detected. Keep 1 heavy model loaded at a time on 24 GB unified memory."}
        return {
            "gpu_available": False,
            "mode": "cpu_only",
            "devices": [],
            "note": "No CUDA/MPS PyTorch runtime detected. CPU data-engineering workflows are active; install torch for Apple Silicon MPS or NVIDIA CUDA.",
        }

    @app.get("/api/v1/models")
    def list_models() -> dict:
        return {"models": get_model_registry()}

    def _compile_overlay_video(frame_paths: list[Path], out_mp4: Path, fps: int = 8) -> bool:
        """Compile an ordered list of overlay images into a browser-compatible H.264 MP4 video."""
        import subprocess
        import tempfile

        valid = [p for p in frame_paths if p.exists() and p.is_file()]
        if not valid or not shutil.which("ffmpeg"):
            return False
        with tempfile.TemporaryDirectory(prefix="vo_vid_") as td:
            td_path = Path(td)
            for idx, src in enumerate(valid):
                shutil.copy2(src, td_path / f"f_{idx:05d}.jpg")
            cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-framerate",
                str(max(1, fps)),
                "-i",
                str(td_path / "f_%05d.jpg"),
                "-vf",
                "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out_mp4),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            return res.returncode == 0 and out_mp4.exists()

    @app.get("/api/v1/depth/models")
    def list_depth_models() -> dict:
        return {"models": get_depth_model_registry(cfg.models_dir)}

    @app.post("/api/v1/depth/predict", status_code=201)
    def depth_predict(payload: dict) -> dict:
        from PIL import Image

        root_alias = str(payload.get("input_root_alias") or "output")
        rel_paths = payload.get("relative_paths") or []
        model_choice = str(payload.get("model_id") or "depth-anything-v2-large").strip()
        out_rel = str(payload.get("output_relative_dir") or "depth_maps").strip() or "depth_maps"
        colormap_name = str(payload.get("colormap") or "inferno").lower()
        if not rel_paths:
            raise HTTPException(status_code=422, detail="relative_paths must be a non-empty list")
        try:
            out_dir = roots.resolve("output", out_rel, require_writable=True)
            resolved = [(roots.resolve(root_alias, p, require_writable=False), p) for p in rel_paths]
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        def _resolve_existing_det_image(alias: str, rel_p: str) -> Path | None:
            clean = str(rel_p).replace("\\", "/").lstrip("/")
            candidates = [(alias, clean)]
            for pref in ("output/", "input/"):
                if clean.startswith(pref):
                    candidates.append((pref.rstrip("/"), clean[len(pref):]))
            alt_alias = "input" if alias == "output" else "output"
            candidates.append((alt_alias, clean))
            for a, c in candidates:
                try:
                    cand = roots.resolve(a, c, require_writable=False)
                    if cand.exists() and cand.is_file():
                        return cand
                except PathSafetyError:
                    continue
            return None

        resolved_existing: list[tuple[Path, str]] = []
        for img_path, rel in resolved:
            if img_path.exists() and img_path.is_file():
                resolved_existing.append((img_path, rel))
            else:
                found = _resolve_existing_det_image(root_alias, rel)
                if found is not None:
                    resolved_existing.append((found, rel))
        if not resolved_existing:
            raise HTTPException(
                status_code=404,
                detail=f"None of the {len(resolved)} selected images were found on disk (first tried: {resolved[0][0]}). Click 'Load Frames' first.",
            )
        resolved = resolved_existing

        try:
            predictor = DepthPredictor(model_choice, cfg.models_dir)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except MemoryError as exc:
            raise HTTPException(
                status_code=503,
                detail="This device does not have enough memory (RAM) to load the selected depth model. Try fewer frames or a GPU-enabled machine.",
            ) from exc

        out_dir.mkdir(parents=True, exist_ok=True)
        input_mode = str(payload.get("input_mode") or "videos").strip().lower()
        is_image_mode = input_mode == "images"
        save_frames = bool(payload["save_frames"]) if "save_frames" in payload and payload["save_frames"] is not None else is_image_mode
        save_video = bool(payload["save_video"]) if "save_video" in payload and payload["save_video"] is not None else (not is_image_mode)
        if not save_frames and not save_video:
            save_frames = True
        preview_rel_paths: list[str] = []
        color_frame_paths: list[Path] = []
        raw_frame_paths: list[Path] = []
        manifest_items: list[dict] = []
        for img_path, rel in resolved:
            try:
                with Image.open(img_path) as im:
                    pil_rgb = im.convert("RGB")
                depth_f32 = predictor.predict(pil_rgb)
                raw_16_path, color_path, d_min, d_max = save_depth_visuals(
                    depth_f32, out_dir, img_path.stem, colormap_name=colormap_name
                )
            except MemoryError as exc:
                raise HTTPException(
                    status_code=503,
                    detail="This device ran out of memory while estimating depth. Try fewer frames or a GPU-enabled machine.",
                ) from exc
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(status_code=500, detail=f"Depth estimation failed on {img_path.name}: {exc}") from exc

            color_frame_paths.append(color_path)
            raw_frame_paths.append(raw_16_path)
            color_name = color_path.name
            if save_frames:
                preview_rel_paths.append(str(color_path) if Path(out_rel).is_absolute() else f"{out_rel.strip('/')}/{color_name}")
            manifest_items.append(
                {
                    "source": rel,
                    "model_id": model_choice,
                    "backend": predictor.backend_name,
                    "depth_16bit_file": raw_16_path.name if save_frames else None,
                    "depth_color_file": color_name if save_frames else None,
                    "min_val": round(d_min, 3),
                    "max_val": round(d_max, 3),
                }
            )

        overlay_video_path = out_dir / "depth_overlay.mp4"
        video_ok = _compile_overlay_video(color_frame_paths, overlay_video_path, fps=8) if save_video else False
        overlay_video_rel = (
            (str(overlay_video_path) if Path(out_rel).is_absolute() else f"{out_rel.strip('/')}/{overlay_video_path.name}")
            if video_ok
            else None
        )
        if not save_frames and video_ok:
            for p in color_frame_paths + raw_frame_paths:
                p.unlink(missing_ok=True)

        manifest_path = out_dir / "depth_manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "model_id": model_choice,
                    "backend": predictor.backend_name,
                    "colormap": colormap_name,
                    "save_frames": save_frames,
                    "overlay_video_file": overlay_video_path.name if video_ok else None,
                    "items": manifest_items,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return {
            "model_id": model_choice,
            "backend": predictor.backend_name,
            "images_processed": len(manifest_items),
            "output_dir": str(out_dir),
            "preview_relative_paths": preview_rel_paths,
            "overlay_video_file": str(overlay_video_path) if video_ok else None,
            "overlay_video_relative_path": overlay_video_rel,
            "frames_saved": save_frames,
            "manifest_file": str(manifest_path),
        }

    @app.get("/api/v1/detection/models")
    def list_detection_models() -> dict:
        return {"models": get_detection_model_registry(cfg.models_dir)}

    @app.post("/api/v1/detection/predict", status_code=201)
    def detection_predict(payload: dict) -> dict:
        try:
            import cv2
            import numpy as np
            import torch
            from PIL import Image
        except ImportError as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Detection runtime dependency missing ({exc}). Install optional [ai] dependencies.",
            ) from exc

        root_alias = str(payload.get("input_root_alias") or "output")
        rel_paths = payload.get("relative_paths") or []
        model_choice = str(payload.get("model_id") or "grounding-dino-tiny").strip()
        out_rel = str(payload.get("output_relative_dir") or "grounding_dino_boxes").strip() or "grounding_dino_boxes"
        raw_prompt = str(payload.get("text_prompt") or "person. car. phone. cup.").strip()
        # Support both quoted comma-separated ("person", "car") and dot-separated (person. car.)
        if "," in raw_prompt or '"' in raw_prompt:
            parts = [p.strip().strip('"').strip("'").strip() for p in raw_prompt.split(",") if p.strip().strip('"').strip("'").strip()]
            text_prompt = ". ".join(parts) + "." if parts else "object."
        else:
            text_prompt = raw_prompt if raw_prompt.endswith(".") else (raw_prompt + ".")
        box_threshold = float(payload.get("box_threshold", 0.3))
        max_boxes = max(1, int(payload.get("max_boxes", 50)))
        if not rel_paths:
            raise HTTPException(status_code=422, detail="relative_paths must be a non-empty list")
        try:
            out_dir = roots.resolve("output", out_rel, require_writable=True)
            resolved = [(roots.resolve(root_alias, p, require_writable=False), p) for p in rel_paths]
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        device = "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
        models_dir = cfg.models_dir.resolve()

        def _resolve_existing_det_image(alias: str, rel_p: str) -> Path | None:
            clean = str(rel_p).replace("\\", "/").lstrip("/")
            candidates = [(alias, clean)]
            for pref in ("output/", "input/"):
                if clean.startswith(pref):
                    candidates.append((pref.rstrip("/"), clean[len(pref):]))
            alt_alias = "input" if alias == "output" else "output"
            candidates.append((alt_alias, clean))
            for a, c in candidates:
                try:
                    cand = roots.resolve(a, c, require_writable=False)
                    if cand.exists() and cand.is_file():
                        return cand
                except PathSafetyError:
                    continue
            return None

        resolved_existing: list[tuple[Path, str]] = []
        for img_path, rel in resolved:
            if img_path.exists() and img_path.is_file():
                resolved_existing.append((img_path, rel))
            else:
                found = _resolve_existing_det_image(root_alias, rel)
                if found is not None:
                    resolved_existing.append((found, rel))
        if not resolved_existing:
            raise HTTPException(
                status_code=404,
                detail=f"None of the {len(resolved)} selected images were found on disk (first tried: {resolved[0][0]}). Click 'Load Frames' first.",
            )
        resolved = resolved_existing

        input_mode = str(payload.get("input_mode") or "videos").strip().lower()
        is_image_mode = input_mode == "images"
        save_frames = bool(payload["save_frames"]) if "save_frames" in payload and payload["save_frames"] is not None else is_image_mode
        save_video = bool(payload["save_video"]) if "save_video" in payload and payload["save_video"] is not None else (not is_image_mode)
        if not save_frames and not save_video:
            save_frames = True
        out_dir.mkdir(parents=True, exist_ok=True)
        overlays_dir = out_dir / "overlays"
        overlays_dir.mkdir(parents=True, exist_ok=True)
        preview_rel_paths: list[str] = []
        overlay_paths: list[Path] = []
        all_detections: list[dict] = []
        total_boxes = 0

        # Route 1: Apache-2.0 RT-DETR (HuggingFace PekingU/rtdetr_r50vd) OR custom HF/ONNX detector
        custom_weight = (models_dir / Path(model_choice).name).resolve() if model_choice not in {"grounding-dino-tiny", "rtdetr-l", "rtdetr-r50vd"} else None
        if model_choice in {"rtdetr-l", "rtdetr-r50vd"} or (custom_weight is not None and custom_weight.exists()):
            from PIL import ImageDraw

            if model_choice in {"rtdetr-l", "rtdetr-r50vd"}:
                local_rtdetr = (models_dir / "rtdetr-r50vd").resolve()
                if not local_rtdetr.exists():
                    raise HTTPException(
                        status_code=503,
                        detail=f"Apache-2.0 RT-DETR R50VD not found in {local_rtdetr}. Run: visionops-download-models --only rtdetr",
                    )
                model_source = local_rtdetr
            else:
                model_source = custom_weight  # type: ignore[assignment]

            if model_source.is_dir() and (model_source / "config.json").is_file():
                try:
                    from transformers import AutoImageProcessor, AutoModelForObjectDetection  # type: ignore[import-not-found]
                except ImportError as exc:
                    raise HTTPException(status_code=503, detail="transformers is not installed (install optional [ai] extra).") from exc

                proc = AutoImageProcessor.from_pretrained(str(model_source))
                det_mod = AutoModelForObjectDetection.from_pretrained(str(model_source)).to(device).eval()
                id2label = getattr(det_mod.config, "id2label", {}) or {}
                for img_path, rel in resolved:
                    with Image.open(img_path) as im:
                        pil_rgb = im.convert("RGB")
                        w, h = pil_rgb.size
                    inputs = proc(images=pil_rgb, return_tensors="pt").to(device)
                    with torch.no_grad():
                        outputs = det_mod(**inputs)
                    post = proc.post_process_object_detection(outputs, threshold=box_threshold, target_sizes=torch.tensor([[h, w]]))[0]
                    boxes_out: list[dict] = []
                    draw_im = pil_rgb.copy()
                    draw = ImageDraw.Draw(draw_im)
                    for sc_t, lbl_t, box_t in list(zip(post["scores"], post["labels"], post["boxes"]))[:max_boxes]:
                        x1, y1, x2, y2 = [round(float(v), 1) for v in box_t.tolist()]
                        sc = round(float(sc_t.item()), 3)
                        cid = int(lbl_t.item())
                        lbl = str(id2label.get(cid, id2label.get(str(cid), f"class_{cid}")))
                        boxes_out.append({"label": lbl, "score": sc, "bbox_xyxy": [x1, y1, x2, y2]})
                        draw.rectangle([x1, y1, x2, y2], outline=(56, 189, 248), width=3)
                        draw.text((max(2, x1 + 4), max(2, y1 + 4)), f"{lbl} {sc:.2f}", fill=(255, 255, 255))
                    total_boxes += len(boxes_out)
                    ov_name = f"{img_path.stem}_boxes.jpg"
                    ov_file = overlays_dir / ov_name
                    draw_im.save(ov_file, quality=92)
                    overlay_paths.append(ov_file)
                    if save_frames:
                        preview_rel_paths.append(str(ov_file) if Path(out_rel).is_absolute() else f"{out_rel.strip('/')}/overlays/{ov_name}")
                    all_detections.append({"source": rel, "width": w, "height": h, "detections": boxes_out})
            elif model_source.is_file() and model_source.suffix.lower() == ".onnx":
                import onnxruntime as ort
                from visionops.core.inference.runner import _parse_onnx_or_tensor_detections

                sess = ort.InferenceSession(str(model_source), providers=["CPUExecutionProvider"])
                inp = sess.get_inputs()[0]
                in_h = int(inp.shape[2]) if len(inp.shape) >= 4 and isinstance(inp.shape[2], int) and inp.shape[2] > 0 else 640
                in_w = int(inp.shape[3]) if len(inp.shape) >= 4 and isinstance(inp.shape[3], int) and inp.shape[3] > 0 else 640
                for img_path, rel in resolved:
                    with Image.open(img_path) as im:
                        pil_rgb = im.convert("RGB")
                        w, h = pil_rgb.size
                    arr = np.asarray(pil_rgb.resize((in_w, in_h)), dtype=np.float32) / 255.0
                    outs = sess.run(None, {inp.name: np.transpose(arr, (2, 0, 1))[None, ...]})
                    boxes_out = _parse_onnx_or_tensor_detections(outs[0], w, h, in_w, in_h, box_threshold, {})[:max_boxes]
                    draw_im = pil_rgb.copy()
                    draw = ImageDraw.Draw(draw_im)
                    for b in boxes_out:
                        x1, y1, x2, y2 = b["bbox_xyxy"]
                        draw.rectangle([x1, y1, x2, y2], outline=(56, 189, 248), width=3)
                        draw.text((max(2, x1 + 4), max(2, y1 + 4)), f"{b['label']} {b['score']:.2f}", fill=(255, 255, 255))
                    total_boxes += len(boxes_out)
                    ov_name = f"{img_path.stem}_boxes.jpg"
                    ov_file = overlays_dir / ov_name
                    draw_im.save(ov_file, quality=92)
                    overlay_paths.append(ov_file)
                    if save_frames:
                        preview_rel_paths.append(str(ov_file) if Path(out_rel).is_absolute() else f"{out_rel.strip('/')}/overlays/{ov_name}")
                    all_detections.append({"source": rel, "width": w, "height": h, "detections": boxes_out})
            else:
                raise HTTPException(
                    status_code=422,
                    detail=f"Unsupported custom detector '{model_source.name}'. Supply an ONNX (.onnx) detector or HuggingFace Transformers directory (pure Apache-2.0).",
                )

            overlay_video_path = out_dir / "detections_overlay.mp4"
            video_ok = _compile_overlay_video(overlay_paths, overlay_video_path, fps=8) if save_video else False
            overlay_video_rel = (
                (str(overlay_video_path) if Path(out_rel).is_absolute() else f"{out_rel.strip('/')}/{overlay_video_path.name}")
                if video_ok
                else None
            )
            if not save_frames and video_ok:
                shutil.rmtree(overlays_dir, ignore_errors=True)

            out_json = out_dir / "rtdetr_detections.json"
            out_json.write_text(json.dumps({"model": model_choice, "items": all_detections}, indent=2), encoding="utf-8")
            return {
                "model_id": model_choice,
                "images_processed": len(all_detections),
                "total_boxes": total_boxes,
                "output_dir": str(out_dir),
                "output_file": str(out_json),
                "preview_relative_paths": preview_rel_paths,
                "overlay_video_file": str(overlay_video_path) if video_ok else None,
                "overlay_video_relative_path": overlay_video_rel,
                "frames_saved": save_frames,
            }

        # Route 2: Grounding DINO Tiny (Zero-Shot Text-Prompted)
        try:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor  # type: ignore[import-not-found]
        except ImportError as exc:
            raise HTTPException(status_code=503, detail="transformers is not installed (install optional [ai] extra).") from exc

        local_gdino = (models_dir / "grounding-dino-tiny").resolve()
        if not local_gdino.exists():
            raise HTTPException(
                status_code=503,
                detail=f"Grounding DINO model not found in {local_gdino}. Run: visionops-download-models --only grounding-dino",
            )

        processor = AutoProcessor.from_pretrained(str(local_gdino))
        model = AutoModelForZeroShotObjectDetection.from_pretrained(str(local_gdino)).to(device)
        model.eval()

        for img_path, rel in resolved:
            if not img_path.exists():
                continue
            with Image.open(img_path) as im:
                pil_rgb = im.convert("RGB")
                w, h = pil_rgb.size
                img_bgr = cv2.cvtColor(np.array(pil_rgb), cv2.COLOR_RGB2BGR)

            inputs = processor(images=pil_rgb, text=text_prompt.lower(), return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model(**inputs)
            results = processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=box_threshold,
                text_threshold=box_threshold,
                target_sizes=[(h, w)],
            )[0]

            boxes_out: list[dict] = []
            for box, score, label in zip(results["boxes"], results["scores"], results["labels"]):
                x1, y1, x2, y2 = [round(float(v), 1) for v in box.detach().cpu().tolist()]
                sc = round(float(score.detach().cpu().item()), 3)
                lbl = str(label)
                boxes_out.append({"label": lbl, "score": sc, "bbox_xyxy": [x1, y1, x2, y2]})
                cv2.rectangle(img_bgr, (int(x1), int(y1)), (int(x2), int(y2)), (99, 102, 241), 2)
                cv2.putText(img_bgr, f"{lbl} {sc:.2f}", (int(x1), max(14, int(y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (99, 102, 241), 2)

            total_boxes += len(boxes_out)
            ov_name = f"{img_path.stem}_boxes.jpg"
            ov_file = overlays_dir / ov_name
            cv2.imwrite(str(ov_file), img_bgr)
            overlay_paths.append(ov_file)
            if save_frames:
                preview_rel_paths.append(str(ov_file) if Path(out_rel).is_absolute() else f"{out_rel.strip('/')}/overlays/{ov_name}")
            all_detections.append({"source": rel, "width": w, "height": h, "detections": boxes_out})

        overlay_video_path = out_dir / "detections_overlay.mp4"
        video_ok = _compile_overlay_video(overlay_paths, overlay_video_path, fps=8) if save_video else False
        overlay_video_rel = (
            (str(overlay_video_path) if Path(out_rel).is_absolute() else f"{out_rel.strip('/')}/{overlay_video_path.name}")
            if video_ok
            else None
        )
        if not save_frames and video_ok:
            shutil.rmtree(overlays_dir, ignore_errors=True)

        out_json = out_dir / "grounding_dino_detections.json"
        out_json.write_text(json.dumps({"model": "grounding-dino-tiny", "prompt": text_prompt, "items": all_detections}, indent=2), encoding="utf-8")
        return {
            "model_id": "grounding-dino-tiny",
            "images_processed": len(all_detections),
            "total_boxes": total_boxes,
            "output_dir": str(out_dir),
            "output_file": str(out_json),
            "preview_relative_paths": preview_rel_paths,
            "overlay_video_file": str(overlay_video_path) if video_ok else None,
            "overlay_video_relative_path": overlay_video_rel,
            "frames_saved": save_frames,
        }

    @app.post("/api/v1/exports/boxes")
    def export_detection_boxes(payload: dict) -> dict:
        fmt = str(payload.get("format") or "coco").lower()
        tasks = payload.get("tasks") or []
        out_rel = str(payload.get("output_relative_dir") or "").strip()
        if not tasks and out_rel:
            try:
                out_dir = roots.resolve("output", out_rel, require_writable=False)
                for fname in ("rtdetr_detections.json", "grounding_dino_detections.json"):
                    det_file = out_dir / fname
                    if det_file.exists():
                        raw = json.loads(det_file.read_text(encoding="utf-8"))
                        for item in raw.get("items", []):
                            dets = [
                                {
                                    "label": d.get("label", "Object"),
                                    "box_xyxy": d.get("bbox_xyxy") or d.get("box_xyxy") or [0, 0, 0, 0],
                                    "score": d.get("score", 1.0),
                                }
                                for d in item.get("detections", [])
                            ]
                            tasks.append(
                                {
                                    "image_url": item.get("source", "image.jpg"),
                                    "original_width": int(item.get("width", 640)),
                                    "original_height": int(item.get("height", 360)),
                                    "detections": dets,
                                }
                            )
                        break
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(status_code=400, detail=f"Failed to read detections from {out_rel}: {exc}") from exc
        if fmt == "coco":
            return {"format": "coco", "data": export_boxes_coco(tasks)}
        if fmt == "yolo":
            return {"format": "yolo", "data": export_boxes_yolo(tasks)}
        if fmt == "label_studio":
            return {"format": "label_studio", "data": export_boxes_label_studio(tasks, model_version=str(payload.get("model_version") or "visionops-det-v2"))}
        raise HTTPException(status_code=422, detail=f"Unsupported box export format: {fmt!r}")

    @app.get("/api/v1/conversion/capabilities")
    def conversion_capabilities() -> dict:
        return {
            "capabilities": get_conversion_capabilities(),
            "supported_matrix": CONVERSION_COMPATIBILITY_MATRIX,
        }

    @app.post("/api/v1/conversion/convert", status_code=201)
    def conversion_convert(payload: dict) -> dict:
        model_name = str(payload.get("model_name") or "").strip()
        target_format = str(payload.get("target_format") or "onnx").strip().lower()
        precision = str(payload.get("precision") or "fp32").strip().lower()
        imgsz = int(payload.get("imgsz", 640))
        opset = int(payload.get("opset", 17))
        out_rel = str(payload.get("output_relative_dir") or "converted_models").strip() or "converted_models"
        if not model_name:
            raise HTTPException(status_code=422, detail="model_name is required")
        if target_format not in {"onnx", "torchscript", "jit", "coreml", "tflite"}:
            raise HTTPException(status_code=422, detail="Unsupported target_format. Allowed: onnx, torchscript, jit, coreml, tflite")
        if precision not in {"fp32", "fp16", "int8"}:
            raise HTTPException(status_code=422, detail="Unsupported precision. Allowed: fp32, fp16, int8")
        try:
            out_dir = roots.resolve("output", out_rel, require_writable=True)
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        src_path = (cfg.models_dir.resolve() / Path(model_name).name).resolve()
        if not src_path.exists():
            raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found in ./models/")

        src_ext = src_path.suffix.lower()
        out_dir.mkdir(parents=True, exist_ok=True)
        # Validate conversion compatibility upfront so users get explicit guidance instead of cryptic errors
        if src_ext == ".onnx":
            if target_format != "onnx" or precision != "int8":
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"Cannot convert ONNX graph '{model_name}' to '{target_format}' ({precision}). "
                        "An .onnx model can only be quantized directly to ONNX (INT8) via ONNX Runtime. "
                        "To export TorchScript, CoreML, or TFLite, upload the original PyTorch (.pt) checkpoint."
                    ),
                )
            try:
                from onnxruntime.quantization import QuantType, quantize_dynamic
                import onnxruntime as ort

                dest_path = out_dir / f"{src_path.stem}_int8.onnx"
                quantize_dynamic(str(src_path), str(dest_path), weight_type=QuantType.QUInt8)
                sess = ort.InferenceSession(str(dest_path), providers=["CPUExecutionProvider"])
                ort_verified = len(sess.get_inputs()) > 0
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(status_code=422, detail=f"ONNX INT8 quantization failed: {exc}") from exc
            return {
                "source_model": model_name,
                "target_format": "onnx",
                "precision": "int8",
                "output_path": str(dest_path),
                "size_mb": round(dest_path.stat().st_size / (1024 * 1024), 2) if dest_path.is_file() else 0.0,
                "onnxruntime_verified": ort_verified,
            }

        if src_ext not in {".pt", ".torchscript"}:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Unsupported source weight '{model_name}' ({src_ext}). "
                    "Pure Apache-2.0 Conversion Studio supports PyTorch TorchScript / nn.Module (.pt, .torchscript) -> ONNX / TorchScript / JIT, "
                    "or ONNX (.onnx) -> INT8 Quantized ONNX. Raw state dicts (.safetensors/.pth/.bin) and pre-compiled runtime files "
                    "(.engine/.tflite/.mlpackage/.gguf) cannot be re-exported directly."
                ),
            )

        try:
            import torch

            try:
                module = torch.jit.load(str(src_path), map_location="cpu")
            except Exception:
                loaded = torch.load(str(src_path), map_location="cpu", weights_only=False)
                if not (hasattr(loaded, "eval") and callable(loaded)):
                    raise ValueError(
                        "Source .pt file is a weight-only state_dict rather than a traced TorchScript/nn.Module. "
                        "Export to TorchScript or ONNX first from your training script."
                    )
                module = loaded
            module.eval()
            dummy = torch.randn(1, 3, imgsz, imgsz)
            if precision == "fp16":
                module = module.half()
                dummy = dummy.half()

            ort_verified = False
            if target_format in {"torchscript", "jit"}:
                dest_name = f"{src_path.stem}.jit.pt" if target_format == "jit" else f"{src_path.stem}.torchscript"
                dest_path = out_dir / dest_name
                traced = torch.jit.trace(module, dummy) if not isinstance(module, torch.jit.ScriptModule) else module
                traced.save(str(dest_path))
            elif target_format == "onnx":
                dest_path = out_dir / f"{src_path.stem}.onnx"
                torch.onnx.export(
                    module,
                    dummy,
                    str(dest_path),
                    opset_version=opset,
                    input_names=["input"],
                    output_names=["output"],
                )
                if precision == "int8" and dest_path.is_file():
                    from onnxruntime.quantization import QuantType, quantize_dynamic

                    q_dest = out_dir / f"{dest_path.stem}_int8.onnx"
                    quantize_dynamic(str(dest_path), str(q_dest), weight_type=QuantType.QUInt8)
                    dest_path = q_dest
                import onnxruntime as ort

                sess = ort.InferenceSession(str(dest_path), providers=["CPUExecutionProvider"])
                ort_verified = len(sess.get_inputs()) > 0
            else:
                raise ValueError(
                    f"Target format '{target_format}' requires external vendor SDKs; supported pure open-source targets are 'onnx', 'torchscript', and 'jit'."
                )
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=422, detail=f"Model conversion failed: {exc}") from exc

        return {
            "source_model": model_name,
            "target_format": target_format,
            "output_path": str(dest_path),
            "size_mb": round(dest_path.stat().st_size / (1024 * 1024), 2) if dest_path.is_file() else 0.0,
            "onnxruntime_verified": ort_verified,
        }

    @app.get("/api/v1/inference/models")
    def list_inference_weights() -> dict:
        models_dir = cfg.models_dir.resolve()
        return {
            "models": list_local_weight_files(models_dir),
            "configs": list_local_config_files(models_dir),
            "supported_extensions": sorted(SUPPORTED_MODEL_EXTENSIONS),
            "supported_config_extensions": sorted(SUPPORTED_CONFIG_EXTENSIONS),
        }

    @app.post("/api/v1/inference/configs/upload", status_code=201)
    async def upload_inference_config(request: Request, filename: str = Query(..., min_length=1)) -> dict:
        clean_name = Path(filename).name
        if not clean_name or clean_name in {".", ".."} or "\x00" in clean_name:
            raise HTTPException(status_code=400, detail="Invalid config filename")
        ext = Path(clean_name).suffix.lower()
        if ext not in SUPPORTED_CONFIG_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported config extension '{ext}'. Allowed: {', '.join(sorted(SUPPORTED_CONFIG_EXTENSIONS))}",
            )
        models_dir = cfg.models_dir.resolve()
        models_dir.mkdir(parents=True, exist_ok=True)
        dest = (models_dir / clean_name).resolve()
        if dest.parent != models_dir:
            raise HTTPException(status_code=400, detail="Invalid config destination path")
        tmp_dest = dest.with_name(f".{dest.name}.uploading")
        total = 0
        try:
            with tmp_dest.open("wb") as fh:
                async for chunk in request.stream():
                    if not chunk:
                        continue
                    total += len(chunk)
                    fh.write(chunk)
            tmp_dest.replace(dest)
        except Exception as exc:  # noqa: BLE001
            if tmp_dest.exists():
                tmp_dest.unlink(missing_ok=True)
            raise HTTPException(status_code=499, detail=f"Model upload interrupted: {exc}") from exc
        return {"name": dest.name, "size_bytes": total, "format": ext.lstrip(".")}

    @app.post("/api/v1/inference/models/upload", status_code=201)
    async def upload_inference_model(request: Request, filename: str = Query(..., min_length=1)) -> dict:
        clean_name = Path(filename).name
        if not clean_name or clean_name in {".", ".."} or "\x00" in clean_name:
            raise HTTPException(status_code=400, detail="Invalid model filename")
        ext = Path(clean_name).suffix.lower()
        if ext not in SUPPORTED_MODEL_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported model extension '{ext}'. Allowed: {', '.join(sorted(SUPPORTED_MODEL_EXTENSIONS))}",
            )
        models_dir = cfg.models_dir.resolve()
        models_dir.mkdir(parents=True, exist_ok=True)
        dest = (models_dir / clean_name).resolve()
        if dest.parent != models_dir:
            raise HTTPException(status_code=400, detail="Invalid model destination path")
        tmp_dest = dest.with_name(f".{dest.name}.uploading")
        total = 0
        try:
            with tmp_dest.open("wb") as fh:
                async for chunk in request.stream():
                    if not chunk:
                        continue
                    total += len(chunk)
                    fh.write(chunk)
            tmp_dest.replace(dest)
        except Exception as exc:  # noqa: BLE001
            if tmp_dest.exists():
                tmp_dest.unlink(missing_ok=True)
            raise HTTPException(status_code=499, detail=f"Model upload interrupted: {exc}") from exc
        return {
            "name": dest.name,
            "size_bytes": total,
            "size_mb": round(total / (1024 * 1024), 2),
            "format": ext.lstrip("."),
        }

    @app.get("/api/v1/inference/runs")
    def list_inference_runs() -> dict:
        run_store = InferenceRunStore(_project_state_dir() / "inference_runs.json")
        return {"runs": run_store.list_runs()}

    @app.get("/api/v1/inference/runs/{run_id}/export")
    def export_inference_run(run_id: str, fmt: str = Query(default="csv", pattern="^(csv|json|html)$")):
        from fastapi.responses import HTMLResponse, PlainTextResponse

        run_store = InferenceRunStore(_project_state_dir() / "inference_runs.json")
        run = run_store.get_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Inference run not found")
        if fmt == "csv":
            return PlainTextResponse(
                content=export_run_csv(run),
                media_type="text/csv",
                headers={"Content-Disposition": f'attachment; filename="{run_id}_per_frame.csv"'},
            )
        if fmt == "html":
            return HTMLResponse(content=export_run_plotly_html(run))
        return PlainTextResponse(
            content=json.dumps(run, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{run_id}_per_frame.json"'},
        )

    @app.post("/api/v1/inference/run", status_code=201)
    def run_inference(payload: dict) -> dict:
        rel_video = str(payload.get("video_relative_path") or "").strip()
        rel_folder = str(payload.get("video_folder_relative_path") or "").strip()
        if not rel_video and not rel_folder:
            raise HTTPException(status_code=422, detail="video_relative_path or video_folder_relative_path is required")
        out_rel_dir = str(payload.get("output_relative_dir") or ".inference_runs").strip() or ".inference_runs"
        try:
            work_dir = roots.resolve("output", out_rel_dir, require_writable=True)
            if rel_folder:
                entries = roots.scan_videos("input", rel_folder, recursive=True, limit=100)
                if not entries:
                    raise HTTPException(status_code=404, detail=f"No videos found in input/{rel_folder}")
                targets = [(roots.resolve("input", e.relative_path, require_writable=False), e.relative_path) for e in entries]
            else:
                vid_path = roots.resolve("input", rel_video, require_writable=False)
                if not vid_path.exists():
                    raise HTTPException(status_code=404, detail="Video not found")
                targets = [(vid_path, rel_video)]
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        raw_w = payload.get("input_width")
        raw_h = payload.get("input_height")
        run_store = InferenceRunStore(_project_state_dir() / "inference_runs.json")
        created_runs: list[dict] = []
        try:
            for vid_path, v_rel in targets:
                run = run_video_inference_session(
                    video_path=vid_path,
                    video_relative_path=v_rel,
                    work_dir=work_dir,
                    output_relative_dir=out_rel_dir,
                    models_dir=cfg.models_dir.resolve(),
                    model_name=str(payload.get("model_name") or "builtin_telemetry_probe"),
                    config_name=str(payload.get("config_name") or "") or None,
                    run_name=str(payload.get("run_name") or ""),
                    model_task=str(payload.get("model_task") or "detection"),
                    prompt=str(payload.get("prompt") or ""),
                    every_nth=int(payload.get("every_nth", 15)),
                    conf_threshold=float(payload.get("conf_threshold", 0.5)),
                    max_frames=int(payload.get("max_frames", 40)),
                    input_width=int(raw_w) if raw_w not in (None, "", 0) else None,
                    input_height=int(raw_h) if raw_h not in (None, "", 0) else None,
                    auto_resize=bool(payload.get("auto_resize", False)),
                    resize_mode=str(payload.get("resize_mode") or "letterbox"),
                    save_frames=bool(payload.get("save_frames", False)),
                )
                run_store.append_run(run)
                created_runs.append(run)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"run": created_runs[0], "runs": created_runs}

    @app.post("/api/v1/integrations/s3/list")
    def integrations_s3_list(payload: dict) -> dict:
        try:
            s3 = S3StorageConnector(
                S3Config(
                    bucket=str(payload.get("bucket") or ""),
                    endpoint_url=str(payload.get("endpoint_url") or "") or None,
                    access_key=str(payload.get("access_key") or "") or None,
                    secret_key=str(payload.get("secret_key") or "") or None,
                    region=str(payload.get("region") or "us-east-1"),
                )
            )
            items = s3.list_objects(prefix=str(payload.get("prefix") or ""), max_keys=int(payload.get("max_keys", 100)))
            return {"count": len(items), "items": [{"key": o.key, "size_bytes": o.size_bytes, "last_modified": o.last_modified} for o in items]}
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/integrations/s3/download", status_code=201)
    def integrations_s3_download(payload: dict) -> dict:
        key = str(payload.get("key") or "").strip()
        target_root = str(payload.get("target_root_alias") or "input")
        target_rel = str(payload.get("target_relative_path") or Path(key).name).strip()
        if not key:
            raise HTTPException(status_code=422, detail="key is required")
        try:
            dest = roots.resolve(target_root, target_rel, require_writable=(target_root == "output"))
            s3 = S3StorageConnector(
                S3Config(
                    bucket=str(payload.get("bucket") or ""),
                    endpoint_url=str(payload.get("endpoint_url") or "") or None,
                    access_key=str(payload.get("access_key") or "") or None,
                    secret_key=str(payload.get("secret_key") or "") or None,
                    region=str(payload.get("region") or "us-east-1"),
                )
            )
            s3.download_file(key, dest)
            return {"downloaded": True, "key": key, "target_root_alias": target_root, "target_relative_path": target_rel}
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/integrations/s3/upload", status_code=201)
    def integrations_s3_upload(payload: dict) -> dict:
        src_root = str(payload.get("source_root_alias") or "output")
        src_rel = str(payload.get("source_relative_path") or "").strip()
        key = str(payload.get("key") or Path(src_rel).name).strip()
        if not src_rel:
            raise HTTPException(status_code=422, detail="source_relative_path is required")
        try:
            src_path = roots.resolve(src_root, src_rel, require_writable=False)
            if not src_path.exists():
                raise HTTPException(status_code=404, detail="Source file not found")
            s3 = S3StorageConnector(
                S3Config(
                    bucket=str(payload.get("bucket") or ""),
                    endpoint_url=str(payload.get("endpoint_url") or "") or None,
                    access_key=str(payload.get("access_key") or "") or None,
                    secret_key=str(payload.get("secret_key") or "") or None,
                    region=str(payload.get("region") or "us-east-1"),
                )
            )
            s3.upload_file(src_path, key)
            return {"uploaded": True, "key": key, "source_relative_path": src_rel}
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/integrations/label-studio/push", status_code=201)
    def integrations_label_studio_push(payload: dict) -> dict:
        base_url = str(payload.get("base_url") or "").strip()
        api_token = str(payload.get("api_token") or "").strip()
        project_id = int(payload.get("project_id") or 1)
        tasks = payload.get("tasks")
        predictions_rel = str(payload.get("predictions_relative_path") or "").strip()
        if not tasks and predictions_rel:
            try:
                pred_path = roots.resolve("output", predictions_rel, require_writable=False)
                if not pred_path.exists():
                    raise HTTPException(status_code=404, detail=f"Predictions JSON not found: output/{predictions_rel}")
                tasks = json.loads(pred_path.read_text(encoding="utf-8"))
            except HTTPException:
                raise
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            return push_to_label_studio(
                base_url=base_url,
                api_token=api_token,
                project_id=project_id,
                tasks=tasks or [],
            )
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/integrations/mlflow/push", status_code=201)
    def integrations_mlflow_push(payload: dict) -> dict:
        tracking_uri = str(payload.get("tracking_uri") or "").strip()
        experiment_name = str(payload.get("experiment_name") or "VisionOps-Studio").strip()
        run_id = str(payload.get("run_id") or "").strip()
        if not run_id:
            raise HTTPException(status_code=422, detail="run_id is required")
        run_store = InferenceRunStore(_project_state_dir() / "inference_runs.json")
        run = run_store.get_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Inference run not found")
        try:
            return push_run_to_mlflow(tracking_uri=tracking_uri, experiment_name=experiment_name, run=run)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/integrations/s3/list")
    def integrations_s3_list(payload: dict) -> dict:
        from visionops.storage.s3 import S3Config, S3StorageConnector

        bucket = str(payload.get("bucket") or "").strip()
        if not bucket:
            raise HTTPException(status_code=422, detail="bucket is required")
        try:
            conn = S3StorageConnector(
                S3Config(
                    bucket=bucket,
                    endpoint_url=str(payload.get("endpoint_url") or "").strip() or None,
                    access_key=str(payload.get("access_key") or "").strip() or None,
                    secret_key=str(payload.get("secret_key") or "").strip() or None,
                    region_name=str(payload.get("region_name") or "us-east-1"),
                )
            )
            objects = conn.list_objects(prefix=str(payload.get("prefix") or ""), limit=int(payload.get("limit", 100)))
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=502, detail=f"S3/MinIO list failed: {exc}") from exc
        return {"bucket": bucket, "count": len(objects), "objects": objects}

    @app.post("/api/v1/integrations/s3/download", status_code=201)
    def integrations_s3_download(payload: dict) -> dict:
        from visionops.storage.s3 import S3Config, S3StorageConnector

        bucket = str(payload.get("bucket") or "").strip()
        key = str(payload.get("key") or "").strip()
        target_root = str(payload.get("target_root_alias") or "input").strip()
        target_rel = str(payload.get("target_relative_path") or Path(key).name).strip()
        if not bucket or not key:
            raise HTTPException(status_code=422, detail="bucket and key are required")
        try:
            dest = roots.resolve(target_root, target_rel, require_writable=(target_root != "input"))
            dest.parent.mkdir(parents=True, exist_ok=True)
            conn = S3StorageConnector(
                S3Config(
                    bucket=bucket,
                    endpoint_url=str(payload.get("endpoint_url") or "").strip() or None,
                    access_key=str(payload.get("access_key") or "").strip() or None,
                    secret_key=str(payload.get("secret_key") or "").strip() or None,
                    region_name=str(payload.get("region_name") or "us-east-1"),
                )
            )
            conn.download_file(key, dest)
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=502, detail=f"S3/MinIO download failed: {exc}") from exc
        return {"downloaded": True, "key": key, "target_root": target_root, "target_relative_path": target_rel}

    @app.post("/api/v1/integrations/s3/upload", status_code=201)
    def integrations_s3_upload(payload: dict) -> dict:
        from visionops.storage.s3 import S3Config, S3StorageConnector

        bucket = str(payload.get("bucket") or "").strip()
        source_root = str(payload.get("source_root_alias") or "output").strip()
        source_rel = str(payload.get("source_relative_path") or "").strip()
        key = str(payload.get("key") or source_rel).strip()
        if not bucket or not source_rel:
            raise HTTPException(status_code=422, detail="bucket and source_relative_path are required")
        try:
            src = roots.resolve(source_root, source_rel, require_writable=False)
            if not src.exists() or not src.is_file():
                raise HTTPException(status_code=404, detail="Source file not found")
            conn = S3StorageConnector(
                S3Config(
                    bucket=bucket,
                    endpoint_url=str(payload.get("endpoint_url") or "").strip() or None,
                    access_key=str(payload.get("access_key") or "").strip() or None,
                    secret_key=str(payload.get("secret_key") or "").strip() or None,
                    region_name=str(payload.get("region_name") or "us-east-1"),
                )
            )
            conn.upload_file(src, key)
        except HTTPException:
            raise
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=502, detail=f"S3/MinIO upload failed: {exc}") from exc
        return {"uploaded": True, "bucket": bucket, "key": key}

    @app.post("/api/v1/integrations/label-studio/push", status_code=201)
    def integrations_label_studio_push(payload: dict) -> dict:
        base_url = str(payload.get("base_url") or "").strip()
        api_token = str(payload.get("api_token") or "").strip()
        project_id = int(payload.get("project_id", 1))
        tasks = payload.get("tasks")
        predictions_rel = str(payload.get("predictions_relative_path") or "").strip()
        if not tasks and predictions_rel:
            try:
                p_file = roots.resolve("output", predictions_rel, require_writable=False)
            except PathSafetyError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            if not p_file.exists():
                raise HTTPException(status_code=404, detail=f"Predictions file not found: {predictions_rel}")
            tasks = json.loads(p_file.read_text(encoding="utf-8"))
        if not isinstance(tasks, list) or not tasks:
            raise HTTPException(status_code=422, detail="Provide either tasks list or predictions_relative_path in output/")
        try:
            return push_to_label_studio(base_url=base_url, api_token=api_token, project_id=project_id, tasks=tasks)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.post("/api/v1/integrations/mlflow/push", status_code=201)
    def integrations_mlflow_push(payload: dict) -> dict:
        tracking_uri = str(payload.get("tracking_uri") or "").strip()
        experiment_name = str(payload.get("experiment_name") or "VisionOps-Studio").strip()
        run_id = str(payload.get("run_id") or "").strip()
        if not tracking_uri or not run_id:
            raise HTTPException(status_code=422, detail="tracking_uri and run_id are required")
        run_store = InferenceRunStore(_project_state_dir() / "inference_runs.json")
        run = run_store.get_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail=f"Inference run '{run_id}' not found")
        try:
            return push_run_to_mlflow(tracking_uri=tracking_uri, experiment_name=experiment_name, run=run)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.post("/api/v1/exports/label-studio")
    def export_label_studio_sample(payload: dict) -> dict:
        tasks = payload.get("tasks") or []
        model_version = str(payload.get("model_version") or "visionops-v1")
        out_rel = str(payload.get("output_relative_dir") or "").strip()
        if not tasks and out_rel:
            try:
                out_dir = roots.resolve("output", out_rel, require_writable=False)
                ls_file = out_dir / "label_studio_predictions.json"
                if ls_file.exists():
                    data = json.loads(ls_file.read_text(encoding="utf-8"))
                    return {"count": len(data) if isinstance(data, list) else 1, "label_studio_json": data}
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(status_code=400, detail=f"Failed to read polygon labels from {out_rel}: {exc}") from exc
        parsed_tasks = []
        for t in tasks:
            preds = [
                PolygonPrediction(
                    label=p["label"],
                    points_xy=[(float(pt[0]), float(pt[1])) for pt in p["points_xy"]],
                    score=p.get("score"),
                )
                for p in t.get("predictions", [])
            ]
            parsed_tasks.append(
                {
                    "image_url": t["image_url"],
                    "original_width": t["original_width"],
                    "original_height": t["original_height"],
                    "predictions": preds,
                }
            )
        return {
            "count": len(parsed_tasks),
            "label_studio_json": export_label_studio_predictions(parsed_tasks, model_version=model_version),
        }

    @app.post("/api/v1/segmentation/predict")
    def segmentation_predict(payload: dict) -> dict:
        root_alias = str(payload.get("input_root_alias") or "output")
        rel_paths: list[str] = payload.get("relative_paths") or []
        model_choice = str(payload.get("model_id") or "sam2").strip()
        out_rel = str(payload.get("output_relative_dir") or "sam2_predictions")
        raw_labels = payload.get("labels")
        if isinstance(raw_labels, list):
            class_labels = [str(x).strip() for x in raw_labels if str(x).strip()]
        elif isinstance(raw_labels, str) and raw_labels.strip():
            class_labels = [x.strip() for x in raw_labels.split(",") if x.strip()]
        else:
            class_labels = [x.strip() for x in str(payload.get("label") or "Object").split(",") if x.strip()]
        if not class_labels:
            class_labels = ["Object"]
        label = class_labels[0]
        max_polygons = max(1, min(200, int(payload.get("max_polygons", 20))))
        max_points = max(3, min(256, int(payload.get("max_points_per_polygon", 24))))
        if not rel_paths:
            raise HTTPException(status_code=422, detail="relative_paths is required")
        try:
            out_dir = roots.resolve("output", out_rel, require_writable=True)
            resolved = [(roots.resolve(root_alias, p, require_writable=False), p) for p in rel_paths]
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        # Validate input images exist BEFORE loading any heavy model
        resolved_existing: list[tuple[Path, str]] = []
        for img_path, rel in resolved:
            if img_path.exists() and img_path.is_file():
                resolved_existing.append((img_path, rel))
            else:
                alt = "input" if root_alias == "output" else "output"
                try:
                    cand = roots.resolve(alt, str(rel).replace("\\", "/").lstrip("/"), require_writable=False)
                    if cand.exists() and cand.is_file():
                        resolved_existing.append((cand, rel))
                except PathSafetyError:
                    pass
        if not resolved_existing:
            raise HTTPException(
                status_code=404,
                detail=f"None of the {len(resolved)} selected images were found on disk (first tried: {resolved[0][0]}). Click 'Load Frames' first.",
            )
        resolved = resolved_existing

        models_dir = cfg.models_dir.resolve()
        if model_choice in {"sam3", "sam3-text"}:
            sam3_dir = models_dir / "sam3"
            if not (sam3_dir.is_dir() and (any(sam3_dir.glob("*.safetensors")) or any(sam3_dir.glob("*.pt")))):
                raise HTTPException(
                    status_code=503,
                    detail="SAM 3 is a gated Hugging Face model and its weights are not installed in ./models/sam3/. Set HF_TOKEN (after accepting Meta's license) and run `visionops-download-models --only sam3`, or select SAM 2.",
                )
            raise HTTPException(
                status_code=503,
                detail="SAM 3 weights found, but automated SAM 3 text-prompted mask generation requires the optional Meta SAM 3 runtime. Select SAM 2 for open-source automatic segmentation.",
            )
        if model_choice in {"dinov3", "dinov3-sam2", "dinov2-sam2", "dinov2_sam2", "dinov3_sam2"}:
            dino_dir = models_dir / "dinov3"
            if not (dino_dir.is_dir() and (any(dino_dir.glob("*.safetensors")) or any(dino_dir.glob("*.bin")))):
                raise HTTPException(
                    status_code=503,
                    detail="DINOv3 + SAM 2 requires gated Hugging Face DINOv3 weights in ./models/dinov3/. Set HF_TOKEN and run `visionops-download-models --only dinov3`, or select SAM 2.",
                )
            raise HTTPException(
                status_code=503,
                detail="DINOv3 few-shot exemplar matching requires labeled exemplar prompts. Select SAM 2 for automatic zero-prompt segmentation.",
            )

        ckpt = cfg.sam2_checkpoint.resolve()
        if not ckpt.exists():
            for candidate in (
                models_dir / "sam2.1_hiera_large.pt",
                models_dir / "model.safetensors",
                *sorted(models_dir.glob("*sam2*")),
            ):
                if candidate.is_file():
                    ckpt = candidate
                    break
        adapter = SAM2Adapter(checkpoint_path=ckpt, model_cfg=cfg.sam2_config)
        cap = adapter.capabilities()
        if not cap.available:
            raise HTTPException(status_code=503, detail=cap.unavailable_reason or "SAM 2 model not available")

        from PIL import Image, ImageDraw
        import json as _json

        palette = [
            (99, 102, 241),
            (16, 185, 129),
            (244, 63, 94),
            (245, 158, 11),
            (14, 165, 233),
            (168, 85, 247),
        ]
        input_mode = str(payload.get("input_mode") or "videos").strip().lower()
        is_image_mode = input_mode == "images"
        save_frames = bool(payload["save_frames"]) if "save_frames" in payload and payload["save_frames"] is not None else is_image_mode
        save_video = bool(payload["save_video"]) if "save_video" in payload and payload["save_video"] is not None else (not is_image_mode)
        if not save_frames and not save_video:
            save_frames = True
        out_dir.mkdir(parents=True, exist_ok=True)
        overlays_dir = out_dir / "overlays"
        overlays_dir.mkdir(parents=True, exist_ok=True)
        overlay_rel_paths: list[str] = []
        overlay_file_paths: list[Path] = []

        tasks = []
        for img_path, rel in resolved:
            if not img_path.exists():
                continue
            try:
                preds = adapter.predict_automatic(
                    img_path,
                    label=label,
                    max_polygons=max_polygons,
                    max_points_per_polygon=max_points,
                )
                if len(class_labels) > 1:
                    preds = [
                        PolygonPrediction(
                            label=class_labels[p_i % len(class_labels)],
                            score=p.score,
                            points_xy=p.points_xy,
                        )
                        for p_i, p in enumerate(preds)
                    ]
            except MemoryError as exc:
                raise HTTPException(
                    status_code=503,
                    detail="This device does not have enough memory (RAM) to run SAM 2 on these frames. Try fewer frames or a GPU-enabled machine.",
                ) from exc
            except Exception as exc:  # noqa: BLE001
                msg = str(exc).lower()
                if any(k in msg for k in ("out of memory", "not enough memory", "cuda", "alloc", "mps")):
                    raise HTTPException(
                        status_code=503,
                        detail=f"This device does not have enough memory or compute capability to run SAM 2 ({exc}). Try fewer frames or a GPU-enabled machine.",
                    ) from exc
                raise HTTPException(status_code=500, detail=f"SAM 2 segmentation could not complete: {exc}") from exc
            with Image.open(img_path) as im:
                w, h = im.size
                base = im.convert("RGBA")
                overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
                draw = ImageDraw.Draw(overlay)
                for p_idx, pred in enumerate(preds):
                    pts = [(float(x), float(y)) for x, y in pred.points_xy]
                    if len(pts) >= 3:
                        r, g, b = palette[p_idx % len(palette)]
                        draw.polygon(pts, fill=(r, g, b, 90), outline=(r, g, b, 240))
                composited = Image.alpha_composite(base, overlay).convert("RGB")
                ov_name = f"{img_path.stem}_overlay.jpg"
                ov_path = overlays_dir / ov_name
                composited.save(ov_path, format="JPEG", quality=92)
                overlay_file_paths.append(ov_path)
                if save_frames:
                    overlay_rel_paths.append(str(ov_path) if Path(out_rel).is_absolute() else f"{out_rel}/overlays/{ov_name}".lstrip("/"))

            tasks.append({"image_url": f"/data/local-files/?d={root_alias}/{rel}", "original_width": w, "original_height": h, "predictions": preds})

        overlay_video_path = out_dir / "segmentation_overlay.mp4"
        video_ok = _compile_overlay_video(overlay_file_paths, overlay_video_path, fps=8) if save_video else False
        overlay_video_rel = (
            (str(overlay_video_path) if Path(out_rel).is_absolute() else f"{out_rel.strip('/')}/{overlay_video_path.name}")
            if video_ok
            else None
        )
        if not save_frames and video_ok:
            shutil.rmtree(overlays_dir, ignore_errors=True)

        ls_json = export_label_studio_predictions(tasks, model_version=cap.model_id)
        out_file = out_dir / "label_studio_predictions.json"
        out_file.write_text(_json.dumps(ls_json, indent=2), encoding="utf-8")
        return {
            "model_id": cap.model_id,
            "images_processed": len(tasks),
            "output_dir": str(out_dir),
            "output_file": str(out_file),
            "overlay_relative_paths": overlay_rel_paths,
            "overlay_video_file": str(overlay_video_path) if video_ok else None,
            "overlay_video_relative_path": overlay_video_rel,
            "frames_saved": save_frames,
            "label_studio_json": ls_json,
        }

    @app.get("/api/v1/presets")
    def list_presets(operation: str | None = Query(default=None)) -> dict:
        return {"items": store.list_presets(operation=operation)}

    @app.post("/api/v1/presets", status_code=201)
    def create_preset(req: PresetCreateRequest) -> dict:
        try:
            preset = store.create_preset(req.name, req.operation, req.config)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"preset": preset}

    @app.delete("/api/v1/presets/{preset_id}")
    def delete_preset(preset_id: str) -> dict:
        try:
            deleted = store.delete_preset(preset_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail="Preset not found")
        return {"deleted": True, "id": preset_id}

    @app.post("/api/v1/files/rename/preview")
    def preview_rename(req: RenamePlanRequest) -> dict:
        try:
            root_dir = roots.resolve(req.root_alias, "", require_writable=True)
            for rel in req.relative_paths:
                roots.resolve(req.root_alias, rel, require_writable=True)
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        plan = build_rename_plan(
            req.root_alias,
            root_dir,
            req.relative_paths,
            prefix=req.prefix,
            suffix=req.suffix,
            remove_text=req.remove_text,
            replace_with=req.replace_with,
            sequential=req.sequential,
            zero_pad=req.zero_pad,
            start_index=req.start_index,
        )
        return asdict(plan)

    @app.post("/api/v1/files/rename/execute")
    def run_rename(req: RenamePlanRequest) -> dict:
        try:
            root_dir = roots.resolve(req.root_alias, "", require_writable=True)
            for rel in req.relative_paths:
                roots.resolve(req.root_alias, rel, require_writable=True)
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        plan = build_rename_plan(
            req.root_alias,
            root_dir,
            req.relative_paths,
            prefix=req.prefix,
            suffix=req.suffix,
            remove_text=req.remove_text,
            replace_with=req.replace_with,
            sequential=req.sequential,
            zero_pad=req.zero_pad,
            start_index=req.start_index,
        )
        if plan.has_collisions:
            raise HTTPException(status_code=409, detail="Rename plan contains filename collisions")
        try:
            return execute_rename_plan(root_dir, plan)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/v1/datasets/split")
    def dataset_split(req: DatasetSplitRequest) -> dict:
        try:
            out_dir = roots.resolve(req.output_root_alias, req.output_relative_dir, require_writable=True)
            for rel in req.relative_paths:
                roots.resolve(req.input_root_alias, rel, require_writable=False)
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            return build_dataset_split(
                req.relative_paths,
                out_dir,
                train_ratio=req.train_ratio,
                val_ratio=req.val_ratio,
                test_ratio=req.test_ratio,
                seed=req.seed,
                group_by_source=req.group_by_source,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/v1/videos/extract-hard-frame", status_code=201)
    def extract_hard_frame(req: HardFrameExtractRequest) -> dict:
        try:
            raw_path = roots.resolve(req.raw_root_alias, req.raw_relative_path, require_writable=False)
            out_dir = roots.resolve(req.output_root_alias, req.output_folder_name, require_writable=True)
            pred_path = (
                roots.resolve(req.pred_root_alias, req.pred_relative_path, require_writable=False)
                if req.pred_relative_path
                else None
            )
            if pred_path is not None and not pred_path.exists() and req.pred_relative_path:
                alt_pred_alias = "output" if req.pred_root_alias == "input" else "input"
                try:
                    alt_pred = roots.resolve(alt_pred_alias, req.pred_relative_path, require_writable=False)
                    if alt_pred.exists() and alt_pred.is_file():
                        pred_path = alt_pred
                except PathSafetyError:
                    pass
            pred_out_dir = (
                roots.resolve(req.output_root_alias, req.pred_output_folder_name, require_writable=True)
                if req.pred_output_folder_name and pred_path is not None
                else None
            )
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not raw_path.exists() or not raw_path.is_file():
            raise HTTPException(status_code=404, detail="Raw video file not found")
        try:
            record = extract_hard_frame_at_timestamp(
                raw_video_path=raw_path,
                raw_relative_path=req.raw_relative_path,
                output_dir=out_dir,
                timestamp_seconds=req.timestamp_seconds,
                prefix=req.prefix,
                image_format=req.image_format,
                pred_video_path=pred_path,
                pred_relative_path=req.pred_relative_path,
                pred_output_dir=pred_out_dir,
                failure_reason=req.failure_reason,
            )
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "output_folder": req.output_folder_name,
            "pred_output_folder": req.pred_output_folder_name if record.get("pred_output_filename") else None,
            "record": record,
        }

    @app.post("/api/v1/sql/export-manifest", status_code=201)
    def sql_export_manifest(req: SQLExportRequest) -> dict:
        try:
            out_dir = roots.resolve("output", req.output_relative_dir, require_writable=True)
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        sqlite_path = None if req.connection_url else (out_dir / "metadata.sqlite")
        sink = SQLMetadataSink(sqlite_path=sqlite_path, connection_url=req.connection_url)
        n_frames = sink.write_frame_records(req.run_name, req.frame_records)
        n_qc = sink.write_qc_findings(req.run_name, req.qc_findings)
        n_preds = sink.write_predictions(req.run_name, req.model_version, req.predictions)
        return {
            "target": req.connection_url or str(sqlite_path),
            "written": {"frame_records": n_frames, "qc_findings": n_qc, "inference_predictions": n_preds},
            "total_rows": sink.count_rows(),
        }

    @app.post("/api/v1/images/tile", status_code=201)
    def tile_image(req: TileImageRequest) -> dict:
        try:
            src = roots.resolve(req.input_root_alias, req.relative_path, require_writable=False)
            out_dir = roots.resolve("output", req.output_relative_dir, require_writable=True)
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not src.exists():
            raise HTTPException(status_code=404, detail="Image not found")
        try:
            return tile_image_to_dir(src, out_dir, tile_size=req.tile_size, overlap=req.overlap, image_format=req.image_format)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/v1/images/augment", status_code=201)
    def augment_image(req: AugmentImageRequest) -> dict:
        try:
            src = roots.resolve(req.input_root_alias, req.relative_path, require_writable=False)
            out_dir = roots.resolve("output", req.output_relative_dir, require_writable=True)
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not src.exists():
            raise HTTPException(status_code=404, detail="Image not found")
        return augment_image_deterministic(src, out_dir, seed=req.seed, copies=req.copies, allow_flip_h=req.allow_flip_h)

    @app.post("/api/v1/datasets/query")
    def query_dataset(req: DatasetQueryRequest) -> dict:
        try:
            matched = filter_records_by_query(req.records, req.query)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"total": len(req.records), "matched_count": len(matched), "items": matched}

    @app.post("/api/v1/datasets/doctor")
    def dataset_doctor(req: DatasetDoctorRequest) -> dict:
        try:
            resolved = [
                (roots.resolve(req.input_root_alias, rel, require_writable=False), rel)
                for rel in req.relative_paths
            ]
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return run_dataset_doctor(
            resolved,
            splits=req.splits,
            class_counts=req.class_counts,
            blur_threshold=req.blur_threshold,
        )

    @app.post("/api/v1/search/similar")
    def search_similar_images(req: VisualSearchRequest) -> dict:
        try:
            resolved = [
                (roots.resolve(req.input_root_alias, rel, require_writable=False), rel)
                for rel in req.index_paths
            ]
            query_path = roots.resolve(req.input_root_alias, req.query_relative_path, require_writable=False)
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not query_path.exists():
            raise HTTPException(status_code=404, detail="Query image not found")
        index = IncrementalVisualIndex(_project_state_dir() / "visual_index.json")
        sync_stats = index.sync_images(resolved)
        matches = index.search_similar(query_path, top_k=req.top_k)
        return {"index_stats": sync_stats, "matches": matches}

    @app.post("/api/v1/evaluation/tide")
    def evaluate_tide(req: TideEvalRequest) -> dict:
        return compute_tide_diagnostics(
            req.ground_truth,
            req.predictions,
            iou_pos=req.iou_pos,
            iou_bg=req.iou_bg,
        )

    @app.post("/api/v1/evaluation/auto-optimize")
    def auto_optimize_autolabel(req: AutoOptimizeRequest) -> dict:
        result = optimize_autolabel_with_tide(
            req.ground_truth,
            req.predictions,
            initial_box_threshold=req.initial_box_threshold,
            initial_max_boxes=req.initial_max_boxes,
            initial_text_prompt=req.initial_text_prompt,
            iou_pos=req.iou_pos,
            iou_bg=req.iou_bg,
            max_iterations=req.max_iterations,
        )
        saved_preset = None
        if req.save_preset_name and req.save_preset_name.strip():
            saved_preset = store.create_preset(
                req.save_preset_name.strip(),
                "auto_detect.optimize",
                {
                    "box_threshold": result["best_config"]["box_threshold"],
                    "max_boxes": result["best_config"]["max_boxes"],
                    "text_prompt": result["best_config"]["text_prompt"],
                    "f1": result["best_metrics"]["f1"],
                    "f1_gain": result["f1_gain"],
                },
            )
        result["saved_preset"] = saved_preset
        return result

    @app.get("/api/v1/mcp/manifest")
    def mcp_manifest() -> dict:
        return get_mcp_server_manifest()

    @app.post("/api/v1/mcp/call")
    def mcp_call_tool(payload: dict) -> dict:
        tool_name = str(payload.get("tool") or "").strip()
        if not tool_name:
            raise HTTPException(status_code=422, detail="tool name is required")
        arguments = payload.get("arguments")
        if arguments is not None and not isinstance(arguments, dict):
            raise HTTPException(status_code=422, detail="arguments must be an object")
        approve = bool(payload.get("approve", False))
        try:
            result = dispatch_mcp_tool(
                tool_name,
                arguments,
                approve=approve,
                active_project_id=_CURRENT_PROJECT_ID.get(),
                cfg=cfg,
                store=store,
                catalog=catalog,
                versioning=versioning,
                similarity=similarity,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except (ValueError, PathSafetyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"tool": tool_name, "status": "completed", "result": result}

    @app.post("/api/v1/advisors/eval-arena")
    def advisors_eval_arena() -> dict:
        return run_agent_eval_arena()

    @app.post("/api/v1/advisors/model-recommend")
    def advisors_model_recommend(payload: dict) -> dict:
        return recommend_foundation_model(
            objective=str(payload.get("objective") or "speed_first"),
            vram_gb=float(payload.get("vram_gb", 16.0)),
        )

    @app.post("/api/v1/active-learning/prioritize")
    def active_learning_prioritize(payload: dict) -> dict:
        preds = payload.get("predictions") or []
        top_k = int(payload.get("top_k", 10))
        return prioritize_active_learning_queue(
            preds,
            top_k=top_k,
            reference_bank_path=_project_state_dir() / "active_learning_queue.json",
        )

    @app.post("/api/v1/agent/test-connection")
    def agent_test_connection(payload: dict) -> dict:
        provider = str(payload.get("provider") or "deterministic_local")
        endpoint = str(payload.get("endpoint") or "").strip().rstrip("/")
        model = str(payload.get("model") or "").strip()
        api_key = str(payload.get("api_key") or "").strip()

        if provider == "deterministic_local":
            return {"connected": True, "provider": provider, "model": model or "rule-planner-v1", "message": "Built-in offline planner is loaded and ready."}

        if provider in {"openai", "gemini"}:
            if not api_key:
                return {"connected": False, "provider": provider, "model": model, "message": f"Enter your {provider.upper()} API key to connect."}
            return {"connected": True, "provider": provider, "model": model, "message": f"{provider.upper()} API configured for model '{model}'."}

        # Local Ollama / vLLM connectivity probe
        import httpx as _httpx

        probe_url = endpoint.replace("/v1", "") + "/api/tags" if provider == "ollama" else f"{endpoint}/models"
        try:
            r = _httpx.get(probe_url, timeout=3.0)
            if r.status_code == 200:
                data = r.json()
                local_models = [m.get("name") for m in data.get("models", [])] if "models" in data else [m.get("id") for m in data.get("data", [])]
                return {
                    "connected": True,
                    "provider": provider,
                    "model": model,
                    "available_models": local_models[:20],
                    "message": f"Connected to {provider} ({len(local_models)} local model(s) detected).",
                }
            return {"connected": False, "provider": provider, "model": model, "message": f"Endpoint responded with HTTP {r.status_code}."}
        except Exception:  # noqa: BLE001
            hint = f"Run `ollama pull {model or 'qwen2.5:7b'}` and ensure Ollama is running." if provider == "ollama" else "Ensure your local OpenAI-compatible server is running."
            return {"connected": False, "provider": provider, "model": model, "message": f"Could not reach {probe_url}. {hint}"}

    @app.post("/api/v1/agent/plan")
    def agent_plan(payload: dict) -> dict:
        prompt = str(payload.get("prompt") or "").strip()
        if not prompt:
            raise HTTPException(status_code=422, detail="prompt is required")
        selected_videos = payload.get("selected_videos")
        sources = (
            [str(p) for p in selected_videos]
            if isinstance(selected_videos, list) and len(selected_videos) > 0
            else [e.relative_path for e in roots.scan_videos("input", "", recursive=True, limit=20)]
        )
        return copilot.create_plan(
            prompt,
            provider=str(payload.get("provider") or "deterministic_local"),
            model=str(payload.get("model") or "rule-planner-v1"),
            available_sources=sources,
            project_id=_CURRENT_PROJECT_ID.get(),
        )

    @app.post("/api/v1/agent/execute")
    def agent_execute(payload: dict) -> dict:
        plan_id = str(payload.get("plan_id") or "")
        approve = bool(payload.get("approve", False))
        try:
            plan = copilot.approve_and_get(plan_id, approve=approve)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

        steps = plan.get("steps", [])
        tool_names = [s["tool"] for s in steps]
        dispatched: list[dict] = []

        # If multi-step (extract_frames + qc/split), execute full sequential pipeline end-to-end
        if "extract_frames" in tool_names and ("dataset_split" in tool_names or "dataset_qc" in tool_names):
            ext_step = next(s for s in steps if s["tool"] == "extract_frames")
            ext_args = ext_step.get("arguments", {})
            src_folder = ext_args.get("source_folder")
            if src_folder:
                video_paths = [e.relative_path for e in roots.scan_videos("input", src_folder, recursive=True, limit=100)]
            else:
                video_paths = [p for p in (ext_args.get("source_paths") or []) if (roots.get_root("input").path.resolve() / p).exists()]

            pipe_stages: list[dict] = [
                {
                    "operation": "video.extract",
                    "params": {
                        "mode": ext_args.get("mode", "every_nth"),
                        "every_nth": int(ext_args.get("every_nth", 10)),
                        "target_fps": float(ext_args.get("target_fps", 2.0)),
                    },
                }
            ]
            if "dataset_qc" in tool_names:
                qc_step = next(s for s in steps if s["tool"] == "dataset_qc")
                pipe_stages.append({"operation": "dataset.qc", "params": {"blur_threshold": float(qc_step["arguments"].get("blur_threshold", 15.0))}})
            if "dataset_split" in tool_names:
                sp_step = next(s for s in steps if s["tool"] == "dataset_split")
                sp_args = sp_step["arguments"]
                pipe_stages.append({
                    "operation": "dataset.split",
                    "params": {
                        "train_ratio": float(sp_args.get("train_ratio", 0.7)),
                        "val_ratio": float(sp_args.get("val_ratio", 0.2)),
                        "test_ratio": float(sp_args.get("test_ratio", 0.1)),
                    },
                })

            out_base = str(ext_args.get("output_relative_dir", "agent_run_01"))
            out_abs_raw = ext_args.get("output_absolute_dir")
            if out_abs_raw and not cfg.allow_local_absolute_paths:
                raise HTTPException(
                    status_code=403,
                    detail="Absolute output paths are disabled by default for security. Set VISIONOPS_ALLOW_LOCAL_ABSOLUTE_PATHS=true in .env to enable local absolute paths.",
                )
            for vp in video_paths:
                stem = sanitize_filename_component(Path(vp).stem, fallback="video")
                sub_out = f"{out_base}/{stem}" if len(video_paths) > 1 else out_base
                abs_dir = (Path(out_abs_raw) / stem if len(video_paths) > 1 else Path(out_abs_raw)) if out_abs_raw else None
                res = run_sequential_pipeline(
                    roots,
                    name=f"agent_{stem}",
                    input_root_alias="input",
                    source_video_path=vp,
                    output_root_alias="output",
                    output_relative_dir=sub_out,
                    output_absolute_dir=abs_dir,
                    stages=pipe_stages,
                )
                dest_label = str(abs_dir) if abs_dir else f"output/{sub_out}"
                dispatched.append({"tool": "pipeline", "status": "completed", "note": f"{vp} -> {dest_label} ({res['total_elapsed_seconds']}s)"})
            return {"executed": True, "plan": plan, "dispatched": dispatched}

        for step in steps:
            tool = step["tool"]
            args = step.get("arguments", {})
            if tool == "list_sources":
                entries = roots.scan_videos("input", str(args.get("relative_dir", "")), recursive=True, limit=50)
                dispatched.append({"tool": tool, "status": "completed", "count": len(entries)})
            elif tool == "extract_frames":
                src_folder = args.get("source_folder")
                if src_folder:
                    valid_srcs = [e.relative_path for e in roots.scan_videos("input", src_folder, recursive=True, limit=100)]
                else:
                    valid_srcs = [p for p in (args.get("source_paths") or []) if (roots.get_root("input").path.resolve() / p).exists()]
                if valid_srcs:
                    job, _ = store.create_job(
                        "video.extract",
                        {
                            "operation": "video.extract",
                            "project_id": _CURRENT_PROJECT_ID.get(),
                            "input_root_alias": "input",
                            "output_root_alias": "output",
                            "output_relative_dir": args.get("output_relative_dir", "agent_run_01"),
                            "source_paths": valid_srcs,
                            "mode": args.get("mode", "every_nth"),
                            "every_nth": int(args.get("every_nth", 10)),
                            "target_fps": float(args.get("target_fps", 2.0)),
                            "offset": 0,
                            "naming": {"prefix": "agent", "suffix": "", "zero_pad": 5, "start_index": 0, "include_source_stem": True, "image_format": "jpg"},
                        },
                        project_id=_CURRENT_PROJECT_ID.get(),
                    )
                    dispatched.append({"tool": tool, "status": "queued", "job_id": job["id"]})
                else:
                    dispatched.append({"tool": tool, "status": "skipped", "reason": "No matching input video file found"})
            elif tool.startswith("v3_"):
                try:
                    res = dispatch_mcp_tool(
                        tool,
                        args,
                        approve=approve,
                        active_project_id=_CURRENT_PROJECT_ID.get(),
                        cfg=cfg,
                        store=store,
                        catalog=catalog,
                        versioning=versioning,
                        similarity=similarity,
                    )
                    summary = ""
                    if "count" in res:
                        summary = f"{res['count']} item(s)"
                    elif "scan" in res:
                        summary = f"Scanned {res['scan'].get('files_scanned', 0)} file(s)"
                    elif "project" in res:
                        summary = f"Created project '{res['project'].get('name')}'"
                    elif "total_leak_pairs" in res:
                        summary = f"Leak pairs: {res['total_leak_pairs']} (has_leakage={res['has_leakage']})"
                    elif "near_duplicate_groups_count" in res:
                        summary = f"Exact: {res['exact_duplicate_groups_count']}, Near clusters: {res['near_duplicate_groups_count']}"
                    elif "snapshot" in res:
                        summary = f"Snapshot {res['snapshot'].get('tag')} created"
                    dispatched.append({"tool": tool, "status": "completed", "note": summary, "result": res})
                except Exception as exc:  # noqa: BLE001
                    dispatched.append({"tool": tool, "status": "failed", "reason": str(exc)})
            else:
                dispatched.append({"tool": tool, "status": "planned", "note": "Ready for downstream images"})

        return {"executed": True, "plan": plan, "dispatched": dispatched}

    @app.post("/api/v1/datasets/qc")
    def dataset_qc(req: DatasetQCRequest) -> dict:
        try:
            resolved = [
                (roots.resolve(req.input_root_alias, rel, require_writable=False), rel)
                for rel in req.relative_paths
            ]
            out_dir = (
                roots.resolve("output", req.save_report_dir, require_writable=True)
                if req.save_report_dir
                else None
            )
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return run_dataset_qc(resolved, output_dir=out_dir, blur_threshold=req.blur_threshold)

    @app.post("/api/v1/pipelines/run")
    def run_pipeline(req: PipelineRunRequest) -> dict:
        try:
            if req.source_folder is not None and not req.source_video_path:
                entries = roots.scan_videos(req.input_root_alias, req.source_folder, recursive=True, limit=200)
                if not entries:
                    raise HTTPException(status_code=404, detail="No videos found in source_folder")
                batch_runs = []
                for entry in entries:
                    stem = sanitize_filename_component(Path(entry.name).stem, fallback="video")
                    sub_out = f"{req.output_relative_dir.rstrip('/')}/{stem}"
                    batch_runs.append(
                        run_sequential_pipeline(
                            roots,
                            name=f"{req.name}_{stem}",
                            input_root_alias=req.input_root_alias,
                            source_video_path=entry.relative_path,
                            output_root_alias=req.output_root_alias,
                            output_relative_dir=sub_out,
                            stages=[s.model_dump() for s in req.stages],
                        )
                    )
                return {
                    "pipeline_name": req.name,
                    "batch_mode": True,
                    "videos_processed": len(batch_runs),
                    "total_elapsed_seconds": round(sum(r["total_elapsed_seconds"] for r in batch_runs), 4),
                    "stages": batch_runs[0]["stages"] if batch_runs else [],
                    "runs": batch_runs,
                }

            if not req.source_video_path:
                raise HTTPException(status_code=422, detail="Provide either source_video_path or source_folder")

            return run_sequential_pipeline(
                roots,
                name=req.name,
                input_root_alias=req.input_root_alias,
                source_video_path=req.source_video_path,
                output_root_alias=req.output_root_alias,
                output_relative_dir=req.output_relative_dir,
                stages=[s.model_dump() for s in req.stages],
            )
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/v1/videos/extract-hard-frame", status_code=201)
    def extract_hard_frame(req: HardFrameExtractRequest) -> dict:
        try:
            raw_path = roots.resolve(req.raw_root_alias, req.raw_relative_path, require_writable=False)
            out_dir = roots.resolve(req.output_root_alias, req.output_folder_name, require_writable=True)
            pred_path = (
                roots.resolve(req.pred_root_alias, req.pred_relative_path, require_writable=False)
                if req.pred_relative_path
                else None
            )
            if pred_path is not None and not pred_path.exists() and req.pred_relative_path:
                alt_pred_alias = "output" if req.pred_root_alias == "input" else "input"
                try:
                    alt_pred = roots.resolve(alt_pred_alias, req.pred_relative_path, require_writable=False)
                    if alt_pred.exists() and alt_pred.is_file():
                        pred_path = alt_pred
                except PathSafetyError:
                    pass
            pred_out_dir = (
                roots.resolve(req.output_root_alias, req.pred_output_folder_name, require_writable=True)
                if req.pred_output_folder_name and pred_path is not None
                else None
            )
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not raw_path.exists() or not raw_path.is_file():
            raise HTTPException(status_code=404, detail="Raw video file not found")
        try:
            record = extract_hard_frame_at_timestamp(
                raw_video_path=raw_path,
                raw_relative_path=req.raw_relative_path,
                output_dir=out_dir,
                timestamp_seconds=req.timestamp_seconds,
                prefix=req.prefix,
                image_format=req.image_format,
                pred_video_path=pred_path,
                pred_relative_path=req.pred_relative_path,
                pred_output_dir=pred_out_dir,
                failure_reason=req.failure_reason,
            )
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "output_folder": req.output_folder_name,
            "pred_output_folder": req.pred_output_folder_name if record.get("pred_output_filename") else None,
            "record": record,
        }

    @app.post("/api/v1/sql/export-manifest", status_code=201)
    def sql_export_manifest(req: SQLExportRequest) -> dict:
        try:
            out_dir = roots.resolve("output", req.output_relative_dir, require_writable=True)
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        sqlite_path = None if req.connection_url else (out_dir / "metadata.sqlite")
        sink = SQLMetadataSink(sqlite_path=sqlite_path, connection_url=req.connection_url)
        n_frames = sink.write_frame_records(req.run_name, req.frame_records)
        n_qc = sink.write_qc_findings(req.run_name, req.qc_findings)
        n_preds = sink.write_predictions(req.run_name, req.model_version, req.predictions)
        return {
            "target": req.connection_url or str(sqlite_path),
            "written": {"frame_records": n_frames, "qc_findings": n_qc, "inference_predictions": n_preds},
            "total_rows": sink.count_rows(),
        }

    @app.post("/api/v1/images/tile", status_code=201)
    def tile_image(req: TileImageRequest) -> dict:
        try:
            src = roots.resolve(req.input_root_alias, req.relative_path, require_writable=False)
            out_dir = roots.resolve("output", req.output_relative_dir, require_writable=True)
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not src.exists():
            raise HTTPException(status_code=404, detail="Image not found")
        try:
            return tile_image_to_dir(src, out_dir, tile_size=req.tile_size, overlap=req.overlap, image_format=req.image_format)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/v1/images/augment", status_code=201)
    def augment_image(req: AugmentImageRequest) -> dict:
        try:
            src = roots.resolve(req.input_root_alias, req.relative_path, require_writable=False)
            out_dir = roots.resolve("output", req.output_relative_dir, require_writable=True)
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not src.exists():
            raise HTTPException(status_code=404, detail="Image not found")
        return augment_image_deterministic(src, out_dir, seed=req.seed, copies=req.copies, allow_flip_h=req.allow_flip_h)

    @app.post("/api/v1/datasets/query")
    def query_dataset(req: DatasetQueryRequest) -> dict:
        try:
            matched = filter_records_by_query(req.records, req.query)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"total": len(req.records), "matched_count": len(matched), "items": matched}

    @app.post("/api/v1/datasets/doctor")
    def dataset_doctor(req: DatasetDoctorRequest) -> dict:
        try:
            resolved = [
                (roots.resolve(req.input_root_alias, rel, require_writable=False), rel)
                for rel in req.relative_paths
            ]
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return run_dataset_doctor(
            resolved,
            splits=req.splits,
            class_counts=req.class_counts,
            blur_threshold=req.blur_threshold,
        )

    @app.post("/api/v1/search/similar")
    def search_similar_images(req: VisualSearchRequest) -> dict:
        try:
            resolved = [
                (roots.resolve(req.input_root_alias, rel, require_writable=False), rel)
                for rel in req.index_paths
            ]
            query_path = roots.resolve(req.input_root_alias, req.query_relative_path, require_writable=False)
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not query_path.exists():
            raise HTTPException(status_code=404, detail="Query image not found")
        index = IncrementalVisualIndex(_project_state_dir() / "visual_index.json")
        sync_stats = index.sync_images(resolved)
        matches = index.search_similar(query_path, top_k=req.top_k)
        return {"index_stats": sync_stats, "matches": matches}

    @app.post("/api/v1/evaluation/tide")
    def evaluate_tide(req: TideEvalRequest) -> dict:
        return compute_tide_diagnostics(
            req.ground_truth,
            req.predictions,
            iou_pos=req.iou_pos,
            iou_bg=req.iou_bg,
        )

    @app.post("/api/v1/evaluation/auto-optimize")
    def auto_optimize_autolabel(req: AutoOptimizeRequest) -> dict:
        result = optimize_autolabel_with_tide(
            req.ground_truth,
            req.predictions,
            initial_box_threshold=req.initial_box_threshold,
            initial_max_boxes=req.initial_max_boxes,
            initial_text_prompt=req.initial_text_prompt,
            iou_pos=req.iou_pos,
            iou_bg=req.iou_bg,
            max_iterations=req.max_iterations,
        )
        saved_preset = None
        if req.save_preset_name and req.save_preset_name.strip():
            saved_preset = store.create_preset(
                req.save_preset_name.strip(),
                "auto_detect.optimize",
                {
                    "box_threshold": result["best_config"]["box_threshold"],
                    "max_boxes": result["best_config"]["max_boxes"],
                    "text_prompt": result["best_config"]["text_prompt"],
                    "f1": result["best_metrics"]["f1"],
                    "f1_gain": result["f1_gain"],
                },
            )
        result["saved_preset"] = saved_preset
        return result

    @app.get("/api/v1/mcp/manifest")
    def mcp_manifest() -> dict:
        return get_mcp_server_manifest()

    @app.post("/api/v1/mcp/call")
    def mcp_call_tool(payload: dict) -> dict:
        tool_name = str(payload.get("tool") or "").strip()
        if not tool_name:
            raise HTTPException(status_code=422, detail="tool name is required")
        arguments = payload.get("arguments")
        if arguments is not None and not isinstance(arguments, dict):
            raise HTTPException(status_code=422, detail="arguments must be an object")
        approve = bool(payload.get("approve", False))
        try:
            result = dispatch_mcp_tool(
                tool_name,
                arguments,
                approve=approve,
                active_project_id=_CURRENT_PROJECT_ID.get(),
                cfg=cfg,
                store=store,
                catalog=catalog,
                versioning=versioning,
                similarity=similarity,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except (ValueError, PathSafetyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"tool": tool_name, "status": "completed", "result": result}

    @app.post("/api/v1/advisors/eval-arena")
    def advisors_eval_arena() -> dict:
        return run_agent_eval_arena()

    @app.post("/api/v1/advisors/model-recommend")
    def advisors_model_recommend(payload: dict) -> dict:
        return recommend_foundation_model(
            objective=str(payload.get("objective") or "speed_first"),
            vram_gb=float(payload.get("vram_gb", 16.0)),
        )

    @app.post("/api/v1/active-learning/prioritize")
    def active_learning_prioritize(payload: dict) -> dict:
        preds = payload.get("predictions") or []
        top_k = int(payload.get("top_k", 10))
        return prioritize_active_learning_queue(
            preds,
            top_k=top_k,
            reference_bank_path=_project_state_dir() / "active_learning_queue.json",
        )

    @app.post("/api/v1/agent/test-connection")
    def agent_test_connection(payload: dict) -> dict:
        provider = str(payload.get("provider") or "deterministic_local")
        endpoint = str(payload.get("endpoint") or "").strip().rstrip("/")
        model = str(payload.get("model") or "").strip()
        api_key = str(payload.get("api_key") or "").strip()

        if provider == "deterministic_local":
            return {"connected": True, "provider": provider, "model": model or "rule-planner-v1", "message": "Built-in offline planner is loaded and ready."}

        if provider in {"openai", "gemini"}:
            if not api_key:
                return {"connected": False, "provider": provider, "model": model, "message": f"Enter your {provider.upper()} API key to connect."}
            return {"connected": True, "provider": provider, "model": model, "message": f"{provider.upper()} API configured for model '{model}'."}

        # Local Ollama / vLLM connectivity probe
        import httpx as _httpx

        probe_url = endpoint.replace("/v1", "") + "/api/tags" if provider == "ollama" else f"{endpoint}/models"
        try:
            r = _httpx.get(probe_url, timeout=3.0)
            if r.status_code == 200:
                data = r.json()
                local_models = [m.get("name") for m in data.get("models", [])] if "models" in data else [m.get("id") for m in data.get("data", [])]
                return {
                    "connected": True,
                    "provider": provider,
                    "model": model,
                    "available_models": local_models[:20],
                    "message": f"Connected to {provider} ({len(local_models)} local model(s) detected).",
                }
            return {"connected": False, "provider": provider, "model": model, "message": f"Endpoint responded with HTTP {r.status_code}."}
        except Exception:  # noqa: BLE001
            hint = f"Run `ollama pull {model or 'qwen2.5:7b'}` and ensure Ollama is running." if provider == "ollama" else "Ensure your local OpenAI-compatible server is running."
            return {"connected": False, "provider": provider, "model": model, "message": f"Could not reach {probe_url}. {hint}"}

    @app.post("/api/v1/agent/plan")
    def agent_plan(payload: dict) -> dict:
        prompt = str(payload.get("prompt") or "").strip()
        if not prompt:
            raise HTTPException(status_code=422, detail="prompt is required")
        selected_videos = payload.get("selected_videos")
        sources = (
            [str(p) for p in selected_videos]
            if isinstance(selected_videos, list) and len(selected_videos) > 0
            else [e.relative_path for e in roots.scan_videos("input", "", recursive=True, limit=20)]
        )
        return copilot.create_plan(
            prompt,
            provider=str(payload.get("provider") or "deterministic_local"),
            model=str(payload.get("model") or "rule-planner-v1"),
            available_sources=sources,
            project_id=_CURRENT_PROJECT_ID.get(),
        )

    @app.post("/api/v1/agent/execute")
    def agent_execute(payload: dict) -> dict:
        plan_id = str(payload.get("plan_id") or "")
        approve = bool(payload.get("approve", False))
        try:
            plan = copilot.approve_and_get(plan_id, approve=approve)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

        steps = plan.get("steps", [])
        tool_names = [s["tool"] for s in steps]
        dispatched: list[dict] = []

        # If multi-step (extract_frames + qc/split), execute full sequential pipeline end-to-end
        if "extract_frames" in tool_names and ("dataset_split" in tool_names or "dataset_qc" in tool_names):
            ext_step = next(s for s in steps if s["tool"] == "extract_frames")
            ext_args = ext_step.get("arguments", {})
            src_folder = ext_args.get("source_folder")
            if src_folder:
                video_paths = [e.relative_path for e in roots.scan_videos("input", src_folder, recursive=True, limit=100)]
            else:
                video_paths = [p for p in (ext_args.get("source_paths") or []) if (roots.get_root("input").path.resolve() / p).exists()]

            pipe_stages: list[dict] = [
                {
                    "operation": "video.extract",
                    "params": {
                        "mode": ext_args.get("mode", "every_nth"),
                        "every_nth": int(ext_args.get("every_nth", 10)),
                        "target_fps": float(ext_args.get("target_fps", 2.0)),
                    },
                }
            ]
            if "dataset_qc" in tool_names:
                qc_step = next(s for s in steps if s["tool"] == "dataset_qc")
                pipe_stages.append({"operation": "dataset.qc", "params": {"blur_threshold": float(qc_step["arguments"].get("blur_threshold", 15.0))}})
            if "dataset_split" in tool_names:
                sp_step = next(s for s in steps if s["tool"] == "dataset_split")
                sp_args = sp_step["arguments"]
                pipe_stages.append({
                    "operation": "dataset.split",
                    "params": {
                        "train_ratio": float(sp_args.get("train_ratio", 0.7)),
                        "val_ratio": float(sp_args.get("val_ratio", 0.2)),
                        "test_ratio": float(sp_args.get("test_ratio", 0.1)),
                    },
                })

            out_base = str(ext_args.get("output_relative_dir", "agent_run_01"))
            out_abs_raw = ext_args.get("output_absolute_dir")
            if out_abs_raw and not cfg.allow_local_absolute_paths:
                raise HTTPException(
                    status_code=403,
                    detail="Absolute output paths are disabled by default for security. Set VISIONOPS_ALLOW_LOCAL_ABSOLUTE_PATHS=true in .env to enable local absolute paths.",
                )
            for vp in video_paths:
                stem = sanitize_filename_component(Path(vp).stem, fallback="video")
                sub_out = f"{out_base}/{stem}" if len(video_paths) > 1 else out_base
                abs_dir = (Path(out_abs_raw) / stem if len(video_paths) > 1 else Path(out_abs_raw)) if out_abs_raw else None
                res = run_sequential_pipeline(
                    roots,
                    name=f"agent_{stem}",
                    input_root_alias="input",
                    source_video_path=vp,
                    output_root_alias="output",
                    output_relative_dir=sub_out,
                    output_absolute_dir=abs_dir,
                    stages=pipe_stages,
                )
                dest_label = str(abs_dir) if abs_dir else f"output/{sub_out}"
                dispatched.append({"tool": "pipeline", "status": "completed", "note": f"{vp} -> {dest_label} ({res['total_elapsed_seconds']}s)"})
            return {"executed": True, "plan": plan, "dispatched": dispatched}

        for step in steps:
            tool = step["tool"]
            args = step.get("arguments", {})
            if tool == "list_sources":
                entries = roots.scan_videos("input", str(args.get("relative_dir", "")), recursive=True, limit=50)
                dispatched.append({"tool": tool, "status": "completed", "count": len(entries)})
            elif tool == "extract_frames":
                src_folder = args.get("source_folder")
                if src_folder:
                    valid_srcs = [e.relative_path for e in roots.scan_videos("input", src_folder, recursive=True, limit=100)]
                else:
                    valid_srcs = [p for p in (args.get("source_paths") or []) if (roots.get_root("input").path.resolve() / p).exists()]
                if valid_srcs:
                    job, _ = store.create_job(
                        "video.extract",
                        {
                            "operation": "video.extract",
                            "project_id": _CURRENT_PROJECT_ID.get(),
                            "input_root_alias": "input",
                            "output_root_alias": "output",
                            "output_relative_dir": args.get("output_relative_dir", "agent_run_01"),
                            "source_paths": valid_srcs,
                            "mode": args.get("mode", "every_nth"),
                            "every_nth": int(args.get("every_nth", 10)),
                            "target_fps": float(args.get("target_fps", 2.0)),
                            "offset": 0,
                            "naming": {"prefix": "agent", "suffix": "", "zero_pad": 5, "start_index": 0, "include_source_stem": True, "image_format": "jpg"},
                        },
                        project_id=_CURRENT_PROJECT_ID.get(),
                    )
                    dispatched.append({"tool": tool, "status": "queued", "job_id": job["id"]})
                else:
                    dispatched.append({"tool": tool, "status": "skipped", "reason": "No matching input video file found"})
            elif tool.startswith("v3_"):
                try:
                    res = dispatch_mcp_tool(
                        tool,
                        args,
                        approve=approve,
                        active_project_id=_CURRENT_PROJECT_ID.get(),
                        cfg=cfg,
                        store=store,
                        catalog=catalog,
                        versioning=versioning,
                        similarity=similarity,
                    )
                    summary = ""
                    if "count" in res:
                        summary = f"{res['count']} item(s)"
                    elif "scan" in res:
                        summary = f"Scanned {res['scan'].get('files_scanned', 0)} file(s)"
                    elif "project" in res:
                        summary = f"Created project '{res['project'].get('name')}'"
                    elif "total_leak_pairs" in res:
                        summary = f"Leak pairs: {res['total_leak_pairs']} (has_leakage={res['has_leakage']})"
                    elif "near_duplicate_groups_count" in res:
                        summary = f"Exact: {res['exact_duplicate_groups_count']}, Near clusters: {res['near_duplicate_groups_count']}"
                    elif "snapshot" in res:
                        summary = f"Snapshot {res['snapshot'].get('tag')} created"
                    dispatched.append({"tool": tool, "status": "completed", "note": summary, "result": res})
                except Exception as exc:  # noqa: BLE001
                    dispatched.append({"tool": tool, "status": "failed", "reason": str(exc)})
            else:
                dispatched.append({"tool": tool, "status": "planned", "note": "Ready for downstream images"})

        return {"executed": True, "plan": plan, "dispatched": dispatched}

    @app.get("/api/v1/roots")
    def list_roots() -> dict:
        return {
            "roots": [
                {
                    "alias": r.alias,
                    "read_only": r.read_only,
                    "description": r.description,
                    "exists": r.path.exists(),
                }
                for r in roots.list_roots()
            ]
        }

    @app.get("/api/v1/sources")
    def list_sources(
        root_alias: str = Query(default="input"),
        relative_dir: str = Query(default=""),
        recursive: bool = Query(default=True),
        limit: int = Query(default=200, ge=1, le=1000),
    ) -> dict:
        try:
            entries = roots.scan_videos(root_alias, relative_dir, recursive=recursive, limit=limit)
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"root_alias": root_alias, "count": len(entries), "items": [asdict(e) for e in entries]}

    @app.post("/api/v1/videos/uploads", status_code=201)
    async def upload_video(
        request: Request,
        filename: str = Query(..., min_length=1),
    ) -> dict:
        raw_name = Path(filename).name
        ext = Path(raw_name).suffix.lower()
        if ext not in ALLOWED_VIDEO_EXTENSIONS:
            raise HTTPException(status_code=400, detail=f"Unsupported video extension: {ext}")
        safe_stem = sanitize_filename_component(Path(raw_name).stem, fallback="uploaded_video")
        in_root = roots.get_root("input").path.resolve()
        upload_dir = in_root / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        dest = upload_dir / f"{safe_stem}{ext}"
        tmp_dest = upload_dir / f".upload_{safe_stem}_{id(request)}{ext}"

        total_bytes = 0
        try:
            with tmp_dest.open("wb") as fh:
                async for chunk in request.stream():
                    if not chunk:
                        continue
                    total_bytes += len(chunk)
                    if total_bytes > cfg.max_upload_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"Upload exceeds limit of {cfg.max_upload_bytes} bytes",
                        )
                    fh.write(chunk)
            if total_bytes == 0:
                raise HTTPException(status_code=400, detail="Empty upload body")
            tmp_dest.replace(dest)
        except Exception:
            tmp_dest.unlink(missing_ok=True)
            raise

        rel = dest.relative_to(in_root).as_posix()
        return {"project_id": _CURRENT_PROJECT_ID.get(), "root_alias": "input", "relative_path": rel, "size_bytes": total_bytes}

    @app.post("/api/v1/images/uploads", status_code=201)
    async def upload_image(
        request: Request,
        filename: str = Query(..., min_length=1),
        sub_dir: str = Query(default="uploads_images"),
    ) -> dict:
        raw_name = Path(filename).name
        ext = Path(raw_name).suffix.lower()
        if ext not in ALLOWED_IMAGE_EXTENSIONS:
            raise HTTPException(status_code=400, detail=f"Unsupported image extension: {ext}")
        safe_stem = sanitize_filename_component(Path(raw_name).stem, fallback="uploaded_image")
        try:
            out_root = roots.get_root("output").path.resolve()
            upload_dir = roots.resolve("output", sub_dir or "uploads_images", require_writable=True)
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        upload_dir.mkdir(parents=True, exist_ok=True)
        dest = upload_dir / f"{safe_stem}{ext}"
        tmp_dest = upload_dir / f".upload_{safe_stem}_{id(request)}{ext}"

        total_bytes = 0
        try:
            with tmp_dest.open("wb") as fh:
                async for chunk in request.stream():
                    if not chunk:
                        continue
                    total_bytes += len(chunk)
                    if total_bytes > cfg.max_upload_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"Upload exceeds limit of {cfg.max_upload_bytes} bytes",
                        )
                    fh.write(chunk)
            if total_bytes == 0:
                raise HTTPException(status_code=400, detail="Empty upload body")
            tmp_dest.replace(dest)
        except Exception:
            tmp_dest.unlink(missing_ok=True)
            raise

        rel = dest.relative_to(out_root).as_posix() if dest.is_relative_to(out_root) else str(dest)
        return {"project_id": _CURRENT_PROJECT_ID.get(), "root_alias": "output", "relative_path": rel, "size_bytes": total_bytes}

    @app.get("/api/v1/images")
    def list_images(
        root_alias: str = Query(default="output"),
        relative_dir: str = Query(default=""),
        recursive: bool = Query(default=True),
        limit: int = Query(default=2000, ge=1, le=20000),
        offset: int = Query(default=0, ge=0),
    ) -> dict:
        try:
            scan_cap = min(20001, offset + limit + 1)
            all_entries = roots.scan_images(root_alias, relative_dir, recursive=recursive, limit=scan_cap)
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        page = all_entries[offset : offset + limit]
        has_more = len(all_entries) > offset + limit
        return {
            "root_alias": root_alias,
            "count": len(page),
            "offset": offset,
            "has_more": has_more,
            "total_count": len(all_entries) if not has_more else offset + limit + 1,
            "items": [asdict(e) for e in page],
        }

    @app.post("/api/v1/search/similar/export", status_code=201)
    def export_similar_matches(req: SimilarExportRequest) -> dict:
        import csv
        from xml.sax.saxutils import escape as xml_escape

        try:
            out_dir = roots.resolve("output", req.output_relative_dir, require_writable=True)
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        out_dir.mkdir(parents=True, exist_ok=True)
        copied = 0
        rows: list[dict] = []
        for idx, m in enumerate(req.matches):
            rel = str(m.get("relative_path") or "").strip()
            score = m.get("similarity", m.get("score", 0.0))
            copied_name = None
            if req.copy_images and rel:
                try:
                    src = roots.resolve(req.input_root_alias, rel, require_writable=False)
                    if src.exists() and src.is_file():
                        dest_name = f"{idx:04d}_{sanitize_filename_component(src.stem)}{src.suffix.lower()}"
                        shutil.copy2(src, out_dir / dest_name)
                        copied_name = dest_name
                        copied += 1
                except PathSafetyError:
                    pass
            rows.append({"rank": idx + 1, "relative_path": rel, "similarity": score, "copied_filename": copied_name or ""})

        json_path = out_dir / "similar_matches.json"
        json_path.write_text(json.dumps({"count": len(rows), "matches": rows}, indent=2), encoding="utf-8")

        csv_path = out_dir / "similar_matches.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=["rank", "relative_path", "similarity", "copied_filename"])
            writer.writeheader()
            writer.writerows(rows)

        xml_lines = ['<?xml version="1.0" encoding="UTF-8"?>', f'<similar_matches count="{len(rows)}">']
        for r in rows:
            xml_lines.append(
                f'  <match rank="{r["rank"]}" similarity="{xml_escape(str(r["similarity"]))}" '
                f'relative_path="{xml_escape(str(r["relative_path"]))}" copied_filename="{xml_escape(str(r["copied_filename"]))}" />'
            )
        xml_lines.append("</similar_matches>")
        xml_path = out_dir / "similar_matches.xml"
        xml_path.write_text("\n".join(xml_lines), encoding="utf-8")

        return {
            "output_dir": str(out_dir),
            "matches_exported": len(rows),
            "images_copied": copied,
            "files": {"json": str(json_path), "csv": str(csv_path), "xml": str(xml_path)},
        }

    @app.post("/api/v1/evaluation/segmentation")
    def evaluate_segmentation_route(req: SegEvalRequest) -> dict:
        try:
            return evaluate_segmentation(
                req.samples,
                class_names=req.class_names,
                ignore_background=req.ignore_background,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/v1/evaluation/depth")
    def evaluate_depth_route(req: DepthEvalRequest) -> dict:
        try:
            return evaluate_depth(
                req.samples,
                align_scale=req.align_scale,
                min_depth=req.min_depth,
                max_depth=req.max_depth,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/v1/evaluation/classification")
    def evaluate_classification_route(req: ClsEvalRequest) -> dict:
        try:
            return evaluate_classification(req.samples)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/v1/media/preview")
    def media_preview(
        root_alias: str = Query(default="output"),
        relative_path: str = Query(...),
        project_id: str | None = Query(default=None),
    ):
        import mimetypes
        from fastapi.responses import Response

        eff_pid = (project_id or _CURRENT_PROJECT_ID.get() or DEFAULT_PROJECT_ID).strip() or DEFAULT_PROJECT_ID
        if root_alias.startswith("s3:"):
            try:
                raw_bytes, _, _ = catalog.resolve_cloud_asset_bytes(eff_pid, root_alias, relative_path)
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except (ValueError, PathSafetyError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            mime, _ = mimetypes.guess_type(relative_path)
            return Response(content=raw_bytes, media_type=mime or "application/octet-stream")
        try:
            active_roots = default_roots if eff_pid == DEFAULT_PROJECT_ID else catalog.get_root_manager(eff_pid)
            target = active_roots.resolve(root_alias, relative_path, require_writable=False)
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="Media file not found")
        return FileResponse(target)

    @app.post("/api/v1/videos/probe")
    def video_probe(req: ProbeRequest) -> dict:
        pid = _CURRENT_PROJECT_ID.get()
        try:
            path = roots.resolve(req.root_alias, req.relative_path, require_writable=False)
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not path.exists() or not path.is_file():
            raise HTTPException(status_code=404, detail="Source file not found")
        st = path.stat()
        cached = catalog.get_cached_metadata(
            project_id=pid,
            root_alias=req.root_alias,
            relative_path=req.relative_path.replace("\\", "/"),
            current_mtime_ns=st.st_mtime_ns,
            current_size_bytes=st.st_size,
        )
        if cached is not None:
            return {"root_alias": req.root_alias, "relative_path": req.relative_path, "cache_hit": True, "metadata": cached}
        try:
            meta = probe_video(path)
        except RuntimeError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        catalog.upsert_asset_metadata(
            project_id=pid,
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
        return {"root_alias": req.root_alias, "relative_path": req.relative_path, "cache_hit": False, "metadata": asdict(meta)}

    @app.post("/api/v1/preview/names")
    def preview_names(req: NamePreviewRequest) -> dict:
        naming_cfg = NamingConfig(**req.naming.model_dump())
        samples = [format_frame_filename(req.source_stem, i, naming_cfg) for i in range(req.count)]
        return {"samples": samples}

    @app.post("/api/v1/jobs", status_code=202)
    def submit_job(
        req: JobCreateRequest,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> dict:
        pid = _CURRENT_PROJECT_ID.get()
        try:
            roots.resolve(req.output_root_alias, req.output_relative_dir, require_writable=True)
            for rel_src in req.source_paths:
                p = roots.resolve(req.input_root_alias, rel_src, require_writable=False)
                if not p.exists() or not p.is_file():
                    raise HTTPException(status_code=404, detail=f"Source not found: {rel_src}")
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            job, created = store.create_job(
                req.operation,
                req.model_dump(),
                idempotency_key=idempotency_key,
                project_id=pid,
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"created": created, "job": job}

    @app.get("/api/v1/jobs")
    def get_jobs(limit: int = Query(default=50, ge=1, le=200)) -> dict:
        return {"items": store.list_jobs(limit=limit, project_id=_CURRENT_PROJECT_ID.get())}

    @app.get("/api/v1/jobs/{job_id}")
    def get_job(job_id: str) -> dict:
        job = store.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return {"job": job}

    @app.post("/api/v1/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict:
        job = store.request_cancel(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return {"job": job}

    @app.post("/api/v1/jobs/{job_id}/retry")
    def retry_job(job_id: str) -> dict:
        try:
            job = store.retry_job(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return {"job": job}

    def _resolve_job_output_dir(job_id: str) -> Path:
        job = store.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        cfg_map = job.get("config") or {}
        job_pid = str(job.get("project_id") or cfg_map.get("project_id") or DEFAULT_PROJECT_ID).strip() or DEFAULT_PROJECT_ID
        out_alias = cfg_map.get("output_root_alias", "output")
        out_rel = cfg_map.get("output_relative_dir", "")
        try:
            job_roots = default_roots if job_pid == DEFAULT_PROJECT_ID else catalog.get_root_manager(job_pid)
            return job_roots.resolve(out_alias, out_rel, require_writable=False)
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/v1/jobs/{job_id}/artifacts")
    def list_job_artifacts(job_id: str, limit: int = Query(default=60, ge=1, le=500)) -> dict:
        out_dir = _resolve_job_output_dir(job_id)
        if not out_dir.exists() or not out_dir.is_dir():
            return {"job_id": job_id, "images": [], "manifests": []}

        images: list[str] = []
        manifests: list[str] = []
        for path in sorted(out_dir.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            rel_parts = path.relative_to(out_dir).parts
            if any(part.startswith(".") for part in rel_parts):
                continue
            rel = path.relative_to(out_dir).as_posix()
            if path.name in {"manifest.json", "manifest.csv", "COMPLETE.json"}:
                manifests.append(rel)
            elif path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} and len(images) < limit:
                images.append(rel)
        return {"job_id": job_id, "images": images, "manifests": manifests}

    @app.get("/api/v1/jobs/{job_id}/files/{file_path:path}")
    def get_job_file(job_id: str, file_path: str) -> FileResponse:
        out_dir = _resolve_job_output_dir(job_id).resolve()
        if "\x00" in file_path or ".." in Path(file_path).parts or file_path.startswith(("/", "\\")):
            raise HTTPException(status_code=400, detail="Invalid artifact file path")
        target = (out_dir / file_path).resolve()
        try:
            target.relative_to(out_dir)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Artifact path escapes job output directory") from exc
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="Artifact file not found")
        return FileResponse(target)

    # Serve unified local Documentation & Platform Portal at /docs-portal if website/ exists
    meipass = getattr(sys, "_MEIPASS", None)
    website_dir = next(
        (
            p
            for p in (
                (Path(meipass) / "website" if meipass else None),
                Path.cwd() / "website",
                Path(__file__).resolve().parents[4] / "website",
            )
            if p is not None and p.exists() and (p / "docs.html").exists()
        ),
        None,
    )
    if website_dir is not None:
        from fastapi.responses import RedirectResponse

        @app.get("/docs-portal", include_in_schema=False)
        def _docs_portal_redirect():
            return RedirectResponse(url="/docs-portal/docs.html")

        app.mount("/docs-portal", StaticFiles(directory=str(website_dir), html=True), name="docs_portal")

    # Serve built React frontend if present (supports PyInstaller bundle, installed .venv cwd, and source checkout)
    frontend_dist = next(
        (
            p
            for p in (
                (Path(meipass) / "frontend" / "dist" if meipass else None),
                Path.cwd() / "frontend" / "dist",
                Path(__file__).resolve().parents[4] / "frontend" / "dist",
            )
            if p is not None and p.exists()
        ),
        None,
    )
    if frontend_dist is not None:
        app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="ui")

    return app
