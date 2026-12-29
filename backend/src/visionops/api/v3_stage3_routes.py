"""FastAPI Stage 3 Router — Multi-Cam Sync Hard-Frame Extraction, Maker-Checker Team Review Queues,
Closed-Loop External Training Dispatcher & Sandboxed `@ocucycle_operator` Plugins."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from visionops.api.auth_helpers import ensure_project_object_access
from visionops.config import Settings
from visionops.core.collaboration.review_engine import MakerCheckerReviewStore
from visionops.core.plugins.registry import PluginRegistry
from visionops.core.training.dispatcher import SUPPORTED_TRAINING_PROVIDERS, ExternalTrainingDispatcher
from visionops.core.video.sync_extract import extract_multicam_sync_hard_frames
from visionops.jobs.store import JobStore
from visionops.storage.auth import TeamAuthStore, get_current_actor
from visionops.storage.catalog import DEFAULT_PROJECT_ID, MediaCatalog
from visionops.storage.roots import PathSafetyError


class SyncCameraSpec(BaseModel):
    camera_id: str = Field(min_length=1, max_length=64)
    root_alias: str = "input"
    relative_path: str = Field(min_length=1, max_length=1024)
    offset_ms: float = Field(default=0.0, ge=-60000.0, le=60000.0)
    measured_skew_ms: float = 0.0


class MultiCamSyncExtractPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    cameras: list[SyncCameraSpec] = Field(min_length=1, max_length=12)
    master_timestamp_seconds: float = Field(ge=0.0)
    output_relative_dir: str = Field(default="multicam_hard_frames", min_length=1, max_length=512)
    failure_reason: str = Field(default="multicam_hard_case", min_length=1, max_length=120)
    image_format: Literal["jpg", "png", "webp"] = "jpg"
    prefix: str = Field(default="sync", max_length=48)


class ReviewEnqueuePayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    root_alias: str = "output"
    relative_paths: list[str] = Field(min_length=1, max_length=5000)
    initial_status: Literal["unlabeled", "auto_labeled", "needs_review", "approved", "changes_requested"] = "needs_review"
    assignee: str | None = None
    priority: int = Field(default=0, ge=0, le=100)
    labels_by_path: dict[str, list[dict[str, Any]]] | None = None


class ReviewUpdatePayload(BaseModel):
    status: Literal["unlabeled", "auto_labeled", "needs_review", "approved", "changes_requested"] | None = None
    assignee: str | None = None
    reviewer: str | None = None
    labels: list[dict[str, Any]] | None = None
    priority: int | None = Field(default=None, ge=0, le=100)


class ReviewCommentPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    author: str | None = None
    body: str = Field(min_length=1, max_length=4000)
    parent_comment_id: str | None = None
    anchor_box_xyxy: list[float] | None = None


class ReviewCommentResolvePayload(BaseModel):
    resolved: bool = True


class ReviewJudgmentPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    reviewer: str | None = None
    decision: Literal["approved", "changes_requested", "rejected"]
    label_class: str | None = None
    notes: str = Field(default="", max_length=2000)


class TrainingDispatchCreatePayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    name: str = Field(min_length=1, max_length=160)
    provider: str = "local_cli"
    vcs_ref: str = "HEAD"
    model_arch: str = "rtdetr_l"
    hyperparams: dict[str, Any] = Field(default_factory=lambda: {"epochs": 50, "batch_size": 16, "lr": 1e-4, "imgsz": 640, "gpu": "A100:1"})
    webhook_url: str | None = None
    baseline_run_id: str | None = None
    trigger_webhook: bool = False


class TrainingIngestPredsPayload(BaseModel):
    gt_by_sample: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    preds_by_sample: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    slices_by_sample: dict[str, list[str]] | None = None
    iou_threshold: float = Field(default=0.50, ge=0.05, le=0.99)
    baseline_run_id: str | None = None


class PluginRunPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    params: dict[str, Any] = Field(default_factory=dict)
    background: bool = False
    timeout_seconds: int = Field(default=30, ge=5, le=180)


def create_v3_stage3_router(
    cfg: Settings,
    store: JobStore,
    catalog: MediaCatalog,
    reviews: MakerCheckerReviewStore,
    trainer: ExternalTrainingDispatcher,
    plugins: PluginRegistry,
    auth_store: TeamAuthStore | None = None,
) -> APIRouter:
    router = APIRouter()

    def _require_review_item_access(item_id: str, min_role: str) -> str:
        owner_pid = reviews.get_item_project_id(item_id)
        if owner_pid is None:
            raise HTTPException(status_code=404, detail="Review item not found")
        ensure_project_object_access(auth_store, owner_pid, min_role, not_found_detail="Review item not found")
        return owner_pid

    def _project_artifacts_dir(project_id: str) -> Path:
        if project_id == DEFAULT_PROJECT_ID:
            d = cfg.state_dir.resolve()
        else:
            proj = catalog.get_project(project_id)
            if not proj:
                raise HTTPException(status_code=404, detail=f"Unknown project: {project_id!r}")
            d = Path(proj["artifacts_root_path"]).resolve()
        d.mkdir(parents=True, exist_ok=True)
        return d

    # ------------------------------------------------------------------
    # 1. Multi-Camera Synchronized Hard-Frame Extraction
    # ------------------------------------------------------------------
    @router.post("/api/v1/v3/multicam/extract-sync-hard-frame", status_code=201)
    def extract_sync_hard_frame(req: MultiCamSyncExtractPayload) -> dict[str, Any]:
        try:
            rm = catalog.get_root_manager(req.project_id)
            out_dir = rm.resolve("output", req.output_relative_dir, require_writable=True)
            resolved_cams: list[dict[str, Any]] = []
            for cam in req.cameras:
                p = rm.resolve(cam.root_alias, cam.relative_path, require_writable=False)
                if not p.exists() or not p.is_file():
                    raise FileNotFoundError(f"Camera source not found: {cam.root_alias}/{cam.relative_path}")
                resolved_cams.append(
                    {
                        "camera_id": cam.camera_id,
                        "relative_path": cam.relative_path,
                        "resolved_path": str(p),
                        "offset_ms": cam.offset_ms,
                        "measured_skew_ms": cam.measured_skew_ms,
                    }
                )
            return extract_multicam_sync_hard_frames(
                cameras=resolved_cams,
                master_timestamp_seconds=req.master_timestamp_seconds,
                output_dir=out_dir,
                failure_reason=req.failure_reason,
                image_format=req.image_format,
                prefix=req.prefix,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, PathSafetyError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # 2. Native Maker-Checker Team Review Queues, Comments & Cohen's κ
    # ------------------------------------------------------------------
    @router.get("/api/v1/v3/review/queue")
    def list_review_queue(
        project_id: str = Query(default=DEFAULT_PROJECT_ID),
        status: str | None = Query(default=None),
        assignee: str | None = Query(default=None),
        limit: int = Query(default=200, ge=1, le=1000),
    ) -> dict[str, Any]:
        return reviews.list_queue(project_id=project_id, status=status, assignee=assignee, limit=limit)

    @router.post("/api/v1/v3/review/enqueue", status_code=201)
    def enqueue_review_items(req: ReviewEnqueuePayload) -> dict[str, Any]:
        try:
            return reviews.enqueue_samples(
                project_id=req.project_id,
                root_alias=req.root_alias,
                relative_paths=req.relative_paths,
                initial_status=req.initial_status,
                assignee=req.assignee,
                priority=req.priority,
                labels_by_path=req.labels_by_path,
                actor=get_current_actor(),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.patch("/api/v1/v3/review/items/{item_id}")
    def update_review_item(item_id: str, req: ReviewUpdatePayload) -> dict[str, Any]:
        _require_review_item_access(item_id, "editor")
        try:
            return {
                "item": reviews.update_item(
                    item_id,
                    status=req.status,
                    assignee=req.assignee,
                    reviewer=req.reviewer,
                    labels=req.labels,
                    priority=req.priority,
                    actor=get_current_actor(),
                )
            }
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/v3/review/items/{item_id}/undo")
    def undo_review_item(item_id: str) -> dict[str, Any]:
        _require_review_item_access(item_id, "editor")
        try:
            return {"item": reviews.undo(item_id, actor=get_current_actor())}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/v3/review/items/{item_id}/redo")
    def redo_review_item(item_id: str) -> dict[str, Any]:
        _require_review_item_access(item_id, "editor")
        try:
            return {"item": reviews.redo(item_id, actor=get_current_actor())}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/api/v1/v3/review/items/{item_id}/comments")
    def get_review_comments(item_id: str) -> dict[str, Any]:
        _require_review_item_access(item_id, "viewer")
        items = reviews.list_comments(item_id)
        return {"count": len(items), "items": items}

    @router.post("/api/v1/v3/review/items/{item_id}/comments", status_code=201)
    def post_review_comment(item_id: str, req: ReviewCommentPayload) -> dict[str, Any]:
        owner_pid = _require_review_item_access(item_id, "editor")
        try:
            return {
                "comment": reviews.add_comment(
                    project_id=owner_pid,
                    review_item_id=item_id,
                    author=(req.author or get_current_actor()),
                    body=req.body,
                    parent_comment_id=req.parent_comment_id,
                    anchor_box_xyxy=req.anchor_box_xyxy,
                )
            }
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.patch("/api/v1/v3/review/comments/{comment_id}/resolve")
    def resolve_review_comment(comment_id: str, req: ReviewCommentResolvePayload) -> dict[str, Any]:
        owner_pid = reviews.get_comment_project_id(comment_id)
        if owner_pid is None:
            raise HTTPException(status_code=404, detail="Review comment not found")
        ensure_project_object_access(auth_store, owner_pid, "editor", not_found_detail="Review comment not found")
        try:
            return {"comment": reviews.resolve_comment(comment_id, resolved=req.resolved)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/api/v1/v3/review/items/{item_id}/judgments", status_code=201)
    def post_review_judgment(item_id: str, req: ReviewJudgmentPayload) -> dict[str, Any]:
        owner_pid = _require_review_item_access(item_id, "editor")
        try:
            return {
                "judgment": reviews.record_judgment(
                    project_id=owner_pid,
                    review_item_id=item_id,
                    reviewer=(req.reviewer or get_current_actor()),
                    decision=req.decision,
                    label_class=req.label_class,
                    notes=req.notes,
                )
            }
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/api/v1/v3/review/consensus")
    def get_review_consensus(project_id: str = Query(default=DEFAULT_PROJECT_ID)) -> dict[str, Any]:
        return reviews.compute_consensus(project_id=project_id)

    # ------------------------------------------------------------------
    # 3. Closed-Loop External Training Webhook & Job Dispatcher
    # ------------------------------------------------------------------
    @router.get("/api/v1/v3/training/providers")
    def list_training_providers() -> dict[str, Any]:
        return {"providers": list(SUPPORTED_TRAINING_PROVIDERS)}

    @router.get("/api/v1/v3/training/dispatches")
    def list_training_dispatches(project_id: str = Query(default=DEFAULT_PROJECT_ID)) -> dict[str, Any]:
        items = trainer.list_dispatches(project_id=project_id)
        return {"count": len(items), "items": items}

    @router.post("/api/v1/v3/training/dispatches", status_code=201)
    def create_training_dispatch(req: TrainingDispatchCreatePayload) -> dict[str, Any]:
        try:
            return {
                "dispatch": trainer.create_dispatch(
                    project_id=req.project_id,
                    name=req.name,
                    provider=req.provider,
                    vcs_ref=req.vcs_ref,
                    model_arch=req.model_arch,
                    hyperparams=req.hyperparams,
                    webhook_url=req.webhook_url,
                    baseline_run_id=req.baseline_run_id,
                    trigger_webhook=req.trigger_webhook,
                    actor=get_current_actor(),
                )
            }
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/v3/training/dispatches/{dispatch_id}/ingest-predictions")
    def ingest_training_predictions(dispatch_id: str, req: TrainingIngestPredsPayload) -> dict[str, Any]:
        owner_pid = trainer.get_dispatch_project_id(dispatch_id)
        if owner_pid is None:
            raise HTTPException(status_code=404, detail="Training dispatch not found")
        ensure_project_object_access(auth_store, owner_pid, "editor", not_found_detail="Training dispatch not found")
        try:
            return trainer.ingest_predictions(
                dispatch_id,
                gt_by_sample=req.gt_by_sample,
                preds_by_sample=req.preds_by_sample,
                slices_by_sample=req.slices_by_sample,
                iou_threshold=req.iou_threshold,
                baseline_run_id=req.baseline_run_id,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # 4. Sandboxed Python-Only `@ocucycle_operator` Plugins
    # ------------------------------------------------------------------
    @router.get("/api/v1/v3/plugins")
    def list_plugins() -> dict[str, Any]:
        ops = plugins.discover()
        return {"count": len(ops), "plugin_dirs": [str(d) for d in plugins.plugin_dirs], "operators": ops}

    @router.post("/api/v1/v3/plugins/{operator_name}/run")
    def run_plugin_operator(operator_name: str, req: PluginRunPayload) -> dict[str, Any]:
        ensure_project_object_access(auth_store, req.project_id, "editor", not_found_detail=f"Unknown project: {req.project_id!r}")
        op = plugins.get_operator(operator_name)
        if op is None:
            raise HTTPException(status_code=404, detail=f"Unknown plugin operator: {operator_name!r}")
        if req.background:
            job, created = store.create_job(
                "plugin.run",
                {
                    "project_id": req.project_id,
                    "operator_name": op["name"],
                    "params": req.params,
                    "timeout_seconds": req.timeout_seconds,
                },
                project_id=req.project_id,
            )
            return {"mode": "background", "created": created, "job": job}
        try:
            rm = catalog.get_root_manager(req.project_id)
            in_root = Path(rm.get_root("input").path).resolve()
            out_root = Path(rm.get_root("output").path).resolve()
            art_root = _project_artifacts_dir(req.project_id)
            res = plugins.run_operator(
                operator_name=op["name"],
                params=req.params,
                project_id=req.project_id,
                input_root=in_root,
                output_root=out_root,
                artifacts_root=art_root,
                timeout_seconds=req.timeout_seconds,
            )
            return {"mode": "sync", **res}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return router
