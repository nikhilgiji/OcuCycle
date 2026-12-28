"""FastAPI Router for Stage 2 DuckDB Live Facets, NL-to-SQL, Overlays, Eval Run Diffs & Brain Quality Scoring."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from visionops.core.analytics.duckdb_engine import CatalogAnalyticsEngine
from visionops.jobs.store import JobStore
from visionops.storage.catalog import DEFAULT_PROJECT_ID


class AnalyticsFacetQueryPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    root_alias: str = "output"
    media_type: Literal["image", "video", "all"] = "image"
    parent_dir: str = ""
    q: str = ""
    nl_or_sql: str = ""
    split: str = ""
    label_state: str = ""
    class_name: str = ""
    blur_bucket: str = ""
    brightness_bucket: str = ""
    resolution_bucket: str = ""
    box_bucket: str = ""
    run_id: str | None = None
    error_type: str = ""
    relative_paths: list[str] | None = None
    sort_by: str = "mtime_desc"
    limit: int = Field(default=120, ge=1, le=500)
    offset: int = Field(default=0, ge=0)


class BatchOverlaysPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    relative_paths: list[str] = Field(default_factory=list)
    run_a_id: str | None = None
    run_b_id: str | None = None
    include_gt: bool = True
    min_confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class RegisterEvalRunPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    run_name: str = Field(min_length=1, max_length=160)
    model_name: str = Field(default="custom-model", max_length=160)
    task_type: str = Field(default="detection", max_length=32)
    root_alias: str = "output"
    gt_by_sample: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    preds_by_sample: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    slices_by_sample: dict[str, list[str]] = Field(default_factory=dict)
    iou_threshold: float = Field(default=0.50, ge=0.05, le=0.99)
    source_commit_id: str | None = None


class DiffEvalRunsPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    run_a_id: str = Field(min_length=1)
    run_b_id: str = Field(min_length=1)


class ScoreQualityPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    root_alias: str = "output"
    max_samples: int = Field(default=50_000, ge=1, le=500_000)
    run_id: str | None = None
    background: bool = False


class SeedDemoRunsPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    root_alias: str = "output"
    max_images: int = Field(default=24, ge=1, le=200)


def create_v3_analytics_router(
    analytics: CatalogAnalyticsEngine,
    store: JobStore,
) -> APIRouter:
    router = APIRouter(tags=["v3-analytics"])

    @router.post("/api/v1/v3/analytics/facets")
    def analytics_facets(payload: AnalyticsFacetQueryPayload) -> dict[str, Any]:
        try:
            return analytics.query_facets_and_slice(**payload.model_dump())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Analytics query failed: {exc}") from exc

    @router.post("/api/v1/v3/analytics/nl-query")
    def analytics_nl_query(payload: AnalyticsFacetQueryPayload) -> dict[str, Any]:
        try:
            return analytics.query_facets_and_slice(**payload.model_dump())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"NL/SQL query failed: {exc}") from exc

    @router.post("/api/v1/v3/analytics/overlays/batch")
    def analytics_batch_overlays(payload: BatchOverlaysPayload) -> dict[str, Any]:
        return analytics.get_batch_overlays(
            project_id=payload.project_id,
            relative_paths=payload.relative_paths,
            run_a_id=payload.run_a_id,
            run_b_id=payload.run_b_id,
            include_gt=payload.include_gt,
            min_confidence=payload.min_confidence,
        )

    @router.get("/api/v1/v3/analytics/eval-runs")
    def analytics_list_eval_runs(project_id: str = Query(default=DEFAULT_PROJECT_ID)) -> dict[str, Any]:
        items = analytics.list_eval_runs(project_id=project_id)
        return {"count": len(items), "items": items}

    @router.post("/api/v1/v3/analytics/eval-runs", status_code=201)
    def analytics_register_eval_run(payload: RegisterEvalRunPayload) -> dict[str, Any]:
        try:
            run = analytics.register_eval_run(
                project_id=payload.project_id,
                run_name=payload.run_name,
                model_name=payload.model_name,
                task_type=payload.task_type,
                root_alias=payload.root_alias,
                gt_by_sample=payload.gt_by_sample,
                preds_by_sample=payload.preds_by_sample,
                slices_by_sample=payload.slices_by_sample,
                iou_threshold=payload.iou_threshold,
                source_commit_id=payload.source_commit_id,
            )
            return {"run": run}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.delete("/api/v1/v3/analytics/eval-runs/{run_id}")
    def analytics_delete_eval_run(
        run_id: str,
        project_id: str = Query(default=DEFAULT_PROJECT_ID),
    ) -> dict[str, Any]:
        deleted = analytics.delete_eval_run(project_id, run_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Model eval run {run_id!r} not found")
        return {"deleted": True, "run_id": run_id}

    @router.post("/api/v1/v3/analytics/eval-runs/diff")
    def analytics_diff_eval_runs(payload: DiffEvalRunsPayload) -> dict[str, Any]:
        try:
            return analytics.diff_eval_runs(
                project_id=payload.project_id,
                run_a_id=payload.run_a_id,
                run_b_id=payload.run_b_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/api/v1/v3/analytics/eval-runs/seed-demo", status_code=201)
    def analytics_seed_demo_runs(payload: SeedDemoRunsPayload) -> dict[str, Any]:
        try:
            return analytics.seed_demo_runs_on_project(
                project_id=payload.project_id,
                root_alias=payload.root_alias,
                max_images=payload.max_images,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/v3/analytics/quality/score")
    def analytics_score_quality(payload: ScoreQualityPayload) -> dict[str, Any]:
        if payload.background:
            job, created = store.create_job(
                "catalog.auto_score",
                payload.model_dump(),
                project_id=payload.project_id,
            )
            return {"mode": "background", "created": created, "job": job}
        res = analytics.score_project_quality(
            project_id=payload.project_id,
            root_alias=payload.root_alias,
            max_samples=payload.max_samples,
            run_id=payload.run_id,
        )
        return {"mode": "sync", "quality": res}

    return router
