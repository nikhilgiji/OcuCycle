"""FastAPI V3.0 Phase 3C Router — Embedding Similarity, Cross-Split Leakage & One-/Few-Shot VLM Pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Header, HTTPException, Query
from pydantic import BaseModel, Field

from visionops.config import Settings
from visionops.core.autolabel.oneshot_pipeline import (
    export_rfdetr_student_dataset,
    get_oneshot_capabilities,
    load_exemplar_crop,
    run_oneshot_vlm_pipeline,
)
from visionops.core.similarity.engine import SimilarityEngine, get_embedder_registry
from visionops.jobs.store import JobStore
from visionops.storage.catalog import DEFAULT_PROJECT_ID, AssetQueryFilter, MediaCatalog
from visionops.storage.roots import PathSafetyError


class SimilarityIndexPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    root_alias: str = "output"
    parent_dir: str = ""
    q: str = ""
    embedder_id: str = "visionops-spatial-v1"
    chunk_size: int = Field(default=250, ge=10, le=2000)
    force_recompute: bool = False
    background: bool = False


class SimilaritySearchPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    query_root_alias: str = "output"
    query_relative_path: str
    embedder_id: str = "visionops-spatial-v1"
    top_k: int = Field(default=12, ge=1, le=100)
    min_score: float = Field(default=0.0, ge=-1.0, le=1.0)


class TextSimilaritySearchPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    query_text: str = Field(min_length=1, max_length=500)
    embedder_id: str = "visionops-spatial-v1"
    top_k: int = Field(default=24, ge=1, le=200)
    min_score: float = Field(default=0.0, ge=-1.0, le=1.0)


class PatchSimilaritySearchPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    root_alias: str = "output"
    relative_path: str = Field(min_length=1, max_length=1024)
    box_xyxy: list[float] = Field(min_length=4, max_length=4)
    embedder_id: str = "visionops-spatial-v1"
    top_k: int = Field(default=12, ge=1, le=100)
    min_score: float = Field(default=0.0, ge=-1.0, le=1.0)
    search_scope: Literal["patches_and_images", "patches_only", "images_only"] = "patches_and_images"


class LassoActionPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    relative_paths: list[str] = Field(min_length=1, max_length=100000)
    action: Literal["tag_outliers", "cut_vcs_branch", "export_json"] = "tag_outliers"
    tag_name: str = Field(default="lasso_selection", min_length=1, max_length=80)
    branch_name: str = Field(default="", max_length=120)
    output_relative_dir: str = Field(default="lasso_exports", min_length=1, max_length=512)


class DuplicateClustersPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    embedder_id: str = "visionops-spatial-v1"
    near_threshold: float = Field(default=0.96, ge=0.5, le=1.0)
    max_near_scan: int = Field(default=5000, ge=10, le=50000)


class CrossSplitLeakagePayload(BaseModel):
    snapshot_id: str
    embedder_id: str = "visionops-spatial-v1"
    near_threshold: float = Field(default=0.96, ge=0.5, le=1.0)
    top_pairs_limit: int = Field(default=50, ge=1, le=500)


class ExemplarSpec(BaseModel):
    root_alias: str = "output"
    relative_path: str
    label: str = Field(default="target_object", min_length=1, max_length=80)
    box_xyxy: list[float] | None = None


class OneShotRunPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    target_root_alias: str = "output"
    target_relative_paths: list[str] | None = None
    target_parent_dir: str = ""
    max_targets: int = Field(default=100, ge=1, le=2000)
    positive_exemplars: list[ExemplarSpec] = Field(min_length=1, max_length=5)
    negative_exemplars: list[ExemplarSpec] = Field(default_factory=list, max_length=10)
    output_relative_dir: str = Field(default="oneshot_verified_export", min_length=1, max_length=512)
    proposer_threshold: float = Field(default=0.35, ge=0.1, le=0.95)
    nms_iou: float = Field(default=0.45, ge=0.1, le=0.95)
    max_candidates: int = Field(default=20, ge=1, le=100)
    judge_provider: Literal["local_visual_judge", "ollama", "openai_compat", "gemini"] = "local_visual_judge"
    judge_model: str = "qwen2.5vl:7b"
    judge_endpoint: str = ""
    judge_api_key: str = ""
    min_positive_sim: float = Field(default=0.72, ge=0.1, le=0.99)
    negative_margin: float = Field(default=0.03, ge=0.0, le=0.5)
    export_rfdetr: bool = True


class ReviewedDetectionSpec(BaseModel):
    label: str = Field(min_length=1, max_length=80)
    box_xyxy: list[float] = Field(min_length=4, max_length=4)
    score: float = 1.0


class ReviewedImageSpec(BaseModel):
    root_alias: str = "output"
    relative_path: str
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    detections: list[ReviewedDetectionSpec] = Field(default_factory=list)


class OneShotExportReviewedPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    output_relative_dir: str = Field(default="oneshot_reviewed_export", min_length=1, max_length=512)
    items: list[ReviewedImageSpec] = Field(min_length=1, max_length=5000)
    train_ratio: float = Field(default=0.75, gt=0.0, lt=1.0)
    valid_ratio: float = Field(default=0.15, ge=0.0, lt=1.0)
    test_ratio: float = Field(default=0.10, ge=0.0, lt=1.0)
    seed: int = 42


def create_v3_intel_router(
    cfg: Settings,
    store: JobStore,
    catalog: MediaCatalog,
    similarity: SimilarityEngine,
) -> APIRouter:
    router = APIRouter()

    # ==================================================================
    # Area 5: FiftyOne-Grade Embedding Similarity & Cross-Split Leakage
    # ==================================================================
    @router.get("/api/v1/v3/similarity/backends")
    def list_similarity_backends() -> dict:
        return {"embedders": get_embedder_registry(cfg.models_dir)}

    @router.post("/api/v1/v3/similarity/index")
    def index_similarity_embeddings(
        req: SimilarityIndexPayload,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> dict:
        if req.background:
            job, created = store.create_job(
                "similarity.index",
                req.model_dump(),
                idempotency_key=idempotency_key,
                project_id=req.project_id,
            )
            return {"mode": "background", "created": created, "job": job}

        try:
            res = similarity.index_catalog_embeddings(
                project_id=req.project_id,
                root_alias=req.root_alias,
                parent_dir=req.parent_dir,
                q=req.q,
                embedder_id=req.embedder_id,
                chunk_size=req.chunk_size,
                force_recompute=req.force_recompute,
            )
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"mode": "sync", "index": res}

    @router.post("/api/v1/v3/similarity/search")
    def search_similar_assets(req: SimilaritySearchPayload) -> dict:
        try:
            return similarity.search_similar(
                project_id=req.project_id,
                query_root_alias=req.query_root_alias,
                query_relative_path=req.query_relative_path,
                embedder_id=req.embedder_id,
                top_k=req.top_k,
                min_score=req.min_score,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, PathSafetyError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/v3/similarity/duplicates")
    def cluster_duplicate_assets(req: DuplicateClustersPayload) -> dict:
        try:
            return similarity.find_duplicate_clusters(
                project_id=req.project_id,
                embedder_id=req.embedder_id,
                near_threshold=req.near_threshold,
                max_near_scan=req.max_near_scan,
            )
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/v3/similarity/leakage")
    def audit_cross_split_leakage(req: CrossSplitLeakagePayload) -> dict:
        try:
            return similarity.compute_cross_split_leakage(
                snapshot_id=req.snapshot_id,
                embedder_id=req.embedder_id,
                near_threshold=req.near_threshold,
                top_pairs_limit=req.top_pairs_limit,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/api/v1/v3/similarity/scatter")
    def get_similarity_scatter(
        project_id: str = Query(default=DEFAULT_PROJECT_ID),
        embedder_id: str = Query(default="visionops-spatial-v1"),
        method: Literal["pca", "umap", "tsne"] = Query(default="pca"),
        color_by: Literal["folder", "split", "class", "uniqueness", "hardness"] = Query(default="folder"),
        limit: int = Query(default=20000, ge=2, le=200000),
        force_recompute: bool = Query(default=False),
    ) -> dict:
        return similarity.compute_2d_scatter(
            project_id=project_id,
            embedder_id=embedder_id,
            method=method,
            color_by=color_by,
            limit=limit,
            force_recompute=force_recompute,
        )

    @router.get("/api/v1/v3/similarity/index-status")
    def get_vector_index_status(
        project_id: str = Query(default=DEFAULT_PROJECT_ID),
        embedder_id: str = Query(default="visionops-spatial-v1"),
    ) -> dict:
        return similarity.get_vector_index_status(project_id=project_id, embedder_id=embedder_id)

    @router.post("/api/v1/v3/similarity/text-search")
    def search_assets_by_text(req: TextSimilaritySearchPayload) -> dict:
        try:
            return similarity.search_by_text(
                project_id=req.project_id,
                query_text=req.query_text,
                embedder_id=req.embedder_id,
                top_k=req.top_k,
                min_score=req.min_score,
            )
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/v3/similarity/patch-search")
    def search_assets_by_patch(req: PatchSimilaritySearchPayload) -> dict:
        try:
            return similarity.search_by_patch(
                project_id=req.project_id,
                root_alias=req.root_alias,
                relative_path=req.relative_path,
                box_xyxy=req.box_xyxy,
                embedder_id=req.embedder_id,
                top_k=req.top_k,
                min_score=req.min_score,
                search_scope=req.search_scope,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, PathSafetyError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/v3/similarity/lasso-action")
    def run_lasso_action(req: LassoActionPayload) -> dict:
        try:
            return similarity.execute_lasso_action(
                project_id=req.project_id,
                relative_paths=req.relative_paths,
                action=req.action,
                tag_name=req.tag_name,
                branch_name=req.branch_name,
                output_relative_dir=req.output_relative_dir,
            )
        except (ValueError, PathSafetyError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ==================================================================
    # Area 8: One-/Few-Shot Proposer + BYOM VLM Judge + RF-DETR Export
    # ==================================================================
    @router.get("/api/v1/v3/autolabel/oneshot/capabilities")
    def oneshot_capabilities() -> dict:
        return get_oneshot_capabilities(cfg.models_dir)

    @router.post("/api/v1/v3/autolabel/oneshot/run", status_code=201)
    def run_oneshot_pipeline(req: OneShotRunPayload) -> dict:
        try:
            roots = catalog.get_root_manager(req.project_id)
            out_dir = roots.resolve("output", req.output_relative_dir, require_writable=True)
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        # Load positive & negative reference exemplars
        pos_crops = []
        for ex in req.positive_exemplars:
            try:
                p = roots.resolve(ex.root_alias, ex.relative_path, require_writable=False)
            except PathSafetyError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            if not p.exists() or not p.is_file():
                raise HTTPException(status_code=404, detail=f"Positive exemplar image not found: {ex.relative_path}")
            pos_crops.append(load_exemplar_crop(p, label=ex.label, box_xyxy=ex.box_xyxy, is_negative=False))

        neg_crops = []
        for ex in req.negative_exemplars:
            try:
                p = roots.resolve(ex.root_alias, ex.relative_path, require_writable=False)
            except PathSafetyError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            if not p.exists() or not p.is_file():
                raise HTTPException(status_code=404, detail=f"Negative exemplar image not found: {ex.relative_path}")
            neg_crops.append(load_exemplar_crop(p, label=ex.label, box_xyxy=ex.box_xyxy, is_negative=True))

        # Resolve target images either from explicit paths OR from indexed catalog folder
        target_pairs: list[tuple[Path, str]] = []
        if req.target_relative_paths:
            for rel in req.target_relative_paths[: req.max_targets]:
                try:
                    p = roots.resolve(req.target_root_alias, rel, require_writable=False)
                except PathSafetyError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
                if p.exists() and p.is_file():
                    target_pairs.append((p, rel.replace("\\", "/")))
        else:
            flt = AssetQueryFilter(
                project_id=req.project_id,
                root_alias=req.target_root_alias,
                media_type="image",
                parent_dir=req.target_parent_dir,
            )
            page = catalog.query_assets_keyset(flt, limit=min(req.max_targets, 500), include_total=False)
            for item in page["items"]:
                rel = str(item["relative_path"])
                p = roots.resolve(req.target_root_alias, rel, require_writable=False)
                if p.exists() and p.is_file():
                    target_pairs.append((p, rel))

        if not target_pairs:
            raise HTTPException(
                status_code=422,
                detail="No target images found. Provide target_relative_paths or scan a target_parent_dir first.",
            )

        try:
            report = run_oneshot_vlm_pipeline(
                target_paths=target_pairs,
                positive_exemplars=pos_crops,
                negative_exemplars=neg_crops,
                output_dir=out_dir,
                proposer_threshold=req.proposer_threshold,
                nms_iou=req.nms_iou,
                max_candidates=req.max_candidates,
                judge_provider=req.judge_provider,
                judge_model=req.judge_model,
                judge_endpoint=req.judge_endpoint,
                judge_api_key=req.judge_api_key,
                min_positive_sim=req.min_positive_sim,
                negative_margin=req.negative_margin,
                export_rfdetr=req.export_rfdetr,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"One-shot VLM pipeline failed: {exc}") from exc

        # Attach browser-previewable relative paths for audit overlays
        out_rel_clean = req.output_relative_dir.strip("/")
        for item in report["items"]:
            item["audit_overlay_relative_path"] = f"{out_rel_clean}/audit_overlays/{item['audit_overlay_file']}"
            item["target_root_alias"] = req.target_root_alias
        return report

    @router.post("/api/v1/v3/autolabel/oneshot/export-reviewed", status_code=201)
    def export_reviewed_oneshot_dataset(req: OneShotExportReviewedPayload) -> dict:
        """Export human-reviewed detections from the Visual Label Reviewer to RF-DETR COCO + YOLO + Label Studio."""
        try:
            roots = catalog.get_root_manager(req.project_id)
            out_dir = roots.resolve("output", req.output_relative_dir, require_writable=True)
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        verified_tasks: list[dict] = []
        source_paths_by_url: dict[str, Path] = {}
        for item in req.items:
            try:
                src_path = roots.resolve(item.root_alias, item.relative_path, require_writable=False)
            except PathSafetyError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            if not src_path.exists() or not src_path.is_file():
                raise HTTPException(status_code=404, detail=f"Image not found: {item.relative_path}")
            rel_norm = item.relative_path.replace("\\", "/")
            source_paths_by_url[rel_norm] = src_path
            verified_tasks.append(
                {
                    "image_url": rel_norm,
                    "original_width": item.width,
                    "original_height": item.height,
                    "detections": [
                        {
                            "label": d.label,
                            "score": float(d.score),
                            "box_xyxy": [float(v) for v in d.box_xyxy],
                            "human_reviewed": True,
                        }
                        for d in item.detections
                    ],
                }
            )

        export_info = export_rfdetr_student_dataset(
            verified_tasks=verified_tasks,
            source_paths_by_url=source_paths_by_url,
            output_dir=out_dir / "rfdetr_dataset",
            train_ratio=req.train_ratio,
            valid_ratio=req.valid_ratio,
            test_ratio=req.test_ratio,
            seed=req.seed,
        )
        return {
            "project_id": req.project_id,
            "reviewed_images": len(verified_tasks),
            "total_approved_boxes": export_info["total_verified_boxes"],
            "rfdetr_export": export_info,
        }

    return router
