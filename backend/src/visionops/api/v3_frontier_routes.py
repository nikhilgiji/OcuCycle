"""FastAPI V3.5 Frontier Lab Router — Content-Addressed Blobs, WebDataset Shards, Motion/SemDeDup Curation & Post-Training Audits."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from visionops.config import Settings
from visionops.storage.audit_log import SecurityAuditLog
from visionops.storage.auth import get_current_actor, get_current_user
from visionops.core.curation.frontier import extract_motion_gated_keyframes, sample_semdedup_coreset
from visionops.core.curation.mixtures import (
    compose_weighted_mixture,
    compute_slice_histograms,
    list_mixture_recipes,
)
from visionops.core.curation.pii_redaction import redact_images_pii_batch
from visionops.core.curation.sft_rlhf import (
    build_multimodal_sft_dataset,
    build_rlvr_grpo_and_bon_dataset,
    validate_sft_dataset,
)
from visionops.core.evaluation.frontier_eval import (
    audit_label_noise,
    audit_quantization_parity,
    evaluate_slice_regression,
    mine_temporal_flicker,
)
from visionops.core.evaluation.preference_arena import PreferenceArenaStore
from visionops.core.similarity.engine import SimilarityEngine
from visionops.storage.catalog import DEFAULT_PROJECT_ID, AssetQueryFilter, MediaCatalog
from visionops.storage.roots import PathSafetyError
from visionops.storage.sharding import ContentAddressedBlobStore, export_webdataset_shards
from visionops.storage.vcs import VisionVCSRepo
from visionops.storage.versioning import VersioningStore


class BlobIngestPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    root_alias: str = "output"
    parent_dir: str = ""
    algorithm: Literal["auto", "blake3", "blake2b", "sha256"] = "auto"
    max_files: int = Field(default=5000, ge=1, le=50000)


class BlobGcPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    dry_run: bool = True


class ShardExportPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    root_alias: str = "output"
    parent_dir: str = ""
    output_relative_dir: str = Field(default="webdataset_shards_v1", min_length=1, max_length=512)
    split_name: str = Field(default="train", min_length=1, max_length=32)
    shard_max_mb: float = Field(default=100.0, gt=0.1, le=4096.0)
    hash_algorithm: Literal["auto", "blake3", "blake2b", "sha256"] = "auto"
    deduplicate_exact: bool = True
    export_parquet: bool = True
    export_csv: bool = True
    export_sqlite: bool = True
    max_files: int = Field(default=5000, ge=1, le=50000)


class MotionKeyframesPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    video_relative_path: str
    output_relative_dir: str = Field(default="motion_keyframes", min_length=1, max_length=512)
    motion_threshold: float = Field(default=0.04, ge=0.001, le=0.5)
    blur_threshold: float = Field(default=15.0, ge=0.0, le=5000.0)
    min_frame_gap: int = Field(default=3, ge=1, le=300)
    max_keyframes: int = Field(default=200, ge=1, le=5000)
    image_format: Literal["jpg", "png", "webp"] = "jpg"


class SemDeDupCoresetPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    embedder_id: str = "visionops-spatial-v1"
    dedup_threshold: float = Field(default=0.96, ge=0.5, le=1.0)
    num_clusters: int = Field(default=8, ge=1, le=128)
    target_size: int = Field(default=100, ge=1, le=10000)
    seed: int = 42
    auto_index: bool = True
    save_manifest_dir: str | None = "semdedup_coreset"


class LabelNoisePayload(BaseModel):
    ground_truth: list[dict[str, Any]]
    reference_predictions: list[dict[str, Any]]
    iou_match: float = Field(default=0.50, gt=0.0, le=1.0)
    iou_loose: float = Field(default=0.25, gt=0.0, le=1.0)
    high_conf_threshold: float = Field(default=0.65, ge=0.0, le=1.0)


class SliceRegressionPayload(BaseModel):
    ground_truth: list[dict[str, Any]]
    model_a_predictions: list[dict[str, Any]]
    model_b_predictions: list[dict[str, Any]]
    model_a_name: str = "baseline_model_a"
    model_b_name: str = "candidate_model_b"
    iou_pos: float = Field(default=0.50, gt=0.0, le=1.0)
    max_f1_regression: float = Field(default=0.02, ge=0.0, le=1.0)


class TemporalFlickerPayload(BaseModel):
    frames: list[dict[str, Any]]
    iou_track: float = Field(default=0.45, gt=0.0, le=1.0)


class QuantizationParityPayload(BaseModel):
    fp32_predictions: list[dict[str, Any]]
    quantized_predictions: list[dict[str, Any]]
    ground_truth: list[dict[str, Any]] | None = None
    iou_match: float = Field(default=0.50, gt=0.0, le=1.0)
    max_iou_drift: float = Field(default=0.08, ge=0.0, le=1.0)
    max_score_mae: float = Field(default=0.10, ge=0.0, le=1.0)
    min_match_rate: float = Field(default=0.90, ge=0.0, le=1.0)


class PIIRedactPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    root_alias: str = "output"
    parent_dir: str = ""
    relative_paths: list[str] | None = None
    output_relative_dir: str = Field(default="pii_redacted", min_length=1, max_length=512)
    detect_faces: bool = True
    detect_plates: bool = True
    style: Literal["gaussian_blur", "pixelate", "solid_black"] = "gaussian_blur"
    padding_ratio: float = Field(default=0.08, ge=0.0, le=0.5)
    min_res_compliance: int = Field(default=128, ge=16, le=4096)
    manual_boxes_by_path: dict[str, list[list[int]]] | None = None
    max_files: int = Field(default=2000, ge=1, le=20000)


class MixtureSourceSpec(BaseModel):
    label: str = Field(min_length=1, max_length=80)
    weight: float = Field(gt=0.0)
    snapshot_id: str | None = None
    split_name: Literal["train", "val", "test", "all"] = "all"
    root_alias: str = "output"
    parent_dir: str = ""


class MixtureComposePayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    recipe_name: str = Field(min_length=1, max_length=120)
    sources: list[MixtureSourceSpec] = Field(min_length=1, max_length=20)
    target_total_samples: int = Field(default=100, ge=1, le=100000)
    output_relative_dir: str = Field(default="mixture_recipes", min_length=1, max_length=512)
    seed: int = 42
    allow_oversample: bool = False


class SliceHistogramPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    root_alias: str = "output"
    parent_dir: str = ""
    max_images: int = Field(default=500, ge=1, le=5000)
    annotations: list[dict[str, Any]] | None = None


class PreferenceVotePayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    image_root_alias: str = "output"
    image_relative_path: str
    prompt: str = Field(min_length=1, max_length=2000)
    model_a_name: str = Field(min_length=1, max_length=120)
    model_b_name: str = Field(min_length=1, max_length=120)
    model_a_output: Any
    model_b_output: Any
    winner: Literal["model_a", "model_b", "tie", "both_bad"]
    reason_tags: list[str] = Field(default_factory=list)
    notes: str = ""
    rater_id: str = "default_rater"
    displayed_left_model: str | None = None
    blind_mode: bool = False


class PreferenceExportDpoPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    output_relative_dir: str = Field(default="dpo_preferences_export", min_length=1, max_length=512)
    include_ties: bool = False
    export_format: Literal["visionops_dpo", "trl_dpo", "kto", "reward_model"] = "visionops_dpo"


class SftExportPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    vcs_ref: str | None = None
    samples: list[dict[str, Any]] | None = None
    output_relative_dir: str | None = "sft_dataset_export"
    sft_format: Literal["openai_messages", "sharegpt", "llava"] = "openai_messages"
    task_mode: Literal["grounding", "caption", "mixed"] = "grounding"
    coord_mode: Literal["norm_1000", "pixel"] = "norm_1000"
    include_reviewed_negatives: bool = True


class SftValidatePayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    records: list[dict[str, Any]]
    eval_records: list[dict[str, Any]] | None = None
    check_files_in_output: bool = False
    max_estimated_tokens: int = Field(default=4096, ge=64, le=131072)


class RlvrGrpoBuildPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    rollout_groups: list[dict[str, Any]] = Field(min_length=1, max_length=5000)
    output_relative_dir: str | None = "rlvr_grpo_export"
    iou_threshold: float = Field(default=0.50, gt=0.0, le=1.0)
    min_bon_reward: float = Field(default=0.70, ge=0.0, le=1.0)
    min_dpo_margin: float = Field(default=0.25, ge=0.0, le=1.0)


def create_v3_frontier_router(
    cfg: Settings,
    catalog: MediaCatalog,
    versioning: VersioningStore,  # noqa: ARG001
    similarity: SimilarityEngine,
    audit_log: SecurityAuditLog | None = None,
) -> APIRouter:
    router = APIRouter()

    def _project_artifacts_dir(project_id: str) -> Path:
        proj = catalog.get_project(project_id)
        if not proj:
            raise HTTPException(status_code=404, detail=f"Unknown project: {project_id!r}")
        d = (
            cfg.state_dir.resolve()
            if project_id == DEFAULT_PROJECT_ID
            else Path(proj["artifacts_root_path"]).resolve()
        )
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _blob_store_for(project_id: str) -> ContentAddressedBlobStore:
        return ContentAddressedBlobStore(_project_artifacts_dir(project_id) / "blob_store")

    # ------------------------------------------------------------------
    # F012 / F092: Content-Addressed Blob Store (BLAKE3/BLAKE2b/SHA256)
    # ------------------------------------------------------------------
    @router.post("/api/v1/v3/frontier/blobs/ingest", status_code=201)
    def frontier_blobs_ingest(req: BlobIngestPayload) -> dict:
        store = _blob_store_for(req.project_id)
        try:
            rm = catalog.get_root_manager(req.project_id)
            entries = rm.scan_images(req.root_alias, req.parent_dir, recursive=True, limit=req.max_files)
            pairs = [(rm.resolve(req.root_alias, e.relative_path, require_writable=False), e.relative_path) for e in entries]
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not pairs:
            raise HTTPException(status_code=422, detail=f"No images found under {req.root_alias}/{req.parent_dir}")
        return store.ingest_files(pairs, algorithm=req.algorithm)

    @router.get("/api/v1/v3/frontier/blobs/fsck")
    def frontier_blobs_fsck(project_id: str = Query(default=DEFAULT_PROJECT_ID)) -> dict:
        store = _blob_store_for(project_id)
        return store.fsck()

    @router.post("/api/v1/v3/frontier/blobs/gc")
    def frontier_blobs_gc(req: BlobGcPayload) -> dict:
        store = _blob_store_for(req.project_id)
        return store.gc(dry_run=req.dry_run)

    # ------------------------------------------------------------------
    # F050 / F052 / F053 / F080: WebDataset (.tar) + Parquet/CSV/SQLite
    # ------------------------------------------------------------------
    @router.post("/api/v1/v3/frontier/shards/export", status_code=201)
    def frontier_export_shards(req: ShardExportPayload) -> dict:
        try:
            rm = catalog.get_root_manager(req.project_id)
            out_dir = rm.resolve("output", req.output_relative_dir, require_writable=True)
            entries = rm.scan_images(req.root_alias, req.parent_dir, recursive=True, limit=req.max_files)
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not entries:
            raise HTTPException(status_code=422, detail=f"No images found under {req.root_alias}/{req.parent_dir} to pack into shards")

        items = [
            {
                "abs_path": str(rm.resolve(req.root_alias, e.relative_path, require_writable=False)),
                "relative_path": e.relative_path,
                "root_alias": req.root_alias,
                "split": req.split_name,
            }
            for e in entries
        ]
        return export_webdataset_shards(
            items=items,
            output_dir=out_dir,
            shard_max_mb=req.shard_max_mb,
            hash_algorithm=req.hash_algorithm,
            deduplicate_exact=req.deduplicate_exact,
            split_name=req.split_name,
            export_parquet=req.export_parquet,
            export_csv=req.export_csv,
            export_sqlite=req.export_sqlite,
        )

    # ------------------------------------------------------------------
    # F114: Motion-Gated & Sharpness Video Keyframe Sampler
    # ------------------------------------------------------------------
    @router.post("/api/v1/v3/frontier/curation/motion-keyframes", status_code=201)
    def frontier_motion_keyframes(req: MotionKeyframesPayload) -> dict:
        try:
            rm = catalog.get_root_manager(req.project_id)
            vid_path = rm.resolve("input", req.video_relative_path, require_writable=False)
            out_dir = rm.resolve("output", req.output_relative_dir, require_writable=True)
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not vid_path.exists() or not vid_path.is_file():
            raise HTTPException(status_code=404, detail=f"Video not found: {req.video_relative_path}")
        try:
            res = extract_motion_gated_keyframes(
                video_path=vid_path,
                output_dir=out_dir,
                motion_threshold=req.motion_threshold,
                blur_threshold=req.blur_threshold,
                min_frame_gap=req.min_frame_gap,
                max_keyframes=req.max_keyframes,
                image_format=req.image_format,
            )
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=422, detail=f"Motion-gated extraction failed: {exc}") from exc

        out_clean = req.output_relative_dir.strip("/")
        res["preview_relative_paths"] = [f"{out_clean}/{it['filename']}" for it in res["items"][:24]]
        return res

    # ------------------------------------------------------------------
    # F115: Cluster-Balanced SemDeDup Coreset Sampler
    # ------------------------------------------------------------------
    @router.post("/api/v1/v3/frontier/curation/semdedup-coreset", status_code=201)
    def frontier_semdedup_coreset(req: SemDeDupCoresetPayload) -> dict:
        if req.auto_index:
            catalog.scan_directory_streaming(
                project_id=req.project_id,
                root_alias="output",
                media_type="image",
                batch_size=cfg.catalog_scan_batch_size,
            )
            similarity.index_catalog_embeddings(
                project_id=req.project_id,
                root_alias="output",
                embedder_id=req.embedder_id,
            )

        rows = similarity.load_project_vectors(req.project_id, req.embedder_id)
        if not rows:
            raise HTTPException(status_code=422, detail="No indexed image embeddings found in this project.")

        assets = [
            {
                "asset_id": r["asset_id"],
                "root_alias": r["root_alias"],
                "relative_path": r["relative_path"],
                "sha256": r.get("sha256", ""),
            }
            for r in rows
        ]
        vecs = np.stack([r["vector"] for r in rows], axis=0).astype(np.float32)

        manifest_path: Path | None = None
        if req.save_manifest_dir:
            rm = catalog.get_root_manager(req.project_id)
            out_dir = rm.resolve("output", req.save_manifest_dir, require_writable=True)
            manifest_path = out_dir / "semdedup_coreset_manifest.json"

        return sample_semdedup_coreset(
            assets=assets,
            vectors=vecs,
            dedup_threshold=req.dedup_threshold,
            num_clusters=req.num_clusters,
            target_size=req.target_size,
            seed=req.seed,
            output_manifest_path=manifest_path,
        )

    # ------------------------------------------------------------------
    # F121 / F130 / F131 / F133: Post-Training Audits & Parity Gates
    # ------------------------------------------------------------------
    @router.post("/api/v1/v3/frontier/eval/label-noise")
    def frontier_label_noise(req: LabelNoisePayload) -> dict:
        return audit_label_noise(
            ground_truth=req.ground_truth,
            reference_predictions=req.reference_predictions,
            iou_match=req.iou_match,
            iou_loose=req.iou_loose,
            high_conf_threshold=req.high_conf_threshold,
        )

    @router.post("/api/v1/v3/frontier/eval/slice-regression")
    def frontier_slice_regression(req: SliceRegressionPayload) -> dict:
        return evaluate_slice_regression(
            ground_truth=req.ground_truth,
            model_a_predictions=req.model_a_predictions,
            model_b_predictions=req.model_b_predictions,
            model_a_name=req.model_a_name,
            model_b_name=req.model_b_name,
            iou_pos=req.iou_pos,
            max_f1_regression=req.max_f1_regression,
        )

    @router.post("/api/v1/v3/frontier/eval/temporal-flicker")
    def frontier_temporal_flicker(req: TemporalFlickerPayload) -> dict:
        return mine_temporal_flicker(frames=req.frames, iou_track=req.iou_track)

    @router.post("/api/v1/v3/frontier/eval/quantization-parity")
    def frontier_quantization_parity(req: QuantizationParityPayload) -> dict:
        return audit_quantization_parity(
            fp32_predictions=req.fp32_predictions,
            quantized_predictions=req.quantized_predictions,
            ground_truth=req.ground_truth,
            iou_match=req.iou_match,
            max_iou_drift=req.max_iou_drift,
            max_score_mae=req.max_score_mae,
            min_match_rate=req.min_match_rate,
        )

    # ------------------------------------------------------------------
    # F116: Deterministic PII Face/Plate Redaction & Compliance Filter
    # ------------------------------------------------------------------
    @router.post("/api/v1/v3/frontier/curation/pii-redact", status_code=201)
    def frontier_pii_redact(req: PIIRedactPayload) -> dict:
        try:
            rm = catalog.get_root_manager(req.project_id)
            out_dir = rm.resolve("output", req.output_relative_dir, require_writable=True)
            if req.relative_paths:
                pairs = [
                    (rm.resolve(req.root_alias, rel, require_writable=False), rel.replace("\\", "/"))
                    for rel in req.relative_paths[: req.max_files]
                ]
            else:
                entries = rm.scan_images(req.root_alias, req.parent_dir, recursive=True, limit=req.max_files)
                pairs = [
                    (rm.resolve(req.root_alias, e.relative_path, require_writable=False), e.relative_path)
                    for e in entries
                ]
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not pairs:
            raise HTTPException(status_code=422, detail=f"No images found under {req.root_alias}/{req.parent_dir}")
        res = redact_images_pii_batch(
            items=pairs,
            output_dir=out_dir,
            detect_faces=req.detect_faces,
            detect_plates=req.detect_plates,
            style=req.style,
            padding_ratio=req.padding_ratio,
            min_res_compliance=req.min_res_compliance,
            manual_boxes_by_path=req.manual_boxes_by_path,
            models_dir=cfg.models_dir,
        )
        out_clean = req.output_relative_dir.strip("/")
        res["preview_relative_paths"] = [f"{out_clean}/{it['output_filename']}" for it in res["items"][:24]]
        if audit_log is not None:
            audit_log.append(
                "privacy.pii_redact",
                actor=get_current_actor("local"),
                project_id=req.project_id,
                details={
                    "output_relative_dir": req.output_relative_dir,
                    "style": req.style,
                    "images_processed": res.get("images_processed", len(res.get("items") or [])),
                    "total_redactions": res.get("total_redactions", 0),
                    "audit_receipt_sha256": res.get("audit_receipt_sha256") or res.get("receipt_sha256") or "",
                },
            )
        return res

    # ------------------------------------------------------------------
    # F122: Weighted Multi-Dataset Mixture Recipes & Slice Histograms
    # ------------------------------------------------------------------
    @router.get("/api/v1/v3/frontier/mixtures")
    def frontier_list_mixtures(project_id: str = Query(default=DEFAULT_PROJECT_ID)) -> dict:
        reg = _project_artifacts_dir(project_id) / "mixture_recipes.json"
        items = list_mixture_recipes(reg)
        return {"project_id": project_id, "count": len(items), "items": items}

    @router.post("/api/v1/v3/frontier/mixtures/compose", status_code=201)
    def frontier_compose_mixture(req: MixtureComposePayload) -> dict:
        try:
            rm = catalog.get_root_manager(req.project_id)
            out_dir = rm.resolve("output", req.output_relative_dir, require_writable=True)
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        resolved_sources: list[dict[str, Any]] = []
        for src in req.sources:
            pool_items: list[dict[str, Any]] = []
            if src.snapshot_id:
                snap = versioning.get_snapshot(src.snapshot_id)
                if not snap:
                    raise HTTPException(status_code=404, detail=f"Snapshot not found: {src.snapshot_id!r}")
                target_splits = ["train", "val", "test"] if src.split_name == "all" else [src.split_name]
                for sp in target_splits:
                    sv = (snap.get("splits") or {}).get(sp)
                    if not sv:
                        continue
                    cursor = None
                    while True:
                        page = versioning.list_split_items_keyset(sv["id"], cursor=cursor, limit=500)
                        for it in page["items"]:
                            pool_items.append(
                                {"root_alias": it["root_alias"], "relative_path": it["relative_path"]}
                            )
                        if not page["has_more"] or not page["next_cursor"]:
                            break
                        cursor = page["next_cursor"]
            else:
                entries = rm.scan_images(src.root_alias, src.parent_dir, recursive=True, limit=50000)
                pool_items = [{"root_alias": src.root_alias, "relative_path": e.relative_path} for e in entries]

            resolved_sources.append(
                {
                    "label": src.label,
                    "weight": src.weight,
                    "snapshot_id": src.snapshot_id,
                    "items": pool_items,
                }
            )

        try:
            reg_file = _project_artifacts_dir(req.project_id) / "mixture_recipes.json"
            return compose_weighted_mixture(
                recipe_name=req.recipe_name,
                sources=resolved_sources,
                target_total_samples=req.target_total_samples,
                output_dir=out_dir,
                registry_file=reg_file,
                seed=req.seed,
                allow_oversample=req.allow_oversample,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.post("/api/v1/v3/frontier/curation/slice-histograms")
    def frontier_slice_histograms(req: SliceHistogramPayload) -> dict:
        pairs: list[tuple[Path, str]] = []
        try:
            rm = catalog.get_root_manager(req.project_id)
            entries = rm.scan_images(req.root_alias, req.parent_dir, recursive=True, limit=req.max_images)
            pairs = [
                (rm.resolve(req.root_alias, e.relative_path, require_writable=False), e.relative_path)
                for e in entries
            ]
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return compute_slice_histograms(image_paths=pairs, annotations=req.annotations)

    # ------------------------------------------------------------------
    # F132: Pairwise Model-A vs. Model-B DPO / RLHF-V Preference Arena
    # ------------------------------------------------------------------
    def _arena_store_for(project_id: str) -> PreferenceArenaStore:
        return PreferenceArenaStore(_project_artifacts_dir(project_id) / "preference_arena.jsonl")

    @router.get("/api/v1/v3/frontier/arena/preferences")
    def frontier_arena_list(project_id: str = Query(default=DEFAULT_PROJECT_ID)) -> dict:
        return _arena_store_for(project_id).list_preferences_with_leaderboard()

    @router.post("/api/v1/v3/frontier/arena/preferences", status_code=201)
    def frontier_arena_vote(req: PreferenceVotePayload) -> dict:
        arena = _arena_store_for(req.project_id)
        rater_id = req.rater_id
        if get_current_user() is not None and rater_id in ("", "local", "rater_1", "anonymous", "default", "default_rater"):
            rater_id = get_current_actor(rater_id)
        try:
            vote = arena.add_preference(
                project_id=req.project_id,
                image_root_alias=req.image_root_alias,
                image_relative_path=req.image_relative_path,
                prompt=req.prompt,
                model_a_name=req.model_a_name,
                model_b_name=req.model_b_name,
                model_a_output=req.model_a_output,
                model_b_output=req.model_b_output,
                winner=req.winner,
                reason_tags=req.reason_tags,
                notes=req.notes,
                rater_id=rater_id,
                displayed_left_model=req.displayed_left_model,
                blind_mode=req.blind_mode,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        summary = arena.list_preferences_with_leaderboard()
        return {"vote": vote, "summary": summary}

    @router.delete("/api/v1/v3/frontier/arena/preferences/{pref_id}")
    def frontier_arena_delete(pref_id: str, project_id: str = Query(default=DEFAULT_PROJECT_ID)) -> dict:
        deleted = _arena_store_for(project_id).delete_preference(pref_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Preference vote {pref_id!r} not found")
        return {"deleted": True, "id": pref_id}

    @router.get("/api/v1/v3/frontier/arena/audit")
    def frontier_arena_audit(project_id: str = Query(default=DEFAULT_PROJECT_ID)) -> dict:
        return _arena_store_for(project_id).audit_preference_quality()

    @router.post("/api/v1/v3/frontier/arena/export-dpo", status_code=201)
    def frontier_arena_export_dpo(req: PreferenceExportDpoPayload) -> dict:
        try:
            rm = catalog.get_root_manager(req.project_id)
            out_dir = rm.resolve("output", req.output_relative_dir, require_writable=True)
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        fname_map = {
            "visionops_dpo": "dpo_preferences.jsonl",
            "trl_dpo": "trl_chat_dpo.jsonl",
            "kto": "trl_kto_binary.jsonl",
            "reward_model": "reward_model_pairs.jsonl",
        }
        return _arena_store_for(req.project_id).export_dpo_jsonl(
            out_dir,
            include_ties=req.include_ties,
            filename=fname_map[req.export_format],
            export_format=req.export_format,
        )

    # ------------------------------------------------------------------
    # F123 & F135: Multimodal SFT Packager, Hygiene Gate & RLVR/GRPO Builder
    # ------------------------------------------------------------------
    @router.post("/api/v1/v3/frontier/sft/export")
    def frontier_sft_export(req: SftExportPayload) -> dict:
        try:
            rm = catalog.get_root_manager(req.project_id)
            out_dir = (
                rm.resolve("output", req.output_relative_dir, require_writable=True)
                if req.output_relative_dir
                else None
            )
            samples_in: list[dict[str, Any]] = []
            if req.samples is not None:
                samples_in = list(req.samples)
            elif req.vcs_ref:
                art = _project_artifacts_dir(req.project_id)
                vcs = VisionVCSRepo(art / "visionvcs", blob_store=ContentAddressedBlobStore(art / "blob_store"))
                if req.vcs_ref == "INDEX":
                    samples_map = dict(vcs._load_index().get("samples") or {})
                else:
                    cid = vcs.resolve_ref(req.vcs_ref)
                    samples_map, _ = vcs.get_commit_tree(cid)
                samples_in = [samples_map[k] for k in sorted(samples_map.keys())]
            else:
                raise ValueError("Provide either samples or vcs_ref (e.g. 'HEAD' or 'INDEX')")
            return build_multimodal_sft_dataset(
                samples=samples_in,
                output_dir=out_dir,
                sft_format=req.sft_format,
                task_mode=req.task_mode,
                coord_mode=req.coord_mode,
                include_reviewed_negatives=req.include_reviewed_negatives,
            )
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/v3/frontier/sft/validate")
    def frontier_sft_validate(req: SftValidatePayload) -> dict:
        base_dir: Path | None = None
        if req.check_files_in_output:
            rm = catalog.get_root_manager(req.project_id)
            base_dir = rm.resolve("output", "", require_writable=False)
        return validate_sft_dataset(
            records=req.records,
            eval_records=req.eval_records,
            base_dir=base_dir,
            max_estimated_tokens=req.max_estimated_tokens,
        )

    @router.post("/api/v1/v3/frontier/rlvr/grpo-build")
    def frontier_rlvr_grpo_build(req: RlvrGrpoBuildPayload) -> dict:
        try:
            rm = catalog.get_root_manager(req.project_id)
            out_dir = (
                rm.resolve("output", req.output_relative_dir, require_writable=True)
                if req.output_relative_dir
                else None
            )
            return build_rlvr_grpo_and_bon_dataset(
                rollout_groups=req.rollout_groups,
                output_dir=out_dir,
                iou_threshold=req.iou_threshold,
                min_bon_reward=req.min_bon_reward,
                min_dpo_margin=req.min_dpo_margin,
            )
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return router
