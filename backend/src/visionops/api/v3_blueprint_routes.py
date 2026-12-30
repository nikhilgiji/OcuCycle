"""OcuCycle Production CV Blueprint API Routes (Pure Inference-Only & Data Engine Operations).

Exposes all 12 production blueprint engines under `/api/v1/v3/blueprint/...` with strict
project RBAC isolation and SafeRootManager path containment:
  - Smart Splitting v2 (fixed val/test counts, entity/geo-fence/template grouping, iterative multi-label)
  - Long-Tail Sampling Weights (Cui Effective Number, Temperature, Inverse)
  - Persistent Named Golden Evaluation Slices & CI Gate
  - Classification Temperature Scaling (ECE / Brier / 15-bin Reliability)
  - Multi-Label Per-Class SLA Threshold Optimizer
  - Per-Class Detection Confidence & NMS IoU Tuner (class_aware / class_agnostic / nms_free)
  - SAHI Tiled Box Fusion (WBF / NMS)
  - Box & OBB-Aware Offline Augmentations (Mosaic, MixUp, Copy-Paste, Angle-Safe OBB Rotate)
  - Seamless Weighted-Blending Tile Stitcher & Morphological Mask Post-Processing
  - Panoptic Quality (PQ = SQ * RQ) Evaluator
  - Static INT8 Mixed-Precision ONNX PTQ (INT8 Backbone + FP32/FP16 Detection Head)
  - OCR Crop/Deskew, Deterministic Validation (VIN/IBAN/Luhn/Regex/Lexicon), CER/WER & Synth Crops
  - VLM Strict JSON-Schema & Deterministic Count-Offload Auditor + 64-128 PTQ Calibration Pack
  - 3D Camera-to-LiDAR Calibration Integrity Gate & 3D Kalman + Hungarian Tracker/Jitter Auditor
  - Shadow Mode & Disagreement Collector -> Maker-Checker Review Queue Feedback Loop
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from visionops.api.auth_helpers import ensure_project_object_access
from visionops.config import Settings
from visionops.core.collaboration.review_engine import MakerCheckerReviewStore
from visionops.core.conversion.onnx_export import quantize_onnx_static_mixed_precision
from visionops.core.curation.sft_rlhf import audit_vlm_json_and_counts, export_vlm_ptq_calibration_pack
from visionops.core.datasets.smart_split import (
    GoldenSliceStore,
    build_smart_split,
    compute_long_tail_sampling_weights,
)
from visionops.core.evaluation.calibration import (
    fit_temperature_scaling,
    optimize_detection_per_class_nms,
    optimize_multilabel_thresholds,
)
from visionops.core.evaluation.multitask import evaluate_panoptic
from visionops.core.evaluation.shadow_mode import evaluate_shadow_rollout
from visionops.core.image.sahi_wbf import merge_tiled_detections
from visionops.core.image.tiling_augment import (
    augment_copy_paste,
    augment_mixup,
    augment_mosaic_4,
    augment_obb_rotate,
    stitch_tiles_weighted,
)
from visionops.core.ocr.pipeline import (
    crop_and_deskew_roi,
    evaluate_ocr,
    generate_synthetic_ocr_crops,
    validate_ocr_text,
)
from visionops.core.segmentation.postprocess import postprocess_segmentation_mask
from visionops.core.spatial3d.calibration_tracker import (
    track_and_audit_3d_cuboids,
    verify_camera_lidar_calibration,
)
from visionops.storage.auth import TeamAuthStore, get_current_user
from visionops.storage.catalog import DEFAULT_PROJECT_ID, MediaCatalog
from visionops.storage.roots import PathSafetyError


class SmartSplitPayload(BaseModel):
    samples: list[dict[str, Any]]
    train_ratio: float = 0.98
    val_ratio: float = 0.01
    test_ratio: float = 0.01
    val_count: int | None = None
    test_count: int | None = None
    group_by: str = "source"
    geo_cell_km: float = 1.0
    stratify_multilabel: bool = True
    seed: int = 42
    output_relative_dir: str | None = None


class LongTailWeightsPayload(BaseModel):
    samples: list[dict[str, Any]]
    strategy: str = "effective_number"
    beta: float = 0.999
    temperature: float = 2.0
    multilabel_combine: str = "max"
    max_weight_clip: float = 50.0
    output_relative_path: str | None = None


class GoldenSliceUpsertPayload(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = ""
    sample_ids: list[str] = Field(default_factory=list)
    query_filter: str = ""
    tags: list[str] = Field(default_factory=list)
    min_f1: float = 0.80
    min_recall: float = 0.75
    min_precision: float = 0.75
    max_error_rate: float | None = None


class GoldenSliceEvalPayload(BaseModel):
    samples: list[dict[str, Any]]
    iou_threshold: float = 0.5
    slice_names: list[str] | None = None


class TemperatureScalingPayload(BaseModel):
    logits: list[list[float]]
    labels: list[Any]
    mode: str = "multiclass"
    n_bins: int = 15


class MultiLabelThresholdPayload(BaseModel):
    probs: list[list[float]]
    targets: list[list[int]]
    class_names: list[str] | None = None
    objective: str = "max_f1"
    beta: float = 1.0
    min_precision: float = 0.90
    min_recall: float = 0.90
    fp_cost: float = 1.0
    fn_cost: float = 5.0
    default_threshold: float = 0.5


class PerClassNmsPayload(BaseModel):
    samples: list[dict[str, Any]]
    nms_mode: str = "class_aware"
    eval_iou: float = 0.5
    baseline_conf: float = 0.25
    baseline_nms_iou: float = 0.5


class SahiMergePayload(BaseModel):
    detections: list[dict[str, Any]]
    merge_mode: str = "wbf"
    iou_thr: float = 0.55
    skip_box_thr: float = 0.05
    class_agnostic: bool = False


class MaskPostprocessPayload(BaseModel):
    mask: list[list[float]]
    threshold: float = 0.5
    min_area_px: int = 64
    fill_holes: bool = True
    open_kernel: int = 3
    close_kernel: int = 5
    smooth_sigma: float = 0.0
    simplify_epsilon: float = 1.5


class PanopticEvalPayload(BaseModel):
    samples: list[dict[str, Any]]
    thing_classes: list[str] | None = None
    stuff_classes: list[str] | None = None


class FeatherStitchPayload(BaseModel):
    tiles_relative_dir: str = Field(min_length=1)
    output_relative_path: str = "stitched/stitched_weighted.png"


class BoxAugmentPayload(BaseModel):
    mode: str = "obb_rotate"  # mosaic_4 | mixup | copy_paste | obb_rotate
    items: list[dict[str, Any]] = Field(default_factory=list)
    image_relative_path: str | None = None
    obb_boxes: list[dict[str, Any]] = Field(default_factory=list)
    angle_deg: float = 25.0
    expand: bool = True
    canvas_size: int = 640
    alpha: float = 0.5
    max_objects: int = 3
    seed: int = 42
    output_relative_path: str = "augmented/aug_out.jpg"


class StaticMixedPtqPayload(BaseModel):
    onnx_relative_path: str = Field(min_length=1)
    output_relative_path: str = "quantized/model_mixed_int8.onnx"
    calibration_method: str = "minmax"
    protect_head_nodes: bool = True
    head_hops: int = 1
    custom_exclude_nodes: list[str] | None = None


class OcrValidatePayload(BaseModel):
    text: str
    validator: str = "vin"
    pattern: str | None = None
    lexicon: list[str] | None = None
    max_edit_distance: int = 2
    auto_repair_confusables: bool = True


class OcrEvalPayload(BaseModel):
    samples: list[dict[str, Any]]
    case_sensitive: bool = True
    validator: str | None = None
    pattern: str | None = None
    lexicon: list[str] | None = None


class OcrDeskewPayload(BaseModel):
    image_relative_path: str = Field(min_length=1)
    root_alias: str = "output"
    bbox: list[float] | None = None
    quad: list[list[float]] | None = None
    output_relative_path: str = "ocr_crops/deskewed.png"
    auto_deskew: bool = True
    clahe: bool = True


class OcrSynthPayload(BaseModel):
    texts: list[str] = Field(min_length=1)
    output_relative_dir: str = "ocr_synthetic"
    width: int = 320
    height: int = 80
    seed: int = 42
    max_angle_deg: float = 8.0


class VlmAuditPayload(BaseModel):
    records: list[dict[str, Any]]
    json_schema: dict[str, Any] | None = None
    count_field: str | None = None
    class_counts_field: str | None = None


class VlmPtqPackPayload(BaseModel):
    samples: list[dict[str, Any]]
    target_size: int = Field(default=64, ge=1, le=512)
    seed: int = 42
    ptq_format: str = "awq_autoround"
    output_relative_dir: str = "vlm_ptq_calibration"


class SpatialCalibCheckPayload(BaseModel):
    K: list[list[float]]
    T_cam_lidar: list[list[float]]
    image_width: int = 1280
    image_height: int = 720
    points_xyz: list[list[float]] | None = None
    cuboids_3d: list[dict[str, Any]] | None = None
    boxes_2d: list[dict[str, Any]] | None = None
    ortho_tol: float = 1e-3
    min_fov_ratio: float = 0.05
    min_reproj_iou: float = 0.35


class Spatial3DTrackPayload(BaseModel):
    frames: list[dict[str, Any]]
    dt_seconds: float = 0.1
    max_match_distance_m: float = 3.5
    max_misses: int = 3
    max_physical_speed_mps: float = 45.0
    max_yaw_rate_deg_s: float = 180.0


class ShadowRolloutPayload(BaseModel):
    observations: list[dict[str, Any]]
    task: str = "detection"
    prod_model_name: str = "prod_model_a"
    shadow_model_name: str = "shadow_model_b"
    disagreement_threshold: float = 0.35
    max_disagreement_rate: float = 0.25
    confidence_drift_psi_limit: float = 0.20
    latency_overhead_limit_ms: float = 50.0
    iou_threshold: float = 0.5
    auto_enqueue_review: bool = False


def create_v3_blueprint_router(
    cfg: Settings,
    catalog: MediaCatalog,
    reviews: MakerCheckerReviewStore,
    *,
    auth_store: TeamAuthStore | None = None,
    get_project_id: Any = None,
) -> APIRouter:
    router = APIRouter(prefix="/api/v1/v3/blueprint", tags=["production-blueprint"])
    golden_store = GoldenSliceStore(cfg.state_dir)

    def _pid() -> str:
        if callable(get_project_id):
            val = str(get_project_id() or "").strip()
            if val:
                return val
        return DEFAULT_PROJECT_ID

    def _guard(role: str = "viewer") -> str:
        pid = _pid()
        ensure_project_object_access(auth_store, pid, role)
        return pid

    def _actor() -> str:
        u = get_current_user()
        return str(u.get("email") or u.get("username")) if u else "local"

    # ---- 1. Smart Splitting v2, Long-Tail Weights & Golden Slices ----
    @router.post("/smart-split")
    def api_smart_split(req: SmartSplitPayload) -> dict[str, Any]:
        pid = _guard("editor" if req.output_relative_dir else "viewer")
        out_dir: Path | None = None
        if req.output_relative_dir:
            try:
                out_dir = catalog.get_root_manager(pid).resolve("output", req.output_relative_dir, require_writable=True)
            except PathSafetyError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            return build_smart_split(
                req.samples,
                train_ratio=req.train_ratio,
                val_ratio=req.val_ratio,
                test_ratio=req.test_ratio,
                val_count=req.val_count,
                test_count=req.test_count,
                group_by=req.group_by,
                geo_cell_km=req.geo_cell_km,
                stratify_multilabel=req.stratify_multilabel,
                seed=req.seed,
                output_dir=out_dir,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.post("/long-tail-weights")
    def api_long_tail_weights(req: LongTailWeightsPayload) -> dict[str, Any]:
        pid = _guard("editor" if req.output_relative_path else "viewer")
        out_path: Path | None = None
        if req.output_relative_path:
            try:
                out_path = catalog.get_root_manager(pid).resolve("output", req.output_relative_path, require_writable=True)
            except PathSafetyError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            return compute_long_tail_sampling_weights(
                req.samples,
                strategy=req.strategy,
                beta=req.beta,
                temperature=req.temperature,
                multilabel_combine=req.multilabel_combine,
                max_weight_clip=req.max_weight_clip,
                output_path=out_path,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.get("/golden-slices")
    def api_list_golden_slices() -> dict[str, Any]:
        pid = _guard("viewer")
        items = golden_store.list_slices(pid)
        return {"project_id": pid, "count": len(items), "items": items}

    @router.post("/golden-slices", status_code=201)
    def api_upsert_golden_slice(req: GoldenSliceUpsertPayload) -> dict[str, Any]:
        pid = _guard("editor")
        try:
            rec = golden_store.upsert_slice(
                pid,
                name=req.name,
                description=req.description,
                sample_ids=req.sample_ids,
                query_filter=req.query_filter,
                tags=req.tags,
                min_f1=req.min_f1,
                min_recall=req.min_recall,
                min_precision=req.min_precision,
                max_error_rate=req.max_error_rate,
            )
            return {"slice": rec}
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.delete("/golden-slices/{name}")
    def api_delete_golden_slice(name: str) -> dict[str, Any]:
        pid = _guard("editor")
        ok = golden_store.delete_slice(pid, name)
        if not ok:
            raise HTTPException(status_code=404, detail=f"Golden slice {name!r} not found.")
        return {"deleted": True, "name": name}

    @router.post("/golden-slices/evaluate")
    def api_evaluate_golden_slices(req: GoldenSliceEvalPayload) -> dict[str, Any]:
        pid = _guard("viewer")
        return golden_store.evaluate_ci_gate(
            pid,
            samples=req.samples,
            iou_threshold=req.iou_threshold,
            slice_names=req.slice_names,
        )

    # ---- 2. Calibration, Multi-Label SLA Thresholds & Per-Class NMS ----
    @router.post("/calibration/temperature-scale")
    def api_temperature_scale(req: TemperatureScalingPayload) -> dict[str, Any]:
        _guard("viewer")
        try:
            return fit_temperature_scaling(req.logits, req.labels, mode=req.mode, n_bins=req.n_bins)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.post("/calibration/multilabel-thresholds")
    def api_multilabel_thresholds(req: MultiLabelThresholdPayload) -> dict[str, Any]:
        _guard("viewer")
        try:
            return optimize_multilabel_thresholds(
                req.probs,
                req.targets,
                class_names=req.class_names,
                objective=req.objective,
                beta=req.beta,
                min_precision=req.min_precision,
                min_recall=req.min_recall,
                fp_cost=req.fp_cost,
                fn_cost=req.fn_cost,
                default_threshold=req.default_threshold,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.post("/detection/per-class-nms")
    def api_per_class_nms(req: PerClassNmsPayload) -> dict[str, Any]:
        _guard("viewer")
        try:
            return optimize_detection_per_class_nms(
                req.samples,
                nms_mode=req.nms_mode,
                eval_iou=req.eval_iou,
                baseline_conf=req.baseline_conf,
                baseline_nms_iou=req.baseline_nms_iou,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    # ---- 3. SAHI+WBF, Box/OBB Aug, Feather Stitch, Mask Cleanup, Panoptic PQ & Static PTQ ----
    @router.post("/detection/sahi-merge")
    def api_sahi_merge(req: SahiMergePayload) -> dict[str, Any]:
        _guard("viewer")
        try:
            merged = merge_tiled_detections(
                req.detections,
                merge_mode=req.merge_mode,
                iou_thr=req.iou_thr,
                skip_box_thr=req.skip_box_thr,
                class_agnostic=req.class_agnostic,
            )
            return {
                "merge_mode": req.merge_mode,
                "input_count": len(req.detections),
                "fused_count": len(merged),
                "duplicates_merged": max(0, len(req.detections) - len(merged)),
                "detections": merged,
            }
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.post("/segmentation/postprocess-mask")
    def api_mask_postprocess(req: MaskPostprocessPayload) -> dict[str, Any]:
        _guard("viewer")
        try:
            res = postprocess_segmentation_mask(
                np.asarray(req.mask, dtype=np.float32),
                threshold=req.threshold,
                min_area_px=req.min_area_px,
                fill_holes=req.fill_holes,
                open_kernel=req.open_kernel,
                close_kernel=req.close_kernel,
                smooth_sigma=req.smooth_sigma,
                simplify_epsilon=req.simplify_epsilon,
            )
            res.pop("cleaned_mask", None)
            return res
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.post("/evaluation/panoptic")
    def api_panoptic_eval(req: PanopticEvalPayload) -> dict[str, Any]:
        _guard("viewer")
        try:
            return evaluate_panoptic(req.samples, thing_classes=req.thing_classes, stuff_classes=req.stuff_classes)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.post("/image/stitch-weighted")
    def api_stitch_weighted(req: FeatherStitchPayload) -> dict[str, Any]:
        pid = _guard("editor")
        rm = catalog.get_root_manager(pid)
        try:
            t_dir = rm.resolve("output", req.tiles_relative_dir, require_writable=False)
            out_p = rm.resolve("output", req.output_relative_path, require_writable=True)
            return stitch_tiles_weighted(t_dir, out_p)
        except (PathSafetyError, FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/image/box-augment")
    def api_box_augment(req: BoxAugmentPayload) -> dict[str, Any]:
        pid = _guard("editor")
        rm = catalog.get_root_manager(pid)
        try:
            out_p = rm.resolve("output", req.output_relative_path, require_writable=True)
            mode = req.mode.strip().lower()
            if mode == "obb_rotate":
                if not req.image_relative_path:
                    raise ValueError("image_relative_path is required for obb_rotate")
                img_p = rm.resolve("output", req.image_relative_path, require_writable=False)
                return augment_obb_rotate(img_p, req.obb_boxes, angle_deg=req.angle_deg, output_path=out_p, expand=req.expand)
            resolved_items = []
            for item in req.items:
                ip = rm.resolve("output", str(item["image_relative_path"]), require_writable=False)
                resolved_items.append({"image_path": ip, "boxes": item.get("boxes") or []})
            if mode == "mosaic_4":
                return augment_mosaic_4(resolved_items, out_p, canvas_size=req.canvas_size, seed=req.seed)
            if mode == "mixup":
                if len(resolved_items) < 2:
                    raise ValueError("mixup requires at least 2 items")
                return augment_mixup(resolved_items[0], resolved_items[1], out_p, alpha=req.alpha)
            if mode == "copy_paste":
                if len(resolved_items) < 2:
                    raise ValueError("copy_paste requires 2 items (background, donor)")
                return augment_copy_paste(resolved_items[0], resolved_items[1], out_p, max_objects=req.max_objects, seed=req.seed)
            raise ValueError(f"Unsupported augmentation mode: {req.mode!r}")
        except (PathSafetyError, FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/conversion/static-mixed-ptq")
    def api_static_mixed_ptq(req: StaticMixedPtqPayload) -> dict[str, Any]:
        pid = _guard("editor")
        rm = catalog.get_root_manager(pid)
        try:
            src_p = rm.resolve("output", req.onnx_relative_path, require_writable=False)
            dst_p = rm.resolve("output", req.output_relative_path, require_writable=True)
            if not src_p.exists():
                raise FileNotFoundError(f"ONNX model not found: {req.onnx_relative_path}")
            return quantize_onnx_static_mixed_precision(
                str(src_p),
                str(dst_p),
                calibration_method=req.calibration_method,
                protect_head_nodes=req.protect_head_nodes,
                head_hops=req.head_hops,
                custom_exclude_nodes=req.custom_exclude_nodes,
            )
        except (PathSafetyError, FileNotFoundError, ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ---- 4. OCR Detect-Deskew-Validate & CER/WER + VLM Audit/PTQ Pack ----
    @router.post("/ocr/validate")
    def api_ocr_validate(req: OcrValidatePayload) -> dict[str, Any]:
        _guard("viewer")
        try:
            return validate_ocr_text(
                req.text,
                validator=req.validator,
                pattern=req.pattern,
                lexicon=req.lexicon,
                max_edit_distance=req.max_edit_distance,
                auto_repair_confusables=req.auto_repair_confusables,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.post("/ocr/evaluate")
    def api_ocr_evaluate(req: OcrEvalPayload) -> dict[str, Any]:
        _guard("viewer")
        try:
            return evaluate_ocr(
                req.samples,
                case_sensitive=req.case_sensitive,
                validator=req.validator,
                pattern=req.pattern,
                lexicon=req.lexicon,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.post("/ocr/deskew")
    def api_ocr_deskew(req: OcrDeskewPayload) -> dict[str, Any]:
        pid = _guard("editor")
        rm = catalog.get_root_manager(pid)
        try:
            img_p = rm.resolve(req.root_alias, req.image_relative_path, require_writable=False)
            out_p = rm.resolve("output", req.output_relative_path, require_writable=True)
            return crop_and_deskew_roi(
                img_p,
                bbox=req.bbox,
                quad=req.quad,
                output_path=out_p,
                auto_deskew=req.auto_deskew,
                clahe=req.clahe,
            )
        except (PathSafetyError, FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/ocr/synthetic-crops")
    def api_ocr_synth(req: OcrSynthPayload) -> dict[str, Any]:
        pid = _guard("editor")
        rm = catalog.get_root_manager(pid)
        try:
            out_d = rm.resolve("output", req.output_relative_dir, require_writable=True)
            return generate_synthetic_ocr_crops(
                req.texts,
                out_d,
                width=req.width,
                height=req.height,
                seed=req.seed,
                max_angle_deg=req.max_angle_deg,
            )
        except (PathSafetyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/vlm/audit-json-counts")
    def api_vlm_audit(req: VlmAuditPayload) -> dict[str, Any]:
        _guard("viewer")
        try:
            return audit_vlm_json_and_counts(
                req.records,
                json_schema=req.json_schema,
                count_field=req.count_field,
                class_counts_field=req.class_counts_field,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.post("/vlm/export-ptq-calibration")
    def api_vlm_ptq_pack(req: VlmPtqPackPayload) -> dict[str, Any]:
        pid = _guard("editor")
        rm = catalog.get_root_manager(pid)
        try:
            out_d = rm.resolve("output", req.output_relative_dir, require_writable=True)
            return export_vlm_ptq_calibration_pack(
                req.samples,
                out_d,
                target_size=req.target_size,
                seed=req.seed,
                ptq_format=req.ptq_format,
            )
        except (PathSafetyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ---- 5. 3D Calibration Gate, 3D Kalman+Hungarian Tracker & Shadow Mode Loop ----
    @router.post("/spatial3d/verify-calibration")
    def api_verify_3d_calib(req: SpatialCalibCheckPayload) -> dict[str, Any]:
        _guard("viewer")
        return verify_camera_lidar_calibration(
            req.K,
            req.T_cam_lidar,
            image_width=req.image_width,
            image_height=req.image_height,
            points_xyz=req.points_xyz,
            cuboids_3d=req.cuboids_3d,
            boxes_2d=req.boxes_2d,
            ortho_tol=req.ortho_tol,
            min_fov_ratio=req.min_fov_ratio,
            min_reproj_iou=req.min_reproj_iou,
        )

    @router.post("/spatial3d/track-audit")
    def api_track_3d_audit(req: Spatial3DTrackPayload) -> dict[str, Any]:
        _guard("viewer")
        try:
            return track_and_audit_3d_cuboids(
                req.frames,
                dt_seconds=req.dt_seconds,
                max_match_distance_m=req.max_match_distance_m,
                max_misses=req.max_misses,
                max_physical_speed_mps=req.max_physical_speed_mps,
                max_yaw_rate_deg_s=req.max_yaw_rate_deg_s,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.post("/shadow/evaluate")
    def api_shadow_evaluate(req: ShadowRolloutPayload) -> dict[str, Any]:
        pid = _guard("editor" if req.auto_enqueue_review else "viewer")
        try:
            return evaluate_shadow_rollout(
                req.observations,
                task=req.task,
                prod_model_name=req.prod_model_name,
                shadow_model_name=req.shadow_model_name,
                disagreement_threshold=req.disagreement_threshold,
                max_disagreement_rate=req.max_disagreement_rate,
                confidence_drift_psi_limit=req.confidence_drift_psi_limit,
                latency_overhead_limit_ms=req.latency_overhead_limit_ms,
                iou_threshold=req.iou_threshold,
                auto_enqueue_review=req.auto_enqueue_review,
                review_engine=reviews if req.auto_enqueue_review else None,
                project_id=pid,
                actor=_actor(),
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return router
