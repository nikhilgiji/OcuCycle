"""OcuCycle Production CV Blueprint API Routes (Pure Inference-Only & Data Engine Operations).

Exposes all 12 production blueprint engines under `/api/v1/v3/blueprint/...` with strict
project RBAC isolation, SafeRootManager path containment, linear-time regex validation (N01),
pre-allocation dimension/pixel/batch budgets (N02), concurrency bounds, and cross-process
project storage quota reservations:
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
  - OCR Crop/Deskew, Deterministic Validation (VIN/IBAN/Luhn/Linear-Time Regex/Lexicon), CER/WER & Synth Crops
  - VLM Strict JSON-Schema & Deterministic Count-Offload Auditor + 64-128 PTQ Calibration Pack
  - 3D Camera-to-LiDAR Calibration Integrity Gate & 3D Kalman + Hungarian Tracker/Jitter Auditor
  - Shadow Mode & Disagreement Collector -> Maker-Checker Review Queue Feedback Loop
"""

from __future__ import annotations

import contextlib
import math
import threading
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, model_validator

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
    MAX_AUGMENT_BOXES,
    MAX_COPY_PASTE_OBJECTS,
    MAX_MOSAIC_CANVAS,
    MIN_MOSAIC_CANVAS,
    augment_copy_paste,
    augment_mixup,
    augment_mosaic_4,
    augment_obb_rotate,
    stitch_tiles_weighted,
)
from visionops.core.ocr.pipeline import (
    MAX_OCR_EDIT_DISTANCE,
    MAX_OCR_LEXICON_ITEM_LEN,
    MAX_OCR_LEXICON_SIZE,
    MAX_OCR_TEXT_LEN,
    MAX_SYNTH_ANGLE_DEG,
    MAX_SYNTH_BATCH_COUNT,
    MAX_SYNTH_BATCH_PIXELS,
    MAX_SYNTH_DIM,
    MAX_SYNTH_SINGLE_PIXELS,
    MAX_SYNTH_TEXT_LEN,
    MIN_SYNTH_DIM,
    crop_and_deskew_roi,
    evaluate_ocr,
    generate_synthetic_ocr_crops,
    validate_ocr_text,
)
from visionops.core.ocr.safe_regex import MAX_REGEX_PATTERN_LEN, SafeRegexError
from visionops.core.segmentation.postprocess import (
    MAX_MORPH_KERNEL,
    MAX_SIMPLIFY_EPSILON,
    MAX_SMOOTH_SIGMA,
    postprocess_segmentation_mask,
)
from visionops.core.spatial3d.calibration_tracker import (
    track_and_audit_3d_cuboids,
    verify_camera_lidar_calibration,
)
from visionops.storage.auth import TeamAuthStore, get_current_user
from visionops.storage.catalog import DEFAULT_PROJECT_ID, MediaCatalog
from visionops.storage.quota import ProjectStorageQuotaLedger, StorageQuotaExceededError
from visionops.storage.roots import PathSafetyError

MAX_API_OCR_EVAL_SAMPLES = 2000
MAX_API_MASK_DIM = 4096
MAX_API_MASK_PIXELS = 4_194_304


class SmartSplitPayload(BaseModel):
    samples: list[dict[str, Any]] = Field(min_length=1, max_length=50_000)
    train_ratio: float = Field(default=0.98, ge=0.0, le=1.0)
    val_ratio: float = Field(default=0.01, ge=0.0, le=1.0)
    test_ratio: float = Field(default=0.01, ge=0.0, le=1.0)
    val_count: int | None = Field(default=None, ge=0, le=50_000)
    test_count: int | None = Field(default=None, ge=0, le=50_000)
    group_by: str = Field(default="source", min_length=1, max_length=128)
    geo_cell_km: float = Field(default=1.0, ge=0.05, le=10_000.0)
    stratify_multilabel: bool = True
    seed: int = 42
    output_relative_dir: str | None = Field(default=None, max_length=512)


class LongTailWeightsPayload(BaseModel):
    samples: list[dict[str, Any]] = Field(min_length=1, max_length=50_000)
    strategy: Literal["effective_number", "temperature", "inverse_freq", "sqrt_inverse"] = "effective_number"
    beta: float = Field(default=0.999, ge=0.5, le=0.999999)
    temperature: float = Field(default=2.0, ge=0.1, le=100.0)
    multilabel_combine: Literal["max", "mean", "sum"] = "max"
    max_weight_clip: float = Field(default=50.0, ge=0.0, le=10_000.0)
    output_relative_path: str | None = Field(default=None, max_length=512)


class GoldenSliceUpsertPayload(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=2000)
    sample_ids: list[str] = Field(default_factory=list, max_length=50_000)
    query_filter: str = Field(default="", max_length=2000)
    tags: list[str] = Field(default_factory=list, max_length=100)
    min_f1: float = Field(default=0.80, ge=0.0, le=1.0)
    min_recall: float = Field(default=0.75, ge=0.0, le=1.0)
    min_precision: float = Field(default=0.75, ge=0.0, le=1.0)
    max_error_rate: float | None = Field(default=None, ge=0.0, le=1.0)


class GoldenSliceEvalPayload(BaseModel):
    samples: list[dict[str, Any]] = Field(min_length=1, max_length=50_000)
    iou_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    slice_names: list[str] | None = Field(default=None, max_length=200)


class TemperatureScalingPayload(BaseModel):
    logits: list[list[float]] = Field(min_length=1, max_length=50_000)
    labels: list[Any] = Field(min_length=1, max_length=50_000)
    mode: Literal["multiclass", "multilabel"] = "multiclass"
    n_bins: int = Field(default=15, ge=2, le=100)

    @model_validator(mode="after")
    def _validate_matrix_budget(self) -> TemperatureScalingPayload:
        cols = len(self.logits[0]) if self.logits else 0
        if cols == 0 or cols > 2000:
            raise ValueError("logits must have between 1 and 2,000 classes per row.")
        if (len(self.logits) * cols) > 2_000_000:
            raise ValueError("logits matrix exceeds API budget (2,000,000 elements).")
        return self


class MultiLabelThresholdPayload(BaseModel):
    probs: list[list[float]] = Field(min_length=1, max_length=50_000)
    targets: list[list[int]] = Field(min_length=1, max_length=50_000)
    class_names: list[str] | None = Field(default=None, max_length=2000)
    objective: Literal[
        "max_f1",
        "max_fbeta",
        "max_recall_at_precision",
        "max_precision_at_recall",
        "min_expected_cost",
    ] = "max_f1"
    beta: float = Field(default=1.0, gt=0.0, le=100.0)
    min_precision: float = Field(default=0.90, ge=0.0, le=1.0)
    min_recall: float = Field(default=0.90, ge=0.0, le=1.0)
    fp_cost: float = Field(default=1.0, ge=0.0, le=1_000_000.0)
    fn_cost: float = Field(default=5.0, ge=0.0, le=1_000_000.0)
    default_threshold: float = Field(default=0.5, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_matrix_budget(self) -> MultiLabelThresholdPayload:
        cols = len(self.probs[0]) if self.probs else 0
        if cols == 0 or cols > 2000:
            raise ValueError("probs must have between 1 and 2,000 classes per row.")
        if (len(self.probs) * cols) > 2_000_000:
            raise ValueError("probs matrix exceeds API budget (2,000,000 elements).")
        return self


class PerClassNmsPayload(BaseModel):
    samples: list[dict[str, Any]] = Field(min_length=1, max_length=2000)
    nms_mode: Literal["class_aware", "class_agnostic", "nms_free"] = "class_aware"
    eval_iou: float = Field(default=0.5, ge=0.0, le=1.0)
    baseline_conf: float = Field(default=0.25, ge=0.0, le=1.0)
    baseline_nms_iou: float = Field(default=0.5, ge=0.0, le=1.0)


class SahiMergePayload(BaseModel):
    detections: list[dict[str, Any]] = Field(max_length=20_000)
    merge_mode: Literal["wbf", "nms"] = "wbf"
    iou_thr: float = Field(default=0.55, ge=0.0, le=1.0)
    skip_box_thr: float = Field(default=0.05, ge=0.0, le=1.0)
    class_agnostic: bool = False


class MaskPostprocessPayload(BaseModel):
    mask: list[list[float]] = Field(min_length=1, max_length=MAX_API_MASK_DIM)
    threshold: float = Field(default=0.5, ge=0.0, le=255.0)
    min_area_px: int = Field(default=64, ge=0, le=MAX_API_MASK_PIXELS)
    fill_holes: bool = True
    open_kernel: int = Field(default=3, ge=0, le=MAX_MORPH_KERNEL)
    close_kernel: int = Field(default=5, ge=0, le=MAX_MORPH_KERNEL)
    smooth_sigma: float = Field(default=0.0, ge=0.0, le=MAX_SMOOTH_SIGMA)
    simplify_epsilon: float = Field(default=1.5, ge=0.0, le=MAX_SIMPLIFY_EPSILON)

    @model_validator(mode="after")
    def _validate_mask_dims(self) -> MaskPostprocessPayload:
        rows = len(self.mask)
        cols = len(self.mask[0]) if rows else 0
        if cols == 0 or cols > MAX_API_MASK_DIM:
            raise ValueError(f"mask width must be within [1..{MAX_API_MASK_DIM}].")
        if any(len(r) != cols for r in self.mask):
            raise ValueError("mask must be a rectangular 2D array.")
        if (rows * cols) > MAX_API_MASK_PIXELS:
            raise ValueError(f"mask pixel count ({rows * cols:,}) exceeds API budget ({MAX_API_MASK_PIXELS:,}).")
        return self


class PanopticEvalPayload(BaseModel):
    samples: list[dict[str, Any]] = Field(min_length=1, max_length=500)
    thing_classes: list[str] | None = Field(default=None, max_length=500)
    stuff_classes: list[str] | None = Field(default=None, max_length=500)


class FeatherStitchPayload(BaseModel):
    tiles_relative_dir: str = Field(min_length=1, max_length=512)
    output_relative_path: str = Field(default="stitched/stitched_weighted.png", min_length=1, max_length=512)


class BoxAugmentPayload(BaseModel):
    mode: Literal["mosaic_4", "mixup", "copy_paste", "obb_rotate"] = "obb_rotate"
    items: list[dict[str, Any]] = Field(default_factory=list, max_length=16)
    image_relative_path: str | None = Field(default=None, max_length=512)
    obb_boxes: list[dict[str, Any]] = Field(default_factory=list, max_length=MAX_AUGMENT_BOXES)
    angle_deg: float = Field(default=25.0, ge=-360.0, le=360.0)
    expand: bool = True
    canvas_size: int = Field(default=640, ge=MIN_MOSAIC_CANVAS, le=MAX_MOSAIC_CANVAS)
    alpha: float = Field(default=0.5, ge=0.05, le=0.95)
    max_objects: int = Field(default=3, ge=1, le=MAX_COPY_PASTE_OBJECTS)
    seed: int = 42
    output_relative_path: str = Field(default="augmented/aug_out.jpg", min_length=1, max_length=512)


class StaticMixedPtqPayload(BaseModel):
    onnx_relative_path: str = Field(min_length=1, max_length=512)
    output_relative_path: str = Field(default="quantized/model_mixed_int8.onnx", min_length=1, max_length=512)
    calibration_method: Literal["minmax", "entropy", "percentile"] = "minmax"
    protect_head_nodes: bool = True
    head_hops: int = Field(default=1, ge=0, le=8)
    custom_exclude_nodes: list[str] | None = Field(default=None, max_length=500)


class OcrValidatePayload(BaseModel):
    text: str = Field(max_length=MAX_OCR_TEXT_LEN)
    validator: Literal["vin", "iban", "luhn", "regex", "lexicon"] = "vin"
    pattern: str | None = Field(default=None, max_length=MAX_REGEX_PATTERN_LEN)
    lexicon: list[str] | None = Field(default=None, max_length=MAX_OCR_LEXICON_SIZE)
    max_edit_distance: int = Field(default=2, ge=0, le=MAX_OCR_EDIT_DISTANCE)
    auto_repair_confusables: bool = True

    @model_validator(mode="after")
    def _validate_lexicon_items(self) -> OcrValidatePayload:
        if self.lexicon:
            for item in self.lexicon:
                if len(str(item)) > MAX_OCR_LEXICON_ITEM_LEN:
                    raise ValueError(f"Each lexicon item must be <= {MAX_OCR_LEXICON_ITEM_LEN} characters.")
        return self


class OcrEvalPayload(BaseModel):
    samples: list[dict[str, Any]] = Field(min_length=1, max_length=MAX_API_OCR_EVAL_SAMPLES)
    case_sensitive: bool = True
    validator: Literal["vin", "iban", "luhn", "regex", "lexicon"] | None = None
    pattern: str | None = Field(default=None, max_length=MAX_REGEX_PATTERN_LEN)
    lexicon: list[str] | None = Field(default=None, max_length=MAX_OCR_LEXICON_SIZE)

    @model_validator(mode="after")
    def _validate_lexicon_items(self) -> OcrEvalPayload:
        if self.lexicon:
            for item in self.lexicon:
                if len(str(item)) > MAX_OCR_LEXICON_ITEM_LEN:
                    raise ValueError(f"Each lexicon item must be <= {MAX_OCR_LEXICON_ITEM_LEN} characters.")
        return self


class OcrDeskewPayload(BaseModel):
    image_relative_path: str = Field(min_length=1, max_length=512)
    root_alias: Literal["input", "output"] = "output"
    bbox: list[float] | None = Field(default=None, min_length=4, max_length=4)
    quad: list[list[float]] | None = Field(default=None, min_length=4, max_length=4)
    output_relative_path: str = Field(default="ocr_crops/deskewed.png", min_length=1, max_length=512)
    auto_deskew: bool = True
    clahe: bool = True


class OcrSynthPayload(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=MAX_SYNTH_BATCH_COUNT)
    output_relative_dir: str = Field(default="ocr_synthetic", min_length=1, max_length=512)
    width: int = Field(default=320, ge=MIN_SYNTH_DIM, le=MAX_SYNTH_DIM)
    height: int = Field(default=80, ge=MIN_SYNTH_DIM, le=MAX_SYNTH_DIM)
    seed: int = 42
    max_angle_deg: float = Field(default=8.0, ge=0.0, le=MAX_SYNTH_ANGLE_DEG)

    @model_validator(mode="after")
    def _validate_pixel_and_text_budgets(self) -> OcrSynthPayload:
        if not math.isfinite(self.max_angle_deg):
            raise ValueError("max_angle_deg must be a finite number.")
        single_px = self.width * self.height
        if single_px > MAX_SYNTH_SINGLE_PIXELS:
            raise ValueError(
                f"Single crop dimensions ({self.width}x{self.height} = {single_px:,} px) "
                f"exceed maximum ({MAX_SYNTH_SINGLE_PIXELS:,} px)."
            )
        batch_px = single_px * len(self.texts)
        if batch_px > MAX_SYNTH_BATCH_PIXELS:
            raise ValueError(
                f"Aggregate synthetic OCR pixel budget ({batch_px:,} px across {len(self.texts)} crops) "
                f"exceeds maximum ({MAX_SYNTH_BATCH_PIXELS:,} px)."
            )
        for idx, t in enumerate(self.texts):
            if len(str(t)) > MAX_SYNTH_TEXT_LEN:
                raise ValueError(f"texts[{idx}] exceeds maximum length ({MAX_SYNTH_TEXT_LEN} chars).")
        return self


class VlmAuditPayload(BaseModel):
    records: list[dict[str, Any]] = Field(min_length=1, max_length=5000)
    json_schema: dict[str, Any] | None = None
    count_field: str | None = Field(default=None, max_length=128)
    class_counts_field: str | None = Field(default=None, max_length=128)


class VlmPtqPackPayload(BaseModel):
    samples: list[dict[str, Any]] = Field(min_length=1, max_length=10_000)
    target_size: int = Field(default=64, ge=1, le=512)
    seed: int = 42
    ptq_format: str = Field(default="awq_autoround", min_length=1, max_length=64)
    output_relative_dir: str = Field(default="vlm_ptq_calibration", min_length=1, max_length=512)


class SpatialCalibCheckPayload(BaseModel):
    K: list[list[float]] = Field(min_length=3, max_length=3)
    T_cam_lidar: list[list[float]] = Field(min_length=4, max_length=4)
    image_width: int = Field(default=1280, ge=1, le=32768)
    image_height: int = Field(default=720, ge=1, le=32768)
    points_xyz: list[list[float]] | None = Field(default=None, max_length=100_000)
    cuboids_3d: list[dict[str, Any]] | None = Field(default=None, max_length=2000)
    boxes_2d: list[dict[str, Any]] | None = Field(default=None, max_length=2000)
    ortho_tol: float = Field(default=1e-3, ge=1e-9, le=1.0)
    min_fov_ratio: float = Field(default=0.05, ge=0.0, le=1.0)
    min_reproj_iou: float = Field(default=0.35, ge=0.0, le=1.0)


class Spatial3DTrackPayload(BaseModel):
    frames: list[dict[str, Any]] = Field(min_length=1, max_length=2000)
    dt_seconds: float = Field(default=0.1, ge=1e-4, le=60.0)
    max_match_distance_m: float = Field(default=3.5, ge=0.01, le=500.0)
    max_misses: int = Field(default=3, ge=0, le=50)
    max_physical_speed_mps: float = Field(default=45.0, ge=0.1, le=1000.0)
    max_yaw_rate_deg_s: float = Field(default=180.0, ge=1.0, le=3600.0)


class ShadowRolloutPayload(BaseModel):
    observations: list[dict[str, Any]] = Field(min_length=1, max_length=5000)
    task: Literal["detection", "classification", "ocr"] = "detection"
    prod_model_name: str = Field(default="prod_model_a", min_length=1, max_length=128)
    shadow_model_name: str = Field(default="shadow_model_b", min_length=1, max_length=128)
    disagreement_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    max_disagreement_rate: float = Field(default=0.25, ge=0.0, le=1.0)
    confidence_drift_psi_limit: float = Field(default=0.20, ge=0.0, le=100.0)
    latency_overhead_limit_ms: float = Field(default=50.0, ge=0.0, le=60_000.0)
    iou_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    auto_enqueue_review: bool = False


def create_v3_blueprint_router(
    cfg: Settings,
    catalog: MediaCatalog,
    reviews: MakerCheckerReviewStore,
    *,
    auth_store: TeamAuthStore | None = None,
    get_project_id: Any = None,
    quota_ledger: ProjectStorageQuotaLedger | None = None,
    heavy_semaphore: threading.Semaphore | None = None,
) -> APIRouter:
    router = APIRouter(prefix="/api/v1/v3/blueprint", tags=["production-blueprint"])
    golden_store = GoldenSliceStore(cfg.state_dir)
    ledger = quota_ledger or ProjectStorageQuotaLedger(cfg.state_dir.resolve() / "storage_quota.db")
    op_sem = heavy_semaphore or threading.Semaphore(max(1, int(cfg.max_concurrent_inference)))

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

    def _project_quota_roots(pid: str) -> list[Path]:
        rm = catalog.get_root_manager(pid)
        return [
            rm.get_root("input").path.resolve(),
            rm.get_root("output").path.resolve(),
        ]

    @contextlib.contextmanager
    def _guarded_output_budget(
        pid: str,
        *,
        estimated_bytes: int,
        tracked_files: list[Path] | None = None,
    ) -> Iterator[int]:
        """Enforce concurrency limit, atomic SQLite storage reservation, and post-write byte cap."""
        if not op_sem.acquire(blocking=False):
            raise HTTPException(
                status_code=429,
                detail="Too many concurrent blueprint media/quantization operations; retry shortly.",
            )
        res_id = f"bp-{uuid.uuid4().hex}"
        roots = _project_quota_roots(pid)
        files = list(tracked_files or [])
        before_meta = [(fp, fp.exists(), fp.stat().st_size if fp.exists() else 0) for fp in files]
        try:
            try:
                info = ledger.reserve(
                    reservation_id=res_id,
                    scope_key=f"project:{pid}",
                    roots=roots,
                    delta_bytes=max(1, int(estimated_bytes)),
                    quota_limit=int(cfg.max_project_storage_bytes),
                    ttl_seconds=180.0,
                )
            except StorageQuotaExceededError as exc:
                raise HTTPException(status_code=413, detail=str(exc)) from exc
            available_bytes = max(0, info["quota_limit"] - info["disk_bytes"] - info["other_reserved_bytes"])
            yield available_bytes
            if before_meta:
                total_delta = 0
                for fp, _existed, prev_sz in before_meta:
                    if fp.exists():
                        total_delta += max(0, fp.stat().st_size - prev_sz)
                if total_delta > available_bytes:
                    for fp, existed, _prev_sz in before_meta:
                        if not existed:
                            fp.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            f"Generated output ({total_delta} bytes) exceeded remaining project storage quota "
                            f"({available_bytes} bytes available)."
                        ),
                    )
        finally:
            ledger.release(res_id)
            op_sem.release()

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
            est_bytes = max(4096, len(req.samples) * 256)
            with _guarded_output_budget(
                pid,
                estimated_bytes=est_bytes,
                tracked_files=[out_dir / "smart_split_manifest.json", out_dir / "smart_split_manifest.csv"],
            ):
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
                output_dir=None,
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
            est_bytes = max(4096, len(req.samples) * 192)
            with _guarded_output_budget(pid, estimated_bytes=est_bytes, tracked_files=[out_path]):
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
        try:
            return compute_long_tail_sampling_weights(
                req.samples,
                strategy=req.strategy,
                beta=req.beta,
                temperature=req.temperature,
                multilabel_combine=req.multilabel_combine,
                max_weight_clip=req.max_weight_clip,
                output_path=None,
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
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        est_bytes = 65_536
        mf_path = t_dir / "tiles_manifest.json"
        if mf_path.is_file():
            try:
                import json as _json

                mf = _json.loads(mf_path.read_text(encoding="utf-8"))
                ow, oh = int(mf.get("orig_width", 0)), int(mf.get("orig_height", 0))
                if ow > 0 and oh > 0:
                    est_bytes = min(16 * 1024 * 1024, max(4096, (ow * oh) // 2))
            except (OSError, ValueError, TypeError):
                est_bytes = 65_536
        with _guarded_output_budget(pid, estimated_bytes=est_bytes, tracked_files=[out_p]):
            try:
                return stitch_tiles_weighted(t_dir, out_p)
            except (PathSafetyError, FileNotFoundError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/image/box-augment")
    def api_box_augment(req: BoxAugmentPayload) -> dict[str, Any]:
        pid = _guard("editor")
        rm = catalog.get_root_manager(pid)
        try:
            out_p = rm.resolve("output", req.output_relative_path, require_writable=True)
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        est_bytes = max(8192, (req.canvas_size * req.canvas_size) // 4) if req.mode == "mosaic_4" else 32_768
        with _guarded_output_budget(pid, estimated_bytes=est_bytes, tracked_files=[out_p]):
            try:
                mode = req.mode.strip().lower()
                if mode == "obb_rotate":
                    if not req.image_relative_path:
                        raise ValueError("image_relative_path is required for obb_rotate")
                    img_p = rm.resolve("output", req.image_relative_path, require_writable=False)
                    return augment_obb_rotate(img_p, req.obb_boxes, angle_deg=req.angle_deg, output_path=out_p, expand=req.expand)
                resolved_items = []
                for item in req.items:
                    if not isinstance(item, dict) or not item.get("image_relative_path"):
                        raise ValueError("Each augmentation item must specify 'image_relative_path'.")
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
            if not src_p.is_file():
                raise FileNotFoundError(f"ONNX model not found: {req.onnx_relative_path}")
        except (PathSafetyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        est_bytes = max(65_536, src_p.stat().st_size)
        with _guarded_output_budget(pid, estimated_bytes=est_bytes, tracked_files=[dst_p]):
            try:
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
        except (SafeRegexError, ValueError) as exc:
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
        except (SafeRegexError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.post("/ocr/deskew")
    def api_ocr_deskew(req: OcrDeskewPayload) -> dict[str, Any]:
        pid = _guard("editor")
        rm = catalog.get_root_manager(pid)
        try:
            img_p = rm.resolve(req.root_alias, req.image_relative_path, require_writable=False)
            out_p = rm.resolve("output", req.output_relative_path, require_writable=True)
            if not img_p.is_file():
                raise FileNotFoundError(f"OCR source image not found: {req.image_relative_path}")
        except (PathSafetyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        est_bytes = max(65_536, img_p.stat().st_size * 2)
        with _guarded_output_budget(pid, estimated_bytes=est_bytes, tracked_files=[out_p]):
            try:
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
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        est_per_crop = max(1024, (req.width * req.height) // 8)
        est_bytes = max(2048, len(req.texts) * est_per_crop + 2048)
        with _guarded_output_budget(pid, estimated_bytes=est_bytes) as available_bytes:
            try:
                return generate_synthetic_ocr_crops(
                    req.texts,
                    out_d,
                    width=req.width,
                    height=req.height,
                    seed=req.seed,
                    max_angle_deg=req.max_angle_deg,
                    max_total_bytes=available_bytes,
                )
            except StorageQuotaExceededError as exc:
                raise HTTPException(status_code=413, detail=str(exc)) from exc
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
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        est_bytes = max(4096, min(req.target_size, len(req.samples)) * 1024)
        with _guarded_output_budget(
            pid,
            estimated_bytes=est_bytes,
            tracked_files=[out_d / "vlm_ptq_calibration.jsonl", out_d / "vlm_ptq_calibration_manifest.json"],
        ):
            try:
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
        try:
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
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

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
