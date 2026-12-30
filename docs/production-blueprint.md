# Production CV Blueprint Reference (`v4.1.0` — 12 Inference-Only SOTA Engines)

OcuCycle is strictly **inference-only** and **pure Apache-2.0**: it never runs in-process neural weight backpropagation or bundles AGPL-3.0 training frameworks. Instead, it automates **every data-engine, splitting, augmentation, calibration, evaluation, quantization, verification, and shadow-rollout stage** surrounding your external trainer (PyTorch, RF-DETR, Hugging Face, TRL, Qwen-VL, LLaMA-Factory).

---

## 1. Where Every Feature Fits in a Real Computer Vision Lifecycle

If you are unsure *when* to use *which* module, follow this linear production flow:

```text
[1. Raw Media Ingest]
   ├─► 3D Camera-to-LiDAR Calibration Gate (for robotics / AV logs BEFORE labeling or training)
   ├─► OCR Synthetic Crop Bootstrapping + Perspective Deskew & CLAHE (for OCR pipelines)
   ▼
[2. Leak-Proof Partitioning & Rebalancing]
   ├─► Smart Splitting v2 (Fixed val/test counts e.g. 98/1/1, Entity/Camera/Geo-Fence/Template grouping,
   │                       Group-Aware Iterative Multi-Label Stratification, 0.00% leakage proof)
   ├─► Long-Tail Sampling Weights (Cui Effective Number / Temperature weights -> PyTorch WeightedRandomSampler)
   ├─► Persistent Named Golden Evaluation Slices (night_glare, tiny_objects, rare_defects CI unit tests)
   ▼
[3. Offline Dataset Preparation & Teacher Auto-Labeling]
   ├─► Box & OBB-Aware Offline Augmentations (4-Image Mosaic, MixUp, Copy-Paste, Angle-Safe OBB Rotation)
   ├─► VLM Strict JSON-Schema & Count-Offload Audit (catch hallucinated counts before SFT)
   ▼
[4. External Training (Outside OcuCycle via External Training Dispatcher or Jupyter Notebook)]
   │   (PyTorch / RF-DETR / SegFormer / SmolVLM2 / LoRA / Focal Loss / QAT)
   ▼
[5. Post-Training Inference Calibration, Tuning & Quantization (Zero Weight Retraining)]
   ├─► Classification: Temperature Scaling (ECE / Brier) + Exact O(N log N) Multi-Label SLA Thresholds
   ├─► Detection:      SAHI Tiled Detection + Weighted Boxes Fusion (WBF) + Per-Class Conf/NMS IoU Tuner
   ├─► Segmentation:   Seamless 2D Raised-Cosine Tile Stitcher + Morphological Cleanup + Panoptic PQ
   ├─► OCR:            Deterministic Checksums (VIN ISO 3779, IBAN ISO 7064, Luhn, Regex, Lexicon) + CER/WER
   ├─► VLMs:           64-128 Diverse PTQ Calibration Pack (AWQ / AutoRound / SmoothQuant / imatrix)
   ├─► Edge ONNX:      Static INT8 Mixed-Precision PTQ (INT8 Backbone + FP32/FP16 Detection Head Protection)
   ├─► 3D Tracking:    6-DOF Kalman + Pure-NumPy Hungarian Temporal Smoother & Jitter/Flip Auditor
   ▼
[6. Pre-Deployment Verification & Production Rollout Loop]
   ├─► Persistent Named Golden Slice CI Gate (exit 0 PASS vs exit 2 REGRESSION)
   └─► Shadow Mode Disagreement & PSI Confidence Drift -> Auto-Route Hard Frames to Maker-Checker Review Queue
```

### Modality Quick-Pick Matrix (Which Notebook & Modules Do I Need?)

| Your CV Task | Use These OcuCycle Blueprint Modules | Runnable Cookbook |
|---|---|---|
| **Image Classification (Single / Multi-Label / Long-Tail)** | Smart Split v2 (`camera_id` + Multi-Label Stratification) → Long-Tail Sampling Weights → Temperature Scaling (ECE) → Multi-Label SLA Threshold Optimizer → Shadow Mode | [`notebooks/01_classification_long_tail_calibration_sla.ipynb`](https://github.com/nikhilgiji/OcuCycle/blob/main/notebooks/01_classification_long_tail_calibration_sla.ipynb) |
| **Object Detection (Standard, 4K Tiny Objects, OBB)** | Smart Split v2 (`source` clip grouping) → Golden Slices → Box/OBB Augmentations (Mosaic, MixUp, Copy-Paste, Angle-Safe OBB Rotate) → SAHI + WBF → Per-Class NMS/Conf Tuner → Static INT8 Mixed-Precision ONNX PTQ → Shadow Mode | [`notebooks/02_object_detection_sahi_obb_static_ptq.ipynb`](https://github.com/nikhilgiji/OcuCycle/blob/main/notebooks/02_object_detection_sahi_obb_static_ptq.ipynb) |
| **Segmentation (Semantic, Instance, Panoptic, 100MP Tiles)** | Seamless Raised-Cosine Feather Tile Stitcher → Morphological Mask Cleanup (speckles, holes, polygons) → Panoptic Quality (`PQ = SQ × RQ`) Evaluator | [`notebooks/03_segmentation_feather_stitch_morphology_panoptic.ipynb`](https://github.com/nikhilgiji/OcuCycle/blob/main/notebooks/03_segmentation_feather_stitch_morphology_panoptic.ipynb) |
| **OCR (Plates, VINs, IBANs, Invoices, Serials)** | Synthetic OCR Crops → Smart Split v2 (`vendor_template`) → Crop + 4-Pt Perspective / Auto-Skew Deskew + CLAHE → Deterministic Validators (`VIN`/`IBAN`/`Luhn`/`Regex`/`Lexicon`) → CER/WER Evaluator | [`notebooks/04_ocr_detect_deskew_validate_cer_wer.ipynb`](https://github.com/nikhilgiji/OcuCycle/blob/main/notebooks/04_ocr_detect_deskew_validate_cer_wer.ipynb) |
| **Vision-Language Models (VLMs & Structured Extraction)** | Strict JSON-Schema & Deterministic Count-Offload Auditor → Farthest-Point 64–128 PTQ Calibration Pack (`AWQ` / `AutoRound` / `imatrix`) → SFT Hygiene Gate | [`notebooks/05_vlm_sft_schema_audit_ptq_calibration.ipynb`](https://github.com/nikhilgiji/OcuCycle/blob/main/notebooks/05_vlm_sft_schema_audit_ptq_calibration.ipynb) |
| **3D Vision (LiDAR, Multi-Cam Robotics, Autonomous Driving)** | Smart Split v2 (`geo_fence` spatial grid) → Camera-to-LiDAR Calibration Integrity Gate → 6-DOF Kalman + Hungarian Tracker & Jitter Audit → Shadow Mode Loop | [`notebooks/06_3d_lidar_calibration_kalman_shadow_rollout.ipynb`](https://github.com/nikhilgiji/OcuCycle/blob/main/notebooks/06_3d_lidar_calibration_kalman_shadow_rollout.ipynb) |

---

## 2. Technical Specifications & Mathematical Formulations

### 2.1 Smart Splitting v2, Long-Tail Sampling & Golden Slices
**Module:** `visionops.core.datasets.smart_split`

- **Fixed Validation/Test Budgets:** Pass `val_count` and `test_count` (e.g. `10_000` each on a 2M-frame dataset) instead of wasting 20% of training data. Ratio splits (`train_ratio=0.98, val_ratio=0.01, test_ratio=0.01`) remain supported.
- **Leak-Proof Entity Grouping (`group_by`):**
  - `source`: parent folder + filename stem stripped of trailing frame counters (`clip_00012` → `clip`).
  - `camera_id`, `vendor_template`, `driving_log`, `embedding_cluster_id`, or any dot-path inside `sample["metadata"]`.
  - `geo_fence`: WGS-84 spatial grid bucketing at `geo_cell_km` resolution (`dlat = cell_km / 111.32`, `dlon = cell_km / (111.32 * cos(lat))`).
  - Automatically computes exact cross-split entity set intersections (`zero_leakage_verified: bool`).
- **Group-Aware Iterative Multi-Label Stratification:** Generalizes Sechidis et al. (2011) to indivisible entity groups with an inverted `label → groups` index and relative satisfaction deficit `desired[split, c] / initial_desired[split, c]`, preventing rare grouped defects from starving validation/test sets.
- **Long-Tail Sampling Weights (`compute_long_tail_sampling_weights`):**
  - `effective_number` (Cui et al., CVPR 2019): $w_c \propto \frac{1 - \beta}{1 - \beta^{n_c}}$ (default $\beta = 0.999$).
  - `temperature`: $p_c \propto n_c^{1/\tau},\; w_c = p_c / n_c$ (default $\tau = 2.0$).
  - `inverse_freq`: $w_c \propto 1 / n_c$; `sqrt_inverse`: $w_c \propto 1 / \sqrt{n_c}$.
  - Multi-label sample aggregation (`max`, `mean`, or `sum`) + `max_weight_clip` stability ceiling.
- **Golden Slices (`GoldenSliceStore`):** Atomic JSON persistence per project (`state_dir/golden_slices/<project_id>.json`) with per-slice thresholds (`min_f1`, `min_recall`, `min_precision`, `max_error_rate`) returning CI exit code `0` (pass) or `2` (regression).

### 2.2 Probability Calibration, Multi-Label SLA Thresholds & Per-Class Detection NMS
**Module:** `visionops.core.evaluation.calibration`

- **Temperature Scaling (`fit_temperature_scaling`):** Optimizes scalar $T = e^u > 0$ over $u \in [-2.5, 3.5]$ via 64-step Golden-Section minimization of exact multi-class softmax or multi-label binary cross-entropy NLL. Reports before/after **NLL**, **Brier Score**, **ECE**, **MCE**, and 15-bin reliability curves. Touches zero neural weights.
- **Exact $O(N \log N)$ Multi-Label SLA Optimizer (`optimize_multilabel_thresholds`):** Sorts probabilities once per class and sweeps every exact distinct threshold boundary in vectorized NumPy cumulative sums:
  - `max_f1` / `max_fbeta`
  - `max_recall_at_precision` (maximize Recall subject to $\text{Precision} \ge \text{SLA}$)
  - `max_precision_at_recall` (maximize Precision subject to $\text{Recall} \ge \text{SLA}$)
  - `min_expected_cost` ($\arg\min(\text{fp\_cost}\cdot\text{FP} + \text{fn\_cost}\cdot\text{FN})$)
- **Per-Class Detection NMS/Conf Tuner (`optimize_detection_per_class_nms`):** Supports `class_aware`, `class_agnostic`, and `nms_free` (end-to-end DETR / RT-DETR) serving modes.

### 2.3 SAHI + Weighted Boxes Fusion, Seamless Feather Stitch, Box/OBB Aug, Morphology, Panoptic PQ & Static Mixed-Precision PTQ
- **SAHI + WBF (`visionops.core.image.sahi_wbf`):** Overlapping tile generator + coordinate projection + Solovyev et al. **Weighted Boxes Fusion** (`weighted_boxes_fusion`) averaging overlapping border coordinates by confidence score, plus vectorized cross-tile NMS.
- **Seamless Feather Stitching & Box/OBB Augmentations (`visionops.core.image.tiling_augment`):**
  - `stitch_tiles_weighted`: 2D separable raised-cosine (Hann) weight maps over overlap zones ($\sum I_k W_k / \sum W_k$) with full border preservation along outer global edges.
  - `augment_mosaic_4`, `augment_mixup`, `augment_copy_paste` (IoU occlusion guard), and `augment_obb_rotate` (exact affine 4-corner transformation with `expand=True` guaranteeing `0%` clipped rotated corners).
- **Morphological Mask Cleanup (`visionops.core.segmentation.postprocess`):** Connected-component minimum-area pruning, external-contour internal hole filling, morphological open/close, optional Gaussian edge smoothing, and Douglas-Peucker polygon simplification.
- **Panoptic Quality (`visionops.core.evaluation.multitask.evaluate_panoptic`):** Kirillov et al. (CVPR 2019) $\text{PQ} = \text{SQ} \times \text{RQ}$ with unique $\text{IoU} > 0.5$ pairing separating `things` and `stuff`.
- **Static INT8 Mixed-Precision ONNX PTQ (`visionops.core.conversion.onnx_export`):** `detect_output_head_nodes()` walks $k$ hops backward from ONNX graph outputs to exclude sensitive box-regression/classification head nodes from INT8 quantization, while `quantize_onnx_static_mixed_precision()` runs QDQ `quantize_static` (`MinMax`/`Entropy`/`Percentile`) over calibration batches and measures ORT cosine similarity & latency.

### 2.4 OCR Engine & VLM Schema/PTQ Auditor
- **OCR (`visionops.core.ocr.pipeline`):** `crop_and_deskew_roi` (4-point homography warp or Otsu `minAreaRect` skew deskew + LAB CLAHE), `validate_ocr_text` (ISO 3779 VIN check digit, ISO 7064 Mod-97 IBAN, Luhn, Regex, Lexicon Levenshtein snapping + confusable repair `0↔O, 1↔I, 5↔S, 8↔B, 2↔Z`), `evaluate_ocr` (CER, WER, Normalized Edit Similarity, Exact Field Match, Checksum Pass Rate, top character confusions), and `generate_synthetic_ocr_crops`.
- **VLM Auditor & PTQ Pack (`visionops.core.curation.sft_rlhf`):** `audit_vlm_json_and_counts` validates strict JSON Schema compliance and cross-checks VLM-reported object counts against ground-truth boxes; `export_vlm_ptq_calibration_pack` runs farthest-point $k$-center diversity sampling to export 64–128 non-redundant image-text samples for AWQ / AutoRound / SmoothQuant / `llama.cpp` imatrix PTQ.

### 2.5 3D Calibration Gate, 6-DOF Kalman + Hungarian Tracker & Shadow Mode Loop
- **3D Calibration Gate (`visionops.core.spatial3d.calibration_tracker.verify_camera_lidar_calibration`):** Verifies $K$ finiteness, positive focal lengths, principal point bounds, rotation orthonormality $\|R^T R - I\|_F \le \epsilon$, right-handedness $|\det(R) - 1| \le \epsilon$ (catches axis reflections), homogeneous row, LiDAR FoV projection coverage, and 3D→2D cuboid reprojection IoU (`PASS` / `WARN` / `FAIL`, exit `0` vs `2`).
- **3D Kalman + Hungarian Tracker (`track_and_audit_3d_cuboids`):** Pure-NumPy $O(n^3)$ Kuhn-Munkres Hungarian matcher + 6-DOF Constant-Velocity Kalman filter `[x, y, z, vx, vy, vz]` + wrapped yaw smoothing. Measures second-order trajectory jitter reduction %, physical velocity violations (`m/s`), and $180^\circ$ heading-flip glitches.
- **Shadow Mode Rollout (`visionops.core.evaluation.shadow_mode.evaluate_shadow_rollout`):** Compares Prod Model A vs. Shadow Model B across detection (`1 - box F1`), classification (label + probability shift), or OCR (normalized Levenshtein). Computes Population Stability Index (`PSI`), KL divergence, p50/p95 latency deltas, Canary verdict (`READY_FOR_CANARY` vs `HOLD_*`), and auto-enqueues high-disagreement frames directly into `MakerCheckerReviewStore` (`needs_review`, priority `2`).

---

## 3. REST API Reference (`/api/v1/v3/blueprint/*`)

All endpoints respect the active project (`X-OcuCycle-Project` header) and enforce Team RBAC (`viewer` for read/compute routes; `editor` for disk writes, golden-slice mutations, and review-queue enqueueing):

| Method & Path | Min Role | Purpose |
|---|---|---|
| `POST /api/v1/v3/blueprint/smart-split` | `viewer` (`editor` if writing manifest) | Smart Split v2 (fixed counts, entity/geo/template grouping, iterative multi-label) |
| `POST /api/v1/v3/blueprint/long-tail-weights` | `viewer` (`editor` if exporting file) | Long-tail per-class & per-sample `WeightedRandomSampler` manifest |
| `GET /api/v1/v3/blueprint/golden-slices` | `viewer` | List saved named Golden Evaluation Slices for active project |
| `POST /api/v1/v3/blueprint/golden-slices` | `editor` | Create or update a versioned Golden Evaluation Slice |
| `DELETE /api/v1/v3/blueprint/golden-slices/{name}` | `editor` | Delete a Golden Evaluation Slice |
| `POST /api/v1/v3/blueprint/golden-slices/evaluate` | `viewer` | Run Golden Slices CI regression gate (`exit_code` `0` vs `2`) |
| `POST /api/v1/v3/blueprint/calibration/temperature-scale` | `viewer` | Fit scalar Temperature $T^*$ + 15-bin ECE/Brier/NLL reliability report |
| `POST /api/v1/v3/blueprint/calibration/multilabel-thresholds` | `viewer` | Exact $O(N \log N)$ per-class multi-label SLA threshold optimizer |
| `POST /api/v1/v3/blueprint/detection/per-class-nms` | `viewer` | Per-class detection confidence & NMS IoU sweep (`class_aware`/`class_agnostic`/`nms_free`) |
| `POST /api/v1/v3/blueprint/detection/sahi-merge` | `viewer` | Fuse overlapping cross-tile detections via WBF or vectorized NMS |
| `POST /api/v1/v3/blueprint/segmentation/postprocess-mask` | `viewer` | Morphological speckle removal, hole filling & polygon extraction |
| `POST /api/v1/v3/blueprint/evaluation/panoptic` | `viewer` | Panoptic Quality (`PQ`, `SQ`, `RQ`, `PQ_things`, `PQ_stuff`) |
| `POST /api/v1/v3/blueprint/image/stitch-weighted` | `editor` | Seamless 2D raised-cosine overlapping tile stitcher |
| `POST /api/v1/v3/blueprint/image/box-augment` | `editor` | Box/OBB-aware offline Mosaic, MixUp, Copy-Paste & angle-safe OBB Rotate |
| `POST /api/v1/v3/blueprint/conversion/static-mixed-ptq` | `editor` | Static INT8 ONNX PTQ with automatic FP32/FP16 detection head protection |
| `POST /api/v1/v3/blueprint/ocr/validate` | `viewer` | Deterministic VIN / IBAN / Luhn / Regex / Lexicon validation & confusable repair |
| `POST /api/v1/v3/blueprint/ocr/evaluate` | `viewer` | OCR CER / WER / Normalized Edit Similarity / Checksum Pass Rate |
| `POST /api/v1/v3/blueprint/ocr/deskew` | `editor` | ROI crop + 4-pt perspective warp / auto-skew deskew + CLAHE |
| `POST /api/v1/v3/blueprint/ocr/synthetic-crops` | `editor` | Generate synthetic rotated/blurred/JPEG OCR training & eval crops |
| `POST /api/v1/v3/blueprint/vlm/audit-json-counts` | `viewer` | Strict JSON-Schema + deterministic GT box count-offload hallucination audit |
| `POST /api/v1/v3/blueprint/vlm/export-ptq-calibration` | `editor` | Export 64–128 farthest-point diverse image-text PTQ calibration pack |
| `POST /api/v1/v3/blueprint/spatial3d/verify-calibration` | `viewer` | Camera-to-LiDAR calibration integrity gate (`PASS`/`WARN`/`FAIL`, exit `0`/`2`) |
| `POST /api/v1/v3/blueprint/spatial3d/track-audit` | `viewer` | 6-DOF 3D Kalman + Hungarian tracker, jitter reduction & anomaly audit |
| `POST /api/v1/v3/blueprint/shadow/evaluate` | `viewer` (`editor` if `auto_enqueue_review=true`) | Shadow Mode Prod A vs. Candidate B drift/disagreement & auto Review Queue routing |

---

## 4. Verified Real-Hardware Benchmarks (Apple M5 Pro CPU)

Reproduce anytime via `python scripts/benchmark_production_blueprint.py`:

| Module & Workload | Measured Time | Output / Advantage |
|---|---:|---|
| Smart Split v2 (`100k` multi-label, `5k` camera groups) | **`148.4 ms`** | `673,854 samples/s`, `0%` leakage, TVD `0.00525` |
| Long-Tail Effective-Number Weights (`100k` samples) | **`113.9 ms`** | `878k samples/s`, PyTorch `WeightedRandomSampler` ready |
| Temperature Scaling + 15-bin ECE (`100k × 10` logits) | **`220.6 ms`** | **`-96.6%` ECE reduction** (1M logits on CPU) |
| Multi-Label Exact SLA Thresholds (`50k × 20` probs) | **`133.3 ms`** | Exact $O(N \log N)$ optimum across 1M probabilities |
| SAHI Weighted Boxes Fusion (`2,000` tile boxes) | **`28.1 ms`** | `2,000 → 200` confidence-weighted fused boxes |
| Seamless Raised-Cosine Tile Stitch (`2048×2048`, 25 tiles) | **`231.0 ms`** | Zero visible boundary seams |
| Angle-Safe OBB Rotation (`2048×2048`, 50 OBBs) | **`52.8 ms`** | `0%` clipped corners |
| Morphological Mask Cleanup (`1080p HD`) | **`5.37 ms`** | `~186 FPS` on CPU (hole fill + speckle prune + polygons) |
| OCR CER/WER + ISO 3779 VIN Auto-Repair (`1,000` reads) | **`8.68 ms`** | `~115k VINs/s`, `100%` checksum pass after `0↔O` repair |
| 3D Camera-LiDAR Calibration Gate (`50,000` LiDAR pts) | **`1.69 ms`** | `~590 Hz` pre-ingestion sanity gate |
| 3D Kalman + Hungarian Tracker (`100` frames × `15` cuboids) | **`50.0 ms`** | `2,000 FPS` (`0.50 ms/frame`), **`-68.9%` jitter reduction** |
| Shadow Mode Disagreement + PSI Drift (`1,000` live frames) | **`6.96 ms`** | `~143k frames/s`, `READY_FOR_CANARY` (`PSI=0.037`) |
