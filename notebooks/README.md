# OcuCycle End-to-End Production CV Cookbooks (`notebooks/`)

Confused about **when** and **where** to use each of OcuCycle's 12 Production CV Blueprint engines? Start right here.

Every notebook in this folder is **100% self-contained, zero external API keys, runs locally in seconds on CPU/Apple Silicon/CUDA**, and walks through the complete real-world production loop:

> **1. Dataset Prep in OcuCycle → 2. Leak-Proof Smart Splitting & Balancing → 3. External Training / Model Run → 4. OcuCycle Post-Training Calibration, Tuning & PTQ → 5. Golden Slice CI Gate & Shadow Mode Feedback Loop**

---

## Which Notebook Should I Open?

| # | Notebook | Open This When You Are Building… | OcuCycle Blueprint Engines Covered |
|---:|---|---|---|
| **01** | **[01_classification_long_tail_calibration_sla.ipynb](01_classification_long_tail_calibration_sla.ipynb)** | Single-label or multi-label **image classification** (manufacturing defects, medical triage, content moderation) with severe class imbalance & business Precision/Recall SLAs | Smart Split v2 (`camera_id` + Iterative Multi-Label Stratification) · Long-Tail Effective-Number Weights (`WeightedRandomSampler`) · Real PyTorch Classifier Training · Temperature Scaling (`ECE` / `Brier` / 15-bin Reliability) · Exact $O(N \log N)$ Multi-Label SLA Thresholds · Shadow Mode Rollout |
| **02** | **[02_object_detection_sahi_obb_static_ptq.ipynb](02_object_detection_sahi_obb_static_ptq.ipynb)** | **Object detection**, 4K tiny objects, crowded scenes, **Oriented Bounding Boxes (OBB)**, or edge **INT8 ONNX** deployment | Smart Split v2 (`source` clip grouping) · Persistent Named Golden Slices CI Gate · Box & OBB Augmentations (Mosaic-4, MixUp, Copy-Paste, Angle-Safe OBB Rotate) · SAHI Tiled Detection + Weighted Boxes Fusion (WBF) · Per-Class Confidence & NMS IoU Tuner (`class_aware` / `nms_free`) · Static INT8 Mixed-Precision ONNX PTQ (INT8 Backbone + FP32 Head) · Shadow Mode → Review Queue |
| **03** | **[03_segmentation_feather_stitch_morphology_panoptic.ipynb](03_segmentation_feather_stitch_morphology_panoptic.ipynb)** | **Semantic, instance, or panoptic segmentation** — including ultra-high-resolution pathology / satellite / 100MP industrial tiles | Overlapping High-Res Tiling · Seamless 2D Raised-Cosine (Hann) Feather Tile Stitching vs. Hard Paste · Morphological Mask Cleanup (speckle pruning, hole filling, Douglas-Peucker polygons) · Kirillov Panoptic Quality (`PQ = SQ × RQ`, `PQ_things`, `PQ_stuff`) |
| **04** | **[04_ocr_detect_deskew_validate_cer_wer.ipynb](04_ocr_detect_deskew_validate_cer_wer.ipynb)** | **Production OCR** (VIN plates, IBANs, invoices, serial numbers, warehouse labels) using the Detect → Crop/Deskew → Read → Validate pattern | Synthetic OCR Crop Bootstrapping · Document / `vendor_template` Smart Split (`0%` template leakage) · 4-Point Perspective / Auto-Skew Deskew + CLAHE · Deterministic ISO 3779 VIN, ISO 7064 IBAN, Luhn, Regex & Lexicon Auto-Repair (`0↔O, 1↔I, 5↔S`) · Exact CER / WER Evaluation |
| **05** | **[05_vlm_sft_schema_audit_ptq_calibration.ipynb](05_vlm_sft_schema_audit_ptq_calibration.ipynb)** | **Vision-Language Model (VLM)** enterprise fine-tuning prep (Qwen-VL, SmolVLM2, Florence-2, LLaVA) & 4-bit/6-bit PTQ deployment | SFT Export & Hygiene Gate · Strict JSON-Schema & Deterministic GT-Box Count-Offload Hallucination Auditor · Farthest-Point 64–128 Sample PTQ Calibration Pack (`AWQ` / `AutoRound` / `llama.cpp` imatrix) · External LoRA Hand-Off |
| **06** | **[06_3d_lidar_calibration_kalman_shadow_rollout.ipynb](06_3d_lidar_calibration_kalman_shadow_rollout.ipynb)** | **3D Vision / Robotics / Autonomous Driving** (LiDAR + multi-camera arrays, 3D cuboids, geo-fenced driving logs) | Geo-Fence Spatial Grid Smart Split (`geo_cell_km`) · Camera-to-LiDAR Calibration Integrity Gate (`det(R)=+1`, FoV, 3D→2D Reprojection IoU) · 6-DOF 3D Kalman + Pure-NumPy Hungarian Tracker (`-68%` jitter, velocity & 180° heading-flip alerts) · Shadow Mode Disagreement & PSI Drift Canary Gate |

---

## Quick Launch
```bash
pip install -e ".[ai,scale]" jupyterlab
jupyter lab notebooks/
```

*(Prefer clicking buttons in the browser first? Launch `OCUCYCLE_OPEN_IN_BROWSER=1 python -m visionops.desktop` and open **AI & Deployment → Production Blueprint Lab** — all 12 engines have instant interactive demos right inside Studio!)*
