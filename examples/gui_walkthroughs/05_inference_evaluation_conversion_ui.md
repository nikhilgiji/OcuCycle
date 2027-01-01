# GUI Walkthrough 05 — Live Inference, Model Evaluation (TIDE + Safe RSI) & Conversion Studio

> **Covers Sidebar Sections:** `Live Inference & Metrics` · `Model Evaluation` · `Conversion Studio`
>
> **Real-World Scenario:** Stress-testing a candidate detector on real video streams, diagnosing *why* its mAP dropped using TIDE error decomposition, tuning confidence/NMS thresholds + temperature calibration without retraining, and quantizing to Mixed-Precision INT8 ONNX for edge deployment.
>
> **Matching Code Examples:** [`examples/05_eval_tide_safe_rsi_and_blueprint.py`](../05_eval_tide_safe_rsi_and_blueprint.py) · [`notebooks/01_classification_calibration_and_smart_split.ipynb`](../../notebooks/01_classification_calibration_and_smart_split.ipynb) · [`notebooks/02_object_detection_sahi_wbf_nms_ptq.ipynb`](../../notebooks/02_object_detection_sahi_wbf_nms_ptq.ipynb)

---

## 1. Live Inference & MLflow-Style Metrics (**Sidebar → `Live Inference & Metrics`**)

1. Click **`Live Inference & Metrics`** under **AI & DEPLOYMENT**.
2. Select an input video (or image batch) and a local model checkpoint (RT-DETR, Grounding DINO, Depth Anything V2, or custom ONNX model).
3. Configure confidence threshold, NMS IoU, and optional **Shadow Mode Drift** logging.
4. Click **`Run Inference`**.
5. Inspect real-time telemetry logged as a tracked run:
   - **Latency percentiles (`p50`, `p95`, `p99` ms)** and **FPS throughput**
   - **Per-class detection counts & confidence distributions**
   - **Annotated playback video** with side-by-side Run A vs. Run B metric tables (and 1-click **Push to MLflow** inside **`Integrations Hub`**).

---

## 2. Model Evaluation, TIDE Drill-Down & Safe Deterministic RSI (**Sidebar → `Model Evaluation`**)

1. Click **`Model Evaluation`** under **AI & DEPLOYMENT**.
2. Select **Ground Truth** annotations and load **Model A** (production baseline) + **Model B** (candidate model).
3. **TIDE Error Decomposition & Interactive Drill-Down:**
   - Review the 6 TIDE error buckets (`Cls` Classification, `Loc` Localization, `Both`, `Dupe` Duplicate, `Bkg` Background FP, `Miss` Missed GT) alongside `mAP@50`, `mAP@50:95`, **Panoptic Quality (`PQ = SQ × RQ`)**, and **Confusion Matrix**.
   - **Click any TIDE error bar, Confusion Matrix cell, or Slice Regression Matrix cell** — Studio immediately jumps to **`Dataset Catalog`** pre-filtered to those exact failing frames with GT vs. Model A vs. Model B boxes overlaid!
4. **Golden Slice Regression Gate:**
   - Check per-slice deltas (`night_glare`, `heavy_rain`, `tiny_objects`) — any slice regressing beyond your SLA turns red before production rollout.
5. **Safe Deterministic RSI Optimizer (Zero Code Mutation):**
   - Open the **Safe RSI** panel → click **`Run Threshold Optimization`** to search optimal confidence, NMS IoU, and per-class SLA thresholds (`max_recall_at_precision`, `min_expected_cost`, `max_fbeta`) plus **Temperature Scaling** calibration (dramatically reducing Expected Calibration Error / ECE).
   - Compare before/after F1 & TIDE error reduction, then click **`Approve & Save Config`** to export the tuned inference profile.
6. **Shadow Mode Production Drift Collector:**
   - Ingest shadow-deployment confidence logs to compute Population Stability Index (**PSI**) drift — high-drift / low-confidence frames automatically route into **`Review, Train & Plugins`** for human verification!

---

## 3. Conversion Studio & Mixed-Precision INT8 PTQ (**Sidebar → `Conversion Studio`**)

1. Click **`Conversion Studio`** under **AI & DEPLOYMENT**.
2. Inspect the live **Conversion Capabilities Matrix** (honestly shows which backends — ONNX Runtime CPU/CUDA/CoreML, TensorRT, OpenVINO — are available on your host).
3. Select a model in `./models/` (e.g. `detector.onnx` or PyTorch checkpoint).
4. Choose your target precision:
   - **`FP16`** for GPU serving, or
   - **`Static INT8 (Mixed-Precision PTQ)`** — OcuCycle automatically identifies terminal detection/regression head nodes and keeps them in **FP32/FP16** while quantizing backbone layers to **INT8** using your representative calibration images.
5. Click **`Run Conversion & Parity Check`**.
6. Review the generated **Parity & Speedup Report** (cosine similarity, max absolute output delta, model size reduction MB, latency ms) before downloading the verified edge model artifact.
