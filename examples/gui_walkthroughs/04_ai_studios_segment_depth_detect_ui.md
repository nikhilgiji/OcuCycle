# GUI Walkthrough 04 — AI Auto-Labeling Studios (Auto Segment, Auto Depth, Auto Detect)

> **Covers Sidebar Sections:** `Auto Segment` · `Auto Depth` · `Auto Detect` *(plus Production Blueprint SAHI/WBF, Mask Cleanup & OCR tools)*
>
> **Real-World Scenario:** Auto-labeling raw street, drone, or industrial images with open-source foundation models (masks, metric depth maps, and open-vocabulary bounding boxes) running 100% locally on your GPU (NVIDIA CUDA or Apple Silicon Metal/MPS).
>
> **Prerequisite (First Time Only):**
> - Verify your GPU works: run `ocucycle doctor --verify-gpu` in your terminal (or check the hardware badge in Studio).
> - Download open Apache-2.0 foundation weights into `./models/`: `ocucycle-download-models --only all` (or `--only sam2`, `--only depth`, `--only grounding-dino`, `--only rtdetr`).

---

## 1. Auto Segment (**Sidebar → `Auto Segment`**)

1. Click **`Auto Segment`** under **AI & DEPLOYMENT**.
2. Choose root (`output` or `input`) and image folder, then click **`Load Frames`**.
3. Pick your model from the live capability dropdown:
   - **`SAM 2 (Hiera Large)`** *(Apache-2.0 default)* — supports Automatic everything-mask mode, Point prompts, and Box prompts.
   - *(Optional gated models if you configured `HF_TOKEN` and accepted upstream Meta terms: `SAM 3` / `DINOv3`.)*
4. Configure mask controls:
   - **Class Labels:** e.g. `vehicle, pedestrian, road_sign`
   - **Max Polygons per Image:** `50` and **Max Points per Polygon:** `64` (keeps exported COCO/YOLO-seg polygons crisp and compact).
5. Click **`Run Auto Segment`**.
6. **Inspect & Polish:**
   - Preview filled color masks and polygon contours directly in the studio.
   - For noisy binary/semantic masks, run **Morphological Cleanup** (opening/closing hole fill + connected-component small-speckle removal) from the **Production Blueprint** tools or [`notebooks/03_segmentation_morphology_panoptic_pq.ipynb`](../../notebooks/03_segmentation_morphology_panoptic_pq.ipynb).
   - Export directly to **COCO Polygon JSON**, **YOLO-Seg `.txt`**, **Semantic PNG Masks**, or **Label Studio tasks**.

---

## 2. Auto Depth (**Sidebar → `Auto Depth`**)

1. Click **`Auto Depth`** under **AI & DEPLOYMENT**.
2. Select your frame folder and click **`Load Frames`**.
3. Select checkpoint:
   - **`Depth Anything V2 Small (Relative)`** *(Apache-2.0, fast real-time)*, or
   - **`Depth Anything V2 Metric Large`** *(if installed — check upstream model card for commercial terms)*.
4. Choose visualization **Colormap** (`inferno`, `viridis`, `plasma`, or `magma`) and check **Save 16-Bit Depth PNG** if your robotics/3D pipeline needs lossless depth values alongside visual previews.
5. Click **`Run Auto Depth`**.
6. Inspect the interactive before/after depth split preview and find all 16-bit depth maps + colormaps saved inside `output/<your_depth_folder>/`.

---

## 3. Auto Detect (**Sidebar → `Auto Detect`**)

1. Click **`Auto Detect`** under **AI & DEPLOYMENT**.
2. Select your image folder (or video) and click **`Load Frames`**.
3. Choose your detector:
   - **Open-Vocabulary Text Detection (`Grounding DINO Tiny`):**
     - Enter **Text Prompt:** `hard hat. safety vest. forklift.` (dot- or comma-separated classes).
     - Set **Box Threshold:** `0.30` and **Max Boxes:** `100`.
   - **Real-Time Closed-Set Detection (`RT-DETR R50VD`):**
     - Fast single-pass transformer detection on standard 80 COCO classes.
   - **Bring Your Own Model (BYOM):** Drop any compatible local Hugging Face or ONNX detector checkpoint into `./models/` and select it directly from the dropdown.
4. Click **`Run Auto Detect`** to generate annotated overlays, COCO JSON, YOLO `.txt`, and Label Studio JSON.
5. **Tip for 4K / Drone Tiny Objects:** For objects smaller than 32×32 px, use the **SAHI + Weighted Boxes Fusion (WBF)** workflow (slices 4K images into overlapping tiles and fuses multi-tile detections cleanly without duplicate boxes) — see [`examples/05_eval_tide_safe_rsi_and_blueprint.py`](../05_eval_tide_safe_rsi_and_blueprint.py) and [`notebooks/02_object_detection_sahi_wbf_nms_ptq.ipynb`](../../notebooks/02_object_detection_sahi_wbf_nms_ptq.ipynb).
