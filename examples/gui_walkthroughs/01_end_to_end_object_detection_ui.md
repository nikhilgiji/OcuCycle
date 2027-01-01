# GUI Walkthrough 01 — End-to-End Object Detection in OcuCycle Studio (Click-by-Click)

> **Who this is for:** Vision engineers who want to go from **raw camera videos (`MP4`)** to a **clean, versioned, evaluated, edge-ready Object Detection dataset & ONNX model** using OcuCycle's **browser GUI** — without guessing which sidebar tab to click next.
>
> **Real-World Scenario:** Detecting `forklift`, `person`, and `pallet` in a warehouse camera dataset (including low-light night shifts) for an external YOLO / RT-DETR training pipeline.
>
> **Matching Code Examples:** [`examples/01_workspaces_video_image_pipelines.py`](../01_workspaces_video_image_pipelines.py) · [`examples/02_catalog_duckdb_overlays_and_embeddings.py`](../02_catalog_duckdb_overlays_and_embeddings.py) · [`examples/05_eval_tide_safe_rsi_and_blueprint.py`](../05_eval_tide_safe_rsi_and_blueprint.py) · [`notebooks/02_object_detection_sahi_wbf_nms_ptq.ipynb`](../../notebooks/02_object_detection_sahi_wbf_nms_ptq.ipynb)

---

## Visual Roadmap — Exact Sidebar Order in OcuCycle Studio

```text
1. Overview (Create Project)
     └─► 2. Video Studio (Extract MP4 frames + dedup blur)
           └─► 3. Image Studio (Inspect & letterbox-resize frames)
                 └─► 4. Auto Detect (Zero-shot Grounding DINO / RT-DETR pseudo-labels)
                       └─► 5. Dataset Catalog (DuckDB cross-filter + GT/Model box overlays)
                             └─► 6. Versioning & VCS (Commit v1, branch fix, Semantic IoU Diff)
                                   └─► 7. Dataset & QC (Zero-leakage Smart Split + Export)
                                         └─► 8. Model Evaluation (TIDE errors + Safe RSI + Calibration)
                                               └─► 9. Conversion Studio (ONNX + Mixed-Precision INT8 PTQ)
```

---

## Step 1 — Launch Studio & Create an Isolated Project (**Sidebar → `Overview`**)

1. Start OcuCycle (`docker compose -f docker/compose.solo.yml up --build` or `OCUCYCLE_OPEN_IN_BROWSER=1 python -m ocucycle.desktop`) and open **`http://127.0.0.1:8080`**.
2. In the left sidebar, confirm **`Overview`** is selected.
3. Click the purple **`+ New Project`** button in the top-right corner.
4. Fill in:
   - **Project Name:** `Warehouse Safety Detection`
   - **Local Project Folder:** Click **`Browse`** → select a local folder (in Solo Docker, pick from **Downloads / Documents / Desktop / Network** tabs; in Native Python, macOS Finder / Windows Explorer opens directly).
   - **Description:** `Forklift, pedestrian & pallet cameras — Dock A & B`
   - *(Team mode only)* Choose **Team Visibility**: **Private** or **Shared (Editor)**.
5. Click **`Create Project`**, then click **`Open Project >`** on the new project card. Every studio tab now scopes automatically to this project's isolated `input/`, `output/`, and `artifacts/` directories.

*(Optional 60-second sandbox: if you don't have your own videos yet, run `ocucycle demo` once in your terminal, then refresh **`Overview`** to open the pre-populated demo project with 24 scenes, 2 VisionVCS branches, and Model A vs. Model B predictions!)*

---

## Step 2 — Ingest Raw Videos & Extract Sharp Frames (**Sidebar → `Video Studio`**)

1. Click **`Video Studio`** in the left sidebar under **DATA ENGINE**.
2. **Upload or select videos:**
   - Either drop `.mp4` files into your project's `input/` folder (or click **`Upload Video`** / **`Browse`** to select a mounted local/NAS folder).
   - Click **`Scan Videos`** to populate the video library with resolution, FPS, and duration read via `ffprobe`.
3. Select your warehouse camera clips (e.g. `dock_a_day.mp4`, `dock_a_night.mp4`).
4. Configure extraction settings:
   - **Mode:** `FPS` → set **`1.0 fps`** (or **`Smart Motion-Gated`** to skip static empty aisle frames).
   - **Output Format:** `webp` (or `jpg`) and **Output Folder:** `frames/dock_a`.
   - Toggle **Single Folder Multi-Video** if you want all extracted clips cleanly prefixed in one folder (`dock_a_day_000001.jpg`).
5. Click **`Run Extraction`**. A durable background job runs in the worker — track progress live at the top or in **`Jobs & Gallery`**.

---

## Step 3 — Inspect, Clean & Resize Images (**Sidebar → `Image Studio`**)

1. Click **`Image Studio`** in the left sidebar.
2. Select root **`output`** and folder **`frames/dock_a`**, then click **`Load Frames`**.
3. Review the visual thumbnail grid (click any frame to open the Lightbox).
4. Optional deterministic preprocessing before labeling or edge inference:
   - Open the **Transform** panel → choose **Letterbox Resize** to `640 × 640` (preserves aspect ratio & stores exact inverse-padding metadata so boxes map back to 4K cleanly).
   - Or enable **High-Res Tiling (SAHI)** if forklifts/helmets are tiny (< 32 px) in 4K frames.
   - Set output folder `frames/dock_a_clean` and click **`Run Batch Transform`**.

---

## Step 4 — Generate Initial Boxes Automatically (**Sidebar → `Auto Detect`**)

1. Click **`Auto Detect`** under **AI & DEPLOYMENT**.
2. Click **`Load Frames`** on `frames/dock_a`.
3. Choose your Apache-2.0 detector checkpoint:
   - **`grounding-dino-tiny`** for open-vocabulary text prompts → enter **Text Prompt:** `forklift. person. pallet.` and **Box Threshold:** `0.32`.
   - **OR `rtdetr-r50vd`** for fast real-time COCO-class object detection.
   *(If weights aren't downloaded yet, run `ocucycle-download-models --only grounding-dino` once in your terminal.)*
4. Set **Output Folder:** `autolabel/dock_a_boxes` and click **`Run Auto Detect`**.
5. Inspect the generated box overlays right inside the studio preview — OcuCycle writes standard YOLO `.txt` + COCO `.json` annotations automatically.

---

## Step 5 — Visually Audit, Filter Dark/Blurry Edge Cases & Inspect Overlays (**Sidebar → `Dataset Catalog`**)

1. Click **`Dataset Catalog`** under **DATA ENGINE**.
2. Click **`Scan Catalog`** to index all frames into the SQLite WAL + embedded DuckDB catalog.
3. Click **`Score Quality`** (background Brain scoring computes per-image **Blur**, **Brightness**, **Uniqueness**, **Hardness**, and **Duplicate Cluster ID**).
4. **Live DuckDB Cross-Filtering Sidebar (left pane):**
   - Click facet bars to filter instantly (< 10 ms) by **Class**, **Split**, **Blur**, **Brightness**, or **Box Count**.
   - Or type natural language into the **NL-to-SQL Slice Bar** at the top:
     `dark images with blur < 25 and > 2 person`
5. **Toggle Bounding-Box Overlays directly on thumbnails & Lightbox:**
   - Enable **Ground Truth**, **Model A**, and **Model B** toggles + adjust the **Confidence Slider** to visually inspect TP / FP / FN errors right on the image grid.
6. **Zero-Shot Visual Search (top search toggle):**
   - Type `"forklift near loading dock in rain"` (CLIP/SigLIP text search) or click any bounding box in the Lightbox → **Find Similar Objects** to hunt down rare failure cases across the whole dataset.

---

## Step 6 — Version Your Dataset Like Git (**Sidebar → `Versioning & VCS`**)

1. Click **`Versioning & VCS`** under **DATA ENGINE**.
2. Under **Git-Style VisionVCS**:
   - Click **`Stage All`** → enter commit message `v1: initial dock_a frames + Grounding DINO boxes` → click **`Commit`** (writes immutable SHA-256 blobs into the CAS store).
   - Tag this baseline: click **`Create Tag`** → `v1.0-baseline`.
3. Create a fix branch before cleaning night-shift misses:
   - Click **`New Branch`** → `fix/night-pedestrians` → switch to it.
   - Fix mislabeled boxes (or send low-confidence crops to **`Review, Train & Plugins`** for human review) and commit `Fix missed dark-shift pedestrians`.
4. Click **`Semantic Diff`** between `main` and `fix/night-pedestrians` to view exact **added / removed / moved (IoU) / relabeled bounding-box diffs** before clicking **`Merge Branch`** into `main`.

---

## Step 7 — Build a Zero-Leakage Train/Val/Test Split & Export (**Sidebar → `Dataset & QC`**)

1. Click **`Dataset & QC`** under **DATA ENGINE**.
2. Click **`Run Dataset QC`** to verify class balance, corrupt files, duplicate clusters, and resolution anomalies.
3. Under **Smart Dataset Split**:
   - Select **Grouping Mode:** `Source Video / Camera ID` (ensures consecutive frames from `dock_a_night.mp4` NEVER leak across `train` and `val` — `0.00%` leakage guaranteed!).
   - Choose either percentage (`80 / 10 / 10`) or **Fixed Val/Test Budget** (e.g. `1000` val / `1000` test for large datasets).
   - Enable **Named Golden Evaluation Slices** (e.g. `night_glare`, `tiny_objects`) so future models are regression-tested on your hardest scenes.
4. Click **`Export Dataset`** → pick your external trainer format (**YOLO**, **COCO**, **Pascal VOC**, **CVAT XML**, **OBB**, **TFRecord**, **WebDataset `.tar`**, or **Lance**).

---

## Step 8 — Train Externally, Then Run TIDE Diagnostics, Safe RSI & Calibration (**Sidebar → `Model Evaluation`**)

1. Hand your frozen `v1.0-baseline` snapshot to your external trainer (PyTorch, RF-DETR, YOLO, Hugging Face — or dispatch automatically from **`Review, Train & Plugins → External Training`**).
2. Return to **`Model Evaluation`** under **AI & DEPLOYMENT** and upload/register **Model A** (baseline predictions) and **Model B** (new run predictions).
3. Inspect the **TIDE Error Decomposition** bar chart (`Cls`, `Loc`, `Both`, `Dupe`, `Bkg`, `Miss`) and **Confusion Matrix**:
   - **Click any TIDE error bar or Confusion Matrix cell** to jump straight into **`Dataset Catalog`** filtered to those exact failing images!
4. Run **Safe Deterministic RSI Optimizer** (grid-searches optimal confidence / NMS IoU / class thresholds on validation slices without mutating code) and **Temperature Scaling Calibration** so confidence scores reflect true empirical precision.

---

## Step 9 — Export & Quantize for Edge Deployment (**Sidebar → `Conversion Studio`**)

1. Click **`Conversion Studio`** under **AI & DEPLOYMENT**.
2. Select your trained `.onnx` / checkpoint file inside `models/`.
3. Choose **Mixed-Precision Static INT8 PTQ**:
   - OcuCycle automatically detects and keeps sensitive terminal detection head nodes in **FP32/FP16** while quantizing backbone conv layers to **INT8** (~3–4× smaller, `> 0.999` cosine parity).
4. Review the **Parity Report** (FP32 vs. INT8 cosine similarity, max abs error, latency speedup) and export the verified edge artifact for deployment.
