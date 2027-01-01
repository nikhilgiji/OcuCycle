# GUI Walkthrough 02 — Data Engine Studios (Overview, Video Studio, Image Studio, Dataset & QC, Pipelines & Files)

> **Covers Sidebar Sections:** `Overview` · `Video Studio` · `Image Studio` · `Dataset & QC` · `Pipelines & Files`
>
> **Real-World Scenario:** Turning 2 hours of raw factory conveyor belt `.mp4` footage into clean, deduplicated, letterbox-resized training splits with automated quality checks and repeatable multi-step pipelines.
>
> **Matching Code Example:** [`examples/01_workspaces_video_image_pipelines.py`](../01_workspaces_video_image_pipelines.py)

---

## 1. Workspaces & Isolated Projects (**Sidebar → `Overview`**)

1. Open **`Overview`** at `http://127.0.0.1:8080`.
2. Click **`+ New Project`**, enter a project name (e.g. `Conveyor Defect Line 4`), click **`Browse`** to anchor it to a local folder or mounted NAS drive, and click **`Create Project`**.
3. Click **`Open Project >`** to switch active context. Use the top-left project dropdown anytime to switch between isolated projects without mixing datasets or jobs.
4. Click **`Change Path`** on a project card whenever you need to relocate a project root cleanly to a larger SSD or NAS volume.

---

## 2. Video Studio (**Sidebar → `Video Studio`**)

1. **Inspect & Extract Frames:**
   - Place `.mp4`/`.mov`/`.mkv` videos into `input/` or click **`Upload Video`**, then click **`Scan Videos`**.
   - Select one or more videos, choose **Sampling Mode**:
     - `Every Nth Frame` (deterministic stride),
     - `Target FPS` (e.g. `2.0 fps`), or
     - `Keyframes / Motion-Gated` (drops static duplicate conveyor frames).
   - Pick output format (`webp`, `jpg`, or `png`), set an output subfolder (e.g. `frames/line4`), and click **`Run Extraction`**.
2. **Side-by-Side Hard-Frame Extraction (Compare Raw vs. Predicted Video):**
   - Switch to the **Compare & Hard-Frame** panel inside **`Video Studio`**.
   - Pick a raw video + a model prediction overlay video, scrub to a failure timestamp (e.g. `00:14.25`), enter a failure tag (`missed_scratch`), and click **`Extract Synced Hard Frame`** to save the exact full-res frame straight into your hard-mining folder.

---

## 3. Image Studio (**Sidebar → `Image Studio`**)

1. Select root **`output`** and folder `frames/line4`, then click **`Load Frames`**.
2. Browse the responsive image grid, inspect image resolution/size metadata, and open any frame in the **Lightbox**.
3. **Batch Transforms & Tiling:**
   - **Letterbox Resize:** Set target `640 × 640` (or `1024 × 1024`) — preserves aspect ratio with exact inverse coordinate mapping metadata (`transform_meta.json`).
   - **High-Res Tiling (SAHI Prep):** Split 4K inspection images into overlapping `512 × 512` tiles (e.g. `20%` overlap) for tiny-defect detection, with seamless raised-cosine feather stitching later.
   - **Seeded Offline Augmentation:** Generate deterministic horizontal flips, brightness/contrast shifts, 4-image Mosaic, MixUp, Copy-Paste, or angle-safe OBB rotations with a fixed seed (`seed=42`).
4. Click **`Run Transform`** to process asynchronously via the durable worker.

---

## 4. Dataset & QC (**Sidebar → `Dataset & QC`**)

1. **Automated Quality Control (Dataset Doctor):**
   - Select your image/dataset folder and click **`Run Dataset QC`**.
   - Review the health dashboard: corrupt image count, resolution variance, blurry/overexposed outliers, exact/near-duplicate clusters, and class imbalance warnings.
2. **Zero-Leakage Smart Splitting:**
   - Under **Dataset Split**, enable **Group by Source Video / Entity / Geo-Fence** so consecutive frames from the same belt run never cross `train` and `val`.
   - Set either percentages (`80/10/10`) or **Fixed Val/Test Counts** (`val=500`, `test=500`), optionally check **Iterative Multi-Label Stratification** for multi-defect tags, and click **`Build Split`**.
   - Confirm **`Cross-Split Leakage: 0.00%`** in the split summary before exporting.

---

## 5. Pipelines & Safe File Manager (**Sidebar → `Pipelines & Files`**)

1. **Sequential Pipelines (Zero-Code Automation):**
   - Open the **Pipelines** tab → click **`+ New Pipeline`** (or load a built-in Preset).
   - Chain steps in order: `1. Extract Video Frames (2 fps)` → `2. Letterbox Resize (640x640)` → `3. Dataset QC` → `4. Grouped Split (80/10/10)`.
   - Click **`Save Pipeline`** (automatically versioned so you can diff/rollback DAG changes) and click **`Run Pipeline`**.
2. **Safe File Manager (Dry-Run Batch Rename & Cleanup):**
   - Switch to the **File Manager** tab to browse `input/` and `output/` safely within approved project roots.
   - Use **Batch Rename** (`prefix`, `zero-padded index`, `sanitize spaces`): click **`Preview Dry-Run`** first to verify every source → target mapping (with case-insensitive collision protection) before clicking **`Execute Rename`**.
