# GUI Walkthrough 03 — Scale, Versioning, Embeddings & Post-Training Curation Studios

> **Covers Sidebar Sections:** `Dataset Catalog` · `Versioning & VCS` · `Embeddings & 1-Shot` · `Data Curation & SFT`
>
> **Real-World Scenario:** Managing 500k+ images across local disk and S3/MinIO, cross-filtering failure slices in < 10 ms with DuckDB, lassoing outlier clusters on a 2D embedding map, redacting PII faces/plates, versioning splits like Git, and exporting Multimodal SFT & DPO/RLHF datasets.
>
> **Matching Code Examples:** [`examples/02_catalog_duckdb_overlays_and_embeddings.py`](../02_catalog_duckdb_overlays_and_embeddings.py) · [`examples/03_vision_vcs_splits_and_pipelines.py`](../03_vision_vcs_splits_and_pipelines.py) · [`examples/04_formats_lance_and_migrators.py`](../04_formats_lance_and_migrators.py) · [`examples/06_sft_rlhf_grpo_pii_and_curation.py`](../06_sft_rlhf_grpo_pii_and_curation.py)

---

## 1. Million-Scale Dataset Catalog & DuckDB Analytics (**Sidebar → `Dataset Catalog`**)

1. **Index Local Disk or Virtual Cloud Storage (Zero-Copy):**
   - Click **`Scan Catalog`** to stream-index local project files into SQLite WAL (O(1) keyset pagination — stays < 1 ms even at page 10,000!).
   - Or click **`Mount S3 / MinIO`** → enter bucket URI (`s3://my-vision-bucket/cam_data`), prefix, and credentials to browse remote images zero-copy with sharded WebP thumbnails.
2. **Automatic Brain Quality Scoring:**
   - Click **`Compute Quality Scores`** to populate sortable per-image **Blur**, **Brightness**, **Uniqueness**, **Representativeness**, **Hardness**, and **Mistakenness (Label Noise)**.
3. **Live DuckDB Cross-Filtering & Natural-Language-to-SQL:**
   - Click any histogram bar in the left **DuckDB Facets** sidebar (Classes, Split, Blur, Brightness, Box Count) to cross-filter instantaneously (< 10 ms).
   - Type plain English in the **NL-to-SQL Slice Bar** (e.g., `dark rain images with > 3 pedestrians and blur < 25`) — OcuCycle translates it to read-only DuckDB SQL and shows the exact matching slice.
4. **GT vs. Model A vs. Model B Overlays:**
   - Toggle **GT**, **Model A**, and **Model B** boxes/polygons directly on Catalog thumbnails & Lightbox, and slide the **Confidence Threshold** to spot false positives and missed detections.
5. **8-Format Interop, Lance & Cloud `httpfs`:**
   - Click **`Import / Export`** to convert losslessly across **YOLO, COCO, Pascal VOC, CVAT XML, Cityscapes, TFRecords, OBB (Rotated Boxes), 2D Keypoints, Semantic Masks, Hugging Face Parquet, and Lance**.
   - Use the **`httpfs` Cloud SQL** tab to query remote `https://` or `s3://` Parquet manifests without downloading them.

---

## 2. Git-Style Dataset Versioning (**Sidebar → `Versioning & VCS`**)

1. **Atomic Commits & Branches (VisionVCS):**
   - Click **`Stage Changes`** → write commit message → **`Commit`** (content-addressed SHA-256 blobs — zero duplicate image copies across branches).
   - Click **`New Branch`** (e.g. `exp/hard-negatives`) to experiment safely without modifying `main`.
   - Click **`Tag`** (e.g. `v2.1-gold`) to freeze an immutable training snapshot for external trainers.
2. **Semantic Box/Mask Diff & 3-Way Merge:**
   - Select two refs (`main` vs. `exp/hard-negatives`) and click **`Semantic Diff`**.
   - Review exact added/removed images and moved/relabeled bounding boxes (matched by IoU) before clicking **`3-Way Merge`** (with interactive conflict resolution if both branches edited the same sample).
3. **Multi-Cam Synchronized Episodes:**
   - Switch to the **Episodes** sub-tab to align `cam_front`, `cam_left`, `cam_right`, and `cam_rear` timestamps (`±ms` skew check) and split entire driving/robot episodes atomically.

---

## 3. WebGL/Canvas Embeddings Explorer & One-Shot VLM Judge (**Sidebar → `Embeddings & 1-Shot`**)

1. **1M-Point Canvas Embeddings Map + Freehand Lasso:**
   - Click **`Build Embeddings & Index`** (stores disk-backed FAISS IVF-PQ / HNSW or mmap IVF-BLAS vector index).
   - Pick projection (**PCA**, **UMAP**, or **t-SNE**) and hover points for instant WebP thumbnail previews.
   - Click the **Lasso Tool**, draw freehand around an outlier or night-glare cluster, and click **`Tag Selection`**, **`Filter in Catalog`**, **`Cut VisionVCS Branch`**, or **`Export Slice`**.
2. **Zero-Shot Text & Object-Crop Similarity Search:**
   - Type a text query (CLIP / SigLIP) or click a crop to find visually similar objects across the project in < 15 ms.
3. **One-Shot Visual Exemplar + VLM Judge:**
   - Switch to the **One-Shot Proposer** tab → draw **1–3 positive boxes** (and optional negative boxes) on a single reference frame to bootstrap visual proposals across unlabeled frames.
   - Optionally enable the **VLM Judge** (local Ollama / vLLM or Gemini) to automatically accept true hits and reject look-alike false positives before exporting to RF-DETR / YOLO.

---

## 4. Data Curation, PII Redaction, WebDataset Shards & SFT / RLHF (**Sidebar → `Data Curation & SFT`**)

1. **PII Redaction with Compliance Receipt:**
   - Open the **PII Redaction** panel → select faces / license plates blur or pixelate mode → click **`Run Redaction`**. OcuCycle writes redacted copies plus a SHA-256 tamper-evident compliance receipt to the audit log.
2. **WebDataset `.tar` Sharding & Weighted Mixtures:**
   - Open **Sharding & Mixtures** → configure shard size (e.g. `1000` samples/tar) and domain mixture weights (e.g. `60% highway`, `25% night`, `15% rain`) to produce deterministic streaming `.tar` shards for PyTorch/WebDataset trainers.
3. **Multimodal SFT Hygiene Gate & Blind Elo RLHF-V / DPO Arena:**
   - Switch to **SFT Packager** → run the **Hygiene Gate** (catches broken images, empty turns, JSON-Schema violations, and VLM count hallucinations) and export `openai_messages`, `sharegpt`, or `llava` JSONL.
   - Switch to **RLHF-V Arena** → compare anonymized **Model A** vs. **Model B** outputs side-by-side, vote (`A`, `B`, `Tie`, `Both Bad`), inspect live **Elo ratings** & **Cohen's κ** inter-rater agreement, and export directly to **TRL DPO / KTO / Reward-Model JSONL** (or **RLVR / GRPO** verifiable-reward packs).
