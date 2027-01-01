# OcuCycle Studio UI Walkthroughs, Examples & Cookbooks (`examples/`)

Start in the **OcuCycle Web Studio GUI** with our click-by-click walkthroughs (no code required), or jump straight into self-contained Python (`from ocucycle...`) scripts and Jupyter notebooks.

Every walkthrough and script is **100% Apache-2.0, self-hosted, and offline-capable**.

---

## Part 1 — Step-by-Step Studio UI Walkthroughs (Start Here!)

New to OcuCycle? Follow these **click-by-click GUI tutorials** showing **exactly which sidebar tab to open first, second, and third**, what settings to pick, and how real computer vision teams use every Studio section:

| # | Studio UI Walkthrough | Sidebar Tabs Covered | Best Real-World Use Case |
|---:|---|---|---|
| **01** | [**End-to-End Object Detection in the Studio UI**](gui_walkthroughs/01_end_to_end_object_detection_ui.md) | `Overview` → `Video Studio` → `Dataset & QC` → `Auto Detect` → `Dataset Catalog` → `Versioning & VCS` → `Review & Train` → `Model Evaluation` → `Conversion Studio` | **Flagship full lifecycle:** Turn raw warehouse/factory/street videos into a verified, INT8-quantized production object detector |
| **02** | [**Data Engine: Video, Image, Dataset QC & Pipelines UI**](gui_walkthroughs/02_data_engine_video_image_dataset_pipelines_ui.md) | `Overview` · `Video Studio` · `Image Studio` · `Dataset & QC` · `Pipelines & Files` | Extract crisp frames from dashcams/CCTV, run EXIF-safe resizing, remove duplicates/blur, build zero-leakage splits, and run atomic batch renames |
| **03** | [**Scale: Dataset Catalog, VisionVCS, Embeddings & Curation UI**](gui_walkthroughs/03_scale_catalog_vcs_embeddings_curation_ui.md) | `Dataset Catalog` · `Versioning & VCS` · `Embeddings & 1-Shot` · `Data Curation & SFT` | Index 1M+ images, cross-filter with DuckDB NL-to-SQL, branch/diff/merge labels in Git-for-Datasets, run 1-Shot visual search, redact PII, and package SFT/DPO/GRPO sets |
| **04** | [**AI Studios: Auto Segment, Auto Depth & Auto Detect UI**](gui_walkthroughs/04_ai_studios_segment_depth_detect_ui.md) | `Auto Segment` · `Auto Depth` · `Auto Detect` | Zero-shot promptable masks (`SAM 2`), metric depth maps (`Depth Anything V2`), open-vocabulary box detection (`Grounding DINO` / `RT-DETR`), SAHI+WBF small-object tiling, and mask cleanup |
| **05** | [**Live Inference, Model Evaluation & Conversion Studio UI**](gui_walkthroughs/05_inference_evaluation_conversion_ui.md) | `Live Inference & Metrics` · `Model Evaluation` · `Conversion Studio` | Stream ONNX inference at real-time FPS, run TIDE error diagnostics & Model A vs. Model B regression gates, tune temperature/thresholds, and export FP16/Static INT8 ONNX with parity verification |
| **06** | [**Team Review, Plugins, Agent/MCP & Integrations Hub UI**](gui_walkthroughs/06_team_review_plugins_agent_integrations_ui.md) | `Review, Train & Plugins` · `Agent & MCP` · `Integrations Hub` · `Jobs & Gallery` | Multi-reviewer maker-checker QA (Cohen's κ), external training dispatch, sandboxed `@ocucycle_operator` plugins, BYOM LLM Copilot with approval gate, and S3/Label Studio/MLflow/HF sync |
| **07** | [**3D Spatial LiDAR Lab & Ray Distributed Compute UI**](gui_walkthroughs/07_3d_spatial_lidar_and_ray_ui.md) | `3D Spatial & Ray Cluster` | Inspect `.pcd`/`.ply`/`.las` point clouds in WebGL2, stream MCAP/ROS2 episodes, audit LiDAR-camera calibration, run 6-DOF Kalman tracking, and distribute compute across Ray workers |

---

## Part 2 — Runnable Python SDK & REST API Examples (`from ocucycle...`)

Every script below runs locally in seconds against a real in-process OcuCycle workspace (`FastAPI` + `SQLite WAL` + `DuckDB` + `VisionVCS`) with **zero external API keys**:

| # | Python Script | Features & Integrations Covered | Matching Studio UI Guide | Run Command |
|---:|---|---|---|---|
| **01** | [01_workspaces_video_image_pipelines.py](01_workspaces_video_image_pipelines.py) | Isolated Projects · GPU & Drive Doctor (`GET /api/v1/devices?verify=true`) · Image Studio EXIF/Resize/WebP · Dataset QC · Source-Grouped Split · Atomic Rename | [Guide 02](gui_walkthroughs/02_data_engine_video_image_dataset_pipelines_ui.md) | `python examples/01_workspaces_video_image_pipelines.py` |
| **02** | [02_catalog_duckdb_clip_embeddings.py](02_catalog_duckdb_clip_embeddings.py) | Million-Scale SQLite WAL Catalog · Embedded DuckDB Facets & NL-to-SQL · Auto Brain Quality Scoring · Text-to-Image Search · PCA/UMAP Embeddings | [Guide 03](gui_walkthroughs/03_scale_catalog_vcs_embeddings_curation_ui.md) | `python examples/02_catalog_duckdb_clip_embeddings.py` |
| **03** | [03_visionvcs_branching_diff_merge.py](03_visionvcs_branching_diff_merge.py) | Git-for-Datasets (`VisionVCS`): CAS (`fsck`/`gc`), `stage`, `commit`, `branch`, `switch`, Semantic Box `diff`, 3-Way `merge`, Immutable `tag`, `checkout`, `revert` | [Guide 03](gui_walkthroughs/03_scale_catalog_vcs_embeddings_curation_ui.md) | `python examples/03_visionvcs_branching_diff_merge.py` |
| **04** | [04_auto_labeling_formats_and_pytorch.py](04_auto_labeling_formats_and_pytorch.py) | Model Registry & Auto-Labeling (`SAM 2`, `Depth Anything V2`, `Grounding DINO`, `RT-DETR`) · 8-Format Lossless Interop · `OcuCycleDataset` PyTorch / WebDataset / Lance | [Guide 04](gui_walkthroughs/04_ai_studios_segment_depth_detect_ui.md) | `python examples/04_auto_labeling_formats_and_pytorch.py` |
| **05** | [05_model_evaluation_tide_parity_flicker.py](05_model_evaluation_tide_parity_flicker.py) | Model A vs. Model B Evaluation: TIDE Diagnostics · Slice Regression Matrix · Label Noise Audit · Temporal Video Flicker Mining · FP32 vs. INT8 Parity CI Gate | [Guide 05](gui_walkthroughs/05_inference_evaluation_conversion_ui.md) | `python examples/05_model_evaluation_tide_parity_flicker.py` |
| **06** | [06_sft_rlvr_grpo_dpo_pii_redaction.py](06_sft_rlvr_grpo_dpo_pii_redaction.py) | Deterministic PII Face/Plate Redaction + SHA-256 Receipt · Multimodal SFT Packager (Qwen-VL / ShareGPT / LLaVA + Hygiene Gate) · RLVR / GRPO · Blind RLHF / DPO Arena | [Guide 03](gui_walkthroughs/03_scale_catalog_vcs_embeddings_curation_ui.md) | `python examples/06_sft_rlvr_grpo_dpo_pii_redaction.py` |
| **07** | [07_team_review_multicam_training_plugins.py](07_team_review_multicam_training_plugins.py) | Multi-Camera Synchronized Episodes · Maker-Checker Review Queues + Cohen's κ · External Training Dispatch (CLI/Docker/Slurm/Modal/RunPod/K8s/GH Actions) · Sandboxed Plugins | [Guide 06](gui_walkthroughs/06_team_review_plugins_agent_integrations_ui.md) | `python examples/07_team_review_multicam_training_plugins.py` |
| **08** | [08_spatial3d_lidar_mcap_and_ray_scale.py](08_spatial3d_lidar_mcap_and_ray_scale.py) | 3D Spatial Lab: `.pcd`/`.ply`/`.las` Point Clouds · 3D Cuboids · BEV Projection · MCAP / nuScenes / Waymo Ring-Buffer Streaming · Ray Distributed Compute | [Guide 07](gui_walkthroughs/07_3d_spatial_lidar_and_ray_ui.md) | `python examples/08_spatial3d_lidar_mcap_and_ray_scale.py` |
| **09** | [09_integrations_s3_labelstudio_mlflow_hf_sql_httpfs.py](09_integrations_s3_labelstudio_mlflow_hf_sql_httpfs.py) | **All External Integrations:** Zero-Copy S3/MinIO/R2/NAS Mounts · Label Studio Push · MLflow Tracking Push · HF Parquet & Hub · SQL Sink · DuckDB `httpfs` · `import-from` Migrators | [Guide 06](gui_walkthroughs/06_team_review_plugins_agent_integrations_ui.md) | `python examples/09_integrations_s3_labelstudio_mlflow_hf_sql_httpfs.py` |
| **10** | [10_agent_mcp_byom_and_sdk_parity.py](10_agent_mcp_byom_and_sdk_parity.py) | **OcuCycle Agent, MCP & Python SDK:** Ollama / vLLM / OpenAI / Gemini (BYOM) · MCP Tool Discovery · Copilot Plan + Approval Gate · `OcuCycle`, `AsyncOcuCycle` & Lazy `OcuCycleView` | [Guide 06](gui_walkthroughs/06_team_review_plugins_agent_integrations_ui.md) | `python examples/10_agent_mcp_byom_and_sdk_parity.py` |

### Run All 10 Python Examples at Once
```bash
for f in examples/[0-9][0-9]_*.py; do python "$f" || exit 1; done
```

---

## Part 3 — 6 Modality-Specific Jupyter Cookbooks (`notebooks/`)

Looking for full end-to-end **Data Prep → External Training Hand-Off → Post-Training Calibration, SAHI+WBF, Static INT8 PTQ, OCR Deskew/Checksum, VLM Schema Audit, 3D Kalman Tracking & Shadow Mode** cookbooks? See **[notebooks/README.md](../notebooks/README.md)** (`01` through `06`).
