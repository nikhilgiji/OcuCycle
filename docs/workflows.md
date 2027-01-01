# Workflows & Studio UI Walkthroughs Guide

Want a full click-by-click GUI tutorial showing **which sidebar tab to open first, second, and third** in real computer vision projects? Start with our **7 Studio UI Walkthroughs** in [`examples/gui_walkthroughs/`](https://github.com/nikhilgiji/OcuCycle/tree/main/examples/gui_walkthroughs):

| Studio Section | Click-by-Click GUI Walkthrough | Runnable Python Example (`from ocucycle...`) |
| :--- | :--- | :--- |
| **Complete Lifecycle (Start Here!)** | [**01 — End-to-End Object Detection in the Studio UI**](https://github.com/nikhilgiji/OcuCycle/blob/main/examples/gui_walkthroughs/01_end_to_end_object_detection_ui.md) | [`01_workspaces_video_image_pipelines.py`](https://github.com/nikhilgiji/OcuCycle/blob/main/examples/01_workspaces_video_image_pipelines.py) |
| **Data Engine** (`Overview`, `Video Studio`, `Image Studio`, `Dataset & QC`, `Pipelines & Files`) | [**02 — Data Engine UI Walkthrough**](https://github.com/nikhilgiji/OcuCycle/blob/main/examples/gui_walkthroughs/02_data_engine_video_image_dataset_pipelines_ui.md) | [`01_workspaces_video_image_pipelines.py`](https://github.com/nikhilgiji/OcuCycle/blob/main/examples/01_workspaces_video_image_pipelines.py) |
| **Scale & Curation** (`Dataset Catalog`, `Versioning & VCS`, `Embeddings & 1-Shot`, `Data Curation & SFT`) | [**03 — Scale, VisionVCS, Embeddings & Curation UI Walkthrough**](https://github.com/nikhilgiji/OcuCycle/blob/main/examples/gui_walkthroughs/03_scale_catalog_vcs_embeddings_curation_ui.md) | [`02_catalog_duckdb_clip_embeddings.py`](https://github.com/nikhilgiji/OcuCycle/blob/main/examples/02_catalog_duckdb_clip_embeddings.py) · [`03_visionvcs_branching_diff_merge.py`](https://github.com/nikhilgiji/OcuCycle/blob/main/examples/03_visionvcs_branching_diff_merge.py) · [`06_sft_rlvr_grpo_dpo_pii_redaction.py`](https://github.com/nikhilgiji/OcuCycle/blob/main/examples/06_sft_rlvr_grpo_dpo_pii_redaction.py) |
| **AI Studios** (`Auto Segment`, `Auto Depth`, `Auto Detect`) | [**04 — AI Studios UI Walkthrough**](https://github.com/nikhilgiji/OcuCycle/blob/main/examples/gui_walkthroughs/04_ai_studios_segment_depth_detect_ui.md) | [`04_auto_labeling_formats_and_pytorch.py`](https://github.com/nikhilgiji/OcuCycle/blob/main/examples/04_auto_labeling_formats_and_pytorch.py) |
| **Inference & Evaluation** (`Live Inference & Metrics`, `Model Evaluation`, `Conversion Studio`) | [**05 — Live Inference, Evaluation & Conversion UI Walkthrough**](https://github.com/nikhilgiji/OcuCycle/blob/main/examples/gui_walkthroughs/05_inference_evaluation_conversion_ui.md) | [`05_model_evaluation_tide_parity_flicker.py`](https://github.com/nikhilgiji/OcuCycle/blob/main/examples/05_model_evaluation_tide_parity_flicker.py) |
| **Team & Operations** (`Review, Train & Plugins`, `Agent & MCP`, `Integrations Hub`, `Jobs & Gallery`) | [**06 — Team Review, Plugins, Agent & Integrations UI Walkthrough**](https://github.com/nikhilgiji/OcuCycle/blob/main/examples/gui_walkthroughs/06_team_review_plugins_agent_integrations_ui.md) | [`07_team_review_multicam_training_plugins.py`](https://github.com/nikhilgiji/OcuCycle/blob/main/examples/07_team_review_multicam_training_plugins.py) · [`09_integrations_s3_labelstudio_mlflow_hf_sql_httpfs.py`](https://github.com/nikhilgiji/OcuCycle/blob/main/examples/09_integrations_s3_labelstudio_mlflow_hf_sql_httpfs.py) · [`10_agent_mcp_byom_and_sdk_parity.py`](https://github.com/nikhilgiji/OcuCycle/blob/main/examples/10_agent_mcp_byom_and_sdk_parity.py) |
| **3D Spatial & Scale** (`3D Spatial & Ray Cluster`) | [**07 — 3D Spatial LiDAR & Ray Cluster UI Walkthrough**](https://github.com/nikhilgiji/OcuCycle/blob/main/examples/gui_walkthroughs/07_3d_spatial_lidar_and_ray_ui.md) | [`08_spatial3d_lidar_mcap_and_ray_scale.py`](https://github.com/nikhilgiji/OcuCycle/blob/main/examples/08_spatial3d_lidar_mcap_and_ray_scale.py) |

---

## Video Studio
- **Inputs:** Browse any subfolder inside `OCUCYCLE_INPUT_ROOT` or upload videos directly via `+ Upload Video(s)`.
- **Sampling Modes:**
  - `every_nth`: Extracts every Nth decoded frame with configurable offset.
  - `fps`: Presentation-time sampling at a target frames-per-second rate.
- **Outputs:** Every run writes atomically via a staging folder and produces `manifest.json`, `manifest.csv`, and `COMPLETE.json`.

## Image Studio
- **Visual Selection:** Displays lazy-loaded thumbnails from `output` or `input`.
- **Transforms:** EXIF auto-orientation, Resize (`none`, `exact`, `fit`, `letterbox`), Rotate (`0°/90°/180°/270°`), Flip H/V, Color (`keep`/`RGB`/`grayscale`), and Format (`JPG`/`PNG`/`WEBP`).
- **Coordinate Provenance:** Records `orig_width`, `orig_height`, `scale_x`, `scale_y`, `pad_left`, and `pad_top` per image in `manifest.json` so downstream annotations map cleanly back to original coordinates.

## Dataset Builder & QC
- **Source-Grouped Splits:** Groups frames by source video stem (e.g., `vidA_0001.jpg`, `vidA_0002.jpg`) so frames from the same video never leak across `train`, `val`, and `test`. Writes `split_manifest.json` and `split_manifest.csv` without duplicating image files.
- **Dataset QC:** Checks every image for unreadable/corrupt bytes, exact SHA-256 duplicates, and low edge-variance sharpness/blur.

## Pipelines & Safe File Manager
- **4-Stage Pipeline:** Chains `video.extract → image.transform → dataset.qc → dataset.split` deterministically and saves `pipeline_manifest.json`.
- **Safe Batch Rename:** Always generates a dry-run preview plan first, blocks execution if any filename collision exists, and performs two-phase atomic renames.

## Auto Segment, Depth & Detect + Label Studio Export
- Exposes honest runtime capability registries (`GET /api/v1/models`, `/api/v1/depth/models`, `/api/v1/detection/models`) and exports canonical polygon/box predictions to COCO, YOLO, Pascal VOC, CVAT, Cityscapes, TFRecord, OBB, Lance, and Label Studio's normalized `[0, 100]` JSON format (`POST /api/v1/exports/label-studio`).

## Live Inference, Model Evaluation & Conversion Studio
- Detects installed `torch`, `onnx`, `onnxruntime`, `tensorrt`, and `cuda` runtimes (`GET /api/v1/conversion/capabilities`), provides `export_torch_to_onnx_and_verify(...)` and Static INT8 PTQ with numerical parity checks, and diagnoses model regressions via TIDE, Slice Regression Matrix, Safe RSI, and Shadow Mode.
