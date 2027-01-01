"""Example 04 — Foundation Auto-Labeling Registry, 8-Format Lossless Interop, Lance & PyTorch Dataset.

When to use:
  Inspect installed foundation models (SAM 2, Depth Anything V2, Grounding DINO, RT-DETR),
  convert datasets losslessly across Pascal VOC, CVAT XML, Cityscapes, TFRecords, OBB,
  Keypoints/Pose, Semantic Masks, and Hugging Face Parquet, export Lance/Arrow bundles,
  and consume directly in PyTorch / Arrow / WebDataset via `OcuCycleDataset`.

Run locally:
  python examples/04_auto_labeling_formats_and_pytorch.py

Studio UI Walkthrough (Click-by-Click):
  - examples/gui_walkthroughs/04_ai_studios_segment_depth_detect_ui.md
  - examples/gui_walkthroughs/01_end_to_end_object_detection_ui.md

CLI equivalents:
  ocucycle export-format --format pascal_voc --out ./exports/voc
  ocucycle lance-export --out ./exports/lance_bundle
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from ocucycle import OcuCycleDataset, OcuCycleSample
from ocucycle.api.app import create_app
from ocucycle.config import Settings
from ocucycle.core.datasets.formats import (
    export_cvat_xml,
    export_obb_dataset,
    export_pascal_voc_dir,
    export_tfrecord,
    import_cvat_xml,
    import_obb_dataset,
    import_pascal_voc_dir,
    import_tfrecord,
)


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="ocucycle_ex04_") as td:
        root = Path(td)
        cfg = Settings(
            input_root=root / "input",
            output_root=root / "output",
            state_dir=root / "state",
            models_dir=root / "models",
        )
        cfg.ensure_local_dirs()
        img_dir = cfg.output_root / "ds"
        img_dir.mkdir(parents=True, exist_ok=True)
        img_path = img_dir / "scene_01.jpg"
        Image.new("RGB", (640, 480), color=(70, 95, 130)).save(img_path)

        client = TestClient(create_app(cfg))

        # 1. Inspect honest runtime foundation model & conversion capability registry
        models = client.get("/api/v1/models").json()["models"]
        conv = client.get("/api/v1/conversion/capabilities").json()
        model_names = [m.get("model_id") or m.get("name") or str(m) for m in models[:6]]
        print(f"[1] Registered Foundation Models ({len(models)} total): {model_names}")
        print(f"    Conversion runtimes: { {k: conv.get(k) for k in ('torch', 'onnx', 'onnxruntime', 'cuda') if k in conv} }")

        # 2. Lossless multi-format export & round-trip import (VOC, CVAT XML, TFRecord, OBB)
        canonical_samples = {
            "scene_01.jpg": {
                "width": 640,
                "height": 480,
                "annotations": [
                    {"label": "forklift", "bbox_xyxy": [100.0, 120.0, 320.0, 360.0], "confidence": 0.96},
                    {"label": "worker", "bbox_xyxy": [380.0, 150.0, 460.0, 390.0], "confidence": 0.92},
                ],
            }
        }
        ontology = {"classes": [{"id": 0, "name": "forklift"}, {"id": 1, "name": "worker"}]}

        voc_dir = root / "exports" / "pascal_voc"
        export_pascal_voc_dir(canonical_samples, voc_dir)
        voc_back, _ = import_pascal_voc_dir(voc_dir)
        print(f"[2a] Pascal VOC round-trip boxes: {len(voc_back['scene_01.jpg']['annotations'])}")

        cvat_xml = export_cvat_xml(canonical_samples, ontology)
        cvat_back, _ = import_cvat_xml(cvat_xml)
        print(f"[2b] CVAT XML 1.1 round-trip boxes: {len(cvat_back['scene_01.jpg']['annotations'])}")

        tfrec_path = root / "exports" / "dataset.tfrecord"
        export_tfrecord(canonical_samples, ontology, tfrec_path)
        tf_back, _ = import_tfrecord(tfrec_path, ontology=ontology)
        print(f"[2c] Pure-Python CRC32C TFRecord round-trip samples: {len(tf_back)}")

        obb_samples = {
            "scene_01.jpg": {
                "width": 640,
                "height": 480,
                "annotations": [
                    {
                        "kind": "rotated_box",
                        "class_name": "pallet",
                        "rotated_box": {"cx": 300.0, "cy": 240.0, "w": 120.0, "h": 60.0, "angle_deg": 28.5},
                    }
                ],
            }
        }
        obb_ont = {"classes": [{"id": 0, "name": "pallet"}]}
        obb_dir = root / "exports" / "obb_yolo"
        export_obb_dataset(obb_samples, obb_ont, obb_dir)
        obb_back, _ = import_obb_dataset(obb_dir)
        print(f"[2d] Rotated OBB round-trip angle: {obb_back['scene_01.jpg']['annotations'][0]['rotated_box']['angle_deg']} deg")

        # 3. Unified Multimodal Lance / Arrow Parquet Export via REST API
        lance_res = client.post(
            "/api/v1/v3/interop/lance/export",
            json={"project_id": "default", "root_alias": "output", "parent_dir": "ds", "output_relative_dir": "lance_bundle"},
        )
        assert lance_res.status_code == 200, lance_res.text
        lb = lance_res.json()
        print(f"[3] Lance/Arrow bundle exported: rows={lb.get('rows_exported', lb.get('row_count'))} -> {lb.get('output_dir') or lb.get('table_path')}")

        # 4. Ergonomic PyTorch / Arrow / WebDataset loader via `OcuCycleDataset`
        ds = OcuCycleDataset.from_samples(
            [
                OcuCycleSample(
                    sample_id="scene_01",
                    relative_path="ds/scene_01.jpg",
                    image_path=img_path,
                    split="train",
                    width=640,
                    height=480,
                    label_state="labeled",
                    annotations=canonical_samples["scene_01.jpg"]["annotations"],
                )
            ]
        )
        arrow_tbl = ds.to_arrow_table()
        print(f"[4] OcuCycleDataset len={len(ds)} | Arrow rows={arrow_tbl.num_rows} | classes={ds.class_counts()}")
        print("SUCCESS: Example 04 completed cleanly.")


if __name__ == "__main__":
    main()
