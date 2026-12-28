"""Comprehensive Tests for Stage 2 Wave 2B — Canvas UMAP/t-SNE + Lasso, Disk Vector Index,
Zero-Shot Text & Object Patch Search, Lance Columnar Export, DuckDB httpfs & 8-Format Round-Trip Interop."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from visionops.api.app import create_app
from visionops.config import Settings
from visionops.core.datasets.formats import (
    corners_to_obb,
    export_cityscapes_dir,
    export_cvat_xml,
    export_hf_dataset_parquet,
    export_keypoints_coco,
    export_obb_dataset,
    export_pascal_voc_dir,
    export_semantic_masks,
    export_tfrecord,
    import_cityscapes_dir,
    import_cvat_xml,
    import_hf_dataset_parquet,
    import_keypoints_coco,
    import_obb_dataset,
    import_pascal_voc_dir,
    import_semantic_masks,
    import_tfrecord,
    obb_to_corners,
)
from visionops.vision_cli import run_cli


def _make_settings(tmp_path: Path) -> Settings:
    in_dir = tmp_path / "input"
    out_dir = tmp_path / "output"
    st_dir = tmp_path / "state"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    st_dir.mkdir(parents=True, exist_ok=True)
    return Settings(
        input_root=in_dir,
        output_root=out_dir,
        state_dir=st_dir,
    )


def _create_color_image(path: Path, rgb: tuple[int, int, int], patch_rgb: tuple[int, int, int] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (160, 120), rgb)
    if patch_rgb is not None:
        dr = ImageDraw.Draw(im)
        dr.rectangle([20, 20, 90, 90], fill=patch_rgb)
    im.save(path, format="JPEG", quality=92)


def test_canvas_projections_disk_vector_index_text_patch_search_and_lasso(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    out = cfg.output_root
    # Create distinct visual scenes across multiple folders
    _create_color_image(out / "cars" / "red_car_1.jpg", (225, 32, 32), (245, 220, 40))
    _create_color_image(out / "cars" / "red_car_2.jpg", (215, 42, 42), (240, 210, 45))
    _create_color_image(out / "night" / "dark_ped_1.jpg", (18, 22, 36), (30, 180, 90))
    _create_color_image(out / "night" / "dark_ped_2.jpg", (22, 26, 40), (32, 175, 85))
    _create_color_image(out / "sky" / "blue_sky_1.jpg", (35, 115, 235), (240, 240, 245))
    _create_color_image(out / "grass" / "green_field_1.jpg", (35, 165, 65), (210, 140, 50))

    app = create_app(cfg)
    client = TestClient(app)

    # 1. Scan catalog + index embeddings -> builds persistent disk vector index
    assert client.post("/api/v1/v3/catalog/scan", json={"project_id": "default", "root_alias": "output"}).status_code == 200
    idx_res = client.post("/api/v1/v3/similarity/index", json={"project_id": "default", "root_alias": "output"})
    assert idx_res.status_code == 200
    idx_body = idx_res.json()["index"]
    assert idx_body["computed"] == 6
    assert idx_body["vector_index_backend"] in {"mmap_blas", "mmap_ivf_blas", "faiss_flat", "faiss_hnsw", "faiss_ivfpq"}
    assert idx_body["vector_index_disk_bytes"] > 0

    # 2. Verify warm-start persistent disk index status
    st_res = client.get("/api/v1/v3/similarity/index-status?project_id=default")
    assert st_res.status_code == 200
    st = st_res.json()
    assert st["vector_count"] == 6
    assert st["dim"] == 128
    assert st["warm_hit"] is True

    # 3. Verify PCA, UMAP, and t-SNE projections + disk caching
    for method in ("pca", "umap", "tsne"):
        r1 = client.get(f"/api/v1/v3/similarity/scatter?project_id=default&method={method}&color_by=folder&limit=10000")
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["count"] == 6
        assert d1["method"] == method
        assert d1["unique_groups"] == 4
        assert all(-1.01 <= p["x"] <= 1.01 and -1.01 <= p["y"] <= 1.01 for p in d1["points"])

        # Second call hits disk cache immediately
        r2 = client.get(f"/api/v1/v3/similarity/scatter?project_id=default&method={method}&color_by=folder&limit=10000")
        assert r2.status_code == 200
        assert r2.json()["cached"] is True

    # 4. Auto-score quality so brightness/blur cues exist, then test Zero-Shot Text-to-Image search
    assert client.post("/api/v1/v3/analytics/quality/score", json={"project_id": "default"}).status_code == 200

    red_res = client.post("/api/v1/v3/similarity/text-search", json={"project_id": "default", "query_text": "red car", "top_k": 5})
    assert red_res.status_code == 200
    red_hits = red_res.json()["results"]
    assert len(red_hits) >= 2
    assert red_hits[0]["relative_path"].startswith("cars/red_car_")

    dark_res = client.post("/api/v1/v3/similarity/text-search", json={"project_id": "default", "query_text": "dark night", "top_k": 5})
    assert dark_res.status_code == 200
    assert dark_res.json()["results"][0]["relative_path"].startswith("night/dark_ped_")

    # 5. Ingest GT object boxes so Object/Patch Similarity Search matches similar object crops!
    run_payload = {
        "project_id": "default",
        "run_name": "patch_eval_run",
        "model_name": "rtdetr_v2",
        "gt_by_sample": {
            "cars/red_car_1.jpg": [{"label": "badge", "box_xyxy": [20, 20, 90, 90]}],
            "cars/red_car_2.jpg": [{"label": "badge", "box_xyxy": [20, 20, 90, 90]}],
            "night/dark_ped_1.jpg": [{"label": "pedestrian", "box_xyxy": [20, 20, 90, 90]}],
        },
        "preds_by_sample": {
            "cars/red_car_1.jpg": [{"label": "badge", "box_xyxy": [20, 20, 90, 90], "score": 0.95}],
            "cars/red_car_2.jpg": [{"label": "badge", "box_xyxy": [20, 20, 90, 90], "score": 0.94}],
            "night/dark_ped_1.jpg": [{"label": "pedestrian", "box_xyxy": [20, 20, 90, 90], "score": 0.92}],
        },
    }
    assert client.post("/api/v1/v3/analytics/eval-runs", json=run_payload).status_code == 201

    patch_res = client.post(
        "/api/v1/v3/similarity/patch-search",
        json={
            "project_id": "default",
            "relative_path": "cars/red_car_1.jpg",
            "box_xyxy": [20, 20, 90, 90],
            "search_scope": "patches_only",
            "top_k": 5,
        },
    )
    assert patch_res.status_code == 200
    patch_body = patch_res.json()
    assert patch_body["patches_searched"] >= 2
    assert patch_body["results"][0]["match_type"] == "object_patch"
    assert patch_body["results"][0]["relative_path"] == "cars/red_car_2.jpg"
    assert patch_body["results"][0]["cosine_similarity"] > 0.9

    # 6. Lasso-to-Action: tag_outliers, export_json & cut_vcs_branch
    tag_res = client.post(
        "/api/v1/v3/similarity/lasso-action",
        json={
            "project_id": "default",
            "relative_paths": ["night/dark_ped_1.jpg", "night/dark_ped_2.jpg"],
            "action": "tag_outliers",
            "tag_name": "night_cluster",
        },
    )
    assert tag_res.status_code == 200
    assert tag_res.json()["tagged_count"] == 2

    exp_res = client.post(
        "/api/v1/v3/similarity/lasso-action",
        json={
            "project_id": "default",
            "relative_paths": ["night/dark_ped_1.jpg", "night/dark_ped_2.jpg"],
            "action": "export_json",
            "tag_name": "night_cluster",
        },
    )
    assert exp_res.status_code == 200
    assert Path(exp_res.json()["output_path"]).is_file()

    vcs_res = client.post(
        "/api/v1/v3/similarity/lasso-action",
        json={
            "project_id": "default",
            "relative_paths": ["night/dark_ped_1.jpg", "night/dark_ped_2.jpg"],
            "action": "cut_vcs_branch",
            "branch_name": "lasso-night-subset",
        },
    )
    assert vcs_res.status_code == 200
    assert vcs_res.json()["branch"] == "lasso-night-subset"
    assert vcs_res.json()["staged_count"] == 2
    assert vcs_res.json()["commit_id"]


def test_all_eight_dataset_formats_lossless_round_trip(tmp_path: Path) -> None:
    """Strict geometry & metadata round-trip tests across VOC, CVAT, Cityscapes, TFRecord, OBB, Keypoints, Masks & HF Parquet."""
    ontology = {
        "classes": [
            {"class_id": "cls_car", "name": "car"},
            {"class_id": "cls_person", "name": "person"},
            {"class_id": "cls_ship", "name": "ship"},
        ]
    }

    # 1) Pascal VOC XML
    voc_samples = {
        "street/frame_01.jpg": {
            "width": 640,
            "height": 480,
            "label_state": "annotated",
            "annotations": [
                {
                    "kind": "bbox",
                    "class_name": "car",
                    "bbox_xyxy": [10.5, 20.25, 210.75, 180.5],
                    "attributes": {"difficult": True, "truncated": False, "pose": "Left"},
                }
            ],
        }
    }
    voc_dir = tmp_path / "voc"
    export_pascal_voc_dir(voc_samples, voc_dir)
    voc_rt, _ = import_pascal_voc_dir(voc_dir)
    assert "street/frame_01.jpg" in voc_rt
    assert voc_rt["street/frame_01.jpg"]["annotations"][0]["bbox_xyxy"] == [10.5, 20.25, 210.75, 180.5]
    assert voc_rt["street/frame_01.jpg"]["annotations"][0]["attributes"]["difficult"] is True

    # 2) CVAT XML 1.1 (bbox + rotated_box + polygon + keypoints + classification)
    cvat_samples = {
        "multi_01.jpg": {
            "width": 800,
            "height": 600,
            "label_state": "annotated",
            "annotations": [
                {"kind": "bbox", "class_name": "car", "bbox_xyxy": [50.0, 60.0, 200.0, 180.0]},
                {"kind": "rotated_box", "class_name": "ship", "rotated_box": {"cx": 300.0, "cy": 250.0, "w": 120.0, "h": 40.0, "angle_deg": 32.5}},
                {"kind": "polygon", "class_name": "car", "polygon": [[10.0, 10.0], [90.0, 15.0], [85.0, 75.0]]},
                {"kind": "keypoints", "class_name": "person", "keypoints": [[100.0, 50.0, 2], [110.0, 90.0, 1], [120.0, 140.0, 2]]},
                {"kind": "classification", "class_name": "car"},
            ],
        }
    }
    cvat_xml = export_cvat_xml(cvat_samples, ontology)
    cvat_rt, _ = import_cvat_xml(cvat_xml)
    rt_anns = cvat_rt["multi_01.jpg"]["annotations"]
    kinds = [a["kind"] for a in rt_anns]
    assert kinds == ["bbox", "rotated_box", "polygon", "keypoints", "classification"]
    assert abs(rt_anns[1]["rotated_box"]["angle_deg"] - 32.5) < 1e-3
    assert rt_anns[3]["keypoints"] == [[100.0, 50.0, 2], [110.0, 90.0, 1], [120.0, 140.0, 2]]

    # 3) Cityscapes JSON + uint8 LabelIds PNG
    cs_dir = tmp_path / "cityscapes"
    cs_samples = {
        "frankfurt_001.png": {
            "width": 200,
            "height": 150,
            "label_state": "annotated",
            "annotations": [
                {"kind": "polygon", "class_name": "car", "polygon": [[20.0, 20.0], [120.0, 20.0], [120.0, 100.0], [20.0, 100.0]]}
            ],
        }
    }
    cs_out = export_cityscapes_dir(cs_samples, ontology, cs_dir)
    assert cs_out["samples_written"] == 1
    assert (cs_dir / "gtFine" / "frankfurt_001_gtFine_labelIds.png").is_file()
    cs_rt, _ = import_cityscapes_dir(cs_dir)
    assert cs_rt["frankfurt_001.png"]["annotations"][0]["polygon"] == [[20.0, 20.0], [120.0, 20.0], [120.0, 100.0], [20.0, 100.0]]

    # 4) TensorFlow TFRecord (Pure-Python CRC32C) + corruption rejection
    tfr_path = tmp_path / "dataset.tfrecord"
    tfr_info = export_tfrecord(voc_samples, ontology, tfr_path)
    assert tfr_info["records_written"] == 1
    tfr_rt, _ = import_tfrecord(tfr_path)
    rt_box = tfr_rt["street/frame_01.jpg"]["annotations"][0]["bbox_xyxy"]
    for a, b in zip(rt_box, [10.5, 20.25, 210.75, 180.5]):
        assert abs(a - b) < 1e-2

    # Corrupt 1 byte and confirm CRC32C detects it!
    corrupt_path = tmp_path / "corrupt.tfrecord"
    raw_b = bytearray(tfr_path.read_bytes())
    raw_b[-6] ^= 0xFF
    corrupt_path.write_bytes(bytes(raw_b))
    try:
        import_tfrecord(corrupt_path)
        assert False, "Expected CRC32C mismatch error on corrupted TFRecord"
    except ValueError as exc:
        assert "CRC32C" in str(exc)

    # 5) OBB Rotated Boxes (DOTA / YOLO-OBB 4-corner <-> cx,cy,w,h,angle_deg)
    corners = obb_to_corners(320.0, 240.0, 140.0, 50.0, 27.5)
    recovered = corners_to_obb(corners)
    assert abs(recovered["cx"] - 320.0) < 1e-2
    assert abs(recovered["cy"] - 240.0) < 1e-2
    assert abs(recovered["w"] - 140.0) < 1e-2
    assert abs(recovered["h"] - 50.0) < 1e-2
    assert abs(recovered["angle_deg"] - 27.5) < 1e-2

    obb_dir = tmp_path / "obb"
    obb_samples = {
        "aerial_01.jpg": {
            "width": 1000,
            "height": 800,
            "annotations": [
                {"kind": "rotated_box", "class_name": "ship", "rotated_box": {"cx": 420.0, "cy": 310.0, "w": 180.0, "h": 45.0, "angle_deg": -41.25}}
            ],
        }
    }
    export_obb_dataset(obb_samples, ontology, obb_dir)
    obb_rt, _ = import_obb_dataset(obb_dir)
    rb_rt = obb_rt["aerial_01.jpg"]["annotations"][0]["rotated_box"]
    assert abs(rb_rt["cx"] - 420.0) < 0.05
    assert abs(rb_rt["angle_deg"] - (-41.25)) < 0.05

    # 6) 2D Keypoints / Pose (COCO Keypoints)
    kp_samples = {
        "pose_01.jpg": {
            "width": 640,
            "height": 480,
            "annotations": [
                {"kind": "keypoints", "class_name": "person", "keypoints": [[120.5, 45.0, 2], [115.0, 90.5, 2], [135.0, 150.0, 1]]}
            ],
        }
    }
    kp_coco = export_keypoints_coco(kp_samples, ontology, keypoint_names=["nose", "shoulder", "hip"], skeleton=[[1, 2], [2, 3]])
    kp_rt, _ = import_keypoints_coco(kp_coco)
    assert kp_rt["pose_01.jpg"]["annotations"][0]["keypoints"] == [[120.5, 45.0, 2], [115.0, 90.5, 2], [135.0, 150.0, 1]]

    # 7) Semantic Segmentation PNG Masks
    mask_dir = tmp_path / "sem_masks"
    export_semantic_masks(cs_samples, ontology, mask_dir)
    mask_rt, _ = import_semantic_masks(mask_dir)
    assert "frankfurt_001.png" in mask_rt
    assert mask_rt["frankfurt_001.png"]["annotations"][0]["class_name"] == "car"
    assert mask_rt["frankfurt_001.png"]["annotations"][0]["attributes"]["pixel_count"] > 5000

    # 8) Hugging Face Datasets Arrow Parquet
    hf_dir = tmp_path / "hf_parquet"
    hf_info = export_hf_dataset_parquet(cvat_samples, ontology, hf_dir, split="train", dataset_name="qa_hf_test")
    assert hf_info["num_examples"] == 1
    assert (hf_dir / "dataset_info.json").is_file()
    assert (hf_dir / "README.md").is_file()
    hf_rt, _ = import_hf_dataset_parquet(hf_dir)
    assert len(hf_rt["multi_01.jpg"]["annotations"]) == 5


def test_lance_export_httpfs_security_and_interop_api_cli(tmp_path: Path, capsys) -> None:
    cfg = _make_settings(tmp_path)
    out = cfg.output_root
    _create_color_image(out / "batch" / "img_a.jpg", (200, 40, 40))
    _create_color_image(out / "batch" / "img_b.jpg", (40, 180, 60))

    app = create_app(cfg)
    client = TestClient(app)

    assert client.post("/api/v1/v3/catalog/scan", json={"project_id": "default", "root_alias": "output"}).status_code == 200
    assert client.post("/api/v1/v3/similarity/index", json={"project_id": "default", "root_alias": "output"}).status_code == 200
    assert client.post("/api/v1/v3/analytics/quality/score", json={"project_id": "default"}).status_code == 200

    # 1. Capabilities inventory
    caps_r = client.get("/api/v1/v3/interop/formats")
    assert caps_r.status_code == 200
    assert len(caps_r.json()["formats"]) == 8

    # 2. Export Unified Multimodal Lance / Arrow Bundle (with embedded image_bytes)
    lance_r = client.post(
        "/api/v1/v3/interop/lance/export",
        json={
            "project_id": "default",
            "output_relative_dir": "lance_bundle_v1",
            "include_image_bytes": True,
        },
    )
    assert lance_r.status_code == 200
    lb = lance_r.json()
    assert lb["row_count"] == 2
    assert lb["embedding_dim"] == 128
    assert lb["embeddings_populated"] == 2
    assert "image_bytes" in lb["columns"]
    assert Path(lb["parquet_path"]).is_file()
    assert Path(lb["arrow_ipc_path"]).is_file()

    # 3. Query exported Parquet via DuckDB httpfs endpoint + verify security rejections
    q_ok = client.post(
        "/api/v1/v3/interop/httpfs/query",
        json={
            "project_id": "default",
            "uri": "lance_bundle_v1/dataset.parquet",
            "where_clause": "size_bytes > 100",
            "columns": ["sample_id", "width", "height", "size_bytes"],
        },
    )
    assert q_ok.status_code == 200
    qb = q_ok.json()
    assert qb["total_matching"] == 2
    assert qb["columns"] == ["sample_id", "width", "height", "size_bytes"]

    # Block SQL injection
    q_bad_sql = client.post(
        "/api/v1/v3/interop/httpfs/query",
        json={
            "project_id": "default",
            "uri": "lance_bundle_v1/dataset.parquet",
            "where_clause": "1=1; COPY samples TO '/tmp/x.csv'",
        },
    )
    assert q_bad_sql.status_code == 400

    # Block reading outside approved project roots
    q_bad_path = client.post(
        "/api/v1/v3/interop/httpfs/query",
        json={
            "project_id": "default",
            "uri": "/etc/passwd",
        },
    )
    assert q_bad_path.status_code == 400

    # 4. REST API round-trip custom export -> import (CVAT XML + stage to VCS)
    exp_api = client.post(
        "/api/v1/v3/interop/export",
        json={
            "project_id": "default",
            "format": "cvat",
            "output_relative_dir": "api_cvat_out",
            "source": "custom",
            "samples": {
                "batch/img_a.jpg": {
                    "width": 160,
                    "height": 120,
                    "annotations": [{"kind": "bbox", "class_name": "car", "bbox_xyxy": [10, 10, 80, 80]}],
                }
            },
        },
    )
    assert exp_api.status_code == 200
    imp_api = client.post(
        "/api/v1/v3/interop/import",
        json={
            "project_id": "default",
            "format": "cvat",
            "input_root_alias": "output",
            "input_relative_path": "api_cvat_out",
            "stage_to_vcs": True,
        },
    )
    assert imp_api.status_code == 200
    assert imp_api.json()["samples_imported"] == 1
    assert imp_api.json()["staged_to_vcs"] == 1

    # 5. Unified CLI smoke for Wave 2B subcommands
    base_args = [
        "--input-root",
        str(cfg.input_root),
        "--output-root",
        str(cfg.output_root),
        "--state-dir",
        str(cfg.state_dir),
    ]
    assert run_cli([*base_args, "text-search", "red"]) == 0
    cli_ts = json.loads(capsys.readouterr().out)
    assert cli_ts["results"][0]["relative_path"] == "batch/img_a.jpg"

    cli_lance_out = tmp_path / "cli_lance"
    assert run_cli([*base_args, "lance-export", "--out", str(cli_lance_out)]) == 0
    cli_le = json.loads(capsys.readouterr().out)
    assert cli_le["row_count"] == 2

    assert run_cli([*base_args, "httpfs-query", str(cli_lance_out / "dataset.parquet"), "--where", "size_bytes > 0"]) == 0
    cli_hq = json.loads(capsys.readouterr().out)
    assert cli_hq["total_matching"] == 2
