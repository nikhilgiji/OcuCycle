"""End-to-end tests for V3.5 Frontier Lab & VisionVCS Engine:
- F012 / F092: Content-Addressed Blob Store, exact dedup, fsck integrity & safe GC
- F050 / F052 / F053 / F080: WebDataset (.tar) shards + Polars Parquet + formula-safe CSV + SQLite + ROI
- F114: Motion-Gated & Sharpness Video Keyframe Sampler
- F115: SemDeDup Cluster-Balanced Coreset Sampler
- F121 / F130 / F131 / F133: Label-Noise Auditor, Slice Regression Matrix, Temporal Flicker Miner & Quantization Parity
"""

from __future__ import annotations

import csv
import sqlite3
import tarfile
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from visionops.api.app import create_app
from visionops.config import Settings


def _make_img(path: Path, bg: tuple[int, int, int], fg: tuple[int, int, int], offset: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (180, 140), bg)
    draw = ImageDraw.Draw(im)
    draw.rectangle([20 + offset, 20, 90 + offset, 95], fill=fg)
    im.save(path, format="JPEG", quality=92)


def _make_static_plus_motion_video(path: Path) -> None:
    """Create a 24-frame video with 12 identical static frames followed by sharp moving frames."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (160, 120))
    rng = np.random.default_rng(7)
    base = np.zeros((120, 160, 3), dtype=np.uint8)
    # Sharp checkerboard background so Laplacian sharpness is high
    for y in range(0, 120, 10):
        for x in range(0, 160, 10):
            if ((x // 10) + (y // 10)) % 2 == 0:
                base[y : y + 10, x : x + 10] = (190, 190, 190)

    # First 12 frames: completely static
    for _ in range(12):
        writer.write(base)
    # Next 12 frames: large high-contrast moving blocks across the scene
    for step in range(12):
        frame = base.copy()
        x0 = (step * 12) % 110
        color = tuple(int(c) for c in rng.integers(30, 250, size=3))
        cv2.rectangle(frame, (x0, 10), (x0 + 50, 110), color, -1)
        writer.write(frame)
    writer.release()


def test_content_addressed_blob_store_and_webdataset_shards(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "data" / "input",
        output_root=tmp_path / "data" / "output",
        state_dir=tmp_path / "var" / "state",
    )
    settings.ensure_local_dirs()

    # 2 identical images + 2 distinct images (including a formula-injection filename to test CSV hardening)
    _make_img(settings.output_root / "raw" / "dup_1.jpg", (40, 40, 40), (220, 60, 40))
    _make_img(settings.output_root / "raw" / "dup_2.jpg", (40, 40, 40), (220, 60, 40))
    _make_img(settings.output_root / "raw" / "scene_a.jpg", (20, 120, 210), (240, 220, 50), offset=15)
    _make_img(settings.output_root / "raw" / "=formula.jpg", (210, 90, 30), (20, 40, 180), offset=30)

    client = TestClient(create_app(settings))

    # 1. Blob Store ingest deduplicates identical bytes into 1 physical blob
    r_ing = client.post(
        "/api/v1/v3/frontier/blobs/ingest",
        json={"project_id": "default", "root_alias": "output", "parent_dir": "raw", "algorithm": "auto"},
    )
    assert r_ing.status_code == 201
    ing = r_ing.json()
    assert ing["files_ingested"] == 4
    assert ing["deduplicated_hits"] == 1
    assert ing["unique_blobs_total"] == 3

    # 2. fsck passes & dry-run GC finds 0 orphans
    r_fsck = client.get("/api/v1/v3/frontier/blobs/fsck?project_id=default")
    assert r_fsck.status_code == 200
    assert r_fsck.json()["healthy"] is True
    assert r_fsck.json()["blobs_verified"] == 3

    r_gc = client.post("/api/v1/v3/frontier/blobs/gc", json={"project_id": "default", "dry_run": True})
    assert r_gc.status_code == 200
    assert r_gc.json()["orphan_blobs_found"] == 0

    # 3. Export WebDataset (.tar) + Polars Parquet + formula-safe CSV + SQLite + ROI report
    r_sh = client.post(
        "/api/v1/v3/frontier/shards/export",
        json={
            "project_id": "default",
            "root_alias": "output",
            "parent_dir": "raw",
            "output_relative_dir": "wds_export",
            "split_name": "train",
            "deduplicate_exact": True,
        },
    )
    assert r_sh.status_code == 201
    sh = r_sh.json()
    assert sh["roi"]["raw_samples"] == 4
    assert sh["roi"]["curated_samples"] == 3
    assert sh["roi"]["exact_duplicates_removed"] == 1
    assert len(sh["shards"]) == 1

    # Verify tar archive contains 3 images + 3 JSON sidecars = 6 entries
    tar_path = Path(sh["shards_dir"]) / sh["shards"][0]["shard_file"]
    with tarfile.open(tar_path, "r") as tf:
        names = tf.getnames()
    assert len(names) == 6
    assert sum(1 for n in names if n.endswith(".json")) == 3

    # Verify Parquet, SQLite, and formula-safe CSV
    assert Path(sh["manifests"]["parquet"]).exists()
    conn = sqlite3.connect(sh["manifests"]["sqlite"])
    try:
        cnt = conn.execute("SELECT COUNT(*) FROM shard_samples").fetchone()[0]
    finally:
        conn.close()
    assert cnt == 3

    with open(sh["manifests"]["csv"], encoding="utf-8") as cfh:
        rows = list(csv.DictReader(cfh))
    assert len(rows) == 3
    # Ensure no unescaped formula cell starts with '='
    assert all(not r["relative_path"].startswith("=") for r in rows)


def test_motion_gated_video_sampler_and_semdedup_coreset(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "data" / "input",
        output_root=tmp_path / "data" / "output",
        state_dir=tmp_path / "var" / "state",
    )
    settings.ensure_local_dirs()

    vid_path = settings.input_root / "robot_episode.mp4"
    _make_static_plus_motion_video(vid_path)

    # Also seed 6 images (2 duplicates + 4 distinct visual styles) for SemDeDup Coreset
    _make_img(settings.output_root / "pool" / "c1_a.jpg", (10, 10, 200), (240, 240, 20))
    _make_img(settings.output_root / "pool" / "c1_b.jpg", (10, 10, 200), (240, 240, 20))
    _make_img(settings.output_root / "pool" / "c2.jpg", (200, 20, 20), (20, 220, 220), offset=25)
    _make_img(settings.output_root / "pool" / "c3.jpg", (20, 200, 30), (200, 40, 200), offset=45)
    _make_img(settings.output_root / "pool" / "c4.jpg", (240, 230, 210), (15, 15, 15), offset=60)
    _make_img(settings.output_root / "pool" / "c5.jpg", (120, 30, 180), (240, 120, 10), offset=10)

    client = TestClient(create_app(settings))

    # 1. Motion-gated sampling skips static frames!
    r_mot = client.post(
        "/api/v1/v3/frontier/curation/motion-keyframes",
        json={
            "project_id": "default",
            "video_relative_path": "robot_episode.mp4",
            "output_relative_dir": "motion_kf",
            "motion_threshold": 0.04,
            "blur_threshold": 10.0,
            "min_frame_gap": 2,
        },
    )
    assert r_mot.status_code == 201
    mot = r_mot.json()
    assert mot["total_frames_scanned"] == 24
    assert mot["static_frames_skipped"] >= 10
    assert 2 <= mot["keyframes_saved"] < 14
    assert mot["redundancy_reduction_pct"] > 40.0

    # 2. SemDeDup Cluster-Balanced Coreset removes exact duplicate & balances clusters
    r_core = client.post(
        "/api/v1/v3/frontier/curation/semdedup-coreset",
        json={
            "project_id": "default",
            "dedup_threshold": 0.98,
            "num_clusters": 4,
            "target_size": 4,
            "auto_index": True,
        },
    )
    assert r_core.status_code == 201
    core = r_core.json()
    assert core["duplicates_removed"] >= 1
    assert core["coreset_count"] == 4
    assert len(core["clusters"]) == 4


def test_post_training_audits_noise_regression_flicker_and_parity(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "data" / "input",
        output_root=tmp_path / "data" / "output",
        state_dir=tmp_path / "var" / "state",
    )
    client = TestClient(create_app(settings))

    # 1. Label Noise Auditor catches missing_gt, spurious_gt, class_conflict
    r_noise = client.post(
        "/api/v1/v3/frontier/eval/label-noise",
        json={
            "ground_truth": [
                {"image": "im1.jpg", "label": "person", "box_xyxy": [10, 10, 100, 150]},
                {"image": "im1.jpg", "label": "car", "box_xyxy": [200, 100, 350, 220]},
                {"image": "im1.jpg", "label": "cup", "box_xyxy": [5, 5, 25, 25]},
            ],
            "reference_predictions": [
                {"image": "im1.jpg", "label": "person", "box_xyxy": [12, 10, 100, 148], "score": 0.95},
                {"image": "im1.jpg", "label": "truck", "box_xyxy": [202, 102, 348, 218], "score": 0.90},
                {"image": "im1.jpg", "label": "dog", "box_xyxy": [400, 200, 480, 290], "score": 0.88},
            ],
        },
    )
    assert r_noise.status_code == 200
    noise = r_noise.json()
    assert noise["clean_matches"] == 1
    assert noise["issue_counts"]["class_conflict"] == 1
    assert noise["issue_counts"]["missing_gt"] == 1
    assert noise["issue_counts"]["spurious_gt"] == 1

    # 2. Slice Regression Matrix catches small-object & night regression in Model B
    r_reg = client.post(
        "/api/v1/v3/frontier/eval/slice-regression",
        json={
            "ground_truth": [
                {"label": "cone", "box_xyxy": [10, 10, 30, 30], "tags": ["night"]},
                {"label": "car", "box_xyxy": [100, 100, 260, 220], "tags": ["day"]},
            ],
            "model_a_predictions": [
                {"label": "cone", "box_xyxy": [10, 10, 30, 30], "score": 0.85, "tags": ["night"]},
                {"label": "car", "box_xyxy": [100, 100, 260, 220], "score": 0.95, "tags": ["day"]},
            ],
            "model_b_predictions": [
                {"label": "car", "box_xyxy": [100, 100, 260, 220], "score": 0.97, "tags": ["day"]},
            ],
        },
    )
    assert r_reg.status_code == 200
    reg = r_reg.json()
    assert reg["overall_gate"] == "FAIL"
    slice_map = {s["slice"]: s for s in reg["slices"]}
    assert slice_map["size:small"]["gate_status"] == "REGRESSION"
    assert slice_map["tag:night"]["gate_status"] == "REGRESSION"
    assert slice_map["size:large"]["gate_status"] == "PASS"

    # 3. Temporal Flicker Miner flags blink-out on frame 1 and class-flip on frame 3
    r_fl = client.post(
        "/api/v1/v3/frontier/eval/temporal-flicker",
        json={
            "frames": [
                {"frame_index": 0, "filename": "f0.jpg", "detections": [{"label": "pallet", "box_xyxy": [50, 50, 150, 150], "score": 0.9}]},
                {"frame_index": 1, "filename": "f1.jpg", "detections": []},
                {"frame_index": 2, "filename": "f2.jpg", "detections": [{"label": "pallet", "box_xyxy": [52, 52, 152, 152], "score": 0.9}]},
                {"frame_index": 3, "filename": "f3.jpg", "detections": [{"label": "box", "box_xyxy": [54, 52, 154, 152], "score": 0.6}]},
                {"frame_index": 4, "filename": "f4.jpg", "detections": [{"label": "pallet", "box_xyxy": [56, 52, 156, 152], "score": 0.9}]},
            ]
        },
    )
    assert r_fl.status_code == 200
    fl = r_fl.json()
    assert fl["blink_out_count"] == 1
    assert fl["class_flip_count"] == 1
    assert fl["hard_frame_indices"] == [1, 3]

    # 4. FP32 vs INT8 Quantization Parity Gate passes on tight INT8 and fails when INT8 drops boxes
    r_p_ok = client.post(
        "/api/v1/v3/frontier/eval/quantization-parity",
        json={
            "fp32_predictions": [{"image": "g1.jpg", "label": "car", "box_xyxy": [100, 100, 200, 200], "score": 0.92}],
            "quantized_predictions": [{"image": "g1.jpg", "label": "car", "box_xyxy": [101, 100, 199, 200], "score": 0.90}],
        },
    )
    assert r_p_ok.status_code == 200
    assert r_p_ok.json()["gate_status"] == "PASS"

    r_p_fail = client.post(
        "/api/v1/v3/frontier/eval/quantization-parity",
        json={
            "fp32_predictions": [
                {"image": "g1.jpg", "label": "car", "box_xyxy": [100, 100, 200, 200], "score": 0.92},
                {"image": "g1.jpg", "label": "person", "box_xyxy": [10, 10, 40, 80], "score": 0.85},
            ],
            "quantized_predictions": [
                {"image": "g1.jpg", "label": "car", "box_xyxy": [100, 100, 200, 200], "score": 0.91},
            ],
        },
    )
    assert r_p_fail.status_code == 200
    assert r_p_fail.json()["gate_status"] == "FAIL"
    assert r_p_fail.json()["fp32_dropped_boxes"] == 1
