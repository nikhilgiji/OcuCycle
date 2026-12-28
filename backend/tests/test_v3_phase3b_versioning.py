"""V3.0 Phase 3B Tests — Independent Dataset Split Versioning & Pipeline DAG Versioning."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from visionops.api.app import create_app
from visionops.config import Settings


def _make_img(path: Path, color: tuple[int, int, int] = (40, 120, 200)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (128, 96), color).save(path, format="JPEG", quality=85)


def _make_clip(path: Path, duration: int = 2, fps: int = 10) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={duration}:size=160x120:rate={fps}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )


def test_v3_phase3b_independent_dataset_split_versioning_diff_and_snapshot_export(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    settings.ensure_local_dirs()
    for i in range(10):
        _make_img(settings.output_root / "train_pool" / f"tr_{i:03d}.jpg")
    for i in range(4):
        _make_img(settings.output_root / "val_pool" / f"va_{i:03d}.jpg")
    for i in range(3):
        _make_img(settings.output_root / "test_pool" / f"te_{i:03d}.jpg")

    app = create_app(settings)
    client = TestClient(app)

    # Index output root into catalog
    assert client.post("/api/v1/v3/catalog/scan", json={"root_alias": "output", "media_type": "image"}).status_code == 200

    # Create dataset
    r_ds = client.post("/api/v1/v3/datasets", json={"name": "Defect Inspection", "description": "Line A"})
    assert r_ds.status_code == 201
    ds_id = r_ds.json()["dataset"]["id"]

    # Mint independent split v1 versions from catalog folders
    r_tr1 = client.post(
        f"/api/v1/v3/datasets/{ds_id}/splits",
        json={"split_name": "train", "parent_dir": "train_pool", "notes": "initial train"},
    )
    r_va1 = client.post(
        f"/api/v1/v3/datasets/{ds_id}/splits",
        json={"split_name": "val", "parent_dir": "val_pool", "notes": "frozen val"},
    )
    r_te1 = client.post(
        f"/api/v1/v3/datasets/{ds_id}/splits",
        json={"split_name": "test", "parent_dir": "test_pool", "notes": "frozen test"},
    )
    assert r_tr1.status_code == 201 and r_tr1.json()["split_version"]["ref"] == "train@v1"
    assert r_tr1.json()["split_version"]["item_count"] == 10
    assert r_va1.json()["split_version"]["ref"] == "val@v1"
    assert r_te1.json()["split_version"]["ref"] == "test@v1"

    # Snapshot v1 pins train@v1 + val@v1 + test@v1
    r_snap1 = client.post(f"/api/v1/v3/datasets/{ds_id}/snapshots", json={"tag": "release-v1"})
    assert r_snap1.status_code == 201
    snap1 = r_snap1.json()["snapshot"]
    assert snap1["total_items"] == 17

    # Evolve ONLY train split: add 2 files, remove 1 file, add annotation to 1 existing file
    _make_img(settings.output_root / "train_pool" / "tr_010.jpg")
    _make_img(settings.output_root / "train_pool" / "tr_011.jpg")
    (settings.output_root / "train_pool" / "tr_000.jpg").unlink()
    assert client.post("/api/v1/v3/catalog/scan", json={"root_alias": "output", "media_type": "image"}).status_code == 200

    r_tr2 = client.post(
        f"/api/v1/v3/datasets/{ds_id}/splits",
        json={
            "split_name": "train",
            "parent_dir": "train_pool",
            "annotations_by_path": {"train_pool/tr_001.jpg": {"boxes": [[10, 10, 50, 50]], "label": "scratch"}},
            "notes": "added 2 hard negatives, removed tr_000, annotated tr_001",
        },
    )
    assert r_tr2.status_code == 201
    tr1_id = r_tr1.json()["split_version"]["id"]
    tr2_id = r_tr2.json()["split_version"]["id"]
    assert r_tr2.json()["split_version"]["ref"] == "train@v2"
    assert r_tr2.json()["split_version"]["item_count"] == 11

    # SQL-native diff between train@v1 and train@v2
    r_diff = client.get(f"/api/v1/v3/splits/diff?from_version_id={tr1_id}&to_version_id={tr2_id}")
    assert r_diff.status_code == 200
    summary = r_diff.json()["summary"]
    assert summary["added_count"] == 2
    assert summary["removed_count"] == 1
    assert summary["modified_count"] == 1
    assert summary["unchanged_count"] == 8

    # Snapshot v2 pins train@v2 while keeping val@v1 & test@v1 frozen!
    r_snap2 = client.post(f"/api/v1/v3/datasets/{ds_id}/snapshots", json={"tag": "release-v2"})
    assert r_snap2.status_code == 201
    snap2 = r_snap2.json()["snapshot"]
    assert snap2["splits"]["train"]["ref"] == "train@v2"
    assert snap2["splits"]["val"]["ref"] == "val@v1"
    assert snap2["splits"]["test"]["ref"] == "test@v1"
    assert snap2["snapshot_hash"] != snap1["snapshot_hash"]

    # Export reproducible snapshot manifest + JSONL splits
    r_exp = client.post(
        f"/api/v1/v3/snapshots/{snap2['id']}/export",
        json={"output_relative_dir": "exported_snap_v2"},
    )
    assert r_exp.status_code == 201
    manifest_p = Path(r_exp.json()["manifest_file"])
    assert manifest_p.exists()
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert manifest["snapshot"]["tag"] == "release-v2"
    assert (manifest_p.parent / "train.jsonl").exists()


def test_v3_phase3b_pipeline_versioning_diff_execution_and_rollback(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    settings.ensure_local_dirs()
    _make_clip(settings.input_root / "line_cam.mp4", duration=2, fps=10)

    app = create_app(settings)
    client = TestClient(app)

    # Create Pipeline v1
    r_v1 = client.post(
        "/api/v1/v3/pipelines",
        json={
            "name": "Standard Ingest DAG",
            "stages": [
                {"operation": "video.extract", "params": {"mode": "every_nth", "every_nth": 5}},
                {"operation": "image.transform", "params": {"resize_mode": "letterbox", "width": 320, "height": 320}},
            ],
            "config": {"owner": "cv-team"},
            "notes": "Initial baseline DAG",
        },
    )
    assert r_v1.status_code == 201
    pid = r_v1.json()["pipeline"]["id"]
    v1_id = r_v1.json()["version"]["id"]
    assert r_v1.json()["version"]["version_number"] == 1
    assert r_v1.json()["version"]["dependencies"]["visionops"]

    # Append Pipeline v2 (higher resolution + QC stage)
    r_v2 = client.post(
        "/api/v1/v3/pipelines",
        json={
            "name": "Standard Ingest DAG",
            "stages": [
                {"operation": "video.extract", "params": {"mode": "every_nth", "every_nth": 5}},
                {"operation": "image.transform", "params": {"resize_mode": "letterbox", "width": 640, "height": 640}},
                {"operation": "dataset.qc", "params": {"blur_threshold": 15.0}},
            ],
            "config": {"owner": "cv-team", "strict_qc": True},
            "notes": "Upgrade to 640x640 + blur QC",
        },
    )
    assert r_v2.status_code == 201
    v2_id = r_v2.json()["version"]["id"]
    assert r_v2.json()["version"]["version_number"] == 2

    # Diff v1 -> v2
    r_diff = client.get(f"/api/v1/v3/pipelines/versions/diff?from_version_id={v1_id}&to_version_id={v2_id}")
    assert r_diff.status_code == 200
    assert r_diff.json()["spec_changed"] is True
    assert len(r_diff.json()["stage_changes"]) == 2
    assert "strict_qc" in r_diff.json()["config_changes"]

    # Execute active version (v2) on real video clip
    r_exec = client.post(
        f"/api/v1/v3/pipelines/{pid}/execute",
        json={
            "input_root_alias": "input",
            "source_video_path": "line_cam.mp4",
            "output_root_alias": "output",
            "output_relative_dir": "pipe_run_v2",
        },
    )
    assert r_exec.status_code == 201
    run = r_exec.json()["run"]
    assert run["status"] == "completed"
    assert run["pipeline_version_id"] == v2_id
    assert len(run["stage_metrics"]) == 3

    # 1-Click Rollback back to v1!
    r_rb = client.post(f"/api/v1/v3/pipelines/{pid}/rollback", json={"target_version_number": 1})
    assert r_rb.status_code == 200
    assert r_rb.json()["rolled_back"] is True
    assert r_rb.json()["active_version"]["version_number"] == 1
    assert r_rb.json()["pipeline"]["active_version"]["id"] == v1_id

    # Verify runs history tracked cleanly
    r_runs = client.get(f"/api/v1/v3/pipelines/{pid}/runs")
    assert r_runs.status_code == 200
    assert r_runs.json()["count"] == 1
