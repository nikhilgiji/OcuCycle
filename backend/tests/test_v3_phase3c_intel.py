"""V3.0 Phase 3C Tests — Embedding Similarity, Cross-Split Leakage & One-/Few-Shot VLM + RF-DETR Export."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from visionops.api.app import create_app
from visionops.config import Settings
from visionops.jobs.store import JobStore
from visionops.jobs.worker import process_one_job


def _draw_pattern_image(path: Path, bg: tuple[int, int, int], shapes: list[tuple[str, tuple[int, int, int, int], tuple[int, int, int]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (256, 192), bg)
    draw = ImageDraw.Draw(im)
    for kind, box, color in shapes:
        if kind == "rect":
            draw.rectangle(box, fill=color, outline=(255, 255, 255), width=2)
        elif kind == "ellipse":
            draw.ellipse(box, fill=color, outline=(255, 255, 255), width=2)
    im.save(path, format="JPEG", quality=92)


def test_v3_phase3c_similarity_search_duplicates_scatter_and_cross_split_leakage(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    settings.ensure_local_dirs()

    # Build distinct images + 1 exact duplicate + 1 near-duplicate (slight brightness shift)
    base_shapes = [("rect", (40, 40, 140, 130), (220, 60, 40)), ("ellipse", (160, 70, 220, 150), (40, 180, 220))]
    _draw_pattern_image(settings.output_root / "train" / "scene_a.jpg", (20, 30, 60), base_shapes)
    # Exact byte-for-byte duplicate leaked into val!
    (settings.output_root / "val").mkdir(parents=True, exist_ok=True)
    shutil.copy2(settings.output_root / "train" / "scene_a.jpg", settings.output_root / "val" / "scene_a_leaked.jpg")
    # Near-duplicate (re-saved with tiny color shift) leaked into test!
    _draw_pattern_image(settings.output_root / "test" / "scene_a_near.jpg", (23, 33, 63), base_shapes)
    # Completely different scenes
    _draw_pattern_image(
        settings.output_root / "train" / "scene_b.jpg",
        (210, 220, 180),
        [("ellipse", (20, 20, 110, 110), (30, 120, 40))],
    )
    _draw_pattern_image(
        settings.output_root / "val" / "scene_c.jpg",
        (160, 50, 140),
        [("rect", (100, 30, 230, 160), (240, 200, 30))],
    )

    app = create_app(settings)
    client = TestClient(app)

    # Scan catalog + background worker embedding indexing!
    assert client.post("/api/v1/v3/catalog/scan", json={"root_alias": "output", "media_type": "image"}).status_code == 200
    r_bg = client.post("/api/v1/v3/similarity/index", json={"root_alias": "output", "background": True})
    assert r_bg.status_code == 200 and r_bg.json()["mode"] == "background"
    store = JobStore(database_url=settings.effective_database_url)
    assert process_one_job(settings, store, worker_id="v3-sim-worker") is True
    job = store.get_job(r_bg.json()["job"]["id"])
    assert job is not None and job["status"] == "completed"
    assert job["result"]["computed"] == 5

    # Re-index synchronously -> all 5 should be skipped_cached!
    r_sync = client.post("/api/v1/v3/similarity/index", json={"root_alias": "output", "background": False})
    assert r_sync.status_code == 200
    assert r_sync.json()["index"]["skipped_cached"] == 5

    # Visual similarity search for train/scene_a.jpg -> top 2 must be exact + near-duplicate!
    r_search = client.post(
        "/api/v1/v3/similarity/search",
        json={"query_relative_path": "train/scene_a.jpg", "top_k": 4},
    )
    assert r_search.status_code == 200
    results = r_search.json()["results"]
    assert results[0]["relative_path"] == "val/scene_a_leaked.jpg"
    assert results[0]["cosine_similarity"] >= 0.999
    assert results[1]["relative_path"] == "test/scene_a_near.jpg"
    assert results[1]["cosine_similarity"] >= 0.96

    # Duplicate cluster detection
    r_dups = client.post("/api/v1/v3/similarity/duplicates", json={"near_threshold": 0.95})
    assert r_dups.status_code == 200
    assert r_dups.json()["exact_duplicate_groups_count"] == 1
    assert r_dups.json()["near_duplicate_groups_count"] >= 1

    # 2D Scatter projection
    r_scat = client.get("/api/v1/v3/similarity/scatter?limit=50")
    assert r_scat.status_code == 200
    assert r_scat.json()["count"] == 5

    # Cross-split leakage audit on a V3 Dataset Snapshot (train vs val vs test!)
    ds_id = client.post("/api/v1/v3/datasets", json={"name": "Leakage Audit DS"}).json()["dataset"]["id"]
    client.post(f"/api/v1/v3/datasets/{ds_id}/splits", json={"split_name": "train", "parent_dir": "train"})
    client.post(f"/api/v1/v3/datasets/{ds_id}/splits", json={"split_name": "val", "parent_dir": "val"})
    client.post(f"/api/v1/v3/datasets/{ds_id}/splits", json={"split_name": "test", "parent_dir": "test"})
    snap_id = client.post(f"/api/v1/v3/datasets/{ds_id}/snapshots", json={"tag": "audit-v1"}).json()["snapshot"]["id"]

    r_leak = client.post("/api/v1/v3/similarity/leakage", json={"snapshot_id": snap_id, "near_threshold": 0.95})
    assert r_leak.status_code == 200
    leak = r_leak.json()
    assert leak["has_leakage"] is True
    assert leak["matrix"]["train_vs_val"]["exact_leak_count"] == 1
    assert leak["matrix"]["train_vs_val"]["severity"] == "critical"
    assert leak["matrix"]["train_vs_test"]["near_leak_count"] >= 1


def test_v3_phase3c_oneshot_proposer_vlm_judge_negative_rejection_and_rfdetr_export(tmp_path: Path) -> None:
    """Verify full 3-stage One-Shot pipeline: Proposer -> Local/BYOM Judge (w/ negative lookalike) -> RF-DETR COCO export."""
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    settings.ensure_local_dirs()

    # Create a distinctive target template (orange/blue calibration badge) and a lookalike negative (purple/yellow badge)
    pos_ex = Image.new("RGB", (48, 48), (20, 30, 45))
    pd = ImageDraw.Draw(pos_ex)
    pd.ellipse((4, 4, 43, 43), fill=(240, 120, 20), outline=(255, 255, 255), width=3)
    pd.rectangle((16, 16, 32, 32), fill=(30, 140, 240))
    (settings.output_root / "exemplars").mkdir(parents=True, exist_ok=True)
    pos_ex.save(settings.output_root / "exemplars" / "target_plate.jpg", format="JPEG", quality=95)

    neg_ex = Image.new("RGB", (48, 48), (20, 30, 45))
    nd = ImageDraw.Draw(neg_ex)
    nd.ellipse((4, 4, 43, 43), fill=(150, 40, 210), outline=(255, 255, 255), width=3)
    nd.rectangle((16, 16, 32, 32), fill=(240, 220, 40))
    neg_ex.save(settings.output_root / "exemplars" / "wall_clock_negative.jpg", format="JPEG", quality=95)

    # Create 3 unlabeled target scenes containing the positive target AND the negative lookalike
    (settings.output_root / "targets").mkdir(parents=True, exist_ok=True)
    for idx in range(3):
        scene = Image.new("RGB", (320, 220), (30, 36, 48))
        scene.paste(pos_ex, (36 + idx * 20, 44))
        scene.paste(neg_ex, (210, 120))
        scene.save(settings.output_root / "targets" / f"frame_{idx:03d}.jpg", format="JPEG", quality=95)

    app = create_app(settings)
    client = TestClient(app)

    # Capabilities check
    r_cap = client.get("/api/v1/v3/autolabel/oneshot/capabilities")
    assert r_cap.status_code == 200
    assert "rf-detr-coco" in r_cap.json()["student_export_formats"]

    # Run full 3-stage pipeline
    r_run = client.post(
        "/api/v1/v3/autolabel/oneshot/run",
        json={
            "target_root_alias": "output",
            "target_relative_paths": [
                "targets/frame_000.jpg",
                "targets/frame_001.jpg",
                "targets/frame_002.jpg",
            ],
            "positive_exemplars": [
                {"root_alias": "output", "relative_path": "exemplars/target_plate.jpg", "label": "weight_plate"}
            ],
            "negative_exemplars": [
                {"root_alias": "output", "relative_path": "exemplars/wall_clock_negative.jpg", "label": "wall_clock"}
            ],
            "output_relative_dir": "oneshot_out",
            "proposer_threshold": 0.35,
            "judge_provider": "local_visual_judge",
            "min_positive_sim": 0.75,
            "export_rfdetr": True,
        },
    )
    assert r_run.status_code == 201
    data = r_run.json()
    assert data["images_processed"] == 3
    assert data["total_accepted"] >= 3
    # Verify RF-DETR native folder structure (train/ + valid/ + test/ + _annotations.coco.json + YOLO + Label Studio!)
    rf = data["rfdetr_export"]
    assert rf is not None
    rf_dir = Path(rf["output_dir"])
    assert (rf_dir / "train" / "_annotations.coco.json").exists()
    assert (rf_dir / "valid" / "_annotations.coco.json").exists()
    assert (rf_dir / "test" / "_annotations.coco.json").exists()
    assert (rf_dir / "yolo" / "data.yaml").exists()
    assert (rf_dir / "label_studio_tasks.json").exists()
    manifest = json.loads(Path(rf["manifest_file"]).read_text(encoding="utf-8"))
    assert manifest["scope_boundary"] == "inference_only_export_no_internal_training"
    assert manifest["total_verified_boxes"] >= 3
    # Verify audit overlay images were generated
    assert (settings.output_root / "oneshot_out" / "audit_overlays" / "audit_frame_000.jpg").exists()
