"""End-to-end tests for Wave 1 Frontier Lab Features:
- #12 (F116): Deterministic PII Face/License-Plate Redaction + Compliance Filter & Audit Receipt
- #13 (F122): Reproducible Multi-Dataset Weighted Mixture Recipes & Slice Distribution Histograms
- #15 (F132): Pairwise Model-A vs. Model-B Preference Capture Arena & DPO/RLHF-V JSONL Export
- #16: Unified `vision` CLI (status, projects, scan, blobs, fsck, gc, redact, shards, eval CI exit codes)
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from visionops.api.app import create_app
from visionops.config import Settings
from visionops.vision_cli import run_cli


def _make_pii_test_image(path: Path) -> None:
    """Create a synthetic street scene containing a skin-toned oval face and a crisp horizontal plate strip."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((320, 480, 3), (45, 55, 65), dtype=np.uint8)
    # Skin-toned oval face candidate (BGR matching YCrCb skin band)
    cv2.ellipse(img, (150, 120), (42, 55), 0, 0, 360, (145, 175, 225), -1)
    # High-contrast rectangular license plate strip (white box with crisp dark vertical bars/text)
    cv2.rectangle(img, (240, 220), (390, 260), (240, 240, 240), -1)
    cv2.putText(img, "AB-9421", (248, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (15, 15, 15), 3)
    cv2.imwrite(str(path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])


def _make_solid_img(path: Path, size: tuple[int, int], bgr: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((size[1], size[0], 3), bgr, dtype=np.uint8)
    cv2.imwrite(str(path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def test_wave1_pii_redaction_and_compliance_receipt(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "data" / "input",
        output_root=tmp_path / "data" / "output",
        state_dir=tmp_path / "var" / "state",
    )
    settings.ensure_local_dirs()

    _make_pii_test_image(settings.output_root / "street" / "frame_001.jpg")
    # Also add a tiny extreme-aspect image to trigger compliance flags
    _make_solid_img(settings.output_root / "street" / "banner_bad.jpg", (500, 60), (120, 120, 120))

    client = TestClient(create_app(settings))
    res = client.post(
        "/api/v1/v3/frontier/curation/pii-redact",
        json={
            "project_id": "default",
            "root_alias": "output",
            "parent_dir": "street",
            "output_relative_dir": "redacted_out",
            "detect_faces": True,
            "detect_plates": True,
            "style": "pixelate",
            "manual_boxes_by_path": {"street/frame_001.jpg": [[10, 10, 50, 50]]},
        },
    )
    assert res.status_code == 201
    body = res.json()
    assert body["images_processed"] == 2
    assert body["total_faces_redacted"] >= 1
    assert body["total_plates_redacted"] >= 1
    assert body["total_manual_redacted"] == 1
    assert body["compliance_flagged_images"] >= 1
    assert len(body["receipt_sha256"]) == 64
    assert Path(body["manifest_file"]).exists()

    by_src = {it["source_relative_path"]: it for it in body["items"]}
    assert by_src["street/frame_001.jpg"]["source_sha256"] != by_src["street/frame_001.jpg"]["redacted_sha256"]
    assert "extreme_aspect_ratio" in by_src["street/banner_bad.jpg"]["compliance_flags"]
    assert "low_resolution" in by_src["street/banner_bad.jpg"]["compliance_flags"]


def test_wave1_weighted_mixtures_and_slice_histograms(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "data" / "input",
        output_root=tmp_path / "data" / "output",
        state_dir=tmp_path / "var" / "state",
    )
    settings.ensure_local_dirs()

    # Pool A: 10 bright widescreen images; Pool B: 6 dark portrait images
    for i in range(10):
        _make_solid_img(settings.output_root / "real_day" / f"day_{i:02d}.jpg", (640, 360), (200, 200, 200))
    for i in range(6):
        _make_solid_img(settings.output_root / "hard_night" / f"night_{i:02d}.jpg", (300, 500), (25, 25, 25))

    client = TestClient(create_app(settings))

    payload = {
        "project_id": "default",
        "recipe_name": "day_night_70_30",
        "target_total_samples": 10,
        "seed": 42,
        "sources": [
            {"label": "real_day", "weight": 0.7, "root_alias": "output", "parent_dir": "real_day"},
            {"label": "hard_night", "weight": 0.3, "root_alias": "output", "parent_dir": "hard_night"},
        ],
    }
    r1 = client.post("/api/v1/v3/frontier/mixtures/compose", json=payload)
    assert r1.status_code == 201
    m1 = r1.json()
    assert m1["total_samples"] == 10
    assert Path(m1["items_jsonl"]).exists()
    assert Path(m1["recipe_file"]).exists()

    # Deterministic reproducibility: same seed + inputs yield exact same SHA-256 recipe_hash
    r2 = client.post("/api/v1/v3/frontier/mixtures/compose", json=payload)
    assert r2.status_code == 201
    assert r2.json()["recipe_hash"] == m1["recipe_hash"]

    # Saved recipes list
    r_list = client.get("/api/v1/v3/frontier/mixtures?project_id=default")
    assert r_list.status_code == 200
    assert r_list.json()["count"] >= 2

    # Slice histograms: lighting, aspect ratios, object-size buckets
    r_hist = client.post(
        "/api/v1/v3/frontier/curation/slice-histograms",
        json={
            "project_id": "default",
            "root_alias": "output",
            "annotations": [
                {"label": "cone", "box_xyxy": [10, 10, 28, 28]},
                {"label": "car", "box_xyxy": [50, 50, 240, 200]},
                {"label": "person", "box_xyxy": [10, 10, 60, 120]},
            ],
        },
    )
    assert r_hist.status_code == 200
    hist = r_hist.json()
    assert hist["images_analyzed"] == 16
    assert hist["lighting_histogram"]["dark_night"] == 6
    assert hist["lighting_histogram"]["bright_overexposed"] == 10
    assert hist["aspect_ratio_histogram"]["widescreen_16_9"] == 10
    assert hist["aspect_ratio_histogram"]["portrait"] == 6
    assert hist["object_size_histogram"]["small_<32px2"] == 1
    assert hist["object_size_histogram"]["large_>=96px2"] == 1


def test_wave1_dpo_preference_arena_and_project_isolation(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "data" / "input",
        output_root=tmp_path / "data" / "output",
        state_dir=tmp_path / "var" / "state",
    )
    settings.ensure_local_dirs()
    client = TestClient(create_app(settings))

    # Create a second isolated project
    p2 = client.post("/api/v1/v3/projects", json={"name": "robotics-v2"}).json()["project"]["id"]

    # Cast 3 votes in default project (2 decisive + 1 tie)
    for winner, img in [("model_b", "f1.jpg"), ("model_b", "f2.jpg"), ("tie", "f3.jpg")]:
        rv = client.post(
            "/api/v1/v3/frontier/arena/preferences",
            json={
                "project_id": "default",
                "image_relative_path": img,
                "prompt": "Detect hazards",
                "model_a_name": "vlm-small",
                "model_b_name": "vlm-large",
                "model_a_output": "1 pallet",
                "model_b_output": "1 pallet and 1 oil spill",
                "winner": winner,
                "reason_tags": ["better_grounding"],
            },
        )
        assert rv.status_code == 201

    # Verify leaderboard & zero leakage into robotics-v2
    arena_def = client.get("/api/v1/v3/frontier/arena/preferences?project_id=default").json()
    assert arena_def["total_votes"] == 3
    assert arena_def["decisive_dpo_pairs"] == 2
    assert arena_def["leaderboard"][0]["model"] == "vlm-large"
    assert arena_def["leaderboard"][0]["win_rate_pct"] == 100.0

    arena_p2 = client.get(f"/api/v1/v3/frontier/arena/preferences?project_id={p2}").json()
    assert arena_p2["total_votes"] == 0

    # Export DPO JSONL (excludes ties by default)
    r_exp = client.post(
        "/api/v1/v3/frontier/arena/export-dpo",
        json={"project_id": "default", "output_relative_dir": "dpo_out", "include_ties": False},
    )
    assert r_exp.status_code == 201
    exp = r_exp.json()
    assert exp["exported_pairs"] == 2
    assert exp["skipped_pairs"] == 1

    lines = Path(exp["output_file"]).read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["chosen_model"] == "vlm-large"
    assert first["rejected_model"] == "vlm-small"
    assert first["chosen"] == "1 pallet and 1 oil spill"


def test_wave1_unified_vision_cli_end_to_end(tmp_path: Path, capsys) -> None:
    in_root = tmp_path / "input"
    out_root = tmp_path / "output"
    st_dir = tmp_path / "state"
    base_args = ["--input-root", str(in_root), "--output-root", str(out_root), "--state-dir", str(st_dir)]

    _make_pii_test_image(out_root / "raw" / "a.jpg")
    _make_pii_test_image(out_root / "raw" / "a_dup.jpg")

    # 1. projects create & status
    assert run_cli(base_args + ["projects", "create", "CLI Lab"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["project"]["slug"] == "cli-lab"

    assert run_cli(base_args + ["status"]) == 0
    st = json.loads(capsys.readouterr().out)
    assert st["projects_count"] == 2

    # 2. blobs ingest + fsck + gc
    assert run_cli(base_args + ["blobs", "ingest", "--dir", "raw"]) == 0
    bl = json.loads(capsys.readouterr().out)
    assert bl["unique_blobs_total"] == 1 and bl["deduplicated_hits"] == 1

    assert run_cli(base_args + ["fsck"]) == 0
    assert json.loads(capsys.readouterr().out)["healthy"] is True

    assert run_cli(base_args + ["gc"]) == 0
    assert json.loads(capsys.readouterr().out)["dry_run"] is True

    # 3. export shards + redact + histograms
    shards_out = tmp_path / "cli_shards"
    assert run_cli(base_args + ["export", "shards", "--dir", "raw", "--output", str(shards_out)]) == 0
    sh = json.loads(capsys.readouterr().out)
    assert sh["roi"]["curated_samples"] == 1

    redact_out = tmp_path / "cli_redacted"
    assert run_cli(base_args + ["redact", str(out_root / "raw"), "--output", str(redact_out)]) == 0
    assert json.loads(capsys.readouterr().out)["images_processed"] == 2

    assert run_cli(base_args + ["histograms", "--dir", "raw"]) == 0
    assert json.loads(capsys.readouterr().out)["images_analyzed"] == 2

    # 4. CI eval gates return exit code 0 on PASS and exit code 2 on FAIL
    gt_f = tmp_path / "gt.json"
    a_f = tmp_path / "a.json"
    b_f = tmp_path / "b.json"
    gt_f.write_text(json.dumps([{"label": "car", "box_xyxy": [10, 10, 100, 100]}]), encoding="utf-8")
    a_f.write_text(json.dumps([{"label": "car", "box_xyxy": [10, 10, 100, 100], "score": 0.9}]), encoding="utf-8")
    b_f.write_text(json.dumps([]), encoding="utf-8")

    # Regression PASS (a vs a) -> exit 0; Regression FAIL (a vs empty b) -> exit 2
    assert run_cli(base_args + ["eval", "regression", "--gt", str(gt_f), "--baseline", str(a_f), "--candidate", str(a_f)]) == 0
    capsys.readouterr()
    assert run_cli(base_args + ["eval", "regression", "--gt", str(gt_f), "--baseline", str(a_f), "--candidate", str(b_f)]) == 2
    capsys.readouterr()

    # Parity PASS vs FAIL
    assert run_cli(base_args + ["eval", "parity", "--fp32", str(a_f), "--quantized", str(a_f)]) == 0
    capsys.readouterr()
    assert run_cli(base_args + ["eval", "parity", "--fp32", str(a_f), "--quantized", str(b_f)]) == 2
    capsys.readouterr()
