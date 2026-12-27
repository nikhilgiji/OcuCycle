"""End-to-End Tests for V3.5 Wave 2: Git-Style VisionVCS, Canonical Annotations & Multi-Camera Episodes."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from visionops.api.app import create_app
from visionops.config import Settings
from visionops.storage.annotations import (
    export_coco_annotations,
    export_yolo_lines,
    import_coco_annotations,
    import_yolo_lines,
    normalize_ontology,
    resolve_label_state,
    validate_and_normalize_annotation,
)
from visionops.vision_cli import run_cli


def _make_img(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (200, 150)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="PNG")
    return path


def _test_client(tmp_path: Path) -> tuple[TestClient, Settings]:
    cfg = Settings(
        input_root=tmp_path / "data" / "input",
        output_root=tmp_path / "data" / "output",
        state_dir=tmp_path / "var" / "state",
        models_dir=tmp_path / "models",
    )
    cfg.ensure_local_dirs()
    app = create_app(cfg)
    return TestClient(app), cfg


def test_wave2_canonical_annotations_and_coco_yolo_roundtrip() -> None:
    ont = normalize_ontology(None)

    # P0 bbox + P1 polygon + P2 keypoints & rotated_box
    a_bbox, ont = validate_and_normalize_annotation(
        {"ann_id": "ann_box_1", "kind": "bbox", "class_name": "forklift", "bbox_xyxy": [20.0, 30.0, 120.0, 110.0]},
        ontology=ont,
    )
    a_poly, ont = validate_and_normalize_annotation(
        {
            "ann_id": "ann_poly_1",
            "kind": "polygon",
            "class_name": "pallet",
            "polygon": [[10, 10], [60, 10], [60, 50], [10, 50]],
        },
        ontology=ont,
    )
    a_kp, ont = validate_and_normalize_annotation(
        {"kind": "keypoints", "class_name": "worker", "keypoints": [[50, 40, 2], [55, 60, 2]]},
        ontology=ont,
    )
    a_rot, ont = validate_and_normalize_annotation(
        {"kind": "rotated_box", "class_name": "vehicle", "rotated_box": {"cx": 100, "cy": 80, "w": 40, "h": 20, "angle_deg": 35}},
        ontology=ont,
    )
    assert ont is not None and len(ont["classes"]) == 4
    assert a_kp["kind"] == "keypoints" and a_rot["kind"] == "rotated_box"

    # Explicit unlabeled vs reviewed_negative vs annotated semantics
    assert resolve_label_state([], None) == "unlabeled"
    assert resolve_label_state([], "reviewed_negative") == "reviewed_negative"
    assert resolve_label_state([a_bbox], None) == "annotated"
    try:
        resolve_label_state([], "annotated")
        raise AssertionError("Should reject annotated state with 0 annotations")
    except ValueError:
        pass

    # Lossless COCO round-trip (preserving geometry + reviewed_negative state)
    samples = {
        "img_a.png": {
            "sample_id": "img_a.png",
            "metadata": {"width": 200, "height": 150},
            "label_state": "annotated",
            "annotations": [a_bbox, a_poly],
        },
        "img_empty_checked.png": {
            "sample_id": "img_empty_checked.png",
            "metadata": {"width": 200, "height": 150},
            "label_state": "reviewed_negative",
            "annotations": [],
        },
    }
    coco = export_coco_annotations(samples, ont)
    imported, ont_back = import_coco_annotations(coco)
    assert imported["img_empty_checked.png"]["label_state"] == "reviewed_negative"
    assert len(imported["img_a.png"]["annotations"]) == 2
    box_back = [a for a in imported["img_a.png"]["annotations"] if a["kind"] == "bbox"][0]
    assert box_back["bbox_xyxy"] == [20.0, 30.0, 120.0, 110.0]

    # Exact YOLO pixel <-> normalized round-trip
    yolo_lines = export_yolo_lines([a_bbox], image_width=200, image_height=150, ontology=ont_back)
    assert len(yolo_lines) == 1
    parsed_yolo = import_yolo_lines(yolo_lines, image_width=200, image_height=150, ontology=ont_back)
    assert len(parsed_yolo) == 1
    for got, exp in zip(parsed_yolo[0]["bbox_xyxy"], [20.0, 30.0, 120.0, 110.0], strict=True):
        assert abs(got - exp) < 0.05


def test_wave2_vcs_staging_atomic_commits_tags_checkout_revert_reset(tmp_path: Path) -> None:
    client, cfg = _test_client(tmp_path)
    out = cfg.output_root
    _make_img(out / "batch1" / "a.png", (200, 40, 40))
    _make_img(out / "batch1" / "b_copy.png", (200, 40, 40))  # exact duplicate content of a.png
    _make_img(out / "batch1" / "c.png", (40, 180, 90))

    # Stage directory into CAS blob store + index
    r_stage = client.post(
        "/api/v1/v3/vcs/stage-dir",
        json={"project_id": "default", "root_alias": "output", "parent_dir": "batch1", "split": "train"},
    )
    assert r_stage.status_code == 200, r_stage.text
    st = r_stage.json()
    assert st["staged_count"] == 3
    assert st["deduplicated_blob_hits"] >= 1

    # Commit 1
    r_c1 = client.post("/api/v1/v3/vcs/commit", json={"project_id": "default", "message": "Initial CAS dataset", "author": "alice"})
    assert r_c1.status_code == 200, r_c1.text
    c1 = r_c1.json()
    c1_id = c1["commit_id"]
    assert c1["stats"]["sample_count"] == 3

    # Immutable tag v1.0.0 + duplicate rejection
    r_tag = client.post("/api/v1/v3/vcs/tags", json={"project_id": "default", "name": "v1.0.0", "ref": c1_id[:10]})
    assert r_tag.status_code == 200
    assert r_tag.json()["commit_id"] == c1_id
    r_tag_dup = client.post("/api/v1/v3/vcs/tags", json={"project_id": "default", "name": "v1.0.0"})
    assert r_tag_dup.status_code == 400

    # Stage an extra val sample + Commit 2
    _make_img(out / "batch2" / "val_01.png", (10, 60, 210))
    r_s2 = client.post(
        "/api/v1/v3/vcs/stage-dir",
        json={"project_id": "default", "root_alias": "output", "parent_dir": "batch2", "prefix": "valset", "split": "val"},
    )
    assert r_s2.status_code == 200
    r_c2 = client.post("/api/v1/v3/vcs/commit", json={"project_id": "default", "message": "Add val sample"})
    assert r_c2.status_code == 200
    c2_id = r_c2.json()["commit_id"]
    assert r_c2.json()["stats"]["sample_count"] == 4

    # Materializing checkouts: full, metadata_only, and split=val
    r_co_full = client.post(
        "/api/v1/v3/vcs/checkout",
        json={"project_id": "default", "ref": "v1.0.0", "output_relative_dir": "co_v1", "mode": "full"},
    )
    assert r_co_full.status_code == 200, r_co_full.text
    assert r_co_full.json()["sample_count"] == 3
    assert r_co_full.json()["files_materialized"] == 3
    assert (out / "co_v1" / "annotations_coco.json").exists()
    assert (out / "co_v1" / "CHECKOUT_RECEIPT.json").exists()

    r_co_meta = client.post(
        "/api/v1/v3/vcs/checkout",
        json={"project_id": "default", "ref": "HEAD", "output_relative_dir": "co_meta", "mode": "metadata_only"},
    )
    assert r_co_meta.status_code == 200
    assert r_co_meta.json()["files_materialized"] == 0
    assert r_co_meta.json()["sample_count"] == 4

    r_co_split = client.post(
        "/api/v1/v3/vcs/checkout",
        json={"project_id": "default", "ref": "HEAD", "output_relative_dir": "co_val", "mode": "split", "split_filter": "val"},
    )
    assert r_co_split.status_code == 200
    assert r_co_split.json()["sample_count"] == 1

    # Safe revert of c2 restores 3 samples via a NEW commit (non-destructive history)
    r_rev = client.post("/api/v1/v3/vcs/revert", json={"project_id": "default", "target_ref": c2_id})
    assert r_rev.status_code == 200, r_rev.text
    assert r_rev.json()["stats"]["sample_count"] == 3
    assert len(client.get("/api/v1/v3/vcs/log?project_id=default").json()["items"]) == 3

    # Audited reset back to v1.0.0
    r_rst = client.post(
        "/api/v1/v3/vcs/reset",
        json={"project_id": "default", "target_ref": "v1.0.0", "mode": "hard", "reason": "rollback test"},
    )
    assert r_rst.status_code == 200
    assert client.get("/api/v1/v3/vcs/status?project_id=default").json()["head_commit"] == c1_id


def test_wave2_semantic_diff_and_three_way_merge_with_conflicts(tmp_path: Path) -> None:
    client, cfg = _test_client(tmp_path)
    out = cfg.output_root
    _make_img(out / "raw" / "s1.png", (120, 80, 40))
    _make_img(out / "raw" / "s2.png", (30, 140, 200))
    _make_img(out / "raw" / "s2_new.png", (250, 220, 10))

    # Base commit on main
    r_base_stage = client.post(
        "/api/v1/v3/vcs/stage-samples",
        json={
            "project_id": "default",
            "samples": [
                {
                    "sample_id": "s1.png",
                    "relative_path": "raw/s1.png",
                    "metadata": {"lighting": "day", "notes": None},
                    "split": "train",
                    "annotations": [{"ann_id": "a1", "kind": "bbox", "class_name": "car", "bbox_xyxy": [10, 10, 60, 60]}],
                },
                {
                    "sample_id": "s2.png",
                    "relative_path": "raw/s2.png",
                    "metadata": {"lighting": "day"},
                    "split": "train",
                    "label_state": "reviewed_negative",
                },
            ],
        },
    )
    assert r_base_stage.status_code == 200, r_base_stage.text
    base_commit = client.post("/api/v1/v3/vcs/commit", json={"project_id": "default", "message": "base"}).json()["commit_id"]

    # Create experiment branch for clean auto-merge test
    assert client.post("/api/v1/v3/vcs/branches", json={"project_id": "default", "name": "feat-clean"}).status_code == 200
    assert client.post("/api/v1/v3/vcs/branches/switch", json={"project_id": "default", "name": "feat-clean"}).status_code == 200

    # On feat-clean: edit metadata.weather on s1 + add non-overlapping box a2; also rename s2.png -> s2_renamed.png (same blob)
    r_fc = client.post(
        "/api/v1/v3/vcs/stage-samples",
        json={
            "project_id": "default",
            "samples": [
                {
                    "sample_id": "s1.png",
                    "merge_metadata": True,
                    "metadata": {"weather": "clear"},
                    "annotations": [
                        {"ann_id": "a1", "kind": "bbox", "class_name": "car", "bbox_xyxy": [10, 10, 60, 60]},
                        {"ann_id": "a2", "kind": "bbox", "class_name": "person", "bbox_xyxy": [120, 40, 170, 130]},
                    ],
                },
                {
                    "sample_id": "s2_renamed.png",
                    "relative_path": "raw/s2.png",
                    "metadata": {"lighting": "day"},
                    "split": "val",
                },
            ],
        },
    )
    assert r_fc.status_code == 200
    assert client.post("/api/v1/v3/vcs/unstage", json={"project_id": "default", "sample_ids": ["s2.png"]}).status_code == 200
    feat_commit = client.post("/api/v1/v3/vcs/commit", json={"project_id": "default", "message": "feat clean edits"}).json()["commit_id"]

    # Semantic diff between base and feat-clean: verifies rename, metadata_changed, annotation_changed
    diff = client.post("/api/v1/v3/vcs/diff", json={"project_id": "default", "from_ref": base_commit, "to_ref": feat_commit}).json()
    assert diff["summary"]["renamed"] == 1
    assert diff["summary"]["metadata_changed"] == 1
    assert diff["summary"]["annotation_changed"] == 1

    # Switch back to main and make a DISJOINT edit on s1 (metadata.lighting -> dusk, missing vs null check on notes)
    assert client.post("/api/v1/v3/vcs/branches/switch", json={"project_id": "default", "name": "main"}).status_code == 200
    assert client.post(
        "/api/v1/v3/vcs/stage-samples",
        json={
            "project_id": "default",
            "samples": [
                {
                    "sample_id": "s1.png",
                    "metadata": {"lighting": "dusk"},  # notes removed (null -> missing)
                }
            ],
        },
    ).status_code == 200
    main_commit = client.post("/api/v1/v3/vcs/commit", json={"project_id": "default", "message": "main lighting dusk"}).json()["commit_id"]

    # Check missing vs null in diff
    md_diff = client.post("/api/v1/v3/vcs/diff", json={"project_id": "default", "from_ref": base_commit, "to_ref": main_commit}).json()
    notes_field = [f for f in md_diff["metadata_changed"][0]["fields"] if f["field"] == "notes"][0]
    assert notes_field["old_state"] == "null" and notes_field["new_state"] == "missing"

    # 3-Way Auto-Merge of feat-clean into main succeeds with 0 conflicts!
    m_clean = client.post("/api/v1/v3/vcs/merge", json={"project_id": "default", "source_ref": "feat-clean"})
    assert m_clean.status_code == 200, m_clean.text
    assert m_clean.json()["status"] == "merged"
    assert len(m_clean.json()["commit"]["parents"]) == 2

    # Now create a conflicting branch where both sides edit annotation a1 differently
    assert client.post("/api/v1/v3/vcs/branches", json={"project_id": "default", "name": "feat-conflict"}).status_code == 200
    assert client.post("/api/v1/v3/vcs/branches/switch", json={"project_id": "default", "name": "feat-conflict"}).status_code == 200
    assert client.post(
        "/api/v1/v3/vcs/stage-samples",
        json={
            "project_id": "default",
            "samples": [
                {
                    "sample_id": "s1.png",
                    "annotations": [{"ann_id": "a1", "kind": "bbox", "class_name": "truck", "bbox_xyxy": [12, 12, 65, 65]}],
                }
            ],
        },
    ).status_code == 200
    assert client.post("/api/v1/v3/vcs/commit", json={"project_id": "default", "message": "relabel a1 truck"}).status_code == 200

    assert client.post("/api/v1/v3/vcs/branches/switch", json={"project_id": "default", "name": "main"}).status_code == 200
    assert client.post(
        "/api/v1/v3/vcs/stage-samples",
        json={
            "project_id": "default",
            "samples": [
                {
                    "sample_id": "s1.png",
                    "annotations": [{"ann_id": "a1", "kind": "bbox", "class_name": "van", "bbox_xyxy": [8, 8, 58, 58]}],
                }
            ],
        },
    ).status_code == 200
    assert client.post("/api/v1/v3/vcs/commit", json={"project_id": "default", "message": "relabel a1 van"}).status_code == 200

    # Merge pauses with persisted conflict record and blocks direct commit
    m_conf = client.post("/api/v1/v3/vcs/merge", json={"project_id": "default", "source_ref": "feat-conflict"})
    assert m_conf.status_code == 200
    mc = m_conf.json()
    assert mc["status"] == "conflicts"
    assert mc["conflict_count"] == 1
    assert client.post("/api/v1/v3/vcs/commit", json={"project_id": "default", "message": "should fail"}).status_code == 400

    # Resolve conflict explicitly -> automatically finishes 2-parent merge commit
    r_res = client.post(
        "/api/v1/v3/vcs/conflicts/resolve",
        json={"project_id": "default", "merge_id": mc["merge_id"], "sample_id": "s1.png", "resolution": "theirs"},
    )
    assert r_res.status_code == 200, r_res.text
    assert r_res.json()["completed"] is True
    assert r_res.json()["remaining_conflicts"] == 0
    assert len(r_res.json()["commit"]["parents"]) == 2


def test_wave2_multicam_episodes_alignment_split_and_vcs_stage(tmp_path: Path) -> None:
    client, cfg = _test_client(tmp_path)
    out = cfg.output_root
    for cam in ("front", "left", "wrist"):
        for i in range(1, 4):
            _make_img(out / cam / f"f{i}.png", (40 * i, 90, 150))

    # Create 3 episodes; episode 1 has 2 complete sync frames + 1 partial (wrist skew 60ms > 25ms tolerance)
    ep_ids: list[str] = []
    for ep_idx in range(1, 4):
        r = client.post(
            "/api/v1/v3/episodes",
            json={
                "project_id": "default",
                "name": f"robot_pick_place_{ep_idx:02d}",
                "reference_camera": "cam_front",
                "sync_tolerance_ms": 25.0,
                "cameras": [
                    {
                        "camera_id": "cam_front",
                        "frames": [
                            {"timestamp_ms": 1000.0, "relative_path": "front/f1.png"},
                            {"timestamp_ms": 1033.3, "relative_path": "front/f2.png"},
                            {"timestamp_ms": 1066.6, "relative_path": "front/f3.png"},
                        ],
                    },
                    {
                        "camera_id": "cam_left",
                        "frames": [
                            {"timestamp_ms": 1003.0, "relative_path": "left/f1.png"},
                            {"timestamp_ms": 1035.0, "relative_path": "left/f2.png"},
                            {"timestamp_ms": 1070.0, "relative_path": "left/f3.png"},
                        ],
                    },
                    {
                        "camera_id": "cam_wrist",
                        "frames": [
                            {"timestamp_ms": 999.0, "relative_path": "wrist/f1.png"},
                            {"timestamp_ms": 1034.5, "relative_path": "wrist/f2.png"},
                            {"timestamp_ms": 1130.0, "relative_path": "wrist/f3.png"},  # out of ±25ms tolerance!
                        ],
                    },
                ],
            },
        )
        assert r.status_code == 200, r.text
        ep = r.json()
        assert ep["telemetry"]["total_ref_frames"] == 3
        assert ep["telemetry"]["complete_sync_frames"] == 2
        assert ep["telemetry"]["partial_sync_frames"] == 1
        assert ep["telemetry"]["max_skew_ms"] <= 25.0
        ep_ids.append(ep["episode_id"])

    # Episode-level group split guarantees zero overlap across splits
    r_sp = client.post("/api/v1/v3/episodes/split", json={"project_id": "default", "seed": 42})
    assert r_sp.status_code == 200
    sp = r_sp.json()
    assert sp["leakage_guaranteed_zero"] is True
    assert sp["episode_count"] == 3
    all_assigned = sp["splits"]["train"] + sp["splits"]["val"] + sp["splits"]["test"]
    assert len(all_assigned) == len(set(all_assigned)) == 3

    # Stage episode 1 complete sync frames (2 sync groups * 3 cameras = 6 multi-view samples) into VisionVCS and commit
    r_st = client.post(
        f"/api/v1/v3/episodes/{ep_ids[0]}/stage-vcs",
        json={"project_id": "default", "split": "train", "only_complete_sync": True},
    )
    assert r_st.status_code == 200, r_st.text
    assert r_st.json()["staged_count"] == 6
    r_cm = client.post("/api/v1/v3/vcs/commit", json={"project_id": "default", "message": "Commit aligned multi-cam episode"})
    assert r_cm.status_code == 200
    assert r_cm.json()["stats"]["sample_count"] == 6


def test_wave2_unified_vision_cli_git_vcs_and_episodes(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    state_dir = tmp_path / "state"
    _make_img(out_dir / "ds" / "a.png", (180, 60, 60))
    _make_img(out_dir / "ds" / "b.png", (60, 180, 60))
    base = ["--input-root", str(in_dir), "--output-root", str(out_dir), "--state-dir", str(state_dir)]

    def _run(extra: list[str]) -> tuple[int, dict]:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = run_cli(base + extra)
        return rc, json.loads(buf.getvalue())

    rc, res_add = _run(["add", str(out_dir / "ds"), "--split", "train"])
    assert rc == 0 and res_add["staged_count"] == 2

    rc, res_cm = _run(["commit", "-m", "CLI initial commit"])
    assert rc == 0 and res_cm["stats"]["sample_count"] == 2

    rc, res_tag = _run(["tag", "v1.0.0"])
    assert rc == 0 and res_tag["tag"] == "v1.0.0"

    rc, res_br = _run(["branch", "create", "exp"])
    assert rc == 0 and res_br["name"] == "exp"

    rc, _ = _run(["switch", "exp"])
    assert rc == 0
    _make_img(out_dir / "ds2" / "c.png", (60, 60, 180))
    rc, _ = _run(["add", str(out_dir / "ds2"), "--prefix", "extra", "--split", "val"])
    assert rc == 0
    rc, _ = _run(["commit", "-m", "Add extra val"])
    assert rc == 0

    rc, res_diff = _run(["diff", "v1.0.0", "HEAD"])
    assert rc == 0 and res_diff["summary"]["added"] == 1

    rc, _ = _run(["switch", "main"])
    assert rc == 0
    rc, res_merge = _run(["merge", "exp"])
    assert rc == 0 and res_merge["status"] == "fast_forward"

    co_dir = tmp_path / "checked_out"
    rc, res_co = _run(["checkout", "HEAD", "--output", str(co_dir), "--mode", "full"])
    assert rc == 0 and res_co["sample_count"] == 3 and (co_dir / "CHECKOUT_RECEIPT.json").exists()

    # Episode CLI create & split
    ep_spec = tmp_path / "ep.json"
    ep_spec.write_text(
        json.dumps(
            {
                "name": "cli_rig_01",
                "sync_tolerance_ms": 20.0,
                "cameras": [
                    {"camera_id": "c0", "frames": [{"timestamp_ms": 100.0, "relative_path": "ds/a.png"}]},
                    {"camera_id": "c1", "frames": [{"timestamp_ms": 105.0, "relative_path": "ds/b.png"}]},
                ],
            }
        ),
        encoding="utf-8",
    )
    rc, ep_res = _run(["episodes", "create", str(ep_spec)])
    assert rc == 0 and ep_res["telemetry"]["complete_sync_frames"] == 1
    rc, sp_res = _run(["episodes", "split"])
    assert rc == 0 and sp_res["episode_count"] == 1
