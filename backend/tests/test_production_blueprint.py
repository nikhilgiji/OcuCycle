"""Exhaustive unit, API, mathematical-invariant & RBAC tests for all 12 Production CV Blueprint
Inference-Only & Data-Engine SOTA Modules.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from visionops.api.app import create_app
from visionops.config import Settings
from visionops.core.conversion.onnx_export import detect_output_head_nodes, quantize_onnx_static_mixed_precision
from visionops.core.curation.sft_rlhf import audit_vlm_json_and_counts, export_vlm_ptq_calibration_pack
from visionops.core.datasets.smart_split import (
    GoldenSliceStore,
    build_smart_split,
    compute_long_tail_sampling_weights,
)
from visionops.core.evaluation.calibration import (
    fit_temperature_scaling,
    optimize_detection_per_class_nms,
    optimize_multilabel_thresholds,
)
from visionops.core.evaluation.multitask import evaluate_panoptic
from visionops.core.evaluation.shadow_mode import evaluate_shadow_rollout
from visionops.core.image.sahi_wbf import run_sahi_tiled_detection, weighted_boxes_fusion
from visionops.core.image.tiling_augment import (
    augment_copy_paste,
    augment_mixup,
    augment_mosaic_4,
    augment_obb_rotate,
    stitch_tiles_weighted,
    tile_image_to_dir,
)
from visionops.core.ocr.pipeline import (
    crop_and_deskew_roi,
    evaluate_ocr,
    generate_synthetic_ocr_crops,
    validate_ocr_text,
)
from visionops.core.segmentation.postprocess import postprocess_segmentation_mask
from visionops.core.spatial3d.calibration_tracker import (
    hungarian_linear_assignment,
    track_and_audit_3d_cuboids,
    verify_camera_lidar_calibration,
)


def test_smart_split_v2_fixed_counts_entity_geo_multilabel_and_long_tail(tmp_path: Path) -> None:
    # Build 400 multi-label samples across 40 cameras & 20 geo cells
    samples = []
    for i in range(400):
        cam = f"cam_{i % 40:02d}"
        labels = ["car"]
        if i % 5 == 0:
            labels.append("pedestrian")
        if i % 20 == 0:
            labels.append("rare_defect")
        samples.append(
            {
                "sample_id": f"s_{i:04d}",
                "relative_path": f"{cam}/frame_{i:04d}.jpg",
                "camera_id": cam,
                "lat": 37.70 + (i % 20) * 0.05,
                "lon": -122.50 + (i % 10) * 0.05,
                "vendor_template": f"vendor_{i % 20:02d}",
                "labels": labels,
            }
        )

    # 1. Fixed val/test budget + entity grouping (camera_id) + iterative multi-label stratification
    res = build_smart_split(
        samples,
        val_count=40,
        test_count=40,
        group_by="camera_id",
        stratify_multilabel=True,
        seed=42,
        output_dir=tmp_path / "split_out",
    )
    assert res["zero_leakage_verified"] is True
    assert res["cross_split_entity_overlaps"] == {"train_val": 0, "train_test": 0, "val_test": 0}
    assert res["counts"]["train"] + res["counts"]["val"] + res["counts"]["test"] == 400
    assert res["counts"]["val"] > 0 and res["counts"]["test"] > 0
    # Rare defect must appear in both train and at least one eval split cleanly
    assert res["per_class_distribution"]["rare_defect"]["train"] > 0
    assert (res["per_class_distribution"]["rare_defect"]["val"] + res["per_class_distribution"]["rare_defect"]["test"]) > 0
    assert (tmp_path / "split_out" / "smart_split_manifest.json").exists()
    assert (tmp_path / "split_out" / "smart_split_manifest.csv").exists()

    # 2. Geo-fence spatial grid splitting (zero geo cell overlap)
    geo_res = build_smart_split(samples, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, group_by="geo_fence", geo_cell_km=2.0)
    assert geo_res["zero_leakage_verified"] is True
    assert geo_res["total_groups"] > 1

    # 3. Long-tail sampling weights (Effective Number & Temperature)
    lt_samples = (
        [{"sample_id": f"maj_{i}", "labels": ["normal"]} for i in range(500)]
        + [{"sample_id": f"mid_{i}", "labels": ["scratch"]} for i in range(50)]
        + [{"sample_id": f"min_{i}", "labels": ["crack"]} for i in range(5)]
    )
    lt_eff = compute_long_tail_sampling_weights(lt_samples, strategy="effective_number", beta=0.999, output_path=tmp_path / "weights.json")
    assert lt_eff["imbalance_ratio_before"] == pytest.approx(100.0, rel=1e-2)
    assert lt_eff["imbalance_ratio_after"] < 15.0
    assert lt_eff["imbalance_reduction_factor"] > 6.0
    assert (tmp_path / "weights.json").exists()

    lt_temp = compute_long_tail_sampling_weights(lt_samples, strategy="temperature", temperature=2.0)
    assert lt_temp["imbalance_ratio_after"] < lt_temp["imbalance_ratio_before"]


def test_golden_slices_ci_gate_persistence(tmp_path: Path) -> None:
    store = GoldenSliceStore(tmp_path / "state")
    rec = store.upsert_slice(
        "proj_a",
        name="night_glare",
        sample_ids=["s1", "s2"],
        min_f1=0.85,
        min_recall=0.80,
        min_precision=0.80,
    )
    assert rec["version"] == 1
    assert len(store.list_slices("proj_a")) == 1

    # Passing evaluation -> exit code 0
    good_samples = [
        {"sample_id": "s1", "gt_boxes": [{"bbox": [0, 0, 50, 50], "label": "car"}], "pred_boxes": [{"bbox": [1, 1, 49, 49], "label": "car", "score": 0.9}]},
        {"sample_id": "s2", "gt_boxes": [{"bbox": [10, 10, 60, 60], "label": "car"}], "pred_boxes": [{"bbox": [10, 10, 60, 60], "label": "car", "score": 0.95}]},
    ]
    res_pass = store.evaluate_ci_gate("proj_a", samples=good_samples)
    assert res_pass["ci_gate_passed"] is True
    assert res_pass["exit_code"] == 0

    # Regression evaluation -> exit code 2
    bad_samples = [
        {"sample_id": "s1", "gt_boxes": [{"bbox": [0, 0, 50, 50], "label": "car"}], "pred_boxes": []},
        {"sample_id": "s2", "gt_boxes": [{"bbox": [10, 10, 60, 60], "label": "car"}], "pred_boxes": []},
    ]
    res_fail = store.evaluate_ci_gate("proj_a", samples=bad_samples)
    assert res_fail["ci_gate_passed"] is False
    assert res_fail["exit_code"] == 2
    assert store.delete_slice("proj_a", "night_glare") is True


def test_temperature_scaling_multilabel_sla_and_per_class_nms() -> None:
    # 1. Overconfident multi-class logits (T_true ~ 3.0)
    rng = np.random.default_rng(7)
    n, c = 600, 4
    true_logits = rng.normal(0.0, 1.2, size=(n, c))
    exps = np.exp(true_logits - np.max(true_logits, axis=1, keepdims=True))
    probs_true = exps / np.sum(exps, axis=1, keepdims=True)
    labels = [int(rng.choice(c, p=probs_true[i])) for i in range(n)]
    overconfident_logits = true_logits * 3.5

    cal = fit_temperature_scaling(overconfident_logits, labels, mode="multiclass", n_bins=15)
    assert cal["optimal_temperature"] > 2.0
    assert cal["after"]["nll"] < cal["before"]["nll"]
    assert cal["after"]["ece"] < cal["before"]["ece"]
    assert cal["ece_reduction_pct"] > 50.0
    assert len(cal["after"]["reliability_bins"]) == 15

    # Multi-label temperature scaling
    ml_targets = (rng.random((300, 3)) < 0.3).astype(int)
    ml_logits = np.where(ml_targets == 1, 3.8, -3.8) + rng.normal(0.0, 2.5, size=(300, 3))
    cal_ml = fit_temperature_scaling(ml_logits, ml_targets, mode="multilabel", n_bins=10)
    assert cal_ml["after"]["nll"] <= cal_ml["before"]["nll"] + 1e-6

    # 2. Multi-label SLA threshold optimizer (recall @ precision >= 0.90)
    probs = np.zeros((200, 2), dtype=np.float64)
    targets = np.zeros((200, 2), dtype=np.int8)
    targets[:50, 0] = 1
    probs[:50, 0] = np.linspace(0.20, 0.45, 50)  # all below default 0.5 -> baseline F1 = 0!
    probs[50:, 0] = np.linspace(0.01, 0.18, 150)
    targets[100:150, 1] = 1
    probs[100:150, 1] = np.linspace(0.75, 0.98, 50)
    probs[:100, 1] = np.linspace(0.10, 0.65, 100)
    probs[150:, 1] = np.linspace(0.10, 0.65, 50)

    sla = optimize_multilabel_thresholds(
        probs,
        targets,
        class_names=["rare_defect", "glare"],
        objective="max_recall_at_precision",
        min_precision=0.90,
    )
    assert sla["optimized_macro_f1"] > sla["baseline_macro_f1"] + 0.35
    assert sla["thresholds_by_class"]["rare_defect"] < 0.25
    assert sla["thresholds_by_class"]["glare"] > 0.65
    assert all(row["sla_satisfied"] for row in sla["per_class"])

    # 3. Per-class detection confidence & NMS IoU tuning
    det_samples = [
        {
            "gt_boxes": [
                {"bbox": [10, 10, 60, 60], "label": "bolt"},
                {"bbox": [120, 120, 220, 220], "label": "panel"},
            ],
            "pred_boxes": [
                {"bbox": [10, 10, 60, 60], "label": "bolt", "score": 0.18},
                {"bbox": [12, 12, 62, 62], "label": "bolt", "score": 0.16},
                {"bbox": [120, 120, 220, 220], "label": "panel", "score": 0.85},
                {"bbox": [123, 123, 223, 223], "label": "panel", "score": 0.45},
                {"bbox": [300, 300, 360, 360], "label": "panel", "score": 0.35},
            ],
        }
    ]
    nms_res = optimize_detection_per_class_nms(det_samples, nms_mode="class_aware")
    assert nms_res["optimized_macro_f1"] >= nms_res["baseline_macro_f1"]
    assert nms_res["optimized_macro_f1"] == pytest.approx(1.0, abs=1e-4)
    nms_free = optimize_detection_per_class_nms(det_samples, nms_mode="nms_free")
    assert nms_free["per_class_serving_config"]["panel"]["nms_iou_threshold"] is None


def test_sahi_wbf_feather_stitch_box_obb_augment_morphology_panoptic_and_static_ptq(tmp_path: Path) -> None:
    # 1. SAHI Tiled Detection + WBF
    img_4k = tmp_path / "scene.png"
    arr = np.full((512, 512, 3), 120, dtype=np.uint8)
    # Paint tiny bright object at (300, 300, 320, 320)
    arr[300:320, 300:320] = [255, 40, 40]
    Image.fromarray(arr).save(img_4k)

    def tiny_detector(crop: Image.Image) -> list[dict]:
        a = np.asarray(crop)
        ys, xs = np.where((a[:, :, 0] > 230) & (a[:, :, 1] < 80))
        if len(xs) < 10:
            return []
        return [{"bbox": [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)], "score": 0.9, "label": "tiny_red"}]

    sahi_res = run_sahi_tiled_detection(img_4k, tiny_detector, tile_size=256, overlap_ratio=0.35, include_full_image=False, merge_mode="wbf")
    assert sahi_res["tiles_evaluated"] >= 4
    assert sahi_res["fused_detections_count"] == 1
    fused_box = sahi_res["detections"][0]["bbox"]
    assert abs(fused_box[0] - 300.0) <= 2.0 and abs(fused_box[2] - 320.0) <= 2.0

    # Direct WBF check
    wbf_out = weighted_boxes_fusion(
        [
            {"bbox": [10, 10, 50, 50], "score": 0.9, "label": "a"},
            {"bbox": [12, 12, 52, 52], "score": 0.6, "label": "a"},
        ],
        iou_thr=0.5,
    )
    assert len(wbf_out) == 1 and wbf_out[0]["fused_from_tiles"] == 2

    # 2. Seamless Weighted Feather Tile Stitcher
    tdir = tmp_path / "tiles"
    tile_image_to_dir(img_4k, tdir, tile_size=256, overlap=64, image_format="png")
    stitched_p = tmp_path / "stitched_weighted.png"
    st_res = stitch_tiles_weighted(tdir, stitched_p)
    assert st_res["width"] == 512 and st_res["height"] == 512 and stitched_p.exists()
    stitched_arr = np.asarray(Image.open(stitched_p))
    assert float(np.mean(np.abs(stitched_arr.astype(np.float32) - arr.astype(np.float32)))) < 1.5

    # 3. Box & OBB-Aware Offline Augmentations (Mosaic, MixUp, Copy-Paste, OBB Rotate)
    items = [{"image_path": img_4k, "boxes": [{"bbox": [300, 300, 320, 320], "label": "tiny_red"}]} for _ in range(4)]
    mos = augment_mosaic_4(items, tmp_path / "mosaic.jpg", canvas_size=640, seed=42)
    assert mos["boxes_count"] == 4 and Path(mos["output_path"]).exists()

    mix = augment_mixup(items[0], items[1], tmp_path / "mixup.jpg", alpha=0.4)
    assert mix["boxes_count"] == 2 and Path(mix["output_path"]).exists()

    cp = augment_copy_paste(items[0], items[1], tmp_path / "copypaste.jpg", max_objects=1, seed=42)
    assert cp["pasted_objects"] == 1 and cp["boxes_count"] == 2

    obb_res = augment_obb_rotate(
        img_4k,
        [{"cx": 256.0, "cy": 256.0, "w": 80.0, "h": 40.0, "angle_deg": 15.0, "label": "pallet"}],
        angle_deg=35.0,
        output_path=tmp_path / "obb_rot.jpg",
        expand=True,
    )
    assert obb_res["any_corners_clipped"] is False
    assert obb_res["obb_boxes"][0]["angle_deg"] == pytest.approx(50.0, abs=1e-2)

    # 4. Morphological Mask Cleanup (removes speckles & fills internal hole)
    noisy = np.zeros((64, 64), dtype=np.uint8)
    noisy[16:48, 16:48] = 1
    noisy[28:34, 28:34] = 0  # internal hole
    noisy[3:5, 3:5] = 1  # stray speckle
    mp = postprocess_segmentation_mask(noisy, min_area_px=25, fill_holes=True, open_kernel=3, close_kernel=3)
    assert mp["kept_components"] == 1
    assert mp["cleaned_mask"][30, 30] == 1  # hole filled
    assert mp["cleaned_mask"][4, 4] == 0  # speckle removed
    assert mp["polygon_count"] == 1

    # 5. Panoptic Quality (PQ = SQ * RQ)
    m1 = np.zeros((16, 16), dtype=np.uint8)
    m1[2:8, 2:8] = 1
    m2 = np.zeros((16, 16), dtype=np.uint8)
    m2[10:16, :] = 1
    pq = evaluate_panoptic(
        [
            {
                "gt_segments": [{"id": 1, "category": "car", "is_thing": True, "mask": m1}, {"id": 2, "category": "road", "is_thing": False, "mask": m2}],
                "pred_segments": [{"id": 1, "category": "car", "is_thing": True, "mask": m1}, {"id": 2, "category": "road", "is_thing": False, "mask": m2}],
            }
        ],
        thing_classes=["car"],
        stuff_classes=["road"],
    )
    assert pq["summary"]["pq"] == pytest.approx(1.0, abs=1e-4)
    assert pq["summary"]["pq_things"] == pytest.approx(1.0, abs=1e-4)
    assert pq["summary"]["pq_stuff"] == pytest.approx(1.0, abs=1e-4)

    # 6. Static INT8 Mixed-Precision ONNX PTQ (INT8 backbone + FP32 output head protection)
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(12)
    w1 = numpy_helper.from_array(rng.normal(0, 0.3, (8, 3, 3, 3)).astype(np.float32), name="w1")
    w2 = numpy_helper.from_array(rng.normal(0, 0.3, (4, 8, 1, 1)).astype(np.float32), name="w2")
    n1 = helper.make_node("Conv", ["input", "w1"], ["h1"], name="backbone_conv", pads=[1, 1, 1, 1])
    n2 = helper.make_node("Relu", ["h1"], ["h2"], name="backbone_relu")
    n3 = helper.make_node("Conv", ["h2", "w2"], ["output"], name="detect_head_conv")
    graph = helper.make_graph(
        [n1, n2, n3],
        "tiny_det",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 16, 16])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4, 16, 16])],
        initializer=[w1, w2],
    )
    model_proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model_proto.ir_version = 9
    src_onnx = tmp_path / "tiny_det.onnx"
    dst_onnx = tmp_path / "tiny_det_mixed_int8.onnx"
    onnx.save(model_proto, str(src_onnx))

    head_nodes = detect_output_head_nodes(str(src_onnx), hops=1)
    assert "detect_head_conv" in head_nodes

    ptq = quantize_onnx_static_mixed_precision(str(src_onnx), str(dst_onnx), protect_head_nodes=True, head_hops=1)
    assert dst_onnx.exists()
    assert "detect_head_conv" in ptq["protected_head_nodes"]
    assert ptq["cosine_similarity"] > 0.95


def test_ocr_vlm_spatial3d_and_shadow_mode_api_and_rbac(tmp_path: Path) -> None:
    # 1. OCR Synthetic Crops + Deskew + Deterministic Validators + CER/WER
    synth = generate_synthetic_ocr_crops(["1HGCM82633A004352", "DE89370400440532013000"], tmp_path / "ocr_synth")
    assert synth["count"] == 2
    crop_res = crop_and_deskew_roi(
        tmp_path / "ocr_synth" / "synth_ocr_00000.jpg",
        bbox=[4, 4, 300, 72],
        output_path=tmp_path / "deskewed.png",
    )
    assert Path(crop_res["output_path"]).exists()

    # Valid VIN + auto-repaired VIN with O->0 confusable
    assert validate_ocr_text("1HGCM82633A004352", validator="vin")["valid"] is True
    vin_rep = validate_ocr_text("1HGCM82633AOO4352", validator="vin", auto_repair_confusables=True)
    assert vin_rep["valid"] is True and vin_rep["was_repaired"] is True and vin_rep["validated_text"] == "1HGCM82633A004352"
    # Valid IBAN & Luhn & Lexicon
    assert validate_ocr_text("DE89370400440532013000", validator="iban")["valid"] is True
    assert validate_ocr_text("79927398713", validator="luhn")["valid"] is True
    lex = validate_ocr_text("INVO1CE", validator="lexicon", lexicon=["INVOICE", "RECEIPT"], max_edit_distance=2)
    assert lex["valid"] is True and lex["validated_text"] == "INVOICE"

    ev_ocr = evaluate_ocr(
        [
            {"gt_text": "1HGCM82633A004352", "pred_text": "1HGCM82633A004352"},
            {"gt_text": "1HGCM82633A004352", "pred_text": "1HGCM82633AOO4352"},
        ],
        validator="vin",
    )
    assert ev_ocr["summary"]["exact_field_match_rate"] == pytest.approx(0.5)
    assert ev_ocr["summary"]["checksum_pass_rate"] == pytest.approx(1.0)
    assert ev_ocr["summary"]["cer"] < 0.1

    # 2. VLM Strict JSON-Schema & Deterministic Count-Offload Audit + 64-Sample PTQ Pack
    vlm_res = audit_vlm_json_and_counts(
        [
            {"sample_id": "ok", "vlm_output": '{"scene":"urban","count":2}', "gt_boxes": [{"label": "car"}, {"label": "car"}]},
            {"sample_id": "halluc", "vlm_output": '{"scene":"urban","count":7}', "gt_boxes": [{"label": "car"}]},
            {"sample_id": "bad_schema", "vlm_output": '{"scene":"mars","count":-1}', "gt_boxes": []},
        ],
        json_schema={
            "type": "object",
            "required": ["scene", "count"],
            "properties": {
                "scene": {"type": "string", "enum": ["urban", "highway"]},
                "count": {"type": "integer", "minimum": 0},
            },
        },
        count_field="count",
    )
    assert vlm_res["passed"] is False
    assert vlm_res["violations_count"] == 2
    assert vlm_res["count_exact_accuracy"] == pytest.approx(1.0 / 3.0, abs=1e-3)

    ptq_pool = [{"sample_id": f"p_{i}", "image": f"img_{i}.jpg", "prompt": f"Inspect zone {i % 16}", "embedding": [math.cos(i), math.sin(i), (i % 7) / 7.0, 0.5]} for i in range(150)]
    ptq_pack = export_vlm_ptq_calibration_pack(ptq_pool, tmp_path / "vlm_ptq", target_size=64)
    assert ptq_pack["selected_count"] == 64
    assert Path(ptq_pack["jsonl_path"]).exists()

    # 3. 3D Calibration Gate + Pure-NumPy Hungarian + 3D Kalman Jitter Reduction
    r_ind, c_ind = hungarian_linear_assignment(np.array([[4.0, 1.0, 3.0], [2.0, 0.0, 5.0], [3.0, 2.0, 2.0]]))
    assert float(np.array([[4.0, 1.0, 3.0], [2.0, 0.0, 5.0], [3.0, 2.0, 2.0]])[r_ind, c_ind].sum()) == pytest.approx(5.0)

    K = [[900, 0, 640], [0, 900, 360], [0, 0, 1]]
    T_good = [[0, -1, 0, 0], [0, 0, -1, 0.2], [1, 0, 0, -0.3], [0, 0, 0, 1]]
    T_bad_flip = [[0, 1, 0, 0], [0, 0, -1, 0.2], [1, 0, 0, -0.3], [0, 0, 0, 1]]  # det = -1 reflection!
    pts = [[12.0, 0.0, 0.0], [16.0, 1.0, 0.2], [20.0, -1.0, -0.1]]
    assert verify_camera_lidar_calibration(K, T_good, image_width=1280, image_height=720, points_xyz=pts)["status"] == "PASS"
    bad_cal = verify_camera_lidar_calibration(K, T_bad_flip, image_width=1280, image_height=720, points_xyz=pts)
    assert bad_cal["status"] == "FAIL" and bad_cal["exit_code"] == 2

    noisy_frames = [
        {
            "frame_id": k,
            "cuboids": [
                {
                    "label": "car",
                    "center": [10.0 + k * 1.0 + (0.4 if k % 2 == 0 else -0.4), 1.5 + (0.3 if k % 2 == 0 else -0.3), 0.8],
                    "size": [4.4, 1.8, 1.5],
                    "yaw": math.pi if k == 5 else 0.02,
                    "score": 0.9,
                }
            ],
        }
        for k in range(12)
    ]
    tr = track_and_audit_3d_cuboids(noisy_frames, dt_seconds=0.1)
    assert tr["total_tracks_created"] == 1
    assert tr["jitter_reduction_pct"] > 30.0
    assert tr["heading_flips_count"] >= 1

    # 4. Full End-to-End FastAPI Integration + Shadow Mode -> Review Queue + Team RBAC
    cfg = Settings(
        input_root=tmp_path / "in",
        output_root=tmp_path / "out",
        state_dir=tmp_path / "state",
        models_dir=tmp_path / "models",
        auth_mode="local",
        jwt_secret="blueprint-rbac-test-jwt-secret-key-32-chars",
        bootstrap_token="ocu_boot_blueprint_rbac_token",
    )
    cfg.ensure_local_dirs()
    app = create_app(cfg)
    client = TestClient(app)

    r_adm = client.post(
        "/api/v1/auth/bootstrap",
        json={
            "username": "bpadmin",
            "email": "bp@ocucycle.dev",
            "password": "StrongPassword123!",
            "bootstrap_token": "ocu_boot_blueprint_rbac_token",
        },
    )
    assert r_adm.status_code == 201
    adm_hdr = {"Authorization": f"Bearer {r_adm.json()['token']}"}

    # Shadow rollout auto-routes high-disagreement frame into Maker-Checker Review Queue!
    r_sh = client.post(
        "/api/v1/v3/blueprint/shadow/evaluate",
        headers=adm_hdr,
        json={
            "task": "detection",
            "auto_enqueue_review": True,
            "observations": [
                {
                    "sample_id": "sh_1.jpg",
                    "relative_path": "shadow/sh_1.jpg",
                    "prod_a": {"latency_ms": 12.0, "boxes": [{"bbox": [0, 0, 50, 50], "label": "car", "score": 0.9}]},
                    "shadow_b": {"latency_ms": 14.0, "boxes": []},
                }
            ],
        },
    )
    assert r_sh.status_code == 200
    sh_body = r_sh.json()
    assert sh_body["summary"]["hard_examples_count"] == 1
    assert sh_body["enqueued_to_review_queue"]["created"] == 1

    # Confirm the frame actually landed in the Maker-Checker Review Queue!
    r_q = client.get("/api/v1/v3/review/queue", headers=adm_hdr)
    assert r_q.status_code == 200
    assert any(it["relative_path"] == "shadow/sh_1.jpg" for it in r_q.json()["items"])

    # Viewer user CANNOT mutate Golden Slices or auto-enqueue Shadow frames (403)
    r_u = client.post(
        "/api/v1/auth/users",
        headers=adm_hdr,
        json={"username": "viewer1", "email": "v@ocucycle.dev", "password": "ViewerPassword123!", "global_role": "member"},
    )
    assert r_u.status_code == 201
    uid = r_u.json()["user"]["id"]
    r_mem = client.post("/api/v1/v3/projects/default/members", headers=adm_hdr, json={"user_id": uid, "role": "viewer"})
    assert r_mem.status_code == 201
    viewer_client = TestClient(app)
    r_vl = viewer_client.post("/api/v1/auth/login", json={"identifier": "viewer1", "password": "ViewerPassword123!"})
    assert r_vl.status_code == 200
    v_hdr = {"Authorization": f"Bearer {r_vl.json()['token']}"}

    assert viewer_client.post("/api/v1/v3/blueprint/golden-slices", headers=v_hdr, json={"name": "unauth_slice"}).status_code == 403
    assert viewer_client.get("/api/v1/v3/blueprint/golden-slices", headers=v_hdr).status_code == 200
