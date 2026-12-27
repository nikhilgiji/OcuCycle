"""Regression tests for OcuCycle V3.5 QA Release-Gate fixes.

Covers:
1. Video Studio WebP extraction (FFmpeg + Pillow fallback when libwebp is unavailable)
2. Image Studio WebP transform & parallel batch (>10 images) with P/RGBA/RGB modes
3. Multi-video extraction merged into a single flat folder (merge_into_single_folder=True)
4. Custom local root_dir for isolated projects
5. Removing the 200-image cap in GET /api/v1/images + offset pagination
6. Image direct upload (POST /api/v1/images/uploads)
7. Multi-task Model Evaluation API (Segmentation mIoU/Dice, Depth AbsRel/RMSE/delta1, Classification Top-1/5 & F1)
8. Visual Similarity Search export (CSV/JSON/XML + image copy)
9. Conversion Studio compatibility matrix & upfront unsupported format validation
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from visionops.api.app import create_app
from visionops.config import Settings
from visionops.core.image.transform import ImageTransformConfig, transform_image_batch
from visionops.core.video.extract import ExtractionConfig, extract_frames
from visionops.core.video.naming import NamingConfig
from visionops.jobs.store import JobStore
from visionops.jobs.worker import process_one_job


def _make_clip(path: Path, duration: int = 2, fps: int = 10) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"testsrc2=size=160x120:rate={fps}:duration={duration}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(path),
        ],
        check=True,
    )
    return path


def test_webp_video_extraction_and_image_transform(tmp_path: Path) -> None:
    clip = _make_clip(tmp_path / "in" / "demo_clip.mp4", duration=2, fps=10)
    out_dir = tmp_path / "out_webp"
    res = extract_frames(
        source_path=clip,
        source_relative_path="demo_clip.mp4",
        output_dir=out_dir,
        config=ExtractionConfig(mode="every_nth", every_nth=5, naming=NamingConfig(prefix="frame", image_format="webp")),
    )
    assert res.frames_extracted >= 3
    webps = sorted(out_dir.glob("*.webp"))
    assert len(webps) == res.frames_extracted
    with Image.open(webps[0]) as im:
        assert im.format == "WEBP"
        assert im.size == (160, 120)

    # Test Image Studio parallel batch transform to WebP with RGB, RGBA, and Palette ("P") inputs
    src_dir = tmp_path / "src_imgs"
    src_dir.mkdir()
    sources: list[tuple[Path, str]] = []
    for i in range(12):
        mode = "RGBA" if i % 3 == 0 else ("P" if i % 3 == 1 else "RGB")
        p = src_dir / f"img_{i:02d}.png"
        im = Image.new("RGB", (64, 48), color=(i * 15, 80, 140))
        if mode == "RGBA":
            im = im.convert("RGBA")
        elif mode == "P":
            im = im.convert("P")
        im.save(p)
        sources.append((p, p.name))

    t_out = tmp_path / "transformed_webp"
    t_res = transform_image_batch(
        sources=sources,
        output_dir=t_out,
        config=ImageTransformConfig(resize_mode="letterbox", width=64, height=64, output_format="webp", quality=85),
    )
    assert t_res["total_images_processed"] == 12
    out_webps = sorted(t_out.glob("*.webp"))
    assert len(out_webps) == 12
    with Image.open(out_webps[0]) as im:
        assert im.format == "WEBP"
        assert im.size == (64, 64)


def test_multi_video_single_folder_extraction(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    settings.ensure_local_dirs()
    _make_clip(settings.input_root / "clip_a.mp4", duration=1, fps=10)
    _make_clip(settings.input_root / "clip_b.mp4", duration=1, fps=10)

    app = create_app(settings)
    client = TestClient(app)

    submit = client.post(
        "/api/v1/jobs",
        json={
            "operation": "video.extract",
            "input_root_alias": "input",
            "output_root_alias": "output",
            "output_relative_dir": "merged_frames",
            "source_paths": ["clip_a.mp4", "clip_b.mp4"],
            "mode": "every_nth",
            "every_nth": 5,
            "merge_into_single_folder": True,
            "naming": {"prefix": "f", "image_format": "jpg", "zero_pad": 4, "include_source_stem": False},
        },
    )
    assert submit.status_code == 202
    job_id = submit.json()["job"]["id"]

    store = JobStore(database_url=settings.effective_database_url)
    assert process_one_job(settings, store, "test-worker") is True

    done = client.get(f"/api/v1/jobs/{job_id}").json()["job"]
    assert done["status"] == "completed"
    merged_dir = settings.output_root / "merged_frames"
    # No per-video subdirectories created when merge_into_single_folder=True
    subdirs = [p for p in merged_dir.iterdir() if p.is_dir() and not p.name.startswith(".")]
    assert subdirs == []
    jpgs = sorted(merged_dir.glob("*.jpg"))
    assert len(jpgs) == done["result"]["total_frames_extracted"]
    assert len(jpgs) >= 4
    manifest = json.loads((merged_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["frames_extracted"] == len(jpgs)


def test_custom_project_root_dir_and_over_200_images_pagination(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
        models_dir=tmp_path / "models",
    )
    settings.ensure_local_dirs()
    client = TestClient(create_app(settings))

    # 1. Create project anchored at custom local directory
    custom_root = tmp_path / "my_custom_project_dir"
    created = client.post(
        "/api/v1/v3/projects",
        json={
            "name": "QA Custom Root",
            "description": "Custom local folder test",
            "root_dir": str(custom_root),
        },
    )
    assert created.status_code == 201
    proj = created.json()["project"]
    assert Path(proj["root_dir"]).resolve() == custom_root.resolve()
    assert (custom_root / "input").is_dir()
    assert (custom_root / "output").is_dir()
    assert (custom_root / "artifacts").is_dir()

    # 2. Create 235 images inside the project's output folder — verify >200 cap is broken!
    batch_dir = custom_root / "output" / "bulk"
    batch_dir.mkdir(parents=True, exist_ok=True)
    base_img = Image.new("RGB", (16, 16), color=(20, 120, 220))
    for i in range(235):
        base_img.save(batch_dir / f"frame_{i:04d}.jpg")

    headers = {"X-VisionOps-Project": proj["id"]}
    all_res = client.get("/api/v1/images?root_alias=output&limit=2000", headers=headers)
    assert all_res.status_code == 200
    body = all_res.json()
    assert body["count"] == 235
    assert body["has_more"] is False

    page1 = client.get("/api/v1/images?root_alias=output&limit=100&offset=0", headers=headers).json()
    page2 = client.get("/api/v1/images?root_alias=output&limit=100&offset=200", headers=headers).json()
    assert page1["count"] == 100 and page1["has_more"] is True
    assert page2["count"] == 35 and page2["has_more"] is False

    # 3. Direct image upload endpoint
    up_bytes = (batch_dir / "frame_0000.jpg").read_bytes()
    up_res = client.post(
        "/api/v1/images/uploads?filename=direct_test.jpg&sub_dir=uploaded_imgs",
        content=up_bytes,
        headers=headers,
    )
    assert up_res.status_code == 201
    assert up_res.json()["relative_path"] == "uploaded_imgs/direct_test.jpg"
    assert (custom_root / "output" / "uploaded_imgs" / "direct_test.jpg").exists()

    # 4. Visual similarity export to folder (CSV, JSON, XML + copied images)
    exp_res = client.post(
        "/api/v1/search/similar/export",
        json={
            "input_root_alias": "output",
            "output_relative_dir": "sim_exported",
            "matches": [
                {"relative_path": "bulk/frame_0000.jpg", "score": 0.991},
                {"relative_path": "bulk/frame_0001.jpg", "score": 0.984},
            ],
            "copy_images": True,
        },
        headers=headers,
    )
    assert exp_res.status_code == 201
    exp_body = exp_res.json()
    assert exp_body["images_copied"] == 2
    assert Path(exp_body["files"]["csv"]).exists()
    assert Path(exp_body["files"]["json"]).exists()
    assert Path(exp_body["files"]["xml"]).exists()


def test_multitask_evaluation_and_conversion_matrix(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
        models_dir=tmp_path / "models",
    )
    settings.ensure_local_dirs()
    client = TestClient(create_app(settings))

    # 1. Segmentation Evaluation (mIoU, Dice, Pixel Accuracy)
    seg = client.post(
        "/api/v1/evaluation/segmentation",
        json={
            "samples": [
                {
                    "gt_mask": [[0, 0, 1, 1], [0, 1, 1, 1]],
                    "pred_mask": [[0, 0, 1, 1], [0, 1, 1, 0]],
                }
            ],
            "class_names": ["bg", "car"],
        },
    )
    assert seg.status_code == 200
    seg_data = seg.json()
    assert seg_data["summary"]["pixel_accuracy"] == 0.875
    assert 0.7 < seg_data["summary"]["mIoU"] < 0.9
    assert len(seg_data["per_class"]) == 2

    # 2. Depth Evaluation (AbsRel, RMSE, delta1)
    depth = client.post(
        "/api/v1/evaluation/depth",
        json={
            "samples": [
                {"sample_id": "s1", "gt_depth": [2.0, 4.0, 8.0], "pred_depth": [2.0, 4.0, 8.0]},
            ],
            "align_scale": False,
        },
    )
    assert depth.status_code == 200
    d_data = depth.json()
    assert d_data["summary"]["abs_rel"] == 0.0
    assert d_data["summary"]["rmse"] == 0.0
    assert d_data["summary"]["delta1"] == 1.0

    # 3. Classification Evaluation (Top-1, Top-5, Macro-F1, Confusion Matrix)
    cls_res = client.post(
        "/api/v1/evaluation/classification",
        json={
            "samples": [
                {"gt_label": "cat", "pred_label": "cat", "top_k_preds": ["cat", "dog"]},
                {"gt_label": "dog", "pred_label": "cat", "top_k_preds": ["cat", "dog"]},
                {"gt_label": "dog", "pred_label": "dog", "top_k_preds": ["dog", "cat"]},
            ]
        },
    )
    assert cls_res.status_code == 200
    c_data = cls_res.json()
    assert round(c_data["summary"]["top1_accuracy"], 3) == 0.667
    assert c_data["summary"]["top5_accuracy"] == 1.0
    assert c_data["confusion_matrix"]["labels"] == ["cat", "dog"]

    # 4. Conversion Capabilities Matrix + Upfront Rejection of Unsupported Format (.safetensors)
    caps = client.get("/api/v1/conversion/capabilities")
    assert caps.status_code == 200
    assert len(caps.json()["supported_matrix"]) >= 4

    fake_st = settings.models_dir / "sam2_model.safetensors"
    fake_st.write_bytes(b"stub")
    rej = client.post(
        "/api/v1/conversion/convert",
        json={"model_name": "sam2_model.safetensors", "target_format": "onnx", "precision": "fp32"},
    )
    assert rej.status_code == 422
    assert "Unsupported source weight" in rej.json()["detail"]


def test_builtin_docs_portal_and_logo_assets(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
        models_dir=tmp_path / "models",
    )
    settings.ensure_local_dirs()
    client = TestClient(create_app(settings))

    # Built-in unified Documentation Portal must be served at /docs-portal/docs.html
    docs_html = client.get("/docs-portal/docs.html")
    assert docs_html.status_code == 200
    assert "OcuCycle Documentation" in docs_html.text

    docs_data = client.get("/docs-portal/docs-data.js")
    assert docs_data.status_code == 200
    for expected_id in [
        "dataset-catalog",
        "dataset-versioning",
        "embeddings-oneshot",
        "curation-post-training",
        "model-evaluation",
        "api-reference",
        "sdk-cli-reference",
    ]:
        assert f"id: '{expected_id}'" in docs_data.text

    logo_svg = client.get("/docs-portal/assets/logo-mark.svg")
    assert logo_svg.status_code == 200
    assert "<circle" in logo_svg.text

