"""End-to-End Tests for Stage 6 — 60s Instant Demo, 4 Migrators, OcuCycleDataset SDK/Jupyter, 1M Soak & Packaging."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from ocucycle import OcuCycleDataset
from visionops.api.app import create_app
from visionops.config import Settings
from visionops.vision_cli import run_cli

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_jpg(path: Path, size: tuple[int, int] = (200, 120), color: tuple[int, int, int] = (80, 140, 210)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path, format="JPEG")
    return path


def test_stage6_instant_demo_rest_idempotency_and_cli(tmp_path: Path) -> None:
    cfg = Settings(
        input_root=tmp_path / "in",
        output_root=tmp_path / "out",
        state_dir=tmp_path / "state",
        models_dir=tmp_path / "models",
    )
    cfg.ensure_local_dirs()
    client = TestClient(create_app(cfg))

    # 1. REST 60s Instant Demo bootstrap
    r = client.post(
        "/api/v1/v3/onboarding/demo",
        json={"project_slug": "starter-demo", "num_images": 12, "include_video": True},
    )
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["status"] == "ready"
    assert body["license"] == "Apache-2.0"
    assert body["images_generated"] == 12
    assert body["vcs"]["branch"] == "fix/night-pedestrians"
    assert body["vcs"]["tag"] == "v1.0-demo"
    assert body["embeddings_indexed"] == 12
    assert body["quality_scored"] == 12
    assert body["review_queue_seeded"] >= 2

    # Model B must beat Model A F1 and fix night-pedestrian false negatives
    f1_a = body["eval_runs"]["model_a"]["summary"]["f1"]
    f1_b = body["eval_runs"]["model_b"]["summary"]["f1"]
    assert f1_b > f1_a
    assert body["eval_runs"]["diff_summary"].get("fixed_fn", 0) >= 1

    # 2. Idempotency: calling again without overwrite returns already_exists cleanly
    r2 = client.post("/api/v1/v3/onboarding/demo", json={"project_slug": "starter-demo", "num_images": 12})
    assert r2.status_code == 201
    assert r2.json()["status"] == "already_exists"

    # 3. CLI `ocucycle demo`
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = run_cli(
            [
                "--input-root", str(cfg.input_root),
                "--output-root", str(cfg.output_root),
                "--state-dir", str(cfg.state_dir),
                "demo",
                "--slug", "cli-demo",
                "--num-images", "8",
                "--no-video",
            ]
        )
    assert rc == 0
    cli_body = json.loads(buf.getvalue())
    assert cli_body["status"] == "ready"
    assert cli_body["images_generated"] == 8


def test_stage6_migrators_fiftyone_roboflow_label_studio_cvat_and_zip_slip(tmp_path: Path) -> None:
    cfg = Settings(
        input_root=tmp_path / "in",
        output_root=tmp_path / "out",
        state_dir=tmp_path / "state",
        models_dir=tmp_path / "models",
    )
    cfg.ensure_local_dirs()
    client = TestClient(create_app(cfg))

    # Check migrator discovery endpoint
    r_list = client.get("/api/v1/v3/onboarding/migrators")
    assert r_list.status_code == 200
    assert set(r_list.json()["supported_sources"]) == {"fiftyone", "roboflow", "label_studio", "cvat"}

    # Verify locked-down server rejects external absolute paths outside approved roots (403)
    outside_dir = tmp_path / "outside_unapproved"
    outside_dir.mkdir()
    r_denied = client.post(
        "/api/v1/v3/onboarding/import-from",
        json={"source_type": "fiftyone", "source_path": str(outside_dir), "project_slug": "imp-denied"},
    )
    assert r_denied.status_code == 403

    # Place external exports inside approved input_root for API migration tests
    ext_base = cfg.input_root / "exports"
    ext_base.mkdir(parents=True, exist_ok=True)

    # --- 1. FiftyOne export ---
    fo_dir = ext_base / "ext_fiftyone"
    _make_jpg(fo_dir / "data" / "frame_01.jpg", (200, 100))
    (fo_dir / "samples.json").write_text(
        json.dumps(
            {
                "samples": [
                    {
                        "filepath": "data/frame_01.jpg",
                        "tags": ["val"],
                        "metadata": {"width": 200, "height": 100},
                        "ground_truth": {
                            "detections": [
                                {"label": "car", "bounding_box": [0.1, 0.2, 0.4, 0.5], "confidence": 0.95}
                            ]
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    r_fo = client.post(
        "/api/v1/v3/onboarding/import-from",
        json={"source_type": "fiftyone", "source_path": str(fo_dir), "project_slug": "imp-fiftyone"},
    )
    assert r_fo.status_code == 201, r_fo.text
    fo_body = r_fo.json()
    assert fo_body["samples_imported"] == 1
    assert fo_body["media_files_copied"] == 1
    assert fo_body["annotations_imported"] == 1
    assert fo_body["splits"] == {"val": 1}
    assert fo_body["classes"] == ["car"]
    assert fo_body["vcs_commit_id"]

    # --- 2. Roboflow YOLO .zip export ---
    rf_stage = ext_base / "ext_rf_stage"
    _make_jpg(rf_stage / "train" / "images" / "t1.jpg", (200, 100))
    _make_jpg(rf_stage / "valid" / "images" / "v1.jpg", (200, 100))
    (rf_stage / "train" / "labels").mkdir(parents=True, exist_ok=True)
    (rf_stage / "valid" / "labels").mkdir(parents=True, exist_ok=True)
    (rf_stage / "train" / "labels" / "t1.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
    (rf_stage / "valid" / "labels" / "v1.txt").write_text("1 0.25 0.5 0.2 0.3\n", encoding="utf-8")
    (rf_stage / "data.yaml").write_text("names:\n  0: forklift\n  1: pallet\n", encoding="utf-8")
    rf_zip = ext_base / "roboflow_export.zip"
    with zipfile.ZipFile(rf_zip, "w") as zf:
        for f in rf_stage.rglob("*"):
            if f.is_file():
                zf.write(f, f.relative_to(rf_stage).as_posix())

    r_rf = client.post(
        "/api/v1/v3/onboarding/import-from",
        json={"source_type": "roboflow", "source_path": str(rf_zip), "project_slug": "imp-roboflow"},
    )
    assert r_rf.status_code == 201, r_rf.text
    rf_body = r_rf.json()
    assert rf_body["samples_imported"] == 2
    assert rf_body["splits"] == {"train": 1, "val": 1}
    assert rf_body["classes"] == ["forklift", "pallet"]

    # --- 3. Label Studio JSON export ---
    ls_dir = ext_base / "ext_label_studio"
    _make_jpg(ls_dir / "images" / "ls1.jpg", (200, 100))
    ls_json = ls_dir / "tasks.json"
    ls_json.write_text(
        json.dumps(
            [
                {
                    "id": 7,
                    "data": {"image": "/data/local-files/?d=images/ls1.jpg"},
                    "annotations": [
                        {
                            "result": [
                                {
                                    "type": "rectanglelabels",
                                    "original_width": 200,
                                    "original_height": 100,
                                    "value": {"x": 10, "y": 20, "width": 30, "height": 40, "rectanglelabels": ["helmet"]},
                                },
                                {
                                    "type": "choices",
                                    "value": {"choices": ["indoor"]},
                                },
                            ]
                        }
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    r_ls = client.post(
        "/api/v1/v3/onboarding/import-from",
        json={"source_type": "label_studio", "source_path": str(ls_dir), "project_slug": "imp-ls"},
    )
    assert r_ls.status_code == 201, r_ls.text
    assert r_ls.json()["annotations_imported"] == 1
    assert r_ls.json()["classes"] == ["helmet"]

    # --- 4. CVAT XML 1.1 .zip export via CLI `ocucycle import-from` ---
    cvat_stage = tmp_path / "ext_cvat_stage"
    _make_jpg(cvat_stage / "images" / "c1.jpg", (200, 100))
    (cvat_stage / "annotations.xml").write_text(
        '<?xml version="1.0" encoding="utf-8"?>'
        "<annotations><version>1.1</version>"
        '<meta><task><labels><label><name>cone</name></label></labels></task></meta>'
        '<image id="0" name="c1.jpg" width="200" height="100">'
        '<box label="cone" xtl="10.0" ytl="15.0" xbr="60.0" ybr="85.0"/>'
        "</image></annotations>",
        encoding="utf-8",
    )
    cvat_zip = tmp_path / "cvat_backup.zip"
    with zipfile.ZipFile(cvat_zip, "w") as zf:
        for f in cvat_stage.rglob("*"):
            if f.is_file():
                zf.write(f, f.relative_to(cvat_stage).as_posix())

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = run_cli(
            [
                "--input-root", str(cfg.input_root),
                "--output-root", str(cfg.output_root),
                "--state-dir", str(cfg.state_dir),
                "import-from",
                "cvat",
                str(cvat_zip),
                "--project-slug", "imp-cvat-cli",
            ]
        )
    assert rc == 0
    cvat_body = json.loads(buf.getvalue())
    assert cvat_body["samples_imported"] == 1
    assert cvat_body["annotations_imported"] == 1
    assert cvat_body["classes"] == ["cone"]

    # --- 5. Zip-Slip archive attack MUST be blocked cleanly with 400 ---
    evil_zip = ext_base / "evil_roboflow.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../../escaped.txt", "pwned")
    r_evil = client.post(
        "/api/v1/v3/onboarding/import-from",
        json={"source_type": "roboflow", "source_path": str(evil_zip), "project_slug": "imp-evil"},
    )
    assert r_evil.status_code == 400


def test_stage6_ocucycle_dataset_pytorch_hf_webdataset_and_jupyter(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    cfg = Settings(
        input_root=tmp_path / "in",
        output_root=tmp_path / "out",
        state_dir=tmp_path / "state",
        models_dir=tmp_path / "models",
    )
    cfg.ensure_local_dirs()
    client = TestClient(create_app(cfg))
    r = client.post(
        "/api/v1/v3/onboarding/demo",
        json={"project_slug": "sdk-demo", "num_images": 10, "include_video": False},
    )
    assert r.status_code == 201

    ds = OcuCycleDataset.from_local(
        state_dir=cfg.state_dir,
        output_root=cfg.output_root,
        input_root=cfg.input_root,
        project_id="sdk-demo",
        vcs_ref="HEAD",
    )
    assert len(ds) == 10
    assert len(ds[:4]) == 4
    assert ds.summary()["total_annotations"] > 0
    assert "car" in ds.class_counts()

    # 1. PyTorch DataLoader conversion
    loader = ds.to_pytorch_dataloader(batch_size=4, shuffle=False)
    imgs, targets = next(iter(loader))
    assert len(imgs) == 4
    assert isinstance(imgs[0], torch.Tensor)
    assert tuple(imgs[0].shape) == (3, 360, 640)
    assert targets[0]["boxes"].ndim == 2 and targets[0]["boxes"].shape[1] == 4

    # 2. HuggingFace Dataset (or PyArrow Table fallback) conversion
    hf_or_arrow = ds.to_huggingface_dataset(include_images=True)
    assert len(hf_or_arrow) == 10

    # 3. WebDataset .tar shard export + DeterministicShardStreamer
    import itertools

    wds_res = ds.to_webdataset(tmp_path / "wds_out", shard_max_mb=0.5)
    assert wds_res["manifest"]["roi"]["curated_samples"] == 10
    assert len(wds_res["manifest"]["shards"]) >= 1
    streamed = list(itertools.islice(wds_res["streamer"], 6))
    assert len(streamed) == 6

    # 4. Jupyter / Colab interactive HTML previews
    sample_html = ds[0]._repr_html_()
    assert "data:image/jpeg;base64," in sample_html
    assert "<svg" in sample_html and "<rect" in sample_html

    grid_widget = ds.show_grid(limit=4)
    grid_html = grid_widget._repr_html_()
    assert "OcuCycleDataset:" in grid_html
    assert "Toggle Boxes" in grid_html
    assert "<svg" in grid_html


def test_stage6_soak_suite_stress_and_sigkill_lease_recovery(tmp_path: Path) -> None:
    md_out = tmp_path / "soak.md"
    json_out = tmp_path / "soak.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "soak_1m_benchmark.py"),
            "--rows", "2500",
            "--chunk-size", "500",
            "--concurrent-writers", "3",
            "--json-out", str(json_out),
            "--markdown-out", str(md_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Soak script failed:\n{proc.stdout}\n{proc.stderr}"
    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["catalog_bulk_ingest"]["rows_inserted"] == 2500
    assert report["sigkill_lease_recovery"]["passed"] is True
    assert report["sigkill_lease_recovery"]["completed_by_fresh_worker"] is True
    assert report["memory_gate"]["passed"] is True
    assert "SIGKILL" in md_out.read_text(encoding="utf-8")


def test_stage6_pypi_packaging_pages_and_community_templates() -> None:
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'license = "Apache-2.0"' in pyproject
    assert '"frontend/dist" = "visionops/_bundled/frontend_dist"' in pyproject
    assert '"website" = "visionops/_bundled/website"' in pyproject
    assert '"LICENSE" = "visionops/_bundled/LICENSE"' in pyproject
    assert '"NOTICE" = "visionops/_bundled/NOTICE"' in pyproject
    assert "desktop = [" in pyproject

    pypi_wf = (REPO_ROOT / ".github" / "workflows" / "pypi-release.yml").read_text(encoding="utf-8")
    assert "id-token: write" in pypi_wf
    assert "pypa/gh-action-pypi-publish" in pypi_wf
    assert "twine check" in pypi_wf
    assert "check_licenses.py" in pypi_wf

    pages_wf = (REPO_ROOT / ".github" / "workflows" / "pages.yml").read_text(encoding="utf-8")
    assert "actions/deploy-pages" in pages_wf
    assert "website/" in pages_wf and "mkdocs build" in pages_wf
    assert "node --check website/docs-data.js" in pages_wf

    for rel in (
        ".github/ISSUE_TEMPLATE/bug_report.yml",
        ".github/ISSUE_TEMPLATE/feature_request.yml",
        ".github/ISSUE_TEMPLATE/config.yml",
        ".github/PULL_REQUEST_TEMPLATE.md",
        "CODE_OF_CONDUCT.md",
    ):
        assert (REPO_ROOT / rel).is_file(), f"Missing community template: {rel}"
