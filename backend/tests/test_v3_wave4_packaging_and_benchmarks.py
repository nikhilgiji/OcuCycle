"""End-to-End Tests for V3.5 Wave 4: Packaging Hardening, Docker Alignment, Real Benchmarks & Website Sync."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path

from fastapi.testclient import TestClient

from visionops.api.app import create_app
from visionops.config import Settings
from visionops.vision_cli import run_cli

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_wave4_docker_and_source_release_workflow() -> None:
    workflow = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")

    # Release pipeline qualifies both Source build (pytest + Vite + docs JS) and Docker (Solo + Team Auth + Docs Portal)
    assert "npm --prefix frontend run build" in workflow
    assert "pytest -q backend/tests" in workflow
    assert "docker/Dockerfile.cpu" in workflow
    assert "OCUCYCLE_AUTH_MODE=local" in workflow
    assert "/api/v1/auth/status" in workflow
    assert "/docs-portal/docs.html" in workflow
    assert "pyinstaller" not in workflow.lower()
    assert "VisionOpsStudio-Setup.exe" not in workflow


def test_wave4_docker_cpu_gpu_compose_and_website_sync() -> None:
    d_cpu = (REPO_ROOT / "docker" / "Dockerfile.cpu").read_text(encoding="utf-8")
    d_gpu = (REPO_ROOT / "docker" / "Dockerfile.gpu").read_text(encoding="utf-8")
    compose = (REPO_ROOT / "docker" / "docker-compose.yml").read_text(encoding="utf-8")
    web_html = (REPO_ROOT / "website" / "index.html").read_text(encoding="utf-8")
    web_js = (REPO_ROOT / "website" / "app.js").read_text(encoding="utf-8")

    for df in (d_cpu, d_gpu):
        assert "FROM node:22-slim@sha256:" in df and "AS ui-builder" in df
        assert "FROM cgr.dev/chainguard/wolfi-base@sha256:" in df
        assert "COPY --from=ui-builder /ui/dist ./frontend/dist" in df
        assert "COPY website ./website" in df
        assert "psycopg[binary]" in df
        assert "polars" in df and "faiss-cpu" in df and "blake3" in df
        assert "OCUCYCLE_SERVER_MODE=docker" in df
        assert "COPY LICENSE NOTICE /licenses/" in df
        assert "HEALTHCHECK" in df
        assert "visionops.api.app:create_app" in df
        assert "--factory" in df
        assert "ocucycle-server worker" in df

    assert "torch==2.16.0" in d_gpu and "torchvision==0.29.2" in d_gpu
    assert "onnxruntime-gpu" in d_gpu
    assert 'profiles: ["cpu"]' in compose
    assert 'profiles: ["gpu"]' in compose
    assert 'profiles: ["team-cpu"]' in compose
    assert 'profiles: ["team-gpu"]' in compose
    assert "postgres:16-alpine" in compose
    assert "driver: nvidia" in compose

    # Website synced to V4.1 pure Apache-2.0 & Docker + Source + Team Server (no .exe)
    assert "V4.1" in web_html
    assert "VisionVCS" in web_html
    assert "AGPL" not in web_html
    assert "Setup.exe" not in web_js
    assert "docker/docker-compose.yml" in web_js
    assert "--profile team-gpu" in web_js
    assert "vision benchmark" in web_js


def test_pure_apache_zero_agpl_or_ultralytics_dependency_guard() -> None:
    """Guarantee OcuCycle ships with zero AGPL-3.0 / ultralytics dependencies for corporate adoption."""
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    d_cpu = (REPO_ROOT / "docker" / "Dockerfile.cpu").read_text(encoding="utf-8")
    d_gpu = (REPO_ROOT / "docker" / "Dockerfile.gpu").read_text(encoding="utf-8")

    for label, content in [("pyproject.toml", pyproject), ("Dockerfile.cpu", d_cpu), ("Dockerfile.gpu", d_gpu)]:
        assert "ultralytics" not in content.lower(), f"AGPL dependency 'ultralytics' found in {label}"

    for py_file in (REPO_ROOT / "backend" / "src" / "visionops").rglob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        assert "import ultralytics" not in src and "from ultralytics" not in src, (
            f"AGPL runtime import 'ultralytics' found in {py_file}"
        )


def test_wave4_real_hardware_benchmark_api_and_cli(tmp_path: Path) -> None:
    cfg = Settings(
        input_root=tmp_path / "in",
        output_root=tmp_path / "out",
        state_dir=tmp_path / "state",
        models_dir=tmp_path / "models",
    )
    cfg.ensure_local_dirs()
    client = TestClient(create_app(cfg))

    # 1. REST endpoint
    r = client.post("/api/v1/v3/scale/benchmark", json={"profile": "quick"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["profile"] == "quick"
    assert body["hardware"]["cpu_cores"] >= 1
    assert "blake2b" in body["benchmarks"]["cas_hashing"]
    assert body["benchmarks"]["metadata_filter"]["total_rows"] == 5000
    assert body["benchmarks"]["webdataset_sharding_and_stream"]["stream_samples"] == 80
    assert body["benchmarks"]["visionvcs_commit_and_diff"]["diff_changes_detected"] >= 1
    assert "Measured Hardware Benchmark" in body["markdown_summary"]

    # 2. CLI `vision benchmark` writing JSON + Markdown files
    out_json = tmp_path / "bench.json"
    out_md = tmp_path / "bench.md"
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = run_cli(
            [
                "--input-root", str(cfg.input_root),
                "--output-root", str(cfg.output_root),
                "--state-dir", str(cfg.state_dir),
                "benchmark",
                "--profile", "quick",
                "--output", str(out_json),
                "--markdown", str(out_md),
            ]
        )
    assert rc == 0
    cli_data = json.loads(buf.getvalue())
    assert cli_data["profile"] == "quick"
    assert out_json.exists() and out_md.exists()
    assert "| Stage / Operation |" in out_md.read_text(encoding="utf-8")
