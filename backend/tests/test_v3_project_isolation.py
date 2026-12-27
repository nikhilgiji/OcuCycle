"""End-to-end verification of full local project isolation across Video, Image, Jobs, Inference & Media."""

from __future__ import annotations

import subprocess
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from visionops.api.app import create_app
from visionops.config import Settings
from visionops.jobs.store import JobStore
from visionops.jobs.worker import process_one_job


def _make_image(path: Path, color: tuple[int, int, int] = (80, 120, 220)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (160, 120), color).save(path, format="JPEG", quality=88)


def _make_clip(path: Path, duration: int = 1, fps: int = 6) -> None:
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


def test_full_local_project_isolation_across_all_studios(tmp_path: Path) -> None:
    """Everything done inside a created project stays strictly inside that project."""
    settings = Settings(
        input_root=tmp_path / "data" / "input",
        output_root=tmp_path / "data" / "output",
        state_dir=tmp_path / "var" / "state",
        models_dir=tmp_path / "models",
    )
    settings.ensure_local_dirs()

    # Seed Default Workspace with 1 video, 2 images, 1 completed job, and 1 inference run
    _make_clip(settings.input_root / "default_clip.mp4")
    _make_image(settings.output_root / "default_frames" / "d0.jpg")
    _make_image(settings.output_root / "default_frames" / "d1.jpg")

    app = create_app(settings)
    client = TestClient(app)
    store = JobStore(database_url=settings.effective_database_url)

    # Submit & execute a default-workspace video extraction job
    r_def_job = client.post(
        "/api/v1/jobs",
        json={
            "operation": "video.extract",
            "input_root_alias": "input",
            "output_root_alias": "output",
            "output_relative_dir": "def_extracted",
            "source_paths": ["default_clip.mp4"],
            "mode": "every_nth",
            "every_nth": 3,
        },
    )
    assert r_def_job.status_code == 202
    assert process_one_job(settings, store, "test-worker")

    # Run a Live Inference session in default workspace
    r_def_inf = client.post(
        "/api/v1/inference/run",
        json={
            "video_relative_path": "default_clip.mp4",
            "model_name": "builtin_telemetry_probe",
            "run_name": "default-eval",
            "every_nth": 3,
            "max_frames": 4,
        },
    )
    assert r_def_inf.status_code == 201

    # Confirm default workspace has all its items
    assert client.get("/api/v1/sources").json()["count"] == 1
    assert client.get("/api/v1/images").json()["count"] >= 2
    assert len(client.get("/api/v1/jobs").json()["items"]) == 1
    assert len(client.get("/api/v1/inference/runs").json()["runs"]) == 1

    # Create a brand new local isolated project "sam"
    r_proj = client.post(
        "/api/v1/v3/projects",
        json={"name": "sam", "description": "Isolated SAM project"},
    )
    assert r_proj.status_code == 201
    sam = r_proj.json()["project"]
    sam_id = sam["id"]
    sam_headers = {"X-VisionOps-Project": sam_id}

    # Verify ZERO leakage from Default Workspace into "sam"
    assert client.get("/api/v1/sources", headers=sam_headers).json()["count"] == 0
    assert client.get("/api/v1/images", headers=sam_headers).json()["count"] == 0
    assert client.get("/api/v1/jobs", headers=sam_headers).json()["items"] == []
    assert client.get("/api/v1/inference/runs", headers=sam_headers).json()["runs"] == []

    # Unknown project ID must cleanly fail with 404
    assert client.get("/api/v1/sources", headers={"X-VisionOps-Project": "nonexistent-proj"}).status_code == 404

    # Upload a video strictly into "sam"
    sam_clip_src = tmp_path / "external_sam_clip.mp4"
    _make_clip(sam_clip_src)
    r_up = client.post(
        "/api/v1/videos/uploads?filename=sam_clip.mp4",
        headers=sam_headers,
        content=sam_clip_src.read_bytes(),
    )
    assert r_up.status_code == 201
    up_body = r_up.json()
    assert up_body["project_id"] == sam_id
    sam_vid_rel = up_body["relative_path"]

    # Confirm video exists on disk inside projects/sam/input/ and NOT in default data/input/
    assert (Path(sam["input_root_path"]) / sam_vid_rel).exists()
    assert not (settings.input_root / sam_vid_rel).exists()
    assert client.get("/api/v1/sources", headers=sam_headers).json()["count"] == 1
    assert client.get("/api/v1/sources").json()["count"] == 1  # default still has only default_clip.mp4

    # Preview via query param ?project_id=sam works (as browser <video src> does)
    r_prev = client.get(f"/api/v1/media/preview?project_id={sam_id}&root_alias=input&relative_path={sam_vid_rel}")
    assert r_prev.status_code == 200
    assert len(r_prev.content) > 100

    # Default workspace cannot preview sam's file under default project
    assert client.get(f"/api/v1/media/preview?project_id=default&root_alias=input&relative_path={sam_vid_rel}").status_code == 404

    # Submit & execute a video.extract job inside "sam"
    r_sam_job = client.post(
        "/api/v1/jobs",
        headers=sam_headers,
        json={
            "operation": "video.extract",
            "input_root_alias": "input",
            "output_root_alias": "output",
            "output_relative_dir": "sam_frames",
            "source_paths": [sam_vid_rel],
            "mode": "every_nth",
            "every_nth": 2,
        },
    )
    assert r_sam_job.status_code == 202
    sam_job_id = r_sam_job.json()["job"]["id"]
    assert r_sam_job.json()["job"]["project_id"] == sam_id
    assert process_one_job(settings, store, "test-worker")

    # Worker wrote frames ONLY inside projects/sam/output/sam_frames
    sam_job_after = client.get(f"/api/v1/jobs/{sam_job_id}", headers=sam_headers).json()["job"]
    assert sam_job_after["status"] == "completed"
    assert (Path(sam["output_root_path"]) / "sam_frames").exists()
    assert not (settings.output_root / "sam_frames").exists()

    # Job artifacts & file serving work even without X-VisionOps-Project header (browser <img> tag)
    r_arts = client.get(f"/api/v1/jobs/{sam_job_id}/artifacts")
    assert r_arts.status_code == 200
    assert len(r_arts.json()["images"]) >= 1
    first_img = r_arts.json()["images"][0]
    r_file = client.get(f"/api/v1/jobs/{sam_job_id}/files/{first_img}")
    assert r_file.status_code == 200

    # Job lists stay strictly isolated per project
    assert len(client.get("/api/v1/jobs", headers=sam_headers).json()["items"]) == 1
    assert len(client.get("/api/v1/jobs").json()["items"]) == 1

    # Image Studio images stay isolated per project
    sam_images = client.get("/api/v1/images", headers=sam_headers).json()["items"]
    def_images = client.get("/api/v1/images").json()["items"]
    assert len(sam_images) >= 1
    assert all(item["relative_path"].startswith("sam_frames/") for item in sam_images)
    assert all(not item["relative_path"].startswith("sam_frames/") for item in def_images)

    # Live Inference inside "sam" stays isolated from "default"
    r_sam_inf = client.post(
        "/api/v1/inference/run",
        headers=sam_headers,
        json={
            "video_relative_path": sam_vid_rel,
            "model_name": "builtin_telemetry_probe",
            "run_name": "sam-eval",
            "every_nth": 3,
            "max_frames": 4,
        },
    )
    assert r_sam_inf.status_code == 201
    sam_run_id = r_sam_inf.json()["run"]["run_id"]
    assert len(client.get("/api/v1/inference/runs", headers=sam_headers).json()["runs"]) == 1
    assert len(client.get("/api/v1/inference/runs").json()["runs"]) == 1

    # Export CSV with ?project_id=<sam_id> works directly from browser <a href>
    r_csv = client.get(f"/api/v1/inference/runs/{sam_run_id}/export?fmt=csv&project_id={sam_id}")
    assert r_csv.status_code == 200
    assert "frame_index" in r_csv.text

    # Projects overview endpoint returns accurate per-project counts for Homepage cards
    proj_list = {p["id"]: p for p in client.get("/api/v1/v3/projects").json()["items"]}
    assert proj_list["default"]["jobs_count"] == 1
    assert proj_list["default"]["inference_runs_count"] == 1
    assert proj_list[sam_id]["video_count"] == 1
    assert proj_list[sam_id]["image_count"] >= 1
    assert proj_list[sam_id]["jobs_count"] == 1
    assert proj_list[sam_id]["inference_runs_count"] == 1

    # Deleting project "sam" cleans up sam's jobs without affecting default workspace
    r_del = client.delete(f"/api/v1/v3/projects/{sam_id}")
    assert r_del.status_code == 200
    assert len(client.get("/api/v1/jobs").json()["items"]) == 1
    assert client.get("/api/v1/sources").json()["count"] == 1
