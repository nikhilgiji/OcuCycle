"""Example 07 — Team Review Queues (Maker-Checker + Cohen's κ), Multi-Cam Episodes, External Training & Plugins.

When to use:
  Coordinate multi-engineer teams: align multi-camera robotics/AV episodes, review & approve
  auto-labels with threaded comments and multi-reviewer Cohen's kappa consensus, dispatch
  frozen VisionVCS tags to external trainers (Local CLI, Docker, Slurm, Modal, RunPod,
  SkyPilot, K8s, GitHub Actions), and execute sandboxed `@ocucycle_operator` Python plugins.

Run locally:
  python examples/07_team_review_multicam_training_plugins.py

Studio UI Walkthrough (Click-by-Click):
  - examples/gui_walkthroughs/06_team_review_plugins_agent_integrations_ui.md
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from ocucycle.api.app import create_app
from ocucycle.config import Settings


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="ocucycle_ex07_") as td:
        root = Path(td)
        cfg = Settings(
            input_root=root / "input",
            output_root=root / "output",
            state_dir=root / "state",
            models_dir=root / "models",
        )
        cfg.ensure_local_dirs()
        img_dir = cfg.output_root / "line_b"
        img_dir.mkdir(parents=True, exist_ok=True)
        for i in range(4):
            Image.new("RGB", (200, 150), color=(50 + i * 25, 90, 130)).save(img_dir / f"cam_{i}.jpg")

        client = TestClient(create_app(cfg))

        # 1. Multi-Camera Synchronized Episode Alignment & Leakage-Free Split
        ep = client.post(
            "/api/v1/v3/episodes",
            json={
                "project_id": "default",
                "name": "highway_run_01",
                "sync_tolerance_ms": 25.0,
                "cameras": [
                    {
                        "camera_id": "front",
                        "frames": [
                            {"relative_path": "line_b/cam_0.jpg", "timestamp_ms": 1000},
                            {"relative_path": "line_b/cam_1.jpg", "timestamp_ms": 1100},
                        ],
                    },
                    {
                        "camera_id": "rear",
                        "frames": [
                            {"relative_path": "line_b/cam_2.jpg", "timestamp_ms": 1006},
                            {"relative_path": "line_b/cam_3.jpg", "timestamp_ms": 1104},
                        ],
                    },
                ],
            },
        )
        assert ep.status_code in (200, 201), ep.text
        ep_body = ep.json().get("episode", ep.json())
        print(f"[1] Multi-Cam Episode created: id={ep_body.get('episode_id', ep_body.get('id'))} | aligned_frames={len(ep_body.get('aligned_steps', ep_body.get('frames', [])))}")

        # 2. Native Maker-Checker Review Queue + Threaded Comments + Multi-Reviewer Cohen's Kappa
        enq = client.post(
            "/api/v1/v3/review/enqueue",
            json={
                "project_id": "default",
                "relative_paths": ["line_b/cam_0.jpg", "line_b/cam_1.jpg"],
                "initial_status": "needs_review",
                "priority": 2,
            },
        )
        assert enq.status_code in (200, 201), enq.text
        queue = client.get("/api/v1/v3/review/queue?project_id=default").json()["items"]
        item_id = queue[0]["id"]
        assert client.post(
            f"/api/v1/v3/review/items/{item_id}/comments",
            json={"project_id": "default", "body": "Tighten right box edge.", "author": "reviewer_a"},
        ).status_code in (200, 201)
        assert client.post(
            f"/api/v1/v3/review/items/{item_id}/judgments",
            json={"project_id": "default", "reviewer": "reviewer_a", "decision": "approved"},
        ).status_code in (200, 201)
        assert client.post(
            f"/api/v1/v3/review/items/{item_id}/judgments",
            json={"project_id": "default", "reviewer": "reviewer_b", "decision": "approved"},
        ).status_code in (200, 201)
        cons = client.get("/api/v1/v3/review/consensus?project_id=default").json()
        print(f"[2] Maker-Checker Review: queued={len(queue)} | mean_cohens_kappa={cons.get('mean_cohens_kappa')} ({cons.get('interpretation')})")

        # 3. Closed-Loop External Training Dispatcher (Inference-Only Preserved)
        providers = client.get("/api/v1/v3/training/providers").json()
        disp = client.post(
            "/api/v1/v3/training/dispatches",
            json={
                "project_id": "default",
                "name": "rfdetr-night-fix-v1",
                "provider": "slurm",
                "model_arch": "rf_detr",
                "vcs_ref": "main",
                "hyperparams": {"epochs": 30, "batch_size": 16, "lr": 1e-4},
            },
        )
        assert disp.status_code in (200, 201), disp.text
        prov_list = providers.get("providers") or providers.get("items") or []
        d_rec = disp.json().get("dispatch", disp.json())
        print(f"[3] External Training Providers: {[p.get('id', p) if isinstance(p, dict) else p for p in prov_list]}")
        print(f"    Generated Slurm launch dispatch: id={d_rec.get('id')} status={d_rec.get('status')}")

        # 4. Discover & Execute Sandboxed `@ocucycle_operator` Python Plugins
        plugins = client.get("/api/v1/v3/plugins").json().get("items", [])
        print(f"[4] Discovered Sandboxed Plugins: {[p.get('name') for p in plugins]}")
        if plugins:
            op_name = plugins[0]["name"]
            run_p = client.post(
                f"/api/v1/v3/plugins/{op_name}/run",
                json={"project_id": "default", "params": {"root_alias": "output", "parent_dir": "line_b"}},
            )
            assert run_p.status_code == 200, run_p.text
            print(f"    Executed plugin '{op_name}': status={run_p.json().get('status', run_p.json().get('ok'))}")
        print("SUCCESS: Example 07 completed cleanly.")


if __name__ == "__main__":
    main()
