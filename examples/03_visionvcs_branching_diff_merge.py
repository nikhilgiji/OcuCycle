"""Example 03 — Git-Style VisionVCS: Branch, Stage, Commit, Semantic Box Diff, 3-Way Merge, Tag & Checkout.

When to use:
  Treat datasets and bounding-box labels like Git source code: cut feature branches to fix
  edge-case labels, diff exact added/removed/moved boxes between branches, 3-way merge cleanly,
  tag immutable releases before external training, and materialize exact snapshots.

Run locally:
  python examples/03_visionvcs_branching_diff_merge.py

Studio UI Walkthrough (Click-by-Click):
  - examples/gui_walkthroughs/03_scale_catalog_vcs_embeddings_curation_ui.md

CLI equivalents:
  ocucycle add --dir frames
  ocucycle commit -m "v1 baseline"
  ocucycle branch create fix/night-pedestrians
  ocucycle diff main fix/night-pedestrians
  ocucycle merge fix/night-pedestrians
  ocucycle tag v1.0-freeze
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from ocucycle.api.app import create_app
from ocucycle.config import Settings


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="ocucycle_ex03_") as td:
        root = Path(td)
        cfg = Settings(
            input_root=root / "input",
            output_root=root / "output",
            state_dir=root / "state",
            models_dir=root / "models",
        )
        cfg.ensure_local_dirs()
        img_dir = cfg.output_root / "frames"
        img_dir.mkdir(parents=True, exist_ok=True)
        for i in range(4):
            Image.new("RGB", (160, 120), color=(40 + i * 30, 80, 120)).save(img_dir / f"frame_{i:02d}.jpg")

        client = TestClient(create_app(cfg))

        # 1. Stage directory into Content-Addressed Blob Store & commit on `main`
        assert client.post(
            "/api/v1/v3/vcs/stage-dir",
            json={"project_id": "default", "root_alias": "output", "parent_dir": "frames"},
        ).status_code == 200
        c1_body = client.post(
            "/api/v1/v3/vcs/commit",
            json={"project_id": "default", "message": "v1: initial street scenes", "author": "alice"},
        ).json()
        c1_id = str(c1_body.get("commit_id") or (c1_body.get("commit") or {}).get("commit_id"))
        print(f"[1] Commit on main: {c1_id[:10]} (v1: initial street scenes)")

        # 2. Create & switch to a feature branch `fix/night-pedestrians`
        assert client.post(
            "/api/v1/v3/vcs/branches",
            json={"project_id": "default", "name": "fix/night-pedestrians"},
        ).status_code in (200, 201)
        assert client.post(
            "/api/v1/v3/vcs/branches/switch",
            json={"project_id": "default", "name": "fix/night-pedestrians"},
        ).status_code == 200

        # 3. Stage newly collected hard frame + updated bounding-box annotation on the branch
        Image.new("RGB", (160, 120), color=(12, 15, 25)).save(img_dir / "frame_night_04.jpg")
        assert client.post(
            "/api/v1/v3/vcs/stage-dir",
            json={"project_id": "default", "root_alias": "output", "parent_dir": "frames"},
        ).status_code == 200
        assert client.post(
            "/api/v1/v3/vcs/stage-samples",
            json={
                "project_id": "default",
                "samples": [
                    {
                        "sample_id": "frames/frame_00.jpg",
                        "relative_path": "frames/frame_00.jpg",
                        "split": "train",
                        "annotations": [
                            {"label": "pedestrian", "bbox_xyxy": [20, 30, 60, 110], "confidence": 1.0}
                        ],
                    }
                ],
            },
        ).status_code == 200
        c2_body = client.post(
            "/api/v1/v3/vcs/commit",
            json={"project_id": "default", "message": "add missing pedestrian box + night frame", "author": "bob"},
        ).json()
        c2_id = str(c2_body.get("commit_id") or (c2_body.get("commit") or {}).get("commit_id"))
        print(f"[2] Commit on fix/night-pedestrians: {c2_id[:10]}")

        # 4. Semantic Diff between `main` and `fix/night-pedestrians`
        diff = client.post(
            "/api/v1/v3/vcs/diff",
            json={"project_id": "default", "from_ref": "main", "to_ref": "fix/night-pedestrians"},
        ).json()
        print(f"[3] Semantic Diff summary: {diff.get('summary')}")

        # 5. Switch back to `main`, merge feature branch & freeze immutable tag for training
        assert client.post(
            "/api/v1/v3/vcs/branches/switch",
            json={"project_id": "default", "name": "main"},
        ).status_code == 200
        merged = client.post(
            "/api/v1/v3/vcs/merge",
            json={"project_id": "default", "source_ref": "fix/night-pedestrians", "author": "alice"},
        ).json()
        print(f"[4] Merge result: status={merged.get('status')} conflicts={len(merged.get('conflicts') or [])}")

        tag_res = client.post(
            "/api/v1/v3/vcs/tags",
            json={"project_id": "default", "name": "train-release-v1.0", "ref": "HEAD", "message": "Frozen for RT-DETR"},
        ).json()
        tag_label = tag_res.get("tag") if isinstance(tag_res.get("tag"), str) else tag_res.get("name")
        print(f"[5] Created immutable release tag: {tag_label}")

        # 6. Materialize exact tag snapshot & verify blob store integrity (fsck)
        co = client.post(
            "/api/v1/v3/vcs/checkout",
            json={"project_id": "default", "ref": "train-release-v1.0", "output_relative_dir": "snapshots/v1"},
        ).json()
        fsck = client.get("/api/v1/v3/frontier/blobs/fsck?project_id=default").json()
        print(f"[6] Checkout files={co.get('exported_files', co.get('files_written', co.get('sample_count')))} | Blob fsck healthy={fsck['healthy']}")
        print("SUCCESS: Example 03 completed cleanly.")


if __name__ == "__main__":
    main()
