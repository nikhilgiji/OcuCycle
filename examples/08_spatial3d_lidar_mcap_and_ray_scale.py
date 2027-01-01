"""Example 08 — Experimental 3D Spatial Lab (.pcd/.ply/.las, BEV, MCAP/Arrow Ring Buffer) & Ray Scale.

When to use:
  Work with LiDAR point clouds, 3D oriented bounding cuboids, Bird's-Eye-View (BEV)
  projections, streaming robotics/AV MCAP/nuScenes/Waymo episodes over bounded Arrow IPC
  ring buffers, and multi-worker / Ray Cluster partitioned compute jobs.

Run locally:
  python examples/08_spatial3d_lidar_mcap_and_ray_scale.py

Studio UI Walkthrough (Click-by-Click):
  - examples/gui_walkthroughs/07_3d_spatial_lidar_and_ray_ui.md
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from ocucycle.api.app import create_app
from ocucycle.config import Settings


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="ocucycle_ex08_") as td:
        root = Path(td)
        cfg = Settings(
            input_root=root / "input",
            output_root=root / "output",
            state_dir=root / "state",
            models_dir=root / "models",
        )
        cfg.ensure_local_dirs()
        img_dir = cfg.output_root / "scale_batch"
        img_dir.mkdir(parents=True, exist_ok=True)
        for i in range(6):
            Image.new("RGB", (128, 128), color=(30 * i, 100, 180)).save(img_dir / f"img_{i:02d}.jpg")

        client = TestClient(create_app(cfg))

        # 1. Generate synthetic LiDAR 3D scene (.pcd/.ply/.las + MCAP stream + cuboids)
        demo3d = client.post(
            "/api/v1/v3/spatial3d/demo-scene",
            json={"project_id": "default", "num_frames": 4, "points_per_frame": 4000, "output_relative_dir": "lidar_demo"},
        )
        assert demo3d.status_code in (200, 201), demo3d.text
        d3 = demo3d.json()
        pcd_files = sorted((cfg.output_root / "lidar_demo").glob("*.pcd"))
        mcap_files = sorted((cfg.output_root / "lidar_demo").glob("*.mcap"))
        pcd_rel = f"lidar_demo/{pcd_files[0].name}" if pcd_files else d3.get("sample_pcd_rel_path", "lidar_demo/frame_0000.pcd")
        mcap_rel = f"lidar_demo/{mcap_files[0].name}" if mcap_files else d3.get("mcap_rel_path", "lidar_demo/demo_episode.mcap")
        print(f"[1] Generated 3D Demo Scene: pcd={pcd_rel} | mcap={mcap_rel}")

        # 2. Parse binary .pcd point cloud & rasterize Bird's-Eye-View (BEV)
        parsed = client.post(
            "/api/v1/v3/spatial3d/parse",
            json={"project_id": "default", "root_alias": "output", "relative_path": pcd_rel, "render_bev": True},
        )
        assert parsed.status_code == 200, parsed.text
        pb = parsed.json()
        print(f"[2] Parsed Point Cloud: total_points={pb['total_points']} | bounds={pb['bounds']} | has_bev={bool(pb.get('bev'))}")

        # 3. Stream MCAP sensor chunks into bounded Arrow IPC ring buffer
        ing = client.post(
            "/api/v1/v3/spatial3d/mcap/ingest",
            json={"project_id": "default", "source_format": "mcap", "root_alias": "output", "relative_path": mcap_rel, "stream_name": "av_episode_01"},
        )
        assert ing.status_code in (200, 201), ing.text
        ib = ing.json()
        stream_meta = ib.get("stream", ib)
        sid = stream_meta["stream_id"]
        frame0 = client.get(f"/api/v1/v3/spatial3d/stream/{sid}/frame/0").json()
        print(f"[3] MCAP Ring-Buffer Stream '{sid}': frames={frame0.get('frame_count')} | frame0_points={frame0.get('point_count')}")

        # 4. Distributed Compute (Ray Cluster if connected, else local multi-worker pool)
        st = client.get("/api/v1/v3/distributed/status").json()
        job = client.post(
            "/api/v1/v3/distributed/dispatch",
            json={"project_id": "default", "operation": "hash_dedup", "root_alias": "output", "parent_dir": "scale_batch", "num_partitions": 2},
        )
        assert job.status_code == 200, job.text
        jb = job.json()
        print(f"[4] Distributed Compute: mode={st.get('mode', st.get('backend'))} | processed={jb.get('total_files', jb.get('files_processed'))} files")
        print("SUCCESS: Example 08 completed cleanly.")


if __name__ == "__main__":
    main()
