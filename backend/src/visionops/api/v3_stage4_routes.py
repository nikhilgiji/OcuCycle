"""FastAPI Stage 4 Router — Experimental 3D Spatial (PCD/PLY/LAS/BEV), MCAP/ROS2/nuScenes/Waymo
Bounded Ring-Buffer Streaming & Multi-Node Ray Cluster Distributed Compute."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field

import uuid

from visionops.api.auth_helpers import ensure_project_object_access
from visionops.config import Settings
from visionops.core.security.guards import compute_directory_bytes
from visionops.storage.auth import TeamAuthStore
from visionops.core.distributed.cluster import DistributedClusterManager
from visionops.core.spatial3d.primitives import (
    generate_demo_spatial_frame,
    load_point_cloud,
    project_points_to_camera,
    render_bev_image,
    write_las_12,
    write_pcd_binary,
    write_ply_binary,
)
from visionops.core.spatial3d.streaming import (
    SensorRingBuffer,
    ingest_nuscenes_or_waymo_manifest,
    pack_frame_arrow_ipc,
    read_mcap_sensor_stream,
    write_mcap_sensor_stream,
)
from visionops.storage.catalog import DEFAULT_PROJECT_ID, MediaCatalog
from visionops.storage.roots import PathSafetyError


class PointCloudParsePayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    root_alias: str = "output"
    relative_path: str = Field(min_length=1, max_length=1024)
    max_points: int = Field(default=60000, ge=100, le=500000)
    render_bev: bool = True
    cuboids: list[dict[str, Any]] = Field(default_factory=list)


class DemoScenePayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    num_frames: int = Field(default=12, ge=1, le=32)
    points_per_frame: int = Field(default=16000, ge=2000, le=100000)
    output_relative_dir: str = Field(default="spatial3d_demo", min_length=1, max_length=512)


class McapIngestPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    source_format: Literal["mcap", "nuscenes", "waymo"] = "mcap"
    root_alias: str = "output"
    relative_path: str | None = None
    manifest_json: dict[str, Any] | None = None
    stream_name: str = Field(default="robotics_episode", min_length=1, max_length=120)


class DistributedDispatchPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    operation: Literal["hash_dedup", "quality_score", "shard_plan"] = "hash_dedup"
    root_alias: str = "output"
    parent_dir: str = ""
    num_partitions: int = Field(default=4, ge=1, le=64)
    max_workers: int = Field(default=4, ge=1, le=32)
    ray_address: str | None = None
    prefer_ray: bool = True
    max_files: int = Field(default=5000, ge=1, le=100000)


def create_v3_stage4_router(
    cfg: Settings,
    catalog: MediaCatalog,
    ring_buffer: SensorRingBuffer,
    cluster: DistributedClusterManager,
    auth_store: TeamAuthStore | None = None,
) -> APIRouter:
    router = APIRouter()

    # ------------------------------------------------------------------
    # 1. 3D Point Clouds (.pcd / .ply / .las), BEV & Camera Calibration
    # ------------------------------------------------------------------
    @router.post("/api/v1/v3/spatial3d/upload-pointcloud", status_code=201)
    async def upload_spatial_file(
        request: Request,
        filename: str = Query(default="scene.pcd"),
        project_id: str = Query(default=DEFAULT_PROJECT_ID),
        subfolder: str = Query(default="spatial3d_uploads"),
        overwrite: bool = Query(default=False),
    ) -> dict[str, Any]:
        ensure_project_object_access(auth_store, project_id, "editor", not_found_detail=f"Unknown project: {project_id!r}")
        fname = Path(filename or "scene.pcd").name
        ext = Path(fname).suffix.lower()
        if ext not in {".pcd", ".ply", ".las", ".mcap", ".json"}:
            raise HTTPException(status_code=400, detail=f"Unsupported 3D file extension: {ext!r} (allowed: .pcd, .ply, .las, .mcap, .json)")
        try:
            rm = catalog.get_root_manager(project_id)
            out_root = rm.get_root("output").path.resolve()
            out_dir = rm.resolve("output", subfolder.strip("/") or "spatial3d_uploads", require_writable=True)
            out_dir.mkdir(parents=True, exist_ok=True)
            dst = out_dir / fname
            if dst.is_symlink():
                raise HTTPException(status_code=400, detail="Refusing to write through symbolic link destination")
            if dst.exists() and not overwrite:
                raise HTTPException(status_code=409, detail=f"File {fname!r} already exists (pass overwrite=true to replace)")
            max_file_bytes = min(250 * 1024 * 1024, int(cfg.max_upload_bytes))
            used_bytes = compute_directory_bytes(out_root)
            tmp_dst = out_dir / f".upload_3d_{uuid.uuid4().hex}{ext}"
            total = 0
            try:
                with tmp_dst.open("wb") as fh:
                    async for chunk in request.stream():
                        if not chunk:
                            continue
                        total += len(chunk)
                        if total > max_file_bytes:
                            raise HTTPException(status_code=413, detail=f"3D file exceeds {max_file_bytes} byte upload limit")
                        if used_bytes + total > cfg.max_project_storage_bytes:
                            raise HTTPException(status_code=413, detail="Project storage quota exceeded")
                        fh.write(chunk)
                if total == 0:
                    raise HTTPException(status_code=400, detail="Empty upload body")
                tmp_dst.replace(dst)
            except Exception:
                tmp_dst.unlink(missing_ok=True)
                raise
            rel_out = f"{(subfolder.strip('/') or 'spatial3d_uploads')}/{fname}"
            return {"project_id": project_id, "relative_path": rel_out, "size_bytes": total, "format": ext.lstrip(".")}
        except PathSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/v3/spatial3d/parse")
    def parse_pointcloud_endpoint(req: PointCloudParsePayload) -> dict[str, Any]:
        try:
            rm = catalog.get_root_manager(req.project_id)
            p = rm.resolve(req.root_alias, req.relative_path, require_writable=False)
            if not p.is_file():
                raise FileNotFoundError(f"Point cloud not found: {req.relative_path}")
            parsed = load_point_cloud(p)
            xyz = parsed["xyz"]
            inten = parsed.get("intensity")
            total_pts = int(xyz.shape[0])
            if total_pts > req.max_points:
                stride = max(1, total_pts // req.max_points)
                xyz_v = xyz[::stride]
                inten_v = inten[::stride] if inten is not None else None
            else:
                xyz_v = xyz
                inten_v = inten

            bounds = {
                "min": np.round(xyz.min(axis=0), 3).tolist() if total_pts else [0, 0, 0],
                "max": np.round(xyz.max(axis=0), 3).tolist() if total_pts else [0, 0, 0],
            }
            bev = render_bev_image(xyz, cuboids=req.cuboids) if req.render_bev else None
            # Pack xyz+intensity into compact base64 float32 buffer for instant WebGL2 upload!
            iv = inten_v if inten_v is not None else np.full(xyz_v.shape[0], 0.5, dtype=np.float32)
            interleaved = np.column_stack([xyz_v, iv]).astype("<f4")
            return {
                "format": parsed["format"],
                "relative_path": req.relative_path,
                "total_points": total_pts,
                "returned_points": int(xyz_v.shape[0]),
                "bounds": bounds,
                "xyzi_f32_b64": base64.b64encode(interleaved.tobytes()).decode("ascii"),
                "cuboids": req.cuboids,
                "bev": bev,
            }
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/v3/spatial3d/demo-scene", status_code=201)
    def create_demo_3d_scene(req: DemoScenePayload) -> dict[str, Any]:
        """Generate a synchronized multi-frame LiDAR + 3D Cuboids + Camera Frustum + MCAP/PCD/PLY/LAS demo scene."""
        try:
            rm = catalog.get_root_manager(req.project_id)
            out_dir = rm.resolve("output", req.output_relative_dir, require_writable=True)
            out_dir.mkdir(parents=True, exist_ok=True)
            frames = [
                generate_demo_spatial_frame(i, num_bg_points=req.points_per_frame)
                for i in range(req.num_frames)
            ]
            # Write sample .pcd, .ply, .las (frame 0) + multi-frame .mcap archive
            pcd_info = write_pcd_binary(out_dir / "frame_0000.pcd", frames[0]["xyz"], frames[0]["intensity"])
            ply_info = write_ply_binary(out_dir / "frame_0000.ply", frames[0]["xyz"], frames[0]["intensity"])
            las_info = write_las_12(out_dir / "frame_0000.las", frames[0]["xyz"], frames[0]["intensity"])
            mcap_info = write_mcap_sensor_stream(out_dir / "autonomous_demo.mcap", frames=frames, profile="ros2")
            bev_info = render_bev_image(frames[0]["xyz"], cuboids=frames[0]["cuboids"], output_path=out_dir / "frame_0000_bev.png")

            cam = frames[0]["camera"]
            cam_proj = project_points_to_camera(
                frames[0]["xyz"],
                intrinsics_3x3=cam["intrinsics_3x3"],
                extrinsics_4x4=cam["extrinsics_4x4"],
                image_width=cam["width"],
                image_height=cam["height"],
            )

            stream_status = ring_buffer.register_stream(
                name=f"Autonomous Demo ({req.num_frames} sweeps)",
                source_format="mcap",
                frames=frames,
                source_path=f"{req.output_relative_dir}/autonomous_demo.mcap",
            )
            return {
                "project_id": req.project_id,
                "stream": stream_status,
                "artifacts": {
                    "pcd": pcd_info,
                    "ply": ply_info,
                    "las": las_info,
                    "mcap": mcap_info,
                    "bev_path": bev_info["output_path"],
                },
                "camera_projection_count": cam_proj["projected_count"],
                "bev_png_base64": bev_info["png_base64"],
            }
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # 2. MCAP / ROS2 / nuScenes / Waymo Bounded Frame-Ring Streaming
    # ------------------------------------------------------------------
    @router.post("/api/v1/v3/spatial3d/mcap/ingest", status_code=201)
    def ingest_sensor_stream(req: McapIngestPayload) -> dict[str, Any]:
        try:
            rm = catalog.get_root_manager(req.project_id)
            if req.source_format == "mcap":
                if not req.relative_path:
                    raise ValueError("relative_path is required when source_format='mcap'")
                p = rm.resolve(req.root_alias, req.relative_path, require_writable=False)
                if not p.is_file():
                    raise FileNotFoundError(f"MCAP archive not found: {req.relative_path}")
                parsed = read_mcap_sensor_stream(p)
                status = ring_buffer.register_stream(
                    name=req.stream_name,
                    source_format="mcap",
                    frames=parsed["frames"],
                    topics=[c["topic"] for c in parsed["channels"]],
                    source_path=req.relative_path,
                    project_id=req.project_id,
                )
                return {"stream": status, "channels": parsed["channels"], "profile": parsed["profile"]}

            # nuScenes or Waymo JSON manifest
            payload = req.manifest_json
            if payload is None:
                if not req.relative_path:
                    raise ValueError("Provide either manifest_json or relative_path for nuScenes/Waymo ingest")
                p = rm.resolve(req.root_alias, req.relative_path, require_writable=False)
                if not p.is_file():
                    raise FileNotFoundError(f"Manifest not found: {req.relative_path}")
                payload = json.loads(p.read_text(encoding="utf-8"))
            frames = ingest_nuscenes_or_waymo_manifest(payload, source_format=req.source_format)
            status = ring_buffer.register_stream(
                name=req.stream_name,
                source_format=req.source_format,
                frames=frames,
                source_path=req.relative_path,
                project_id=req.project_id,
            )
            return {"stream": status}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/api/v1/v3/spatial3d/stream/{stream_id}/status")
    def get_3d_stream_status(stream_id: str) -> dict[str, Any]:
        owner_pid = ring_buffer.get_stream_project_id(stream_id)
        if owner_pid is None:
            raise HTTPException(status_code=404, detail=f"Unknown 3D stream: {stream_id!r}")
        ensure_project_object_access(auth_store, owner_pid, "viewer", not_found_detail=f"Unknown 3D stream: {stream_id!r}")
        try:
            return ring_buffer.get_status(stream_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.get("/api/v1/v3/spatial3d/stream/{stream_id}/frame/{frame_index}")
    def get_3d_stream_frame(
        stream_id: str,
        frame_index: int,
        encoding: Literal["webgl_b64", "arrow_ipc"] = Query(default="webgl_b64"),
        include_bev: bool = Query(default=False),
        max_points: int = Query(default=60000, ge=500, le=500000),
    ):
        owner_pid = ring_buffer.get_stream_project_id(stream_id)
        if owner_pid is None:
            raise HTTPException(status_code=404, detail=f"Unknown 3D stream: {stream_id!r}")
        ensure_project_object_access(auth_store, owner_pid, "viewer", not_found_detail=f"Unknown 3D stream: {stream_id!r}")
        try:
            fr = ring_buffer.get_frame(stream_id, frame_index, max_points=max_points)
            if encoding == "arrow_ipc":
                ipc_bytes = pack_frame_arrow_ipc(fr)
                return Response(content=ipc_bytes, media_type="application/vnd.apache.arrow.stream")

            interleaved = np.column_stack([fr["xyz"], fr["intensity"]]).astype("<f4")
            bev = render_bev_image(fr["xyz"], cuboids=fr["cuboids"]) if include_bev else None
            return {
                "stream_id": fr["stream_id"],
                "frame_index": fr["frame_index"],
                "frame_count": fr["frame_count"],
                "timestamp_ns": fr["timestamp_ns"],
                "point_count": fr["point_count"],
                "total_point_count": fr["total_point_count"],
                "xyzi_f32_b64": base64.b64encode(interleaved.tobytes()).decode("ascii"),
                "cuboids": fr["cuboids"],
                "camera": fr["camera"],
                "logs": fr["logs"],
                "ring_bytes": fr["ring_bytes"],
                "bev_png_base64": bev["png_base64"] if bev else None,
            }
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except IndexError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # 3. Multi-Node Distributed Compute (Ray Cluster / Local Multi-Worker)
    # ------------------------------------------------------------------
    @router.get("/api/v1/v3/distributed/status")
    def distributed_cluster_status(ray_address: str | None = Query(default=None)) -> dict[str, Any]:
        return cluster.get_cluster_status(ray_address=ray_address)

    @router.post("/api/v1/v3/distributed/dispatch")
    def distributed_dispatch_job(req: DistributedDispatchPayload) -> dict[str, Any]:
        try:
            rm = catalog.get_root_manager(req.project_id)
            entries = rm.scan_images(req.root_alias, req.parent_dir, recursive=True, limit=req.max_files)
            paths = [rm.resolve(req.root_alias, e.relative_path, require_writable=False) for e in entries]
            out_dir = rm.resolve("output", "distributed_manifests", require_writable=True)
            return cluster.dispatch_partitioned_job(
                project_id=req.project_id,
                operation=req.operation,
                file_paths=paths,
                num_partitions=req.num_partitions,
                max_workers=req.max_workers,
                ray_address=req.ray_address,
                prefer_ray=req.prefer_ray,
                output_manifest_dir=out_dir,
            )
        except (ValueError, PathSafetyError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return router
