"""Experimental 3D Multimodal Primitives: PCD / PLY / LAS Point Clouds, 3D Oriented Cuboids,
Camera-to-LiDAR Calibration Frustums & Bird's-Eye-View (BEV) Projections (Apache-2.0).

Pure Python + NumPy + Pillow (zero heavy C++/Open3D build dependencies) so Docker and
source builds stay light and portable across Apple Silicon, Linux x86_64, and CUDA nodes.
"""

from __future__ import annotations

import base64
import io
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


# ==========================================================================
# 1. Point Cloud Parsers & Writers (.pcd, .ply, .las)
# ==========================================================================
def write_pcd_binary(path: Path, xyz: np.ndarray, intensity: np.ndarray | None = None) -> dict[str, Any]:
    """Write a standard PCL v0.7 binary .pcd file (XYZ or XYZI float32)."""
    pts = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    n = int(pts.shape[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    if intensity is not None:
        inten = np.asarray(intensity, dtype=np.float32).reshape(n, 1)
        data = np.hstack([pts, inten]).astype("<f4")
        header = (
            "# .PCD v0.7 - Point Cloud Data file format\n"
            "VERSION 0.7\n"
            "FIELDS x y z intensity\n"
            "SIZE 4 4 4 4\n"
            "TYPE F F F F\n"
            "COUNT 1 1 1 1\n"
            f"WIDTH {n}\n"
            "HEIGHT 1\n"
            "VIEWPOINT 0 0 0 1 0 0 0\n"
            f"POINTS {n}\n"
            "DATA binary\n"
        )
    else:
        data = pts.astype("<f4")
        header = (
            "# .PCD v0.7 - Point Cloud Data file format\n"
            "VERSION 0.7\n"
            "FIELDS x y z\n"
            "SIZE 4 4 4\n"
            "TYPE F F F\n"
            "COUNT 1 1 1\n"
            f"WIDTH {n}\n"
            "HEIGHT 1\n"
            "VIEWPOINT 0 0 0 1 0 0 0\n"
            f"POINTS {n}\n"
            "DATA binary\n"
        )
    with path.open("wb") as fh:
        fh.write(header.encode("ascii"))
        fh.write(data.tobytes())
    return {"format": "pcd", "path": str(path), "points": n, "size_bytes": path.stat().st_size}


def parse_pcd(path: Path) -> dict[str, Any]:
    """Parse ASCII or binary PCL .pcd point clouds (x, y, z + optional intensity/rgb)."""
    raw = path.read_bytes()
    header_lines: list[str] = []
    pos = 0
    while pos < len(raw):
        nl = raw.find(b"\n", pos)
        if nl == -1:
            line = raw[pos:].decode("ascii", errors="ignore").strip()
            pos = len(raw)
        else:
            line = raw[pos:nl].decode("ascii", errors="ignore").strip()
            pos = nl + 1
        header_lines.append(line)
        if line.upper().startswith("DATA "):
            break

    meta: dict[str, str] = {}
    for ln in header_lines:
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split(None, 1)
        if len(parts) == 2:
            meta[parts[0].upper()] = parts[1].strip()

    fields = meta.get("FIELDS", "x y z").split()
    sizes = [int(s) for s in meta.get("SIZE", " ".join(["4"] * len(fields))).split()]
    types = meta.get("TYPE", " ".join(["F"] * len(fields))).split()
    counts = [int(c) for c in meta.get("COUNT", " ".join(["1"] * len(fields))).split()]
    n_pts = int(meta.get("POINTS", meta.get("WIDTH", "0")))
    data_mode = meta.get("DATA", "ascii").lower()

    if n_pts == 0:
        return {"format": "pcd", "xyz": np.zeros((0, 3), dtype=np.float32), "intensity": None}

    if data_mode == "ascii":
        text_body = raw[pos:].decode("ascii", errors="ignore").strip().splitlines()
        rows = []
        for ln in text_body[:n_pts]:
            vals = ln.split()
            if len(vals) >= 3:
                rows.append([float(v) for v in vals[: len(fields)]])
        arr = np.asarray(rows, dtype=np.float32)
        fx = fields.index("x") if "x" in fields else 0
        fy = fields.index("y") if "y" in fields else 1
        fz = fields.index("z") if "z" in fields else 2
        xyz = arr[:, [fx, fy, fz]] if arr.size else np.zeros((0, 3), dtype=np.float32)
        inten = arr[:, fields.index("intensity")] if ("intensity" in fields and arr.shape[1] > fields.index("intensity")) else None
        return {"format": "pcd", "xyz": xyz, "intensity": inten}

    if data_mode == "binary":
        np_type_map = {("F", 4): "<f4", ("F", 8): "<f8", ("I", 1): "<i1", ("I", 2): "<i2", ("I", 4): "<i4", ("U", 1): "<u1", ("U", 2): "<u2", ("U", 4): "<u4"}
        dt_fields = []
        for f, s, t, c in zip(fields, sizes, types, counts):
            dt = np_type_map.get((t.upper(), s), "<f4")
            dt_fields.append((f, dt) if c == 1 else (f, dt, (c,)))
        dtype = np.dtype(dt_fields)
        avail = min(n_pts, (len(raw) - pos) // dtype.itemsize)
        rec = np.frombuffer(raw, dtype=dtype, count=avail, offset=pos)
        xyz = np.column_stack([rec["x"], rec["y"], rec["z"]]).astype(np.float32)
        inten = rec["intensity"].astype(np.float32) if "intensity" in rec.dtype.names else None
        return {"format": "pcd", "xyz": xyz, "intensity": inten}

    raise ValueError(f"Unsupported PCD DATA mode: {data_mode!r} (supported: ascii, binary)")


def write_ply_binary(path: Path, xyz: np.ndarray, intensity: np.ndarray | None = None) -> dict[str, Any]:
    """Write a standard binary_little_endian .ply point cloud."""
    pts = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    n = int(pts.shape[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    if intensity is not None:
        inten = np.asarray(intensity, dtype=np.float32).reshape(n, 1)
        data = np.hstack([pts, inten]).astype("<f4")
        header = (
            "ply\nformat binary_little_endian 1.0\n"
            f"element vertex {n}\n"
            "property float x\nproperty float y\nproperty float z\nproperty float intensity\n"
            "end_header\n"
        )
    else:
        data = pts.astype("<f4")
        header = (
            "ply\nformat binary_little_endian 1.0\n"
            f"element vertex {n}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "end_header\n"
        )
    with path.open("wb") as fh:
        fh.write(header.encode("ascii"))
        fh.write(data.tobytes())
    return {"format": "ply", "path": str(path), "points": n, "size_bytes": path.stat().st_size}


def parse_ply(path: Path) -> dict[str, Any]:
    """Parse ASCII or binary_little_endian .ply point cloud files."""
    raw = path.read_bytes()
    end_tok = b"end_header\n"
    idx = raw.find(end_tok)
    if idx == -1:
        end_tok = b"end_header\r\n"
        idx = raw.find(end_tok)
    if idx == -1:
        raise ValueError("Invalid PLY file: missing end_header")
    header_text = raw[:idx].decode("ascii", errors="ignore")
    body = raw[idx + len(end_tok) :]

    fmt = "ascii"
    n_verts = 0
    in_vertex = False
    props: list[tuple[str, str]] = []
    for ln in header_text.splitlines():
        parts = ln.strip().split()
        if not parts:
            continue
        if parts[0] == "format" and len(parts) >= 2:
            fmt = parts[1]
        elif parts[0] == "element":
            in_vertex = len(parts) >= 3 and parts[1] == "vertex"
            if in_vertex:
                n_verts = int(parts[2])
        elif parts[0] == "property" and in_vertex and len(parts) >= 3 and parts[1] != "list":
            props.append((parts[1], parts[2]))

    if n_verts == 0:
        return {"format": "ply", "xyz": np.zeros((0, 3), dtype=np.float32), "intensity": None}

    names = [p[1] for p in props]
    if fmt == "ascii":
        rows = []
        for ln in body.decode("ascii", errors="ignore").splitlines()[:n_verts]:
            toks = ln.split()
            if len(toks) >= 3:
                rows.append([float(t) for t in toks[: len(props)]])
        arr = np.asarray(rows, dtype=np.float32)
        fx, fy, fz = names.index("x"), names.index("y"), names.index("z")
        xyz = arr[:, [fx, fy, fz]]
        inten = arr[:, names.index("intensity")] if "intensity" in names else None
        return {"format": "ply", "xyz": xyz, "intensity": inten}

    if fmt == "binary_little_endian":
        ply_dt = {
            "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
            "uchar": "<u1", "uint8": "<u1", "char": "<i1", "int8": "<i1",
            "ushort": "<u2", "uint16": "<u2", "short": "<i2", "int16": "<i2",
            "uint": "<u4", "uint32": "<u4", "int": "<i4", "int32": "<i4",
        }
        dtype = np.dtype([(pname, ply_dt.get(ptype, "<f4")) for ptype, pname in props])
        avail = min(n_verts, len(body) // dtype.itemsize)
        rec = np.frombuffer(body, dtype=dtype, count=avail)
        xyz = np.column_stack([rec["x"], rec["y"], rec["z"]]).astype(np.float32)
        inten = rec["intensity"].astype(np.float32) if "intensity" in rec.dtype.names else None
        return {"format": "ply", "xyz": xyz, "intensity": inten}

    raise ValueError(f"Unsupported PLY format: {fmt!r}")


def write_las_12(path: Path, xyz: np.ndarray, intensity: np.ndarray | None = None) -> dict[str, Any]:
    """Write a standard ASPRS LAS 1.2 binary point cloud (Point Data Record Format 0, 20 bytes/pt)."""
    pts = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    n = int(pts.shape[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    scale = 0.001
    ox, oy, oz = (float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 2].min())) if n else (0.0, 0.0, 0.0)
    min_xyz = pts.min(axis=0) if n else np.zeros(3)
    max_xyz = pts.max(axis=0) if n else np.zeros(3)

    # 227-byte LAS 1.2 public header block
    header = bytearray(227)
    header[0:4] = b"LASF"
    struct.pack_into("<BB", header, 24, 1, 2)  # Version 1.2
    header[26:58] = b"OcuCycle 3D Spatial Engine".ljust(32, b"\x00")
    header[58:90] = b"OcuCycle 4.1".ljust(32, b"\x00")
    struct.pack_into("<HHH", header, 90, 1, 2026, 227)  # DOY, year, header size
    struct.pack_into("<II", header, 96, 227, 0)  # offset to point data, num VLRs
    struct.pack_into("<BHI", header, 104, 0, 20, n)  # format 0, record len 20, point count
    struct.pack_into("<5I", header, 111, n, 0, 0, 0, 0)  # points by return
    struct.pack_into("<3d", header, 131, scale, scale, scale)
    struct.pack_into("<3d", header, 155, ox, oy, oz)
    struct.pack_into("<6d", header, 179, max_xyz[0], min_xyz[0], max_xyz[1], min_xyz[1], max_xyz[2], min_xyz[2])

    rec_dtype = np.dtype(
        [("X", "<i4"), ("Y", "<i4"), ("Z", "<i4"), ("intensity", "<u2"), ("flags", "<u1"), ("cls", "<u1"), ("scan_angle", "<i1"), ("user_data", "<u1"), ("pt_src", "<u2")]
    )
    recs = np.zeros(n, dtype=rec_dtype)
    if n:
        recs["X"] = np.round((pts[:, 0] - ox) / scale).astype("<i4")
        recs["Y"] = np.round((pts[:, 1] - oy) / scale).astype("<i4")
        recs["Z"] = np.round((pts[:, 2] - oz) / scale).astype("<i4")
        if intensity is not None:
            iv = np.clip(np.asarray(intensity, dtype=np.float32).reshape(-1), 0.0, 1.0)
            recs["intensity"] = np.round(iv * 65535.0).astype("<u2")

    with path.open("wb") as fh:
        fh.write(header)
        fh.write(recs.tobytes())
    return {"format": "las", "path": str(path), "points": n, "size_bytes": path.stat().st_size}


def parse_las(path: Path) -> dict[str, Any]:
    """Parse ASPRS LAS 1.2–1.4 binary LiDAR files (formats 0–3, zero external dependency)."""
    raw = path.read_bytes()
    if len(raw) < 227 or raw[0:4] != b"LASF":
        raise ValueError("Invalid LAS file: missing LASF magic header")
    ver_major, ver_minor = struct.unpack_from("<BB", raw, 24)
    offset_to_pts = struct.unpack_from("<I", raw, 96)[0]
    pt_fmt = raw[104] & 0x3F
    pt_rec_len = struct.unpack_from("<H", raw, 105)[0]
    legacy_count = struct.unpack_from("<I", raw, 107)[0]
    sx, sy, sz = struct.unpack_from("<3d", raw, 131)
    ox, oy, oz = struct.unpack_from("<3d", raw, 155)

    n_pts = legacy_count
    if ver_major == 1 and ver_minor >= 4 and len(raw) >= 255 and n_pts == 0:
        n_pts = struct.unpack_from("<Q", raw, 247)[0]

    avail = min(n_pts, max(0, (len(raw) - offset_to_pts) // max(1, pt_rec_len)))
    if avail == 0:
        return {"format": "las", "xyz": np.zeros((0, 3), dtype=np.float32), "intensity": None}

    # Structured view over first 14 bytes (int32 X,Y,Z + uint16 intensity) with itemsize=pt_rec_len
    dt = np.dtype(
        {"names": ["X", "Y", "Z", "intensity"], "formats": ["<i4", "<i4", "<i4", "<u2"], "offsets": [0, 4, 8, 12], "itemsize": pt_rec_len}
    )
    recs = np.frombuffer(raw, dtype=dt, count=avail, offset=offset_to_pts)
    x = recs["X"].astype(np.float64) * sx + ox
    y = recs["Y"].astype(np.float64) * sy + oy
    z = recs["Z"].astype(np.float64) * sz + oz
    xyz = np.column_stack([x, y, z]).astype(np.float32)
    inten = (recs["intensity"].astype(np.float32) / 65535.0)
    return {"format": "las", "version": f"{ver_major}.{ver_minor}", "point_format": int(pt_fmt), "xyz": xyz, "intensity": inten}


def load_point_cloud(path: Path) -> dict[str, Any]:
    ext = path.suffix.lower()
    if ext == ".pcd":
        return parse_pcd(path)
    if ext == ".ply":
        return parse_ply(path)
    if ext == ".las":
        return parse_las(path)
    raise ValueError(f"Unsupported 3D point cloud extension: {ext!r} (supported: .pcd, .ply, .las)")


# ==========================================================================
# 2. 3D Oriented Bounding Cuboids, Camera Calibration Frustums & BEV
# ==========================================================================
CUBOID_EDGES: list[tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 0),  # bottom face
    (4, 5), (5, 6), (6, 7), (7, 4),  # top face
    (0, 4), (1, 5), (2, 6), (3, 7),  # vertical pillars
]


def cuboid_to_corners_3d(cuboid: dict[str, Any]) -> np.ndarray:
    """Compute exact 8 corners (8, 3) of an oriented 3D cuboid {center_xyz, size_lwh, yaw_deg}."""
    cx, cy, cz = (float(v) for v in cuboid["center_xyz"])
    length, width, height = (float(v) for v in cuboid["size_lwh"])
    yaw = math.radians(float(cuboid.get("yaw_deg", 0.0)))
    hl, hw, hh = length / 2.0, width / 2.0, height / 2.0
    local = np.array(
        [
            [hl, hw, -hh],
            [hl, -hw, -hh],
            [-hl, -hw, -hh],
            [-hl, hw, -hh],
            [hl, hw, hh],
            [hl, -hw, hh],
            [-hl, -hw, hh],
            [-hl, hw, hh],
        ],
        dtype=np.float32,
    )
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return (local @ rot.T) + np.array([cx, cy, cz], dtype=np.float32)


def project_points_to_camera(
    xyz_lidar: np.ndarray,
    *,
    intrinsics_3x3: list[list[float]],
    extrinsics_4x4: list[list[float]],
    image_width: int,
    image_height: int,
) -> dict[str, Any]:
    """Project 3D LiDAR points into a calibrated camera image plane (T_cam_lidar + K)."""
    pts = np.asarray(xyz_lidar, dtype=np.float32).reshape(-1, 3)
    K = np.asarray(intrinsics_3x3, dtype=np.float32).reshape(3, 3)
    T = np.asarray(extrinsics_4x4, dtype=np.float32).reshape(4, 4)

    hom = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float32)])
    cam_pts = (hom @ T.T)[:, :3]
    in_front = cam_pts[:, 2] > 0.2
    cam_valid = cam_pts[in_front]
    if cam_valid.shape[0] == 0:
        return {"projected_count": 0, "uv_depth": []}
    proj = cam_valid @ K.T
    u = proj[:, 0] / proj[:, 2]
    v = proj[:, 1] / proj[:, 2]
    z = cam_valid[:, 2]
    in_img = (u >= 0) & (u < image_width) & (v >= 0) & (v < image_height)
    uvz = np.column_stack([u[in_img], v[in_img], z[in_img]])
    return {
        "projected_count": int(uvz.shape[0]),
        "uv_depth": np.round(uvz[:4000], 2).tolist(),
    }


def compute_camera_frustum_world(
    *,
    intrinsics_3x3: list[list[float]],
    extrinsics_4x4: list[list[float]],
    image_width: int,
    image_height: int,
    depth_m: float = 12.0,
) -> list[list[float]]:
    """Return 5 frustum vertices in LiDAR/world frame: [cam_origin, tl, tr, br, bl]."""
    K = np.asarray(intrinsics_3x3, dtype=np.float64).reshape(3, 3)
    T_cam_lidar = np.asarray(extrinsics_4x4, dtype=np.float64).reshape(4, 4)
    T_lidar_cam = np.linalg.inv(T_cam_lidar)
    K_inv = np.linalg.inv(K)

    img_corners = np.array(
        [
            [0.0, 0.0, 1.0],
            [float(image_width), 0.0, 1.0],
            [float(image_width), float(image_height), 1.0],
            [0.0, float(image_height), 1.0],
        ],
        dtype=np.float64,
    )
    rays_cam = (img_corners @ K_inv.T) * depth_m
    verts_cam = np.vstack([np.zeros((1, 3), dtype=np.float64), rays_cam])
    verts_hom = np.hstack([verts_cam, np.ones((5, 1), dtype=np.float64)])
    verts_world = (verts_hom @ T_lidar_cam.T)[:, :3]
    return np.round(verts_world, 3).tolist()


def render_bev_image(
    xyz: np.ndarray,
    *,
    cuboids: list[dict[str, Any]] | None = None,
    x_range: tuple[float, float] = (-30.0, 50.0),
    y_range: tuple[float, float] = (-30.0, 30.0),
    resolution_m: float = 0.15,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Rasterize a LiDAR point cloud + oriented 3D cuboid footprints to a crisp Bird's-Eye-View PNG."""
    pts = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    x_min, x_max = x_range
    y_min, y_max = y_range
    w = max(64, int(math.ceil((y_max - y_min) / resolution_m)))
    h = max(64, int(math.ceil((x_max - x_min) / resolution_m)))

    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[:, :] = (10, 14, 24)  # deep slate background

    mask = (pts[:, 0] >= x_min) & (pts[:, 0] < x_max) & (pts[:, 1] >= y_min) & (pts[:, 1] < y_max)
    sel = pts[mask]
    if sel.shape[0] > 0:
        px = np.clip(((y_max - sel[:, 1]) / resolution_m).astype(np.int32), 0, w - 1)
        py = np.clip(((x_max - sel[:, 0]) / resolution_m).astype(np.int32), 0, h - 1)
        # Height-mapped Turbo-like palette (-2m .. +4m)
        zn = np.clip((sel[:, 2] + 2.0) / 6.0, 0.0, 1.0)
        r = np.clip((zn * 1.8 - 0.3) * 255.0, 30, 255).astype(np.uint8)
        g = np.clip((1.0 - np.abs(zn - 0.5) * 1.8) * 240.0, 40, 245).astype(np.uint8)
        b = np.clip((1.0 - zn * 1.4) * 255.0, 45, 255).astype(np.uint8)
        canvas[py, px, 0] = r
        canvas[py, px, 1] = g
        canvas[py, px, 2] = b

    img = Image.fromarray(canvas, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Ego coordinate crosshair
    ego_px = int((y_max - 0.0) / resolution_m)
    ego_py = int((x_max - 0.0) / resolution_m)
    draw.ellipse([ego_px - 5, ego_py - 5, ego_px + 5, ego_py + 5], fill=(56, 189, 248), outline=(255, 255, 255))

    # Draw oriented 3D cuboid footprints on BEV
    label_colors = {
        "car": (34, 211, 238),
        "truck": (251, 191, 36),
        "pedestrian": (244, 63, 94),
        "cyclist": (168, 85, 247),
    }
    for cub in cuboids or []:
        c3 = cuboid_to_corners_3d(cub)[:4]  # bottom 4 corners
        poly_px = [
            (int((y_max - float(pt[1])) / resolution_m), int((x_max - float(pt[0])) / resolution_m))
            for pt in c3
        ]
        col = label_colors.get(str(cub.get("label", "")).lower(), (52, 211, 153))
        draw.polygon(poly_px, outline=col, width=2)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(png_bytes)

    return {
        "width": w,
        "height": h,
        "points_in_bev": int(sel.shape[0]),
        "output_path": str(output_path) if output_path else None,
        "png_base64": base64.b64encode(png_bytes).decode("ascii"),
    }


def generate_demo_spatial_frame(frame_idx: int = 0, *, num_bg_points: int = 18000, seed: int = 42) -> dict[str, Any]:
    """Generate a realistic synthetic 64-beam autonomous driving LiDAR frame + 3D cuboids + camera calibration."""
    rng = np.random.default_rng(seed + frame_idx * 7)
    t = frame_idx * 0.1  # 10 Hz LiDAR

    # 1) Concentric LiDAR scan rings on ground plane
    n_rings = 48
    n_az = max(120, num_bg_points // n_rings)
    rings_r = np.geomspace(2.2, 46.0, n_rings)
    az = np.linspace(0.0, 2.0 * math.pi, n_az, endpoint=False)
    rr, aa = np.meshgrid(rings_r, az, indexing="ij")
    gx = (rr * np.cos(aa) + rng.normal(0, 0.04, rr.shape)).reshape(-1)
    gy = (rr * np.sin(aa) + rng.normal(0, 0.04, rr.shape)).reshape(-1)
    gz = (-1.65 + 0.012 * np.sin(gx * 0.15) + rng.normal(0, 0.025, gx.shape)).astype(np.float32)
    gi = np.clip(0.35 + 0.35 * np.exp(-((np.abs(gy) - 3.6) ** 2) / 0.15), 0.1, 0.95).astype(np.float32)

    # 2) Roadside buildings / guardrails
    wall_x = rng.uniform(-22.0, 45.0, 1800)
    wall_side = rng.choice([-1.0, 1.0], 1800)
    wall_y = wall_side * rng.uniform(9.5, 13.5, 1800)
    wall_z = rng.uniform(-1.6, 4.2, 1800)
    wall_i = rng.uniform(0.45, 0.85, 1800).astype(np.float32)

    # 3) Dynamic 3D tracked actors (vehicles + pedestrian + cyclist) with dense surface points
    cuboids = [
        {
            "track_id": "trk_car_01",
            "label": "car",
            "center_xyz": [round(12.0 + t * 4.5, 3), -1.8, -0.85],
            "size_lwh": [4.5, 1.95, 1.55],
            "yaw_deg": 1.5,
            "score": 0.97,
        },
        {
            "track_id": "trk_truck_02",
            "label": "truck",
            "center_xyz": [round(24.0 + t * 2.8, 3), 2.1, -0.25],
            "size_lwh": [7.8, 2.5, 2.85],
            "yaw_deg": -2.0,
            "score": 0.94,
        },
        {
            "track_id": "trk_car_03",
            "label": "car",
            "center_xyz": [round(-8.5 + t * 5.2, 3), 2.0, -0.85],
            "size_lwh": [4.3, 1.85, 1.50],
            "yaw_deg": 0.0,
            "score": 0.91,
        },
        {
            "track_id": "trk_ped_04",
            "label": "pedestrian",
            "center_xyz": [round(9.5 - t * 0.4, 3), round(5.2 - t * 1.1, 3), -0.78],
            "size_lwh": [0.75, 0.75, 1.75],
            "yaw_deg": -82.0,
            "score": 0.89,
        },
        {
            "track_id": "trk_cyc_05",
            "label": "cyclist",
            "center_xyz": [round(15.5 + t * 2.2, 3), -4.6, -0.82],
            "size_lwh": [1.85, 0.85, 1.65],
            "yaw_deg": 4.0,
            "score": 0.86,
        },
    ]

    obj_pts_list = []
    obj_i_list = []
    for cub in cuboids:
        cx, cy, cz = cub["center_xyz"]
        l, w, h = cub["size_lwh"]
        yaw = math.radians(cub["yaw_deg"])
        n_obj = 650 if cub["label"] in {"car", "truck"} else 240
        lx = rng.uniform(-l / 2, l / 2, n_obj)
        ly = rng.uniform(-w / 2, w / 2, n_obj)
        lz = rng.uniform(-h / 2, h / 2, n_obj)
        c, s = math.cos(yaw), math.sin(yaw)
        wx = cx + lx * c - ly * s
        wy = cy + lx * s + ly * c
        wz = cz + lz
        obj_pts_list.append(np.column_stack([wx, wy, wz]).astype(np.float32))
        obj_i_list.append(np.full(n_obj, 0.92, dtype=np.float32))

    xyz = np.vstack(
        [
            np.column_stack([gx, gy, gz]).astype(np.float32),
            np.column_stack([wall_x, wall_y, wall_z]).astype(np.float32),
            *obj_pts_list,
        ]
    )
    intensity = np.concatenate([gi, wall_i, *obj_i_list])

    # Standard calibrated front RGB camera (LiDAR x=forward, y=left, z=up -> Cam x=right, y=down, z=forward)
    K = [[720.0, 0.0, 640.0], [0.0, 720.0, 360.0], [0.0, 0.0, 1.0]]
    T_cam_lidar = [
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, -0.35],
        [1.0, 0.0, 0.0, -0.8],
        [0.0, 0.0, 0.0, 1.0],
    ]
    frustum = compute_camera_frustum_world(
        intrinsics_3x3=K, extrinsics_4x4=T_cam_lidar, image_width=1280, image_height=720, depth_m=14.0
    )

    return {
        "frame_index": frame_idx,
        "timestamp_ns": int(1_700_000_000_000_000_000 + frame_idx * 100_000_000),
        "xyz": xyz,
        "intensity": intensity,
        "cuboids": cuboids,
        "camera": {
            "camera_id": "cam_front",
            "width": 1280,
            "height": 720,
            "intrinsics_3x3": K,
            "extrinsics_4x4": T_cam_lidar,
            "frustum_world": frustum,
        },
        "logs": [
            f"[t={t:.1f}s] LiDAR 64-beam sweep: {xyz.shape[0]:,} pts · {len(cuboids)} 3D tracks locked",
            f"[t={t:.1f}s] Ego pose: x={t * 6.5:.1f}m, v=6.5 m/s, yaw=0.0° · cam_front skew=±1.4ms",
        ],
    }
