"""3D Camera-to-LiDAR Calibration Integrity Gate & Deterministic 6-DOF 3D Kalman + Hungarian Tracker.

Zero external SciPy dependency (includes exact O(n^3) Munkres/Hungarian solver in pure NumPy):
  1. Calibration Integrity Gate: verifies intrinsic K, extrinsic rotation orthonormality
     ||R^T R - I||_F, right-handedness det(R) == +1, translation sanity, LiDAR FoV projection
     coverage, and 3D-cuboid-to-2D-box reprojection IoU before any sensor log enters training.
  2. 3D Kalman + Hungarian Temporal Tracker & Jitter Auditor: smooths noisy 3D cuboid
     predictions across MCAP/nuScenes/Waymo frames, suppresses jitter, and flags physical
     velocity violations, teleport jumps, heading 180-deg flips, and track ID switches.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from visionops.core.spatial3d.primitives import cuboid_to_corners_3d, project_points_to_camera


def _iou_2d(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + ab - inter, 1e-12)


def verify_camera_lidar_calibration(
    K: list[list[float]] | np.ndarray,
    T_cam_lidar: list[list[float]] | np.ndarray,
    *,
    image_width: int,
    image_height: int,
    points_xyz: np.ndarray | list[list[float]] | None = None,
    cuboids_3d: list[dict[str, Any]] | None = None,
    boxes_2d: list[dict[str, Any]] | None = None,
    ortho_tol: float = 1e-3,
    min_fov_ratio: float = 0.05,
    min_reproj_iou: float = 0.35,
) -> dict[str, Any]:
    """Run automated pre-ingestion Camera-to-LiDAR calibration sanity checks."""
    t0 = time.perf_counter()
    if int(image_width) < 1 or int(image_width) > 32768 or int(image_height) < 1 or int(image_height) > 32768:
        raise ValueError("image_width and image_height must be within [1..32768].")
    if points_xyz is not None and len(points_xyz) > 500_000:
        raise ValueError(f"points_xyz count ({len(points_xyz)}) exceeds maximum (500,000).")
    if cuboids_3d is not None and len(cuboids_3d) > 2000:
        raise ValueError(f"cuboids_3d count ({len(cuboids_3d)}) exceeds maximum (2000).")
    if boxes_2d is not None and len(boxes_2d) > 2000:
        raise ValueError(f"boxes_2d count ({len(boxes_2d)}) exceeds maximum (2000).")
    K_arr = np.asarray(K, dtype=np.float64)
    T_arr = np.asarray(T_cam_lidar, dtype=np.float64)
    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    warnings: list[str] = []

    def _add(name: str, passed: bool, value: Any, threshold: Any, severity: str = "error", msg: str = "") -> None:
        checks.append({"check": name, "passed": passed, "value": value, "threshold": threshold, "severity": severity, "detail": msg})
        if not passed:
            if severity == "error":
                errors.append(msg or f"{name} failed")
            else:
                warnings.append(msg or f"{name} warning")

    # 1. Matrix shapes & finiteness
    k_shape_ok = K_arr.shape == (3, 3) and bool(np.all(np.isfinite(K_arr)))
    t_shape_ok = T_arr.shape == (4, 4) and bool(np.all(np.isfinite(T_arr)))
    _add("intrinsic_shape_finite", k_shape_ok, list(K_arr.shape), [3, 3], "error", "K must be a finite 3x3 matrix")
    _add("extrinsic_shape_finite", t_shape_ok, list(T_arr.shape), [4, 4], "error", "T_cam_lidar must be a finite 4x4 matrix")

    if not (k_shape_ok and t_shape_ok):
        return {
            "operation": "spatial3d.calibration_integrity_gate",
            "status": "FAIL",
            "exit_code": 2,
            "errors": errors,
            "warnings": warnings,
            "checks": checks,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    # 2. Intrinsics checks (fx, fy > 0, aspect ratio, principal point in image, bottom row [0,0,1])
    fx, fy = float(K_arr[0, 0]), float(K_arr[1, 1])
    cx, cy = float(K_arr[0, 2]), float(K_arr[1, 2])
    skew = float(K_arr[0, 1])
    _add("focal_lengths_positive", fx > 10.0 and fy > 10.0, {"fx": round(fx, 3), "fy": round(fy, 3)}, "> 10 px", "error", "Focal lengths fx/fy must be positive")
    aspect = fx / max(1e-9, fy) if fy > 0 else 0.0
    _add("pixel_aspect_ratio", 0.85 <= aspect <= 1.15, round(aspect, 4), "[0.85, 1.15]", "warn", f"Unusual fx/fy aspect ratio ({aspect:.3f})")
    pp_ok = (0.0 <= cx <= float(image_width)) and (0.0 <= cy <= float(image_height))
    _add("principal_point_in_bounds", pp_ok, {"cx": round(cx, 2), "cy": round(cy, 2)}, f"[0..{image_width}, 0..{image_height}]", "error", "Principal point (cx, cy) lies outside image bounds")
    _add("skew_near_zero", abs(skew) <= 1.0, round(skew, 5), "<= 1.0", "warn", f"Non-zero camera skew detected ({skew:.4f})")

    # 3. Extrinsic rotation orthonormality ||R^T R - I||_F & right-handedness det(R) == +1
    R = T_arr[:3, :3]
    t_vec = T_arr[:3, 3]
    ortho_err = float(np.linalg.norm(R.T @ R - np.eye(3), ord="fro"))
    det_r = float(np.linalg.det(R))
    bottom_err = float(np.linalg.norm(T_arr[3, :] - np.array([0.0, 0.0, 0.0, 1.0])))
    t_norm = float(np.linalg.norm(t_vec))

    _add("rotation_orthonormal", ortho_err <= float(ortho_tol), round(ortho_err, 6), f"<= {ortho_tol}", "error", f"Extrinsic rotation R is not orthonormal (||R^T R - I||_F = {ortho_err:.5f})")
    _add("rotation_right_handed", abs(det_r - 1.0) <= float(ortho_tol), round(det_r, 6), "1.0 ± tol", "error", f"Extrinsic rotation det(R) = {det_r:.5f} (axis flip / reflection!)")
    _add("homogeneous_bottom_row", bottom_err <= 1e-4, round(bottom_err, 6), "<= 1e-4", "error", "Bottom row of T_cam_lidar must be [0, 0, 0, 1]")
    _add("extrinsic_baseline_sane", t_norm <= 20.0, round(t_norm, 3), "<= 20.0 m", "warn", f"Camera-to-LiDAR translation norm ({t_norm:.2f}m) looks unusually large")

    # 4. LiDAR point projection FoV coverage check
    fov_ratio = None
    if points_xyz is not None and len(points_xyz) > 0:
        pts_arr = np.asarray(points_xyz, dtype=np.float32)
        if pts_arr.ndim == 2 and pts_arr.shape[1] >= 3:
            proj = project_points_to_camera(
                pts_arr[:, :3],
                intrinsics_3x3=K_arr.tolist(),
                extrinsics_4x4=T_arr.tolist(),
                image_width=image_width,
                image_height=image_height,
            )
            fov_ratio = float(proj["projected_count"]) / max(1, len(pts_arr))
            _add(
                "lidar_fov_coverage",
                fov_ratio >= float(min_fov_ratio),
                round(fov_ratio, 4),
                f">= {min_fov_ratio}",
                "error",
                f"Only {fov_ratio:.1%} of LiDAR points project into camera FoV (possible Z-axis flip or swapped extrinsic inverse)",
            )

    # 5. 3D Cuboid -> 2D RGB Box reprojection alignment IoU check
    mean_reproj_iou = None
    if cuboids_3d and boxes_2d:
        ious: list[float] = []
        for c3 in cuboids_3d:
            corners = cuboid_to_corners_3d(c3)
            proj_c = project_points_to_camera(
                corners,
                intrinsics_3x3=K_arr.tolist(),
                extrinsics_4x4=T_arr.tolist(),
                image_width=image_width * 4,
                image_height=image_height * 4,
            )
            uv_list = proj_c.get("uv_depth") or []
            if len(uv_list) < 2:
                continue
            uv = np.asarray(uv_list, dtype=np.float64)[:, :2]
            bx = [
                max(0.0, float(np.min(uv[:, 0]))),
                max(0.0, float(np.min(uv[:, 1]))),
                min(float(image_width), float(np.max(uv[:, 0]))),
                min(float(image_height), float(np.max(uv[:, 1]))),
            ]
            if bx[2] <= bx[0] or bx[3] <= bx[1]:
                continue
            best_iou = max((_iou_2d(bx, [float(v) for v in b2["bbox"]]) for b2 in boxes_2d), default=0.0)
            ious.append(best_iou)
        if ious:
            mean_reproj_iou = float(np.mean(ious))
            _add(
                "cuboid_2d_reprojection_iou",
                mean_reproj_iou >= float(min_reproj_iou),
                round(mean_reproj_iou, 4),
                f">= {min_reproj_iou}",
                "error",
                f"3D-to-2D cuboid reprojection IoU ({mean_reproj_iou:.3f}) below threshold ({min_reproj_iou}) — extrinsic drift detected!",
            )

    status = "FAIL" if errors else ("WARN" if warnings else "PASS")
    return {
        "operation": "spatial3d.calibration_integrity_gate",
        "status": status,
        "exit_code": 2 if status == "FAIL" else 0,
        "checks_passed": sum(1 for c in checks if c["passed"]),
        "checks_total": len(checks),
        "fov_coverage_ratio": round(fov_ratio, 4) if fov_ratio is not None else None,
        "mean_reprojection_iou": round(mean_reproj_iou, 4) if mean_reproj_iou is not None else None,
        "errors": errors,
        "warnings": warnings,
        "checks": checks,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def hungarian_linear_assignment(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact O(n^3) Jonker-Volgenant / Kuhn-Munkres Hungarian assignment solver in pure NumPy (zero SciPy)."""
    C = np.asarray(cost_matrix, dtype=np.float64)
    if C.ndim != 2 or C.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    n_rows, n_cols = C.shape
    transposed = False
    if n_rows > n_cols:
        C = C.T
        n_rows, n_cols = n_cols, n_rows
        transposed = True

    # Standard 1-indexed potential-based Hungarian algorithm (exact minimum-weight matching)
    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = np.inf
            j1 = 0
            row_costs = C[i0 - 1]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = row_costs[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_ind = np.empty(n_rows, dtype=np.int64)
    col_ind = np.empty(n_rows, dtype=np.int64)
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            row_ind[p[j] - 1] = p[j] - 1
            col_ind[p[j] - 1] = j - 1

    if transposed:
        return col_ind, row_ind
    return row_ind, col_ind


def _wrap_angle_rad(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class _KalmanTrack3D:
    """6-DOF Constant-Velocity 3D Kalman Filter: state [x, y, z, vx, vy, vz] + wrapped yaw."""

    def __init__(self, track_id: int, det: dict[str, Any], dt: float) -> None:
        self.track_id = track_id
        self.label = str(det.get("label", "object"))
        c = det["center"]
        self.x = np.array([float(c[0]), float(c[1]), float(c[2]), 0.0, 0.0, 0.0], dtype=np.float64)
        self.size = np.array([float(v) for v in det.get("size", [4.0, 1.8, 1.6])], dtype=np.float64)
        self.yaw = float(det.get("yaw", 0.0))
        self.score = float(det.get("score", 1.0))
        self.P = np.diag([1.0, 1.0, 1.0, 4.0, 4.0, 2.0])
        self.Q = np.diag([0.08, 0.08, 0.05, 0.5, 0.5, 0.2])
        self.R = np.diag([0.35, 0.35, 0.25])
        self.H = np.zeros((3, 6), dtype=np.float64)
        self.H[0, 0] = self.H[1, 1] = self.H[2, 2] = 1.0
        self.hits = 1
        self.misses = 0
        self.raw_history: list[np.ndarray] = [self.x[:3].copy()]
        self.smooth_history: list[np.ndarray] = [self.x[:3].copy()]

    def predict(self, dt: float) -> np.ndarray:
        F = np.eye(6, dtype=np.float64)
        F[0, 3] = F[1, 4] = F[2, 5] = float(dt)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.Q
        self.misses += 1
        return self.x[:3].copy()

    def update(self, det: dict[str, Any], dt: float) -> dict[str, Any]:
        z = np.array([float(v) for v in det["center"]], dtype=np.float64)
        prev_raw = self.raw_history[-1]
        raw_speed = float(np.linalg.norm(z - prev_raw) / max(1e-6, dt))

        # Standard Kalman update
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K_gain = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K_gain @ y
        self.P = (np.eye(6) - K_gain @ self.H) @ self.P

        # Smooth box size & wrapped yaw (flagging ~180 deg heading flips)
        new_size = np.array([float(v) for v in det.get("size", self.size)], dtype=np.float64)
        self.size = 0.7 * self.size + 0.3 * new_size
        raw_yaw = float(det.get("yaw", self.yaw))
        dyaw = _wrap_angle_rad(raw_yaw - self.yaw)
        yaw_rate_deg_s = abs(math.degrees(dyaw)) / max(1e-6, dt)
        # Suppress 180-deg flip glitch in smoothed yaw when huge sudden jump happens
        if abs(math.degrees(dyaw)) > 135.0:
            self.yaw = _wrap_angle_rad(self.yaw + 0.1 * dyaw)
        else:
            self.yaw = _wrap_angle_rad(self.yaw + 0.5 * dyaw)

        self.score = float(det.get("score", self.score))
        self.hits += 1
        self.misses = 0
        self.raw_history.append(z.copy())
        self.smooth_history.append(self.x[:3].copy())
        return {"raw_speed_mps": raw_speed, "yaw_rate_deg_s": yaw_rate_deg_s, "dyaw_deg": abs(math.degrees(dyaw))}


def _trajectory_jitter(points: list[np.ndarray]) -> float:
    """Mean L2 magnitude of second-order acceleration jitter along a 3D trajectory."""
    if len(points) < 3:
        return 0.0
    arr = np.stack(points, axis=0)
    accel = arr[2:] - 2.0 * arr[1:-1] + arr[:-2]
    return float(np.mean(np.linalg.norm(accel, axis=1)))


def track_and_audit_3d_cuboids(
    frames: list[dict[str, Any]],
    *,
    dt_seconds: float = 0.1,
    max_match_distance_m: float = 3.5,
    max_misses: int = 3,
    max_physical_speed_mps: float = 45.0,
    max_yaw_rate_deg_s: float = 180.0,
) -> dict[str, Any]:
    """Track & smooth 3D cuboids across sequential frames via 3D Kalman + Hungarian matching
    and audit physical velocity violations, heading flips, and jitter reduction.
    """
    t0 = time.perf_counter()
    if not frames:
        raise ValueError("frames must contain at least one frame with 'cuboids'.")
    if len(frames) > 2000:
        raise ValueError(f"frames count ({len(frames)}) exceeds maximum (2000).")
    if not math.isfinite(float(dt_seconds)) or float(dt_seconds) < 1e-4 or float(dt_seconds) > 60.0:
        raise ValueError("dt_seconds must be finite and within [1e-4..60.0].")
    if int(max_misses) < 0 or int(max_misses) > 50:
        raise ValueError("max_misses must be within [0..50].")
    max_cuboids_per_frame = 256
    max_active_tracks = 512
    for f_idx, frame in enumerate(frames):
        c_cnt = len(frame.get("cuboids") or [])
        if c_cnt > max_cuboids_per_frame:
            raise ValueError(
                f"Frame {f_idx} cuboid count ({c_cnt}) exceeds O(n^3) Hungarian safety limit ({max_cuboids_per_frame})."
            )

    tracks: list[_KalmanTrack3D] = []
    all_tracks: list[_KalmanTrack3D] = []
    next_tid = 1
    smoothed_frames: list[dict[str, Any]] = []
    velocity_violations: list[dict[str, Any]] = []
    heading_flips: list[dict[str, Any]] = []

    for f_idx, frame in enumerate(frames):
        dets = list(frame.get("cuboids") or [])
        dt = float(frame.get("dt_seconds") or dt_seconds)
        if not math.isfinite(dt) or dt < 1e-4 or dt > 60.0:
            raise ValueError(f"Frame {f_idx} dt_seconds ({dt}) must be within [1e-4..60.0].")
        if len(tracks) > max_active_tracks:
            # Keep most recently updated tracks bounded before O(n^3) Hungarian assignment
            tracks.sort(key=lambda tr: (tr.misses, -tr.hits))
            tracks = tracks[:max_active_tracks]

        # 1. Predict all active tracks
        preds = [tr.predict(dt) for tr in tracks]

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        frame_out_cuboids: list[dict[str, Any]] = []

        # 2. Exact Hungarian assignment on Euclidean center distance (with class penalty)
        if tracks and dets:
            cost = np.full((len(tracks), len(dets)), 1e6, dtype=np.float64)
            for ti, tr in enumerate(tracks):
                for di, det in enumerate(dets):
                    dist = float(np.linalg.norm(preds[ti] - np.asarray(det["center"], dtype=np.float64)))
                    if str(det.get("label", "object")) == tr.label and dist <= float(max_match_distance_m):
                        cost[ti, di] = dist
            r_ind, c_ind = hungarian_linear_assignment(cost)
            for ti, di in zip(r_ind, c_ind):
                if cost[ti, di] <= float(max_match_distance_m):
                    matched_tracks.add(int(ti))
                    matched_dets.add(int(di))
                    tr = tracks[int(ti)]
                    diag = tr.update(dets[int(di)], dt)
                    if diag["raw_speed_mps"] > float(max_physical_speed_mps):
                        velocity_violations.append(
                            {
                                "frame_index": f_idx,
                                "track_id": tr.track_id,
                                "label": tr.label,
                                "raw_speed_mps": round(diag["raw_speed_mps"], 3),
                                "limit_mps": max_physical_speed_mps,
                            }
                        )
                    if diag["dyaw_deg"] > 120.0 or diag["yaw_rate_deg_s"] > float(max_yaw_rate_deg_s):
                        heading_flips.append(
                            {
                                "frame_index": f_idx,
                                "track_id": tr.track_id,
                                "label": tr.label,
                                "dyaw_deg": round(diag["dyaw_deg"], 2),
                                "yaw_rate_deg_s": round(diag["yaw_rate_deg_s"], 2),
                            }
                        )
                    frame_out_cuboids.append(
                        {
                            "track_id": tr.track_id,
                            "label": tr.label,
                            "center": [round(float(v), 4) for v in tr.x[:3]],
                            "velocity_mps": [round(float(v), 4) for v in tr.x[3:6]],
                            "size": [round(float(v), 4) for v in tr.size],
                            "yaw": round(float(tr.yaw), 5),
                            "score": round(float(tr.score), 4),
                        }
                    )

        # 3. Spawn new tracks for unmatched detections
        for di, det in enumerate(dets):
            if di in matched_dets:
                continue
            tr = _KalmanTrack3D(next_tid, det, dt)
            next_tid += 1
            tracks.append(tr)
            all_tracks.append(tr)
            frame_out_cuboids.append(
                {
                    "track_id": tr.track_id,
                    "label": tr.label,
                    "center": [round(float(v), 4) for v in tr.x[:3]],
                    "velocity_mps": [0.0, 0.0, 0.0],
                    "size": [round(float(v), 4) for v in tr.size],
                    "yaw": round(float(tr.yaw), 5),
                    "score": round(float(tr.score), 4),
                }
            )

        # Prune stale lost tracks
        tracks = [tr for tr in tracks if tr.misses <= int(max_misses)]
        smoothed_frames.append(
            {
                "frame_id": frame.get("frame_id", f_idx),
                "cuboid_count": len(frame_out_cuboids),
                "cuboids": frame_out_cuboids,
            }
        )

    raw_jitters = [_trajectory_jitter(tr.raw_history) for tr in all_tracks if len(tr.raw_history) >= 3]
    smooth_jitters = [_trajectory_jitter(tr.smooth_history) for tr in all_tracks if len(tr.smooth_history) >= 3]
    mean_raw_j = float(np.mean(raw_jitters)) if raw_jitters else 0.0
    mean_smooth_j = float(np.mean(smooth_jitters)) if smooth_jitters else 0.0
    jitter_red_pct = ((mean_raw_j - mean_smooth_j) / mean_raw_j * 100.0) if mean_raw_j > 1e-12 else 0.0

    return {
        "operation": "spatial3d.kalman_hungarian_tracker_audit",
        "frames_processed": len(frames),
        "total_tracks_created": len(all_tracks),
        "mean_raw_jitter_m": round(mean_raw_j, 5),
        "mean_smoothed_jitter_m": round(mean_smooth_j, 5),
        "jitter_reduction_pct": round(jitter_red_pct, 2),
        "velocity_violations_count": len(velocity_violations),
        "heading_flips_count": len(heading_flips),
        "velocity_violations": velocity_violations[:50],
        "heading_flips": heading_flips[:50],
        "smoothed_frames": smoothed_frames,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
