"""Multi-Camera Synchronized Episodes for Robotics & Autonomous Vehicles (F011 · Apache-2.0).

Features:
  - Project-isolated multi-camera episode registry with camera intrinsics/extrinsics calibration metadata
  - Deterministic O(N log M) timestamp alignment across N camera streams within configurable ±tolerance_ms
  - Detailed synchronization telemetry (complete vs partial sync groups, mean/p95/max temporal skew)
  - Episode-level group-aware train/val/test splitting (zero cross-camera or cross-timestep leakage)
  - One-click staging of aligned multi-camera episode frames directly into VisionVCS
"""

from __future__ import annotations

import bisect
import json
import os
import random
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from visionops.storage.vcs import VisionVCSRepo

_SLUG_RE = re.compile(r"[^a-z0-9_-]+")


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _slugify(name: str) -> str:
    s = _SLUG_RE.sub("-", name.strip().lower()).strip("-")
    return (s or f"ep-{uuid.uuid4().hex[:8]}")[:64]


def align_camera_streams(
    cameras: list[dict[str, Any]],
    *,
    reference_camera: str | None = None,
    sync_tolerance_ms: float = 25.0,
) -> dict[str, Any]:
    """Temporally align N camera frame streams to a reference camera within ±sync_tolerance_ms."""
    if not cameras:
        raise ValueError("At least one camera stream is required to build a synchronized episode")

    normalized_cams: dict[str, dict[str, Any]] = {}
    for cam in cameras:
        cid = str(cam.get("camera_id") or "").strip()
        if not cid:
            raise ValueError("Each camera stream requires a non-empty camera_id")
        raw_frames = cam.get("frames") or []
        sorted_frames = sorted(
            [
                {
                    "timestamp_ms": float(f["timestamp_ms"]),
                    "root_alias": str(f.get("root_alias") or "output"),
                    "relative_path": str(f["relative_path"]),
                    "frame_index": int(f.get("frame_index", idx)),
                    "extra": dict(f.get("extra") or {}),
                }
                for idx, f in enumerate(raw_frames)
            ],
            key=lambda x: x["timestamp_ms"],
        )
        normalized_cams[cid] = {
            "camera_id": cid,
            "role": str(cam.get("role") or "rgb"),
            "fps": float(cam["fps"]) if cam.get("fps") is not None else None,
            "intrinsics": dict(cam.get("intrinsics") or {}),
            "extrinsics": dict(cam.get("extrinsics") or {}),
            "frames": sorted_frames,
            "timestamps": [f["timestamp_ms"] for f in sorted_frames],
        }

    ref_id = reference_camera if (reference_camera and reference_camera in normalized_cams) else next(iter(normalized_cams))
    ref_cam = normalized_cams[ref_id]
    cam_ids = sorted(normalized_cams.keys())

    sync_groups: list[dict[str, Any]] = []
    all_skews: list[float] = []
    per_cam_matched: dict[str, int] = {cid: 0 for cid in cam_ids}
    complete_count = 0
    partial_count = 0

    for sync_idx, rf in enumerate(ref_cam["frames"]):
        ref_ts = rf["timestamp_ms"]
        views: dict[str, dict[str, Any]] = {
            ref_id: {
                "root_alias": rf["root_alias"],
                "relative_path": rf["relative_path"],
                "frame_index": rf["frame_index"],
                "timestamp_ms": ref_ts,
                "skew_ms": 0.0,
            }
        }
        per_cam_matched[ref_id] += 1
        group_max_skew = 0.0

        for cid in cam_ids:
            if cid == ref_id:
                continue
            ts_list = normalized_cams[cid]["timestamps"]
            frames_list = normalized_cams[cid]["frames"]
            if not ts_list:
                continue
            pos = bisect.bisect_left(ts_list, ref_ts)
            best_idx: int | None = None
            best_diff = float("inf")
            for cand in (pos - 1, pos):
                if 0 <= cand < len(ts_list):
                    diff = abs(ts_list[cand] - ref_ts)
                    if diff < best_diff:
                        best_diff = diff
                        best_idx = cand
            if best_idx is not None and best_diff <= sync_tolerance_ms:
                mf = frames_list[best_idx]
                skew = round(mf["timestamp_ms"] - ref_ts, 4)
                abs_skew = abs(skew)
                views[cid] = {
                    "root_alias": mf["root_alias"],
                    "relative_path": mf["relative_path"],
                    "frame_index": mf["frame_index"],
                    "timestamp_ms": mf["timestamp_ms"],
                    "skew_ms": skew,
                }
                per_cam_matched[cid] += 1
                all_skews.append(abs_skew)
                if abs_skew > group_max_skew:
                    group_max_skew = abs_skew

        is_complete = len(views) == len(cam_ids)
        if is_complete:
            complete_count += 1
        else:
            partial_count += 1
        sync_groups.append(
            {
                "sync_index": sync_idx,
                "ref_timestamp_ms": ref_ts,
                "complete": is_complete,
                "matched_cameras": len(views),
                "total_cameras": len(cam_ids),
                "max_skew_ms": round(group_max_skew, 4),
                "views": views,
            }
        )

    sorted_skews = sorted(all_skews)
    mean_skew = round(sum(sorted_skews) / len(sorted_skews), 4) if sorted_skews else 0.0
    p95_skew = (
        round(sorted_skews[min(len(sorted_skews) - 1, int(0.95 * len(sorted_skews)))], 4)
        if sorted_skews
        else 0.0
    )
    max_skew = round(sorted_skews[-1], 4) if sorted_skews else 0.0
    total_ref = len(ref_cam["frames"])

    return {
        "reference_camera": ref_id,
        "sync_tolerance_ms": sync_tolerance_ms,
        "camera_ids": cam_ids,
        "cameras": [
            {
                "camera_id": normalized_cams[cid]["camera_id"],
                "role": normalized_cams[cid]["role"],
                "fps": normalized_cams[cid]["fps"],
                "frame_count": len(normalized_cams[cid]["frames"]),
                "matched_count": per_cam_matched[cid],
                "coverage_pct": round((per_cam_matched[cid] / total_ref) * 100.0, 2) if total_ref else 0.0,
                "intrinsics": normalized_cams[cid]["intrinsics"],
                "extrinsics": normalized_cams[cid]["extrinsics"],
            }
            for cid in cam_ids
        ],
        "telemetry": {
            "total_ref_frames": total_ref,
            "complete_sync_frames": complete_count,
            "partial_sync_frames": partial_count,
            "complete_rate_pct": round((complete_count / total_ref) * 100.0, 2) if total_ref else 0.0,
            "mean_skew_ms": mean_skew,
            "p95_skew_ms": p95_skew,
            "max_skew_ms": max_skew,
        },
        "sync_groups": sync_groups,
    }


class EpisodeStore:
    """Project-isolated multi-camera synchronized episode store (F011)."""

    def __init__(self, episodes_dir: Path) -> None:
        self.root = episodes_dir.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.tmp_dir = self.root / ".tmp"
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

    def _atomic_write_json(self, target: Path, payload: Any) -> None:
        tmp = self.tmp_dir / f"{target.name}.{uuid.uuid4().hex[:8]}.tmp"
        data = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8")
        try:
            with tmp.open("wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, target)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

    def create_episode(
        self,
        *,
        name: str,
        cameras: list[dict[str, Any]],
        reference_camera: str | None = None,
        sync_tolerance_ms: float = 25.0,
        description: str = "",
        metadata: dict[str, Any] | None = None,
        episode_id: str | None = None,
    ) -> dict[str, Any]:
        ep_id = _slugify(episode_id) if episode_id else f"{_slugify(name)}-{uuid.uuid4().hex[:6]}"
        aligned = align_camera_streams(
            cameras,
            reference_camera=reference_camera,
            sync_tolerance_ms=sync_tolerance_ms,
        )
        record = {
            "episode_id": ep_id,
            "name": name.strip() or ep_id,
            "description": description.strip(),
            "metadata": dict(metadata or {}),
            "created_at": _utcnow_iso(),
            **aligned,
        }
        self._atomic_write_json(self.root / f"{ep_id}.json", record)
        return record

    def get_episode(self, episode_id: str) -> dict[str, Any] | None:
        p = self.root / f"{_slugify(episode_id)}.json"
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def list_episodes(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for p in sorted(self.root.glob("*.json")):
            try:
                rec = json.loads(p.read_text(encoding="utf-8"))
                out.append(
                    {
                        "episode_id": rec["episode_id"],
                        "name": rec["name"],
                        "description": rec.get("description", ""),
                        "reference_camera": rec.get("reference_camera"),
                        "sync_tolerance_ms": rec.get("sync_tolerance_ms"),
                        "camera_ids": rec.get("camera_ids", []),
                        "telemetry": rec.get("telemetry", {}),
                        "metadata": rec.get("metadata", {}),
                        "created_at": rec.get("created_at"),
                    }
                )
            except Exception:
                continue
        out.sort(key=lambda r: str(r.get("created_at", "")), reverse=True)
        return out

    def delete_episode(self, episode_id: str) -> bool:
        p = self.root / f"{_slugify(episode_id)}.json"
        if not p.exists():
            return False
        p.unlink()
        return True

    def split_episodes(
        self,
        *,
        episode_ids: list[str] | None = None,
        train_ratio: float = 0.70,
        val_ratio: float = 0.20,
        test_ratio: float = 0.10,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Group-aware episode split: guarantees entire multi-camera episodes stay in 1 split (zero leakage)."""
        total_ratio = train_ratio + val_ratio + test_ratio
        if total_ratio <= 0:
            raise ValueError("Split ratios must sum to a positive value")
        tr = train_ratio / total_ratio
        vr = val_ratio / total_ratio

        all_eps = self.list_episodes()
        ids = [e["episode_id"] for e in all_eps] if not episode_ids else list(dict.fromkeys(episode_ids))
        missing = [eid for eid in ids if self.get_episode(eid) is None]
        if missing:
            raise ValueError(f"Unknown episode_id(s): {missing}")

        shuffled = list(ids)
        rng = random.Random(seed)
        rng.shuffle(shuffled)

        n = len(shuffled)
        n_train = max(1, round(n * tr)) if n > 0 and tr > 0 else 0
        n_val = round(n * vr) if n > n_train and vr > 0 else 0
        if n_train + n_val > n:
            n_val = max(0, n - n_train)

        assignments: dict[str, str] = {}
        splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
        for idx, eid in enumerate(shuffled):
            if idx < n_train:
                sp = "train"
            elif idx < n_train + n_val:
                sp = "val"
            else:
                sp = "test"
            assignments[eid] = sp
            splits[sp].append(eid)

        return {
            "seed": seed,
            "episode_count": n,
            "leakage_guaranteed_zero": True,
            "splits": splits,
            "assignments": assignments,
        }

    def stage_episode_to_vcs(
        self,
        episode_id: str,
        *,
        vcs_repo: VisionVCSRepo,
        root_resolver: Any | None = None,
        split: str | None = None,
        only_complete_sync: bool = True,
    ) -> dict[str, Any]:
        """Stage aligned multi-camera episode frames directly into VisionVCS with full temporal metadata."""
        ep = self.get_episode(episode_id)
        if ep is None:
            raise ValueError(f"Unknown episode_id: {episode_id!r}")

        items: list[dict[str, Any]] = []
        for grp in ep.get("sync_groups") or []:
            if only_complete_sync and not grp.get("complete"):
                continue
            sync_idx = grp["sync_index"]
            ref_ts = grp["ref_timestamp_ms"]
            for cam_id, view in (grp.get("views") or {}).items():
                rel = str(view["relative_path"])
                root_alias = str(view.get("root_alias") or "output")
                sid = f"episodes/{ep['episode_id']}/{cam_id}/sync_{sync_idx:06d}_{Path(rel).name}"
                sample_payload: dict[str, Any] = {
                    "sample_id": sid,
                    "root_alias": root_alias,
                    "relative_path": rel,
                    "split": split,
                    "metadata": {
                        "episode_id": ep["episode_id"],
                        "episode_name": ep["name"],
                        "camera_id": cam_id,
                        "sync_index": sync_idx,
                        "ref_timestamp_ms": ref_ts,
                        "timestamp_ms": view["timestamp_ms"],
                        "skew_ms": view["skew_ms"],
                        "complete_sync_group": bool(grp.get("complete")),
                    },
                }
                if root_resolver is not None:
                    try:
                        resolved = root_resolver.resolve(root_alias, rel, require_writable=False)
                        if resolved.exists() and resolved.is_file():
                            sample_payload["source_path"] = str(resolved)
                    except Exception:
                        pass
                items.append(sample_payload)

        if not items:
            return {"episode_id": episode_id, "staged_count": 0, "only_complete_sync": only_complete_sync}

        res = vcs_repo.stage_samples(items)
        return {"episode_id": episode_id, "only_complete_sync": only_complete_sync, **res}
