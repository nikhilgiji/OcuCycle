"""VisionOps Copilot: BYOM Planner, Structured Tool Registry (V1–V3) & Approval Gate (VO-032 / AG-001–AG-005)."""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

from visionops.core.video.naming import sanitize_filename_component


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    requires_approval: bool
    parameters_schema: dict[str, Any]
    category: str = "core"


SHARED_TOOL_REGISTRY: list[ToolDefinition] = [
    # --- Core V1 / V2 Tools ---
    ToolDefinition(
        name="list_sources",
        description="List available videos inside the active project's approved input root.",
        requires_approval=False,
        category="core",
        parameters_schema={"type": "object", "properties": {"relative_dir": {"type": "string"}}},
    ),
    ToolDefinition(
        name="extract_frames",
        description="Extract frames from one or more videos into the active project's output root.",
        requires_approval=True,
        category="core",
        parameters_schema={
            "type": "object",
            "required": ["source_paths", "output_relative_dir"],
            "properties": {
                "source_paths": {"type": "array", "items": {"type": "string"}},
                "output_relative_dir": {"type": "string"},
                "mode": {"type": "string", "enum": ["every_nth", "fps"]},
                "every_nth": {"type": "integer", "minimum": 1},
                "target_fps": {"type": "number", "minimum": 0.1},
            },
        },
    ),
    ToolDefinition(
        name="dataset_qc",
        description="Run corruption, SHA-256 duplicate, and blur/sharpness QC on images.",
        requires_approval=False,
        category="core",
        parameters_schema={
            "type": "object",
            "required": ["relative_paths"],
            "properties": {
                "relative_paths": {"type": "array", "items": {"type": "string"}},
                "blur_threshold": {"type": "number", "minimum": 0},
            },
        },
    ),
    ToolDefinition(
        name="dataset_split",
        description="Create deterministic source-grouped train/val/test manifest splits.",
        requires_approval=True,
        category="core",
        parameters_schema={
            "type": "object",
            "required": ["relative_paths", "output_relative_dir"],
            "properties": {
                "relative_paths": {"type": "array", "items": {"type": "string"}},
                "output_relative_dir": {"type": "string"},
                "train_ratio": {"type": "number"},
                "val_ratio": {"type": "number"},
                "test_ratio": {"type": "number"},
            },
        },
    ),
    # --- V3.0 Scale, Versioning, Similarity, Cloud & One-Shot Tools ---
    ToolDefinition(
        name="v3_list_projects",
        description="List all locally isolated VisionOps projects with video, image, job, and inference run counts.",
        requires_approval=False,
        category="v3_projects",
        parameters_schema={"type": "object", "properties": {}},
    ),
    ToolDefinition(
        name="v3_create_project",
        description="Create a new isolated local project workspace with dedicated input/, output/, and artifacts/ roots.",
        requires_approval=True,
        category="v3_projects",
        parameters_schema={
            "type": "object",
            "required": ["name"],
            "properties": {
                "name": {"type": "string"},
                "description": {"type": "string"},
                "slug": {"type": "string"},
            },
        },
    ),
    ToolDefinition(
        name="v3_scan_catalog",
        description="Run constant-memory streaming directory indexing into the SQLite WAL million-scale catalog.",
        requires_approval=True,
        category="v3_scale",
        parameters_schema={
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "root_alias": {"type": "string", "default": "output"},
                "media_type": {"type": "string", "enum": ["image", "video", "all"], "default": "all"},
                "relative_dir": {"type": "string", "default": ""},
                "background": {"type": "boolean", "default": False},
            },
        },
    ),
    ToolDefinition(
        name="v3_query_catalog_assets",
        description="Query indexed images/videos (local or virtual s3: cloud mounts) with O(log N) keyset pagination.",
        requires_approval=False,
        category="v3_scale",
        parameters_schema={
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "root_alias": {"type": "string", "default": "output"},
                "media_type": {"type": "string", "enum": ["image", "video", "all"], "default": "image"},
                "parent_dir": {"type": "string", "default": ""},
                "q": {"type": "string", "default": ""},
                "limit": {"type": "integer", "minimum": 1, "maximum": 500, "default": 50},
                "cursor": {"type": "string"},
            },
        },
    ),
    ToolDefinition(
        name="v3_list_cloud_mounts",
        description="List zero-copy virtual S3/MinIO/R2/local-bucket cloud catalog mounts attached to a project.",
        requires_approval=False,
        category="v3_scale",
        parameters_schema={
            "type": "object",
            "properties": {"project_id": {"type": "string"}},
        },
    ),
    ToolDefinition(
        name="v3_create_dataset_snapshot",
        description="Create a versioned dataset and reproducible train/val/test snapshot from catalog folders.",
        requires_approval=True,
        category="v3_versioning",
        parameters_schema={
            "type": "object",
            "required": ["dataset_name"],
            "properties": {
                "project_id": {"type": "string"},
                "dataset_name": {"type": "string"},
                "tag": {"type": "string", "default": "v1.0"},
                "root_alias": {"type": "string", "default": "output"},
                "parent_dir": {"type": "string", "default": ""},
            },
        },
    ),
    ToolDefinition(
        name="v3_find_duplicates",
        description="Compute or reuse embeddings and cluster exact SHA-256 and cosine near-duplicate images.",
        requires_approval=False,
        category="v3_intelligence",
        parameters_schema={
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "embedder_id": {"type": "string", "default": "visionops-spatial-v1"},
                "near_threshold": {"type": "number", "minimum": 0.5, "maximum": 1.0, "default": 0.96},
                "auto_index": {"type": "boolean", "default": True},
            },
        },
    ),
    ToolDefinition(
        name="v3_audit_cross_split_leakage",
        description="Audit a versioned dataset snapshot for exact and near-duplicate data leakage across train/val/test.",
        requires_approval=False,
        category="v3_intelligence",
        parameters_schema={
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "snapshot_id": {"type": "string"},
                "embedder_id": {"type": "string", "default": "visionops-spatial-v1"},
                "near_threshold": {"type": "number", "minimum": 0.5, "maximum": 1.0, "default": 0.96},
            },
        },
    ),
    ToolDefinition(
        name="v3_run_oneshot_autolabel",
        description="Run 3-stage One-/Few-Shot Visual Exemplar Proposer + BYOM VLM Judge -> RF-DETR COCO export.",
        requires_approval=True,
        category="v3_intelligence",
        parameters_schema={
            "type": "object",
            "required": ["positive_exemplars"],
            "properties": {
                "project_id": {"type": "string"},
                "positive_exemplars": {"type": "array", "items": {"type": "object"}},
                "negative_exemplars": {"type": "array", "items": {"type": "object"}},
                "target_parent_dir": {"type": "string", "default": ""},
                "output_relative_dir": {"type": "string", "default": "oneshot_mcp_export"},
                "judge_provider": {"type": "string", "default": "local_visual_judge"},
            },
        },
    ),
]

TOOL_MAP: dict[str, ToolDefinition] = {t.name: t for t in SHARED_TOOL_REGISTRY}


def list_registered_tools() -> list[dict[str, Any]]:
    return [asdict(t) for t in SHARED_TOOL_REGISTRY]


class CopilotPlanner:
    """Deterministic + BYOM-ready planner enforcing explicit approval before execution."""

    def __init__(self) -> None:
        self._plans: dict[str, dict[str, Any]] = {}

    def create_plan(
        self,
        prompt: str,
        *,
        provider: str = "deterministic_local",
        model: str = "rule-planner-v1",
        available_sources: list[str] | None = None,
        project_id: str = "default",
    ) -> dict[str, Any]:
        text = prompt.lower()
        steps: list[dict[str, Any]] = []
        src_list = available_sources or ["sample_10s_30fps.mp4"]

        # Optional "from folder <name>" source folder extraction
        src_folder_match = re.search(r"from\s+(?:the\s+)?folder\s+([a-zA-Z0-9_\-/]+)", prompt, flags=re.IGNORECASE)
        src_folder = src_folder_match.group(1).strip() if src_folder_match else None

        # Extract custom output folder name or absolute path if mentioned
        folder_match = re.search(
            r"(?:folder\s+called|folder\s+named|save\s+(?:it\s+)?to(?:\s+a\s+new\s+folder\s+called|\s+folder)?)\s+([/a-zA-Z0-9_.\-\\: ]+?)(?:\s+with|\s+and|\s+at|$)",
            prompt,
            flags=re.IGNORECASE,
        )
        raw_target = folder_match.group(1).strip() if folder_match else ""
        is_abs = raw_target.startswith("/") or (len(raw_target) >= 3 and raw_target[1] == ":")
        out_abs = raw_target if is_abs else None
        out_folder = (
            sanitize_filename_component(raw_target.replace(" ", "_"), fallback="agent_run_01")
            if raw_target and not is_abs
            else "agent_run_01"
        )
        fps_match = re.search(r"(\d+(?:\.\d+)?)\s*fps", text)
        nth_match = re.search(r"every\s+(\d+)", text)
        split_match = re.search(r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", text)
        train_r, val_r, test_r = 0.7, 0.2, 0.1
        if split_match:
            a, b, c = float(split_match.group(1)), float(split_match.group(2)), float(split_match.group(3))
            if a + b + c > 1.5:
                a, b, c = a / 100.0, b / 100.0, c / 100.0
            train_r, val_r, test_r = round(a, 4), round(b, 4), round(c, 4)

        # --- V3 Natural Language Intents ---
        create_proj_match = re.search(
            r"(?:create|new)\s+(?:a\s+)?project\s+(?:called|named)?\s*['\"]?([a-zA-Z0-9_\- ]{2,60})['\"]?",
            prompt,
            flags=re.IGNORECASE,
        )
        if create_proj_match:
            proj_name = create_proj_match.group(1).strip()
            steps.append(
                {
                    "tool": "v3_create_project",
                    "requires_approval": True,
                    "arguments": {"name": proj_name, "description": "Created via VisionOps Copilot"},
                }
            )
        elif any(k in text for k in ("list project", "show project", "all project", "my projects")):
            steps.append({"tool": "v3_list_projects", "requires_approval": False, "arguments": {}})

        if any(k in text for k in ("cloud mount", "s3 mount", "minio mount", "virtual bucket", "list bucket")):
            steps.append(
                {
                    "tool": "v3_list_cloud_mounts",
                    "requires_approval": False,
                    "arguments": {"project_id": project_id},
                }
            )

        if any(k in text for k in ("scan catalog", "index catalog", "reindex catalog", "re-index catalog")):
            steps.append(
                {
                    "tool": "v3_scan_catalog",
                    "requires_approval": True,
                    "arguments": {
                        "project_id": project_id,
                        "root_alias": "input" if "input" in text else "output",
                        "media_type": "all",
                        "background": "background" in text or "1m" in text,
                    },
                }
            )

        if any(k in text for k in ("query catalog", "browse catalog", "search catalog")):
            steps.append(
                {
                    "tool": "v3_query_catalog_assets",
                    "requires_approval": False,
                    "arguments": {"project_id": project_id, "root_alias": "output", "media_type": "image", "limit": 50},
                }
            )

        if any(k in text for k in ("snapshot", "versioned dataset")):
            ds_match = re.search(r"snapshot\s+(?:(?:for|called|named)\s+)?([a-zA-Z0-9_\-]+)", prompt, flags=re.IGNORECASE)
            ds_name = ds_match.group(1).strip() if ds_match else f"{project_id}_dataset"
            steps.append(
                {
                    "tool": "v3_create_dataset_snapshot",
                    "requires_approval": True,
                    "arguments": {"project_id": project_id, "dataset_name": ds_name, "tag": "v1.0"},
                }
            )

        if any(k in text for k in ("leakage", "cross-split", "cross split", "overlap")):
            steps.append(
                {
                    "tool": "v3_audit_cross_split_leakage",
                    "requires_approval": False,
                    "arguments": {"project_id": project_id, "near_threshold": 0.96},
                }
            )

        if any(k in text for k in ("near-duplicate", "near duplicate", "find duplicate", "duplicate cluster", "embedding similarity")):
            steps.append(
                {
                    "tool": "v3_find_duplicates",
                    "requires_approval": False,
                    "arguments": {"project_id": project_id, "near_threshold": 0.96, "auto_index": True},
                }
            )

        # --- Core V1 / V2 Pipeline Intents (100% Backward Compatible) ---
        if any(k in text for k in ("extract", "frame", "video", "fps")):
            steps.append(
                {
                    "tool": "extract_frames",
                    "requires_approval": True,
                    "arguments": {
                        "source_paths": src_list,
                        "source_folder": src_folder,
                        "output_relative_dir": out_folder,
                        "output_absolute_dir": out_abs,
                        "mode": "fps" if fps_match or "fps" in text else "every_nth",
                        "every_nth": int(nth_match.group(1)) if nth_match else 10,
                        "target_fps": float(fps_match.group(1)) if fps_match else 2.0,
                    },
                }
            )
        if any(k in text for k in ("qc", "blur", "quality", "doctor")) or (
            "duplicate" in text and not any(s["tool"] == "v3_find_duplicates" for s in steps)
        ):
            steps.append(
                {
                    "tool": "dataset_qc",
                    "requires_approval": False,
                    "arguments": {"relative_paths": [], "blur_threshold": 15.0},
                }
            )
        if (any(k in text for k in ("split", "train/val", "train val")) or split_match) and not any(
            s["tool"] == "v3_audit_cross_split_leakage" for s in steps
        ):
            steps.append(
                {
                    "tool": "dataset_split",
                    "requires_approval": True,
                    "arguments": {
                        "relative_paths": [],
                        "output_relative_dir": f"{out_folder}_split",
                        "train_ratio": train_r,
                        "val_ratio": val_r,
                        "test_ratio": test_r,
                    },
                }
            )
        if not steps:
            steps.append({"tool": "list_sources", "requires_approval": False, "arguments": {"relative_dir": ""}})

        plan_id = f"plan_{uuid.uuid4().hex[:10]}"
        normalized = json.dumps(steps, sort_keys=True)
        plan_hash = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]
        requires_approval = any(s["requires_approval"] for s in steps)

        plan = {
            "id": plan_id,
            "plan_hash": plan_hash,
            "prompt": prompt,
            "provider": provider,
            "model": model,
            "project_id": project_id,
            "status": "pending_approval" if requires_approval else "ready",
            "requires_approval": requires_approval,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "steps": steps,
        }
        self._plans[plan_id] = plan
        return plan

    def approve_and_get(self, plan_id: str, *, approve: bool) -> dict[str, Any]:
        plan = self._plans.get(plan_id)
        if not plan:
            raise KeyError(f"Unknown plan_id: {plan_id!r}")
        if plan["requires_approval"] and not approve:
            raise PermissionError("Explicit approval (approve=True) is required before executing this plan")
        plan["status"] = "approved"
        return plan
