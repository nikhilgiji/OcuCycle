"""MCP-Native Tool Discovery & V3 Dispatch Bridge (VO-033 / MCP-001–MCP-004 + V3 Tools)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from visionops.config import Settings
from visionops.core.agent.copilot import TOOL_MAP, list_registered_tools
from visionops.core.autolabel.oneshot_pipeline import load_exemplar_crop, run_oneshot_vlm_pipeline
from visionops.core.similarity.engine import SimilarityEngine
from visionops.jobs.store import JobStore
from visionops.storage.catalog import DEFAULT_PROJECT_ID, AssetQueryFilter, MediaCatalog
from visionops.storage.versioning import VersioningStore


def get_mcp_server_manifest() -> dict[str, Any]:
    """Return MCP-compatible tool, resource, and prompt discovery metadata (V1–V4 + dynamic plugins)."""
    from visionops.core.plugins.registry import PluginRegistry

    tools = list(list_registered_tools())
    for op in PluginRegistry().discover():
        tools.append(
            {
                "name": f"plugin.{op['name']}",
                "description": f"[Sandboxed Plugin] {op['title']}: {op['description']}",
                "requires_approval": bool(op.get("requires_approval", False)),
                "parameters_schema": op.get("params_schema") or {},
            }
        )
    return {
        "protocol": "mcp",
        "server_name": "ocucycle",
        "transport": "streamable-http",
        "call_endpoint": "/api/v1/mcp/call",
        "tools": tools,
        "resources": [
            {"uri": "ocucycle://roots", "description": "Approved storage root aliases for the active project"},
            {"uri": "ocucycle://projects", "description": "Locally isolated OcuCycle project workspaces"},
            {"uri": "ocucycle://catalog/stats", "description": "Million-scale SQLite WAL catalog & sharded cache telemetry"},
            {"uri": "ocucycle://cloud-mounts", "description": "Zero-copy virtual S3/MinIO/R2 cloud catalog mounts"},
            {"uri": "ocucycle://models", "description": "Segmentation, depth, and detection model capabilities"},
        ],
        "prompts": [
            {
                "name": "prepare_industrial_dataset",
                "description": "Extract frames, run Dataset QC, and create a source-grouped train/val/test split.",
            },
            {
                "name": "audit_dataset_leakage",
                "description": "Scan catalog, index embeddings, cluster near-duplicates, and run a train/val/test cross-split leakage audit.",
            },
            {
                "name": "oneshot_vlm_rfdetr_handoff",
                "description": "Run visual exemplar proposer + BYOM VLM Judge with negative lookalikes and export RF-DETR COCO.",
            },
        ],
    }


def dispatch_mcp_tool(
    tool_name: str,
    arguments: dict[str, Any] | None,
    *,
    approve: bool = False,
    active_project_id: str = DEFAULT_PROJECT_ID,
    cfg: Settings,
    store: JobStore,
    catalog: MediaCatalog,
    versioning: VersioningStore,
    similarity: SimilarityEngine,
) -> dict[str, Any]:
    """Execute a registered VisionOps MCP tool (including dynamic sandboxed `plugin.*` tools)."""
    args = dict(arguments or {})
    pid = str(args.get("project_id") or active_project_id or DEFAULT_PROJECT_ID).strip() or DEFAULT_PROJECT_ID

    if tool_name.startswith("plugin."):
        from visionops.core.plugins.registry import PluginRegistry

        reg = PluginRegistry()
        op = reg.get_operator(tool_name)
        if op is None:
            raise KeyError(f"Unknown plugin MCP tool: {tool_name!r}")
        if op.get("requires_approval") and not approve:
            raise PermissionError(f"Plugin tool {tool_name!r} requires explicit approval (approve=True).")
        rm = catalog.get_root_manager(pid)
        in_root = Path(rm.get_root("input").path).resolve()
        out_root = Path(rm.get_root("output").path).resolve()
        art_root = (
            cfg.state_dir.resolve()
            if pid == DEFAULT_PROJECT_ID
            else Path(str((catalog.get_project(pid) or {}).get("artifacts_root_path") or cfg.state_dir)).resolve()
        )
        plugin_params = {k: v for k, v in args.items() if k != "project_id"}
        return reg.run_operator(
            operator_name=op["name"],
            params=plugin_params,
            project_id=pid,
            input_root=in_root,
            output_root=out_root,
            artifacts_root=art_root,
        )

    tool = TOOL_MAP.get(tool_name)
    if tool is None:
        raise KeyError(f"Unknown MCP tool: {tool_name!r}")
    if tool.requires_approval and not approve:
        raise PermissionError(
            f"Tool {tool_name!r} mutates workspace state and requires explicit approval (approve=True)."
        )

    if tool_name == "list_sources":
        rm = catalog.get_root_manager(pid)
        entries = rm.scan_videos("input", str(args.get("relative_dir") or ""), recursive=True, limit=200)
        return {"project_id": pid, "count": len(entries), "items": [e.relative_path for e in entries]}

    if tool_name == "v3_list_projects":
        items = catalog.list_projects()
        job_counts = store.count_jobs_by_project()
        for p in items:
            p["jobs_count"] = job_counts.get(str(p["id"]), 0)
        return {"count": len(items), "items": items}

    if tool_name == "v3_create_project":
        name = str(args.get("name") or "").strip()
        if not name:
            raise ValueError("'name' argument is required for v3_create_project")
        proj = catalog.create_project(
            name,
            slug=args.get("slug"),
            description=str(args.get("description") or ""),
        )
        return {"project": proj}

    if tool_name == "v3_scan_catalog":
        root_alias = str(args.get("root_alias") or "output")
        media_type = str(args.get("media_type") or "all")
        rel_dir = str(args.get("relative_dir") or "")
        if bool(args.get("background", False)):
            job, created = store.create_job(
                "catalog.scan",
                {
                    "project_id": pid,
                    "root_alias": root_alias,
                    "media_type": media_type,
                    "relative_dir": rel_dir,
                    "prune_deleted": True,
                },
                project_id=pid,
            )
            return {"mode": "background", "created": created, "job": job}
        scan = catalog.scan_directory_streaming(
            project_id=pid,
            root_alias=root_alias,
            media_type=media_type,
            relative_dir=rel_dir,
            batch_size=cfg.catalog_scan_batch_size,
        )
        return {"mode": "sync", "scan": scan}

    if tool_name == "v3_query_catalog_assets":
        flt = AssetQueryFilter(
            project_id=pid,
            root_alias=str(args.get("root_alias") or "output"),
            media_type=str(args.get("media_type") or "image"),
            parent_dir=str(args.get("parent_dir") or ""),
            q=str(args.get("q") or ""),
        )
        return catalog.query_assets_keyset(
            flt,
            cursor=args.get("cursor"),
            limit=max(1, min(int(args.get("limit", 50)), 500)),
            include_total=True,
        )

    if tool_name == "v3_list_cloud_mounts":
        mounts = catalog.list_cloud_mounts(project_id=pid)
        return {"project_id": pid, "count": len(mounts), "items": mounts}

    if tool_name == "v3_create_dataset_snapshot":
        ds_name = str(args.get("dataset_name") or f"{pid}_dataset").strip()
        tag = str(args.get("tag") or "v1.0").strip()
        root_alias = str(args.get("root_alias") or "output")
        parent_dir = str(args.get("parent_dir") or "")
        # Ensure catalog is scanned before building versioned splits
        catalog.scan_directory_streaming(
            project_id=pid,
            root_alias=root_alias,
            media_type="image",
            relative_dir=parent_dir,
            batch_size=cfg.catalog_scan_batch_size,
        )
        existing = [d for d in versioning.list_datasets(pid) if d["name"] == ds_name]
        ds = existing[0] if existing else versioning.create_dataset(pid, ds_name, description="Created via V3 MCP tool")
        page = catalog.query_assets_keyset(
            AssetQueryFilter(project_id=pid, root_alias=root_alias, media_type="image", parent_dir=parent_dir),
            limit=500,
            include_total=False,
        )
        all_items = [
            {"root_alias": it["root_alias"], "relative_path": it["relative_path"], "asset_id": it["id"]}
            for it in page["items"]
        ]
        if not all_items:
            raise ValueError(f"No images found in {root_alias}/{parent_dir} to snapshot")
        n = len(all_items)
        n_train = max(1, int(n * 0.7))
        n_val = max(0, int(n * 0.2))
        train_items = all_items[:n_train]
        val_items = all_items[n_train : n_train + n_val]
        test_items = all_items[n_train + n_val :]

        tr = versioning.create_split_version(ds["id"], "train", items=train_items, notes="MCP auto-train")
        va = versioning.create_split_version(ds["id"], "val", items=val_items, notes="MCP auto-val") if val_items else None
        te = versioning.create_split_version(ds["id"], "test", items=test_items, notes="MCP auto-test") if test_items else None
        snap = versioning.create_snapshot(
            ds["id"],
            tag=tag,
            train_split_version_id=tr["id"],
            val_split_version_id=va["id"] if va else None,
            test_split_version_id=te["id"] if te else None,
            notes="Created via v3_create_dataset_snapshot MCP tool",
        )
        return {"dataset": ds, "snapshot": snap}

    if tool_name == "v3_find_duplicates":
        embedder_id = str(args.get("embedder_id") or "visionops-spatial-v1")
        near_threshold = float(args.get("near_threshold", 0.96))
        if bool(args.get("auto_index", True)):
            catalog.scan_directory_streaming(
                project_id=pid, root_alias="output", media_type="image", batch_size=cfg.catalog_scan_batch_size
            )
            similarity.index_catalog_embeddings(project_id=pid, root_alias="output", embedder_id=embedder_id)
        return similarity.find_duplicate_clusters(
            project_id=pid,
            embedder_id=embedder_id,
            near_threshold=near_threshold,
        )

    if tool_name == "v3_audit_cross_split_leakage":
        embedder_id = str(args.get("embedder_id") or "visionops-spatial-v1")
        near_threshold = float(args.get("near_threshold", 0.96))
        snapshot_id = str(args.get("snapshot_id") or "").strip()
        if not snapshot_id:
            # Pick the latest snapshot across project datasets
            for ds in versioning.list_datasets(pid):
                snaps = versioning.list_snapshots(ds["id"])
                if snaps:
                    snapshot_id = str(snaps[0]["id"])
                    break
        if not snapshot_id:
            raise ValueError(f"No dataset snapshot found in project {pid!r}. Create a snapshot first.")
        similarity.index_catalog_embeddings(project_id=pid, root_alias="output", embedder_id=embedder_id)
        return similarity.compute_cross_split_leakage(
            snapshot_id=snapshot_id,
            embedder_id=embedder_id,
            near_threshold=near_threshold,
        )

    if tool_name == "v3_run_oneshot_autolabel":
        rm = catalog.get_root_manager(pid)
        pos_raw = args.get("positive_exemplars") or []
        if not pos_raw:
            raise ValueError("'positive_exemplars' must be a non-empty list")
        pos_crops = []
        for ex in pos_raw:
            p = rm.resolve(str(ex.get("root_alias") or "output"), str(ex["relative_path"]), require_writable=False)
            pos_crops.append(
                load_exemplar_crop(p, label=str(ex.get("label") or "target"), box_xyxy=ex.get("box_xyxy"), is_negative=False)
            )
        neg_crops = []
        for ex in args.get("negative_exemplars") or []:
            p = rm.resolve(str(ex.get("root_alias") or "output"), str(ex["relative_path"]), require_writable=False)
            neg_crops.append(
                load_exemplar_crop(p, label=str(ex.get("label") or "negative"), box_xyxy=ex.get("box_xyxy"), is_negative=True)
            )
        target_parent = str(args.get("target_parent_dir") or "")
        out_rel = str(args.get("output_relative_dir") or "oneshot_mcp_export")
        out_dir = rm.resolve("output", out_rel, require_writable=True)
        page = catalog.query_assets_keyset(
            AssetQueryFilter(project_id=pid, root_alias="output", media_type="image", parent_dir=target_parent),
            limit=min(int(args.get("max_targets", 100)), 500),
            include_total=False,
        )
        targets: list[tuple[Path, str]] = []
        for item in page["items"]:
            p = rm.resolve("output", str(item["relative_path"]), require_writable=False)
            if p.exists() and p.is_file():
                targets.append((p, str(item["relative_path"])))
        if not targets:
            raise ValueError("No target images indexed for one-shot auto-labeling")
        return run_oneshot_vlm_pipeline(
            target_paths=targets,
            positive_exemplars=pos_crops,
            negative_exemplars=neg_crops,
            output_dir=out_dir,
            judge_provider=str(args.get("judge_provider") or "local_visual_judge"),  # type: ignore[arg-type]
            export_rfdetr=True,
        )

    raise ValueError(f"Tool {tool_name!r} should be dispatched through /api/v1/agent/execute or its dedicated endpoint")
