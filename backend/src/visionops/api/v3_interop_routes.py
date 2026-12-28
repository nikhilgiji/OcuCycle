"""FastAPI Stage 2 Wave 2B Router — Format Interop, Lance Multimodal Export & DuckDB httpfs Cloud Querying."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from visionops.config import Settings
from visionops.core.analytics.httpfs_query import query_parquet_or_cloud_uri
from visionops.core.datasets.formats import (
    export_cityscapes_dir,
    export_cvat_xml,
    export_hf_dataset_parquet,
    export_keypoints_coco,
    export_obb_dataset,
    export_pascal_voc_dir,
    export_semantic_masks,
    export_tfrecord,
    get_format_interop_capabilities,
    import_cityscapes_dir,
    import_cvat_xml,
    import_hf_dataset_parquet,
    import_keypoints_coco,
    import_obb_dataset,
    import_pascal_voc_dir,
    import_semantic_masks,
    import_tfrecord,
    pull_dataset_from_hf_hub,
    push_dataset_to_hf_hub,
)
from visionops.core.similarity.engine import SimilarityEngine
from visionops.storage.annotations import default_ontology, normalize_ontology
from visionops.storage.audit_log import SecurityAuditLog
from visionops.storage.auth import get_current_actor
from visionops.storage.catalog import DEFAULT_PROJECT_ID, MediaCatalog
from visionops.storage.lance_export import export_multimodal_lance_dataset
from visionops.storage.roots import PathSafetyError
from visionops.storage.sharding import ContentAddressedBlobStore
from visionops.storage.vcs import VisionVCSRepo


InteropFormat = Literal[
    "pascal_voc",
    "cvat",
    "cityscapes",
    "tfrecord",
    "obb",
    "keypoints",
    "semantic_masks",
    "hf_parquet",
]


class FormatExportPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    format: InteropFormat
    output_relative_dir: str = Field(default="format_export", min_length=1, max_length=512)
    source: Literal["vcs_head", "custom"] = "vcs_head"
    samples: dict[str, dict[str, Any]] | None = None
    ontology: dict[str, Any] | None = None
    split: str = "train"
    dataset_name: str = "ocucycle_vision_dataset"
    embed_images: bool = False


class FormatImportPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    format: InteropFormat
    input_root_alias: str = "output"
    input_relative_path: str = Field(min_length=1, max_length=512)
    stage_to_vcs: bool = False


class LanceExportPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    root_alias: str = "output"
    parent_dir: str = ""
    output_relative_dir: str = Field(default="lance_export", min_length=1, max_length=512)
    embedder_id: str = "visionops-spatial-v1"
    include_image_bytes: bool = False
    limit: int = Field(default=50000, ge=1, le=200000)


class HttpfsQueryPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    uri: str = Field(min_length=1, max_length=2048)
    where_clause: str = Field(default="", max_length=1000)
    columns: list[str] | None = None
    limit: int = Field(default=100, ge=1, le=1000)
    s3_region: str = ""
    s3_endpoint: str = ""
    s3_access_key_id: str = ""
    s3_secret_access_key: str = ""
    s3_use_ssl: bool = True
    s3_url_style: str = "path"


class HfHubPushPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    local_relative_dir: str = Field(min_length=1, max_length=512)
    repo_id: str = Field(min_length=3, max_length=200)
    token: str | None = None
    private: bool = True


class HfHubPullPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    repo_id: str = Field(min_length=3, max_length=200)
    output_relative_dir: str = Field(default="hf_hub_import", min_length=1, max_length=512)
    token: str | None = None
    revision: str | None = None


def create_v3_interop_router(
    cfg: Settings,
    catalog: MediaCatalog,
    similarity: SimilarityEngine,
    audit_log: SecurityAuditLog | None = None,
) -> APIRouter:
    router = APIRouter()

    def _project_artifacts_dir(project_id: str) -> Path:
        if project_id == DEFAULT_PROJECT_ID:
            d = cfg.state_dir.resolve()
        else:
            proj = catalog.get_project(project_id)
            if not proj:
                raise HTTPException(status_code=404, detail=f"Unknown project: {project_id!r}")
            d = Path(proj["artifacts_root_path"]).resolve()
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _vcs_for(project_id: str) -> VisionVCSRepo:
        base = _project_artifacts_dir(project_id)
        return VisionVCSRepo(base / "visionvcs", blob_store=ContentAddressedBlobStore(base / "blob_store"))

    def _resolve_vcs_samples(project_id: str) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
        vcs = _vcs_for(project_id)
        head_id = vcs.head_commit_id()
        if not head_id:
            return {}, default_ontology()
        samples, ont = vcs.get_commit_tree(str(head_id))
        return dict(samples or {}), normalize_ontology(ont)

    @router.get("/api/v1/v3/interop/formats")
    def list_interop_formats() -> dict[str, Any]:
        return get_format_interop_capabilities()

    @router.post("/api/v1/v3/interop/export")
    def export_dataset_format(req: FormatExportPayload) -> dict[str, Any]:
        try:
            rm = catalog.get_root_manager(req.project_id)
            out_dir = rm.resolve("output", req.output_relative_dir, require_writable=True)
            out_dir.mkdir(parents=True, exist_ok=True)
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if req.source == "custom" and req.samples is not None:
            samples = req.samples
            ontology = normalize_ontology(req.ontology)
        else:
            samples, ontology = _resolve_vcs_samples(req.project_id)
            if not samples:
                raise HTTPException(
                    status_code=400,
                    detail="No committed VisionVCS samples found on HEAD. Commit samples in Git Dataset VCS or pass custom samples.",
                )

        try:
            if req.format == "pascal_voc":
                res = export_pascal_voc_dir(samples, out_dir)
            elif req.format == "cvat":
                xml_text = export_cvat_xml(samples, ontology)
                xml_path = out_dir / "annotations.xml"
                xml_path.write_text(xml_text, encoding="utf-8")
                res = {"format": "cvat", "output_path": str(xml_path), "samples_written": len(samples)}
            elif req.format == "cityscapes":
                res = export_cityscapes_dir(samples, ontology, out_dir)
            elif req.format == "tfrecord":
                resolver = (
                    (lambda sid: rm.resolve("output", sid, require_writable=False))
                    if req.embed_images
                    else None
                )
                res = export_tfrecord(samples, ontology, out_dir / f"{req.split}.tfrecord", image_resolver=resolver)
            elif req.format == "obb":
                res = export_obb_dataset(samples, ontology, out_dir)
            elif req.format == "keypoints":
                kp_payload = export_keypoints_coco(samples, ontology)
                out_json = out_dir / "person_keypoints.json"
                out_json.write_text(json.dumps(kp_payload, indent=2), encoding="utf-8")
                res = {
                    "format": "keypoints",
                    "output_path": str(out_json),
                    "images": len(kp_payload["images"]),
                    "annotations": len(kp_payload["annotations"]),
                }
            elif req.format == "semantic_masks":
                res = export_semantic_masks(samples, ontology, out_dir)
            elif req.format == "hf_parquet":
                res = export_hf_dataset_parquet(
                    samples, ontology, out_dir, split=req.split, dataset_name=req.dataset_name
                )
            else:
                raise ValueError(f"Unsupported format: {req.format}")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Format export failed: {exc}") from exc

        if audit_log is not None:
            audit_log.append(
                "export.format",
                actor=get_current_actor("local"),
                project_id=req.project_id,
                details={
                    "format": req.format,
                    "output_relative_dir": req.output_relative_dir,
                    "source": req.source,
                },
            )
        return {"project_id": req.project_id, "output_relative_dir": req.output_relative_dir, **res}

    @router.post("/api/v1/v3/interop/import")
    def import_dataset_format(req: FormatImportPayload) -> dict[str, Any]:
        try:
            rm = catalog.get_root_manager(req.project_id)
            in_path = rm.resolve(req.input_root_alias, req.input_relative_path, require_writable=False)
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not in_path.exists():
            raise HTTPException(status_code=404, detail=f"Import source not found: {req.input_relative_path}")

        try:
            if req.format == "pascal_voc":
                samples, ont = import_pascal_voc_dir(in_path)
            elif req.format == "cvat":
                xml_file = in_path if in_path.is_file() else (in_path / "annotations.xml")
                samples, ont = import_cvat_xml(xml_file.read_text(encoding="utf-8"))
            elif req.format == "cityscapes":
                samples, ont = import_cityscapes_dir(in_path)
            elif req.format == "tfrecord":
                tfr = in_path if in_path.is_file() else next(iter(sorted(in_path.glob("*.tfrecord"))), None)
                if tfr is None:
                    raise FileNotFoundError("No .tfrecord file found")
                samples, ont = import_tfrecord(tfr)
            elif req.format == "obb":
                samples, ont = import_obb_dataset(in_path)
            elif req.format == "keypoints":
                jf = in_path if in_path.is_file() else (in_path / "person_keypoints.json")
                samples, ont = import_keypoints_coco(json.loads(jf.read_text(encoding="utf-8")))
            elif req.format == "semantic_masks":
                samples, ont = import_semantic_masks(in_path)
            elif req.format == "hf_parquet":
                samples, ont = import_hf_dataset_parquet(in_path)
            else:
                raise ValueError(f"Unsupported format: {req.format}")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Format import failed: {exc}") from exc

        staged_count = 0
        if req.stage_to_vcs and samples:
            vcs = _vcs_for(req.project_id)
            if ont.get("classes"):
                vcs.update_ontology(ont["classes"])
            stage_items = [
                {
                    "sample_id": sid,
                    "label_state": entry.get("label_state", "annotated"),
                    "annotations": entry.get("annotations", []),
                    "metadata": {"width": entry.get("width", 0), "height": entry.get("height", 0)},
                }
                for sid, entry in samples.items()
            ]
            vcs.stage_samples(stage_items)
            staged_count = len(stage_items)

        total_anns = sum(len(v.get("annotations") or []) for v in samples.values())
        return {
            "project_id": req.project_id,
            "format": req.format,
            "samples_imported": len(samples),
            "annotations_imported": total_anns,
            "classes": [c["name"] for c in ont.get("classes", [])],
            "staged_to_vcs": staged_count,
            "samples_preview": dict(list(samples.items())[:10]),
        }

    @router.post("/api/v1/v3/interop/lance/export")
    def export_lance_bundle(req: LanceExportPayload) -> dict[str, Any]:
        try:
            rm = catalog.get_root_manager(req.project_id)
            out_dir = rm.resolve("output", req.output_relative_dir, require_writable=True)
            res = export_multimodal_lance_dataset(
                catalog,
                similarity,
                project_id=req.project_id,
                output_dir=out_dir,
                root_alias=req.root_alias,
                parent_dir=req.parent_dir,
                embedder_id=req.embedder_id,
                include_image_bytes=req.include_image_bytes,
                limit=req.limit,
            )
            if audit_log is not None:
                audit_log.append(
                    "export.lance",
                    actor=get_current_actor("local"),
                    project_id=req.project_id,
                    details={
                        "output_relative_dir": req.output_relative_dir,
                        "embedder_id": req.embedder_id,
                        "include_image_bytes": req.include_image_bytes,
                        "rows_exported": res.get("rows_exported", 0),
                    },
                )
            return {"output_relative_dir": req.output_relative_dir, **res}
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/v3/interop/httpfs/query")
    def run_httpfs_query(req: HttpfsQueryPayload) -> dict[str, Any]:
        try:
            rm = catalog.get_root_manager(req.project_id)
            allowed_roots = [Path(r.path).resolve() for r in rm.list_roots()]
            uri = req.uri.strip()
            # Convenience: allow project-relative output path like "lance_export/dataset.parquet"
            if "://" not in uri and not Path(uri).is_absolute():
                uri = str(rm.resolve("output", uri, require_writable=False))
            return query_parquet_or_cloud_uri(
                uri=uri,
                where_clause=req.where_clause,
                columns=req.columns,
                limit=req.limit,
                s3_region=req.s3_region,
                s3_endpoint=req.s3_endpoint,
                s3_access_key_id=req.s3_access_key_id,
                s3_secret_access_key=req.s3_secret_access_key,
                s3_use_ssl=req.s3_use_ssl,
                s3_url_style=req.s3_url_style,
                allowed_local_roots=allowed_roots,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, PathSafetyError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/v3/interop/hf/push")
    def hf_hub_push(req: HfHubPushPayload) -> dict[str, Any]:
        try:
            rm = catalog.get_root_manager(req.project_id)
            local_dir = rm.resolve("output", req.local_relative_dir, require_writable=False)
            if not local_dir.is_dir():
                raise FileNotFoundError(f"Directory not found: {req.local_relative_dir}")
            res = push_dataset_to_hf_hub(local_dir, repo_id=req.repo_id, token=req.token, private=req.private)
            if audit_log is not None:
                audit_log.append(
                    "export.hf_hub",
                    actor=get_current_actor("local"),
                    project_id=req.project_id,
                    details={"repo_id": req.repo_id, "private": req.private, "local_relative_dir": req.local_relative_dir},
                )
            return res
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, PathSafetyError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/v3/interop/hf/pull")
    def hf_hub_pull(req: HfHubPullPayload) -> dict[str, Any]:
        try:
            rm = catalog.get_root_manager(req.project_id)
            out_dir = rm.resolve("output", req.output_relative_dir, require_writable=True)
            return pull_dataset_from_hf_hub(
                repo_id=req.repo_id, local_dir=out_dir, token=req.token, revision=req.revision
            )
        except (ValueError, PathSafetyError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return router
