"""FastAPI V3.5 Wave 2 Router — Git-Style VisionVCS, Canonical Annotations & Multi-Camera Episodes (Apache-2.0)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from visionops.config import Settings
from visionops.storage.annotations import export_coco_annotations, import_coco_annotations
from visionops.storage.audit_log import SecurityAuditLog
from visionops.storage.auth import get_current_actor, get_current_user
from visionops.storage.catalog import DEFAULT_PROJECT_ID, MediaCatalog
from visionops.storage.episodes import EpisodeStore
from visionops.storage.roots import PathSafetyError
from visionops.storage.sharding import ContentAddressedBlobStore
from visionops.storage.vcs import VisionVCSRepo


class VcsStageDirPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    root_alias: str = "output"
    parent_dir: str = ""
    prefix: str = ""
    split: Literal["train", "val", "test"] | None = None
    algorithm: Literal["auto", "blake3", "blake2b", "sha256"] = "auto"
    max_files: int = Field(default=5000, ge=1, le=50000)


class VcsStageSamplesPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    samples: list[dict[str, Any]] = Field(min_length=1, max_length=2000)
    algorithm: Literal["auto", "blake3", "blake2b", "sha256"] = "auto"


class VcsUnstagePayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    sample_ids: list[str] = Field(min_length=1, max_length=2000)


class VcsOntologyPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    classes: list[dict[str, Any]] = Field(min_length=1, max_length=1000)


class VcsCocoImportPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    coco: dict[str, Any]
    root_alias: str = "output"
    split: Literal["train", "val", "test"] | None = None


class VcsCommitPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    message: str = Field(min_length=1, max_length=500)
    author: str = Field(default="local", max_length=120)
    allow_empty: bool = False


class VcsBranchCreatePayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    name: str = Field(min_length=1, max_length=80)
    from_ref: str = "HEAD"


class VcsBranchSwitchPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    name: str = Field(min_length=1, max_length=80)


class VcsTagCreatePayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    name: str = Field(min_length=1, max_length=80)
    ref: str = "HEAD"
    message: str = ""


class VcsDiffPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    from_ref: str = "HEAD"
    to_ref: str = "INDEX"
    iou_threshold: float = Field(default=0.50, gt=0.0, le=1.0)


class VcsCheckoutPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    ref: str = "HEAD"
    output_relative_dir: str | None = Field(default=None, max_length=512)
    mode: Literal["full", "metadata_only", "split"] = "full"
    split_filter: Literal["train", "val", "test"] | None = None
    detach_head: bool = False


class VcsRevertPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    target_ref: str
    author: str = "local"


class VcsResetPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    target_ref: str
    mode: Literal["soft", "mixed", "hard"] = "hard"
    reason: str = "audited reset"
    author: str = "local"


class VcsMergePayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    source_ref: str
    author: str = "local"
    message: str | None = None


class VcsConflictResolvePayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    merge_id: str
    sample_id: str
    resolution: Literal["ours", "theirs", "delete", "custom"]
    custom_entry: dict[str, Any] | None = None
    auto_complete: bool = True


class EpisodeCreatePayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    name: str = Field(min_length=1, max_length=120)
    description: str = ""
    reference_camera: str | None = None
    sync_tolerance_ms: float = Field(default=25.0, ge=0.0, le=10000.0)
    cameras: list[dict[str, Any]] = Field(min_length=1, max_length=32)
    metadata: dict[str, Any] = Field(default_factory=dict)
    episode_id: str | None = None


class EpisodeSplitPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    episode_ids: list[str] | None = None
    train_ratio: float = Field(default=0.70, ge=0.0, le=1.0)
    val_ratio: float = Field(default=0.20, ge=0.0, le=1.0)
    test_ratio: float = Field(default=0.10, ge=0.0, le=1.0)
    seed: int = 42


class EpisodeStageVcsPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    split: Literal["train", "val", "test"] | None = None
    only_complete_sync: bool = True


def create_v3_vcs_router(
    cfg: Settings,
    catalog: MediaCatalog,
    audit_log: SecurityAuditLog | None = None,
) -> APIRouter:
    router = APIRouter()

    def _project_artifacts_dir(project_id: str) -> Path:
        proj = catalog.get_project(project_id)
        if not proj:
            raise HTTPException(status_code=404, detail=f"Unknown project: {project_id!r}")
        d = (
            cfg.state_dir.resolve()
            if project_id == DEFAULT_PROJECT_ID
            else Path(proj["artifacts_root_path"]).resolve()
        )
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _vcs_for(project_id: str) -> VisionVCSRepo:
        base = _project_artifacts_dir(project_id)
        blob_store = ContentAddressedBlobStore(base / "blob_store")
        return VisionVCSRepo(base / "visionvcs", blob_store=blob_store)

    def _episodes_for(project_id: str) -> EpisodeStore:
        return EpisodeStore(_project_artifacts_dir(project_id) / "episodes")

    # ------------------------------------------------------------------
    # VisionVCS Git-Style Dataset VCS Endpoints (F020/F021/F030/F060/F070)
    # ------------------------------------------------------------------
    @router.get("/api/v1/v3/vcs/status")
    def vcs_status(project_id: str = Query(default=DEFAULT_PROJECT_ID)) -> dict[str, Any]:
        return _vcs_for(project_id).status()

    @router.post("/api/v1/v3/vcs/stage-dir")
    def vcs_stage_dir(payload: VcsStageDirPayload) -> dict[str, Any]:
        try:
            rm = catalog.get_root_manager(payload.project_id)
            target_dir = rm.resolve(payload.root_alias, payload.parent_dir, require_writable=False)
            return _vcs_for(payload.project_id).stage_directory(
                target_dir,
                root_alias=payload.root_alias,
                prefix=payload.prefix,
                split=payload.split,
                algorithm=payload.algorithm,
                max_files=payload.max_files,
            )
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/v3/vcs/stage-samples")
    def vcs_stage_samples(payload: VcsStageSamplesPayload) -> dict[str, Any]:
        try:
            rm = catalog.get_root_manager(payload.project_id)
            enriched: list[dict[str, Any]] = []
            for s in payload.samples:
                item = dict(s)
                if item.get("relative_path") and not item.get("source_path") and not item.get("blob_ref"):
                    alias = str(item.get("root_alias") or "output")
                    try:
                        p = rm.resolve(alias, str(item["relative_path"]), require_writable=False)
                        if p.exists() and p.is_file():
                            item["source_path"] = str(p)
                    except Exception:
                        pass
                enriched.append(item)
            return _vcs_for(payload.project_id).stage_samples(enriched, algorithm=payload.algorithm)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/v3/vcs/unstage")
    def vcs_unstage(payload: VcsUnstagePayload) -> dict[str, Any]:
        return _vcs_for(payload.project_id).remove_staged_samples(payload.sample_ids)

    @router.post("/api/v1/v3/vcs/ontology")
    def vcs_update_ontology(payload: VcsOntologyPayload) -> dict[str, Any]:
        try:
            return _vcs_for(payload.project_id).update_ontology(payload.classes)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/v3/vcs/annotations/import-coco")
    def vcs_import_coco(payload: VcsCocoImportPayload) -> dict[str, Any]:
        try:
            repo = _vcs_for(payload.project_id)
            idx = repo._load_index()
            per_sample, ont = import_coco_annotations(payload.coco, ontology=idx.get("ontology"))
            repo.update_ontology(ont["classes"])
            items: list[dict[str, Any]] = []
            for fname, info in per_sample.items():
                items.append(
                    {
                        "sample_id": fname,
                        "root_alias": payload.root_alias,
                        "relative_path": fname,
                        "metadata": {"width": info["width"], "height": info["height"]},
                        "merge_metadata": True,
                        "label_state": info["label_state"],
                        "annotations": info["annotations"],
                        "split": payload.split,
                    }
                )
            staged = repo.stage_samples(items) if items else {"staged_count": 0}
            return {"imported_samples": len(items), "ontology_version": ont["ontology_version"], **staged}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/api/v1/v3/vcs/annotations/export-coco")
    def vcs_export_coco(
        project_id: str = Query(default=DEFAULT_PROJECT_ID),
        ref: str = Query(default="HEAD"),
    ) -> dict[str, Any]:
        try:
            repo = _vcs_for(project_id)
            if ref == "INDEX":
                idx = repo._load_index()
                samples = dict(idx.get("samples") or {})
                ont = idx.get("ontology") or {}
            else:
                cid = repo.resolve_ref(ref)
                samples, ont = repo.get_commit_tree(cid)
            return export_coco_annotations(samples, ont)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/v3/vcs/commit")
    def vcs_commit(payload: VcsCommitPayload) -> dict[str, Any]:
        author = payload.author
        if get_current_user() is not None and author in ("", "visionops", "local", "default"):
            author = get_current_actor(author)
        try:
            return _vcs_for(payload.project_id).commit(
                message=payload.message,
                author=author,
                allow_empty=payload.allow_empty,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/api/v1/v3/vcs/log")
    def vcs_log(
        project_id: str = Query(default=DEFAULT_PROJECT_ID),
        ref: str = Query(default="HEAD"),
        limit: int = Query(default=50, ge=1, le=500),
    ) -> dict[str, Any]:
        commits = _vcs_for(project_id).log(ref=ref, limit=limit)
        return {"ref": ref, "count": len(commits), "items": commits}

    @router.get("/api/v1/v3/vcs/branches")
    def vcs_list_branches(project_id: str = Query(default=DEFAULT_PROJECT_ID)) -> dict[str, Any]:
        items = _vcs_for(project_id).list_branches()
        return {"count": len(items), "items": items}

    @router.post("/api/v1/v3/vcs/branches")
    def vcs_create_branch(payload: VcsBranchCreatePayload) -> dict[str, Any]:
        try:
            return _vcs_for(payload.project_id).create_branch(payload.name, from_ref=payload.from_ref)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/v3/vcs/branches/switch")
    def vcs_switch_branch(payload: VcsBranchSwitchPayload) -> dict[str, Any]:
        try:
            return _vcs_for(payload.project_id).switch_branch(payload.name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.delete("/api/v1/v3/vcs/branches/{branch_name:path}")
    def vcs_delete_branch(branch_name: str, project_id: str = Query(default=DEFAULT_PROJECT_ID)) -> dict[str, Any]:
        try:
            return _vcs_for(project_id).delete_branch(branch_name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/api/v1/v3/vcs/tags")
    def vcs_list_tags(project_id: str = Query(default=DEFAULT_PROJECT_ID)) -> dict[str, Any]:
        items = _vcs_for(project_id).list_tags()
        return {"count": len(items), "items": items}

    @router.post("/api/v1/v3/vcs/tags")
    def vcs_create_tag(payload: VcsTagCreatePayload) -> dict[str, Any]:
        try:
            return _vcs_for(payload.project_id).create_tag(payload.name, ref=payload.ref, message=payload.message)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/v3/vcs/diff")
    def vcs_diff(payload: VcsDiffPayload) -> dict[str, Any]:
        try:
            return _vcs_for(payload.project_id).diff(
                payload.from_ref, payload.to_ref, iou_threshold=payload.iou_threshold
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/v3/vcs/checkout")
    def vcs_checkout(payload: VcsCheckoutPayload) -> dict[str, Any]:
        try:
            out_dir: Path | None = None
            if payload.output_relative_dir:
                rm = catalog.get_root_manager(payload.project_id)
                out_dir = rm.resolve("output", payload.output_relative_dir, require_writable=True)
            return _vcs_for(payload.project_id).checkout(
                payload.ref,
                output_dir=out_dir,
                mode=payload.mode,
                split_filter=payload.split_filter,
                detach_head=payload.detach_head,
            )
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/v3/vcs/revert")
    def vcs_revert(payload: VcsRevertPayload) -> dict[str, Any]:
        try:
            return _vcs_for(payload.project_id).revert(payload.target_ref, author=payload.author)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/v3/vcs/reset")
    def vcs_reset(payload: VcsResetPayload) -> dict[str, Any]:
        try:
            res = _vcs_for(payload.project_id).reset(
                payload.target_ref, mode=payload.mode, reason=payload.reason, author=payload.author
            )
            if audit_log is not None:
                audit_log.append(
                    "vcs.reset",
                    actor=get_current_actor(payload.author or "local"),
                    project_id=payload.project_id,
                    details={
                        "target_ref": payload.target_ref,
                        "mode": payload.mode,
                        "reason": payload.reason,
                    },
                )
            return res
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/v3/vcs/merge")
    def vcs_merge(payload: VcsMergePayload) -> dict[str, Any]:
        try:
            res = _vcs_for(payload.project_id).merge(
                payload.source_ref, author=payload.author, message=payload.message
            )
            if audit_log is not None:
                audit_log.append(
                    "vcs.merge",
                    actor=get_current_actor(payload.author or "local"),
                    project_id=payload.project_id,
                    details={
                        "source_ref": payload.source_ref,
                        "status": res.get("status", "merged"),
                        "commit_id": res.get("commit_id") or "",
                        "conflicts_count": len(res.get("conflicts") or []),
                    },
                )
            return res
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/api/v1/v3/vcs/conflicts")
    def vcs_conflicts(project_id: str = Query(default=DEFAULT_PROJECT_ID)) -> dict[str, Any]:
        items = _vcs_for(project_id).list_conflicts()
        return {"count": len(items), "items": items}

    @router.post("/api/v1/v3/vcs/conflicts/resolve")
    def vcs_resolve_conflict(payload: VcsConflictResolvePayload) -> dict[str, Any]:
        try:
            return _vcs_for(payload.project_id).resolve_conflict(
                payload.merge_id,
                sample_id=payload.sample_id,
                resolution=payload.resolution,
                custom_entry=payload.custom_entry,
                auto_complete=payload.auto_complete,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # Multi-Camera Synchronized Episodes Endpoints (F011)
    # ------------------------------------------------------------------
    @router.get("/api/v1/v3/episodes")
    def list_episodes(project_id: str = Query(default=DEFAULT_PROJECT_ID)) -> dict[str, Any]:
        items = _episodes_for(project_id).list_episodes()
        return {"count": len(items), "items": items}

    @router.post("/api/v1/v3/episodes")
    def create_episode(payload: EpisodeCreatePayload) -> dict[str, Any]:
        try:
            return _episodes_for(payload.project_id).create_episode(
                name=payload.name,
                cameras=payload.cameras,
                reference_camera=payload.reference_camera,
                sync_tolerance_ms=payload.sync_tolerance_ms,
                description=payload.description,
                metadata=payload.metadata,
                episode_id=payload.episode_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/v3/episodes/split")
    def split_episodes(payload: EpisodeSplitPayload) -> dict[str, Any]:
        try:
            return _episodes_for(payload.project_id).split_episodes(
                episode_ids=payload.episode_ids,
                train_ratio=payload.train_ratio,
                val_ratio=payload.val_ratio,
                test_ratio=payload.test_ratio,
                seed=payload.seed,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/api/v1/v3/episodes/{episode_id}")
    def get_episode(episode_id: str, project_id: str = Query(default=DEFAULT_PROJECT_ID)) -> dict[str, Any]:
        ep = _episodes_for(project_id).get_episode(episode_id)
        if not ep:
            raise HTTPException(status_code=404, detail=f"Episode not found: {episode_id!r}")
        return ep

    @router.delete("/api/v1/v3/episodes/{episode_id}")
    def delete_episode(episode_id: str, project_id: str = Query(default=DEFAULT_PROJECT_ID)) -> dict[str, Any]:
        ok = _episodes_for(project_id).delete_episode(episode_id)
        if not ok:
            raise HTTPException(status_code=404, detail=f"Episode not found: {episode_id!r}")
        return {"deleted": True, "episode_id": episode_id}

    @router.post("/api/v1/v3/episodes/{episode_id}/stage-vcs")
    def stage_episode_to_vcs(episode_id: str, payload: EpisodeStageVcsPayload) -> dict[str, Any]:
        try:
            rm = catalog.get_root_manager(payload.project_id)
            return _episodes_for(payload.project_id).stage_episode_to_vcs(
                episode_id,
                vcs_repo=_vcs_for(payload.project_id),
                root_resolver=rm,
                split=payload.split,
                only_complete_sync=payload.only_complete_sync,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return router
