"""FastAPI Router for Stage 6 Developer Onboarding (60s Instant Demo & 1-Command Migrators)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from visionops.config import Settings
from visionops.core.analytics.duckdb_engine import CatalogAnalyticsEngine
from visionops.core.collaboration.review_engine import MakerCheckerReviewStore
from visionops.core.onboarding.demo import bootstrap_instant_demo
from visionops.core.onboarding.migrators import SUPPORTED_MIGRATOR_SOURCES, import_external_dataset
from visionops.core.security.guards import ArchiveSafetyError
from visionops.core.similarity.engine import SimilarityEngine
from visionops.storage.audit_log import SecurityAuditLog
from visionops.storage.auth import get_current_actor
from visionops.storage.catalog import MediaCatalog


class DemoBootstrapPayload(BaseModel):
    project_slug: str = Field(default="ocucycle-demo", min_length=2, max_length=64)
    project_name: str = Field(default="OcuCycle 60s Starter Demo", min_length=2, max_length=120)
    num_images: int = Field(default=24, ge=8, le=120)
    include_video: bool = True
    seed: int = 42
    overwrite: bool = False


class ExternalImportPayload(BaseModel):
    source_type: Literal["fiftyone", "roboflow", "label_studio", "cvat"]
    source_path: str = Field(min_length=1, max_length=2048)
    project_name: str | None = Field(default=None, max_length=120)
    project_slug: str | None = Field(default=None, max_length=64)
    project_id: str | None = Field(default=None, max_length=64)
    dataset_subdir: str = Field(default="", max_length=256)
    commit_message: str | None = Field(default=None, max_length=500)


def create_v3_onboarding_router(
    cfg: Settings,
    catalog: MediaCatalog,
    similarity: SimilarityEngine,
    analytics: CatalogAnalyticsEngine,
    reviews: MakerCheckerReviewStore,
    audit_log: SecurityAuditLog | None = None,
) -> APIRouter:
    router = APIRouter(tags=["Onboarding & Migrators"])

    @router.get("/api/v1/v3/onboarding/migrators")
    def list_migrators() -> dict[str, Any]:
        return {
            "supported_sources": list(SUPPORTED_MIGRATOR_SOURCES),
            "demo_endpoint": "/api/v1/v3/onboarding/demo",
            "cli_commands": {
                "demo": "ocucycle demo",
                "import_from": "ocucycle import-from <fiftyone|roboflow|label_studio|cvat> <path>",
            },
        }

    @router.post("/api/v1/v3/onboarding/demo", status_code=201)
    def run_instant_demo(req: DemoBootstrapPayload) -> dict[str, Any]:
        res = bootstrap_instant_demo(
            cfg,
            catalog,
            similarity,
            analytics,
            reviews,
            project_slug=req.project_slug,
            project_name=req.project_name,
            num_images=req.num_images,
            include_video=req.include_video,
            seed=req.seed,
            overwrite=req.overwrite,
        )
        if audit_log is not None:
            audit_log.append(
                "onboarding.demo",
                actor=get_current_actor("local"),
                project_id=(res.get("project") or {}).get("id", "default"),
                details={"project_slug": req.project_slug, "status": res.get("status")},
            )
        return res

    @router.post("/api/v1/v3/onboarding/import-from", status_code=201)
    def run_external_import(req: ExternalImportPayload) -> dict[str, Any]:
        src = Path(req.source_path)
        if not cfg.allow_local_absolute_paths and src.is_absolute():
            # Allow paths inside configured roots when absolute paths are disabled
            allowed = [Path(r.path).resolve() for r in catalog.get_root_manager().list_roots()]
            resolved = src.resolve()
            if not any(_is_within(resolved, root) for root in allowed):
                raise HTTPException(
                    status_code=403,
                    detail="Absolute import paths outside approved roots are disabled on this server.",
                )
        try:
            res = import_external_dataset(
                cfg,
                catalog,
                source_type=req.source_type,
                source_path=src,
                project_name=req.project_name,
                project_slug=req.project_slug,
                project_id=req.project_id,
                dataset_subdir=req.dataset_subdir,
                commit_message=req.commit_message,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, ArchiveSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if audit_log is not None:
            audit_log.append(
                "onboarding.import_from",
                actor=get_current_actor("local"),
                project_id=(res.get("project") or {}).get("id", "default"),
                details={
                    "source_type": req.source_type,
                    "samples_imported": res.get("samples_imported", 0),
                    "vcs_commit_id": res.get("vcs_commit_id", ""),
                },
            )
        return res

    return router


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False
