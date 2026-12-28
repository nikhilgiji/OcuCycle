"""FastAPI V3.5 Wave 3 Router — Pre-Training Scale Engine & Optional Apache-2.0 Accelerators.

Endpoints:
  - GET  /api/v1/v3/scale/accelerators    (live runtime capability inventory)
  - POST /api/v1/v3/scale/metadata-filter (F010 Polars/DuckDB pre-download filter)
  - POST /api/v1/v3/scale/async-ingest    (F011 aiohttp/httpx async fetcher + in-RAM resizer -> CAS blobs)
  - POST /api/v1/v3/scale/ann-dedup       (F112 FAISS IVF-PQ / Chunked BLAS ANN deduplication)
  - POST /api/v1/v3/scale/vl-funnel       (F111 Dual-Pass Vision-Language curation funnel)
  - POST /api/v1/v3/scale/recaption-ocr   (F113 Local VLM dense recaptioning + text/watermark detector)
  - POST /api/v1/v3/scale/stream-probe    (F051 Deterministic crash-resumable WebDataset streamer probe)
  - POST /api/v1/v3/scale/distributed-hash (F013 Ray Data / ThreadPool parallel hashing profiler)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from visionops.config import Settings
from visionops.benchmarks.suite import run_frontier_benchmarks
from visionops.core.curation.scale_accelerators import (
    accelerated_ann_dedup,
    run_dual_pass_vl_funnel,
    run_local_vlm_recaption_and_ocr,
)
from visionops.core.curation.scale_ingest import async_ingest_and_resize_batch, filter_metadata_archive
from visionops.core.similarity.engine import SimilarityEngine
from visionops.storage.catalog import DEFAULT_PROJECT_ID, MediaCatalog
from visionops.storage.roots import PathSafetyError
from visionops.storage.sharding import ContentAddressedBlobStore
from visionops.storage.streaming_and_ray import (
    get_scale_accelerators_status,
    probe_shard_stream,
    run_distributed_hash_profile,
)


class MetadataFilterPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    records: list[dict[str, Any]] | None = None
    root_alias: str = "output"
    source_relative_path: str | None = None
    output_relative_dir: str | None = "filtered_metadata"
    blocked_domains: list[str] | None = None
    min_caption_chars: int = Field(default=5, ge=0, le=500)
    min_width: int = Field(default=128, ge=1, le=16384)
    min_height: int = Field(default=128, ge=1, le=16384)
    min_aspect_ratio: float = Field(default=0.25, gt=0.0, le=10.0)
    max_aspect_ratio: float = Field(default=4.0, gt=0.1, le=50.0)
    max_pwatermark: float = Field(default=0.50, ge=0.0, le=1.0)
    max_punsafe: float = Field(default=0.50, ge=0.0, le=1.0)
    deduplicate_urls: bool = True


class AsyncIngestPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    sources: list[dict[str, Any]] = Field(min_length=1, max_length=2000)
    output_relative_dir: str | None = None
    max_edge: int | None = Field(default=1024, ge=32, le=8192)
    min_width: int = Field(default=64, ge=1, le=4096)
    min_height: int = Field(default=64, ge=1, le=4096)
    output_format: Literal["webp", "jpg", "png"] = "webp"
    quality: int = Field(default=88, ge=10, le=100)
    preserve_exif: bool = True
    hash_algorithm: Literal["auto", "blake3", "blake2b", "sha256"] = "auto"
    concurrency: int = Field(default=16, ge=1, le=64)
    allow_local_files: bool = True


class AnnDedupPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    embedder_id: str = "visionops-spatial-v1"
    similarity_threshold: float = Field(default=0.94, ge=0.50, le=1.0)
    top_k: int = Field(default=8, ge=2, le=64)
    nlist: int = Field(default=32, ge=4, le=1024)
    m_subquantizers: int = Field(default=8, ge=1, le=64)
    auto_index: bool = True


class VlFunnelPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    root_alias: str = "output"
    parent_dir: str = ""
    target_prompt: str = Field(default="high quality sharp object scene", min_length=1, max_length=500)
    pass1_drop_ratio: float = Field(default=0.70, ge=0.0, le=0.95)
    pass2_min_score: float = Field(default=0.30, ge=0.0, le=1.0)
    use_bf16_fp16: bool = True
    max_images: int = Field(default=1000, ge=1, le=10000)


class RecaptionOcrPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    root_alias: str = "output"
    parent_dir: str = ""
    output_relative_dir: str | None = "recaptions_ocr"
    vlm_endpoint_url: str | None = None
    vlm_model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    max_images: int = Field(default=500, ge=1, le=5000)


class StreamProbePayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    shards_relative_dir: str = Field(min_length=1, max_length=512)
    seed: int = 42
    epoch: int = Field(default=0, ge=0)
    max_samples: int = Field(default=500, ge=1, le=50000)
    prefetch_size: int = Field(default=64, ge=4, le=1024)
    save_checkpoint_name: str | None = "stream_checkpoint.json"


class DistributedHashPayload(BaseModel):
    project_id: str = DEFAULT_PROJECT_ID
    root_alias: str = "output"
    parent_dir: str = ""
    algorithm: Literal["auto", "blake3", "blake2b", "sha256"] = "auto"
    workers: int = Field(default=4, ge=1, le=32)
    prefer_ray: bool = True
    max_files: int = Field(default=5000, ge=1, le=50000)


class BenchmarkPayload(BaseModel):
    profile: Literal["quick", "standard"] = "quick"


def create_v3_scale_router(
    cfg: Settings,
    catalog: MediaCatalog,
    similarity: SimilarityEngine,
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

    @router.get("/api/v1/v3/scale/accelerators")
    def scale_accelerators() -> dict[str, Any]:
        return get_scale_accelerators_status()

    @router.post("/api/v1/v3/scale/metadata-filter")
    def scale_metadata_filter(payload: MetadataFilterPayload) -> dict[str, Any]:
        try:
            rm = catalog.get_root_manager(payload.project_id)
            src_path: Path | None = None
            if payload.source_relative_path:
                src_path = rm.resolve(payload.root_alias, payload.source_relative_path, require_writable=False)
            out_dir: Path | None = None
            if payload.output_relative_dir:
                out_dir = rm.resolve("output", payload.output_relative_dir, require_writable=True)
            return filter_metadata_archive(
                records=payload.records,
                source_path=src_path,
                output_dir=out_dir,
                blocked_domains=payload.blocked_domains,
                min_caption_chars=payload.min_caption_chars,
                min_width=payload.min_width,
                min_height=payload.min_height,
                min_aspect_ratio=payload.min_aspect_ratio,
                max_aspect_ratio=payload.max_aspect_ratio,
                max_pwatermark=payload.max_pwatermark,
                max_punsafe=payload.max_punsafe,
                deduplicate_urls=payload.deduplicate_urls,
            )
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/v3/scale/async-ingest")
    async def scale_async_ingest(payload: AsyncIngestPayload) -> dict[str, Any]:
        try:
            rm = catalog.get_root_manager(payload.project_id)
            out_dir: Path | None = None
            if payload.output_relative_dir:
                out_dir = rm.resolve("output", payload.output_relative_dir, require_writable=True)
            bstore = ContentAddressedBlobStore(_project_artifacts_dir(payload.project_id) / "blob_store")

            # Resolve relative local paths strictly inside approved project roots
            resolved_sources: list[dict[str, Any]] = []
            for item in payload.sources:
                copy_item = dict(item)
                if copy_item.get("relative_path") and not copy_item.get("url"):
                    alias = str(copy_item.get("root_alias") or "output")
                    p = rm.resolve(alias, str(copy_item["relative_path"]), require_writable=False)
                    copy_item["source"] = str(p)
                resolved_sources.append(copy_item)

            return await async_ingest_and_resize_batch(
                sources=resolved_sources,
                blob_store=bstore,
                output_dir=out_dir,
                max_edge=payload.max_edge,
                min_width=payload.min_width,
                min_height=payload.min_height,
                output_format=payload.output_format,
                quality=payload.quality,
                preserve_exif=payload.preserve_exif,
                hash_algorithm=payload.hash_algorithm,
                concurrency=payload.concurrency,
                allow_local_files=payload.allow_local_files,
            )
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/v3/scale/ann-dedup")
    def scale_ann_dedup(payload: AnnDedupPayload) -> dict[str, Any]:
        try:
            if payload.auto_index:
                catalog.scan_directory_streaming(project_id=payload.project_id, root_alias="output", media_type="image")
                similarity.index_catalog_embeddings(
                    project_id=payload.project_id,
                    root_alias="output",
                    embedder_id=payload.embedder_id,
                )
            rows = similarity.load_project_vectors(payload.project_id, embedder_id=payload.embedder_id)
            if not rows:
                return {
                    "backend": "none",
                    "total_vectors": 0,
                    "duplicate_clusters_count": 0,
                    "redundant_count": 0,
                    "redundancy_pct": 0.0,
                    "clusters": [],
                }
            assets = [
                {
                    "asset_id": r["asset_id"],
                    "root_alias": r["root_alias"],
                    "relative_path": r["relative_path"],
                    "sha256": r["sha256"],
                }
                for r in rows
            ]
            vecs = np.stack([r["vector"] for r in rows], axis=0).astype(np.float32)
            return accelerated_ann_dedup(
                assets=assets,
                vectors=vecs,
                similarity_threshold=payload.similarity_threshold,
                top_k=payload.top_k,
                nlist=payload.nlist,
                m_subquantizers=payload.m_subquantizers,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/v3/scale/vl-funnel")
    def scale_vl_funnel(payload: VlFunnelPayload) -> dict[str, Any]:
        try:
            rm = catalog.get_root_manager(payload.project_id)
            entries = rm.scan_images(payload.root_alias, payload.parent_dir, recursive=True, limit=payload.max_images)
            pairs = [(rm.resolve(payload.root_alias, e.relative_path, require_writable=False), e.relative_path) for e in entries]
            return run_dual_pass_vl_funnel(
                image_items=pairs,
                target_prompt=payload.target_prompt,
                pass1_drop_ratio=payload.pass1_drop_ratio,
                pass2_min_score=payload.pass2_min_score,
                models_dir=cfg.models_dir,
                use_bf16_fp16=payload.use_bf16_fp16,
            )
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/v3/scale/recaption-ocr")
    def scale_recaption_ocr(payload: RecaptionOcrPayload) -> dict[str, Any]:
        try:
            rm = catalog.get_root_manager(payload.project_id)
            entries = rm.scan_images(payload.root_alias, payload.parent_dir, recursive=True, limit=payload.max_images)
            pairs = [(rm.resolve(payload.root_alias, e.relative_path, require_writable=False), e.relative_path) for e in entries]
            out_dir: Path | None = None
            if payload.output_relative_dir:
                out_dir = rm.resolve("output", payload.output_relative_dir, require_writable=True)
            return run_local_vlm_recaption_and_ocr(
                image_items=pairs,
                output_dir=out_dir,
                vlm_endpoint_url=payload.vlm_endpoint_url,
                vlm_model_name=payload.vlm_model_name,
            )
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/v3/scale/stream-probe")
    def scale_stream_probe(payload: StreamProbePayload) -> dict[str, Any]:
        try:
            rm = catalog.get_root_manager(payload.project_id)
            sdir = rm.resolve("output", payload.shards_relative_dir, require_writable=False)
            cp_path = (
                _project_artifacts_dir(payload.project_id) / "checkpoints" / Path(payload.save_checkpoint_name).name
                if payload.save_checkpoint_name
                else None
            )
            return probe_shard_stream(
                shards_dir=sdir,
                seed=payload.seed,
                epoch=payload.epoch,
                max_samples=payload.max_samples,
                prefetch_size=payload.prefetch_size,
                checkpoint_path=cp_path,
            )
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/v3/scale/distributed-hash")
    def scale_distributed_hash(payload: DistributedHashPayload) -> dict[str, Any]:
        try:
            rm = catalog.get_root_manager(payload.project_id)
            entries = rm.scan_images(payload.root_alias, payload.parent_dir, recursive=True, limit=payload.max_files)
            paths = [rm.resolve(payload.root_alias, e.relative_path, require_writable=False) for e in entries]
            return run_distributed_hash_profile(
                file_paths=paths,
                algorithm=payload.algorithm,
                workers=payload.workers,
                prefer_ray=payload.prefer_ray,
            )
        except (ValueError, PathSafetyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/v1/v3/scale/benchmark")
    def scale_benchmark(payload: BenchmarkPayload) -> dict[str, Any]:
        try:
            return run_frontier_benchmarks(profile=payload.profile)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return router
