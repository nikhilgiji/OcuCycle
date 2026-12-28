"""Durable background worker executing queued VisionOps jobs (V1/V2 + V3 Million-Scale Streaming)."""

from __future__ import annotations

import logging
import socket
import threading
import time
from dataclasses import asdict
from pathlib import Path

from visionops.config import Settings
from visionops.core.image.transform import ImageTransformConfig, transform_image_batch
from visionops.core.security.guards import configure_pil_decompression_guard
from visionops.core.video.extract import ExtractionConfig, extract_frames
from visionops.core.video.naming import NamingConfig, sanitize_filename_component
from visionops.jobs.store import JobStore
from visionops.storage.catalog import DEFAULT_PROJECT_ID, AssetQueryFilter, MediaCatalog
from visionops.storage.roots import SafeRootManager

logger = logging.getLogger("visionops.worker")


def process_one_job(settings: Settings, store: JobStore, worker_id: str) -> bool:
    configure_pil_decompression_guard()
    store.reconcile_expired_leases()
    job = store.claim_next_job(worker_id=worker_id, lease_seconds=settings.lease_seconds)
    if not job:
        return False

    job_id = job["id"]
    cfg = job["config"]
    project_id = str(job.get("project_id") or cfg.get("project_id") or DEFAULT_PROJECT_ID)

    # Share the same SQLAlchemy engine so SQLite WAL / Postgres stays unified
    catalog = MediaCatalog(settings, engine=store.engine)
    if project_id == DEFAULT_PROJECT_ID:
        roots = SafeRootManager(
            settings.get_roots(),
            allow_local_absolute_paths=settings.allow_local_absolute_paths,
        )
    else:
        roots = catalog.get_root_manager(project_id)

    try:
        op = job["operation"]

        # ------------------------------------------------------------------
        # V3.0 Phase 3C Streaming Background Embedding Indexer (1M+ vectors)
        # ------------------------------------------------------------------
        if op == "similarity.index":
            from visionops.core.similarity.engine import SimilarityEngine
            from visionops.storage.versioning import VersioningStore

            versioning = VersioningStore(settings, catalog)
            sim = SimilarityEngine(settings, catalog, versioning)
            res = sim.index_catalog_embeddings(
                project_id=project_id,
                root_alias=str(cfg.get("root_alias") or "output"),
                parent_dir=str(cfg.get("parent_dir") or ""),
                q=str(cfg.get("q") or ""),
                embedder_id=str(cfg.get("embedder_id") or "visionops-spatial-v1"),
                chunk_size=int(cfg.get("chunk_size") or 250),
                force_recompute=bool(cfg.get("force_recompute", False)),
                is_cancelled=lambda: store.is_cancel_requested(job_id),
                on_progress=lambda cur, tot: store.update_progress(
                    job_id, cur, tot, lease_seconds=settings.lease_seconds
                ),
            )
            store.mark_completed(job_id, res)
            return True

        # ------------------------------------------------------------------
        # V3.0 Streaming Catalog Indexer (Millions of files in O(1) RAM)
        # ------------------------------------------------------------------
        if op == "catalog.scan":
            res = catalog.scan_directory_streaming(
                project_id=project_id,
                root_alias=str(cfg.get("root_alias") or "output"),
                media_type=str(cfg.get("media_type") or "all"),
                relative_dir=str(cfg.get("relative_dir") or ""),
                batch_size=int(cfg.get("batch_size") or settings.catalog_scan_batch_size),
                prune_deleted=bool(cfg.get("prune_deleted", True)),
                is_cancelled=lambda: store.is_cancel_requested(job_id),
                on_progress=lambda cur, tot: store.update_progress(
                    job_id, cur, tot, lease_seconds=settings.lease_seconds
                ),
            )
            if res.get("status") == "cancelled":
                store.mark_cancelled(job_id)
            else:
                if bool(cfg.get("auto_score", False)):
                    try:
                        from visionops.core.analytics.duckdb_engine import CatalogAnalyticsEngine
                        from visionops.core.similarity.engine import SimilarityEngine
                        from visionops.storage.versioning import VersioningStore

                        sim_eng = SimilarityEngine(settings, catalog, VersioningStore(settings, catalog))
                        an_eng = CatalogAnalyticsEngine(settings, catalog, sim_eng)
                        res["auto_quality"] = an_eng.score_project_quality(
                            project_id=project_id,
                            root_alias=str(cfg.get("root_alias") or "output"),
                        )
                    except Exception as exc:
                        res["auto_quality_error"] = str(exc)
                store.mark_completed(job_id, res)
            return True

        if op == "catalog.auto_score":
            from visionops.core.analytics.duckdb_engine import CatalogAnalyticsEngine
            from visionops.core.similarity.engine import SimilarityEngine
            from visionops.storage.versioning import VersioningStore

            sim_eng = SimilarityEngine(settings, catalog, VersioningStore(settings, catalog))
            an_eng = CatalogAnalyticsEngine(settings, catalog, sim_eng)
            res = an_eng.score_project_quality(
                project_id=project_id,
                root_alias=str(cfg.get("root_alias") or "output"),
                max_samples=int(cfg.get("max_samples") or 50_000),
                run_id=cfg.get("run_id"),
            )
            store.mark_completed(job_id, res)
            return True

        # ------------------------------------------------------------------
        # V3.0 Million-Scale Catalog-Backed Streaming Image Transform
        # ------------------------------------------------------------------
        if op == "catalog.batch_transform":
            input_alias = str(cfg.get("input_root_alias") or "output")
            output_alias = str(cfg.get("output_root_alias") or "output")
            output_subdir = (
                cfg.get("output_absolute_dir") if settings.allow_local_absolute_paths else None
            ) or str(cfg.get("output_relative_dir") or f"batch_img_{job_id[:8]}")
            base_output_dir = roots.resolve(output_alias, output_subdir, require_writable=True)

            flt = AssetQueryFilter(
                project_id=project_id,
                root_alias=input_alias,
                media_type="image",
                parent_dir=str(cfg.get("parent_dir") or ""),
                include_subfolders=bool(cfg.get("include_subfolders", True)),
                q=str(cfg.get("q") or ""),
                extension=str(cfg.get("extension") or ""),
            )
            chunk_size = max(10, min(int(cfg.get("chunk_size", 250)), 2000))
            total_expected = catalog.count_matching(flt)
            t_cfg = ImageTransformConfig(
                resize_mode=cfg.get("resize_mode", "none"),
                width=cfg.get("width"),
                height=cfg.get("height"),
                rotate_deg=int(cfg.get("rotate_deg", 0)),
                flip_horizontal=bool(cfg.get("flip_horizontal", False)),
                flip_vertical=bool(cfg.get("flip_vertical", False)),
                color_mode=cfg.get("color_mode", "keep"),
                output_format=cfg.get("output_format", "jpg"),
                quality=int(cfg.get("quality", 90)),
            )

            processed = 0
            chunks_done = 0
            last_asset_id = 0
            t0 = time.perf_counter()

            for chunk in catalog.iter_asset_chunks(flt, chunk_size=chunk_size):
                if store.is_cancel_requested(job_id):
                    store.mark_cancelled(job_id)
                    return True
                resolved_sources: list[tuple[Path, str]] = []
                for item in chunk:
                    rel_src = str(item["relative_path"])
                    src_p = roots.resolve(input_alias, rel_src, require_writable=False)
                    if src_p.exists() and src_p.is_file():
                        resolved_sources.append((src_p, rel_src))
                if resolved_sources:
                    res = transform_image_batch(
                        sources=resolved_sources,
                        output_dir=base_output_dir,
                        config=t_cfg,
                        is_cancelled=lambda: store.is_cancel_requested(job_id),
                    )
                    processed += int(res["total_images_processed"])
                last_asset_id = int(chunk[-1]["id"])
                chunks_done += 1
                store.update_progress(job_id, processed, total_expected, lease_seconds=settings.lease_seconds)

            elapsed = round(time.perf_counter() - t0, 4)
            store.mark_completed(
                job_id,
                {
                    "project_id": project_id,
                    "total_images_processed": processed,
                    "total_matched": total_expected,
                    "chunks_processed": chunks_done,
                    "last_asset_id": last_asset_id,
                    "elapsed_seconds": elapsed,
                    "throughput_per_sec": round(processed / elapsed, 2) if elapsed > 0 else 0.0,
                    "output_root_alias": output_alias,
                    "output_relative_dir": output_subdir,
                },
            )
            return True

        # ------------------------------------------------------------------
        # V3.0 Million-Scale Catalog-Backed Streaming Video Extraction
        # ------------------------------------------------------------------
        if op == "catalog.batch_extract":
            input_alias = str(cfg.get("input_root_alias") or "input")
            output_alias = str(cfg.get("output_root_alias") or "output")
            output_subdir = str(cfg.get("output_relative_dir") or f"batch_vid_{job_id[:8]}")
            base_output_dir = roots.resolve(output_alias, output_subdir, require_writable=True)

            flt = AssetQueryFilter(
                project_id=project_id,
                root_alias=input_alias,
                media_type="video",
                parent_dir=str(cfg.get("parent_dir") or ""),
                include_subfolders=bool(cfg.get("include_subfolders", True)),
                q=str(cfg.get("q") or ""),
                extension=str(cfg.get("extension") or ""),
            )
            total_videos = catalog.count_matching(flt)
            extract_cfg = ExtractionConfig(
                mode=cfg.get("mode", "every_nth"),
                every_nth=int(cfg.get("every_nth", 10)),
                target_fps=float(cfg.get("target_fps", 2.0)),
                offset=int(cfg.get("offset", 0)),
                naming=NamingConfig(
                    prefix=str(cfg.get("prefix", "")),
                    zero_pad=int(cfg.get("zero_pad", 5)),
                    image_format=str(cfg.get("image_format", "jpg")),
                ),
            )
            videos_done = 0
            total_frames = 0
            t0 = time.perf_counter()

            for chunk in catalog.iter_asset_chunks(flt, chunk_size=50):
                for item in chunk:
                    if store.is_cancel_requested(job_id):
                        store.mark_cancelled(job_id)
                        return True
                    rel_src = str(item["relative_path"])
                    src_path = roots.resolve(input_alias, rel_src, require_writable=False)
                    if not src_path.exists() or not src_path.is_file():
                        continue
                    target_dir = base_output_dir / sanitize_filename_component(src_path.stem)
                    res = extract_frames(
                        source_path=src_path,
                        source_relative_path=rel_src,
                        output_dir=target_dir,
                        config=extract_cfg,
                        is_cancelled=lambda: store.is_cancel_requested(job_id),
                    )
                    videos_done += 1
                    total_frames += res.frames_extracted
                    store.update_progress(job_id, videos_done, total_videos, lease_seconds=settings.lease_seconds)

            store.mark_completed(
                job_id,
                {
                    "project_id": project_id,
                    "total_videos": videos_done,
                    "total_frames_extracted": total_frames,
                    "elapsed_seconds": round(time.perf_counter() - t0, 4),
                    "output_root_alias": output_alias,
                    "output_relative_dir": output_subdir,
                },
            )
            return True

        # ------------------------------------------------------------------
        # Existing V1/V2 Operations (100% Backward Compatible)
        # ------------------------------------------------------------------
        if op == "image.transform":
            input_alias = cfg.get("input_root_alias", "output")
            output_alias = cfg.get("output_root_alias", "output")
            output_subdir = (cfg.get("output_absolute_dir") if settings.allow_local_absolute_paths else None) or cfg.get("output_relative_dir", f"img_run_{job_id[:8]}")
            source_paths: list[str] = cfg["source_paths"]
            base_output_dir = roots.resolve(output_alias, output_subdir, require_writable=True)

            resolved_sources = [
                (roots.resolve(input_alias, rel_src, require_writable=False), rel_src)
                for rel_src in source_paths
            ]
            t_cfg = ImageTransformConfig(
                resize_mode=cfg.get("resize_mode", "none"),
                width=cfg.get("width"),
                height=cfg.get("height"),
                rotate_deg=int(cfg.get("rotate_deg", 0)),
                flip_horizontal=bool(cfg.get("flip_horizontal", False)),
                flip_vertical=bool(cfg.get("flip_vertical", False)),
                color_mode=cfg.get("color_mode", "keep"),
                output_format=cfg.get("output_format", "jpg"),
                quality=int(cfg.get("quality", 90)),
            )
            res = transform_image_batch(
                sources=resolved_sources,
                output_dir=base_output_dir,
                config=t_cfg,
                is_cancelled=lambda: store.is_cancel_requested(job_id),
                on_progress=lambda cur, tot: store.update_progress(job_id, cur, tot, lease_seconds=settings.lease_seconds),
            )
            store.mark_completed(
                job_id,
                {
                    "total_images_processed": res["total_images_processed"],
                    "elapsed_seconds": res["elapsed_seconds"],
                    "output_root_alias": output_alias,
                    "output_relative_dir": output_subdir,
                },
            )
            return True

        if op == "plugin.run":
            from visionops.core.plugins.registry import PluginRegistry

            operator_name = str(cfg.get("operator_name") or "").strip()
            params = dict(cfg.get("params") or {})
            timeout_sec = int(cfg.get("timeout_seconds", 60))
            in_root = Path(roots.get_root("input").path).resolve()
            out_root = Path(roots.get_root("output").path).resolve()
            if project_id == DEFAULT_PROJECT_ID:
                art_root = settings.state_dir.resolve()
            else:
                proj = catalog.get_project(project_id)
                art_root = Path(str((proj or {}).get("artifacts_root_path") or settings.state_dir)).resolve()
            store.update_progress(job_id, 0, 1, lease_seconds=max(settings.lease_seconds, timeout_sec + 10))
            reg = PluginRegistry(timeout_seconds=timeout_sec)
            res = reg.run_operator(
                operator_name=operator_name,
                params=params,
                project_id=project_id,
                input_root=in_root,
                output_root=out_root,
                artifacts_root=art_root,
                timeout_seconds=timeout_sec,
            )
            store.update_progress(job_id, 1, 1, lease_seconds=settings.lease_seconds)
            store.mark_completed(job_id, res)
            return True

        if op != "video.extract":
            raise ValueError(f"Unsupported operation: {op!r}")

        input_alias = cfg.get("input_root_alias", "input")
        output_alias = cfg.get("output_root_alias", "output")
        output_subdir = (cfg.get("output_absolute_dir") if settings.allow_local_absolute_paths else None) or cfg.get("output_relative_dir", f"run_{job_id[:8]}")
        source_paths = cfg["source_paths"]

        base_output_dir = roots.resolve(output_alias, output_subdir, require_writable=True)
        naming_raw = cfg.get("naming", {})
        merge_single = bool(cfg.get("merge_into_single_folder", False))
        extract_cfg = ExtractionConfig(
            mode=cfg.get("mode", "every_nth"),
            every_nth=int(cfg.get("every_nth", 10)),
            target_fps=float(cfg.get("target_fps", 2.0)),
            offset=int(cfg.get("offset", 0)),
            naming=NamingConfig(
                prefix=naming_raw.get("prefix", ""),
                suffix=naming_raw.get("suffix", ""),
                zero_pad=int(naming_raw.get("zero_pad", 5)),
                start_index=int(naming_raw.get("start_index", 0)),
                include_source_stem=True if (merge_single and len(source_paths) > 1) else bool(naming_raw.get("include_source_stem", True)),
                image_format=naming_raw.get("image_format", "jpg"),
            ),
        )

        results = []
        total_frames = 0
        t0 = time.perf_counter()

        for idx, rel_src in enumerate(source_paths):
            if store.is_cancel_requested(job_id):
                store.mark_cancelled(job_id)
                return True

            src_path = roots.resolve(input_alias, rel_src, require_writable=False)
            target_dir = (
                base_output_dir / sanitize_filename_component(src_path.stem)
                if (len(source_paths) > 1 and not merge_single)
                else base_output_dir
            )
            res = extract_frames(
                source_path=src_path,
                source_relative_path=rel_src,
                output_dir=target_dir,
                config=extract_cfg,
                is_cancelled=lambda: store.is_cancel_requested(job_id),
                append_manifest=(merge_single and idx > 0),
            )
            results.append(asdict(res))
            total_frames += res.frames_extracted
            store.update_progress(job_id, idx + 1, len(source_paths), lease_seconds=settings.lease_seconds)

        store.mark_completed(
            job_id,
            {
                "total_videos": len(source_paths),
                "total_frames_extracted": total_frames,
                "elapsed_seconds": round(time.perf_counter() - t0, 4),
                "output_root_alias": output_alias,
                "output_relative_dir": output_subdir,
                "merge_into_single_folder": merge_single,
                "items": results,
            },
        )
    except InterruptedError:
        store.mark_cancelled(job_id)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Job %s failed", job_id)
        store.mark_failed(job_id, str(exc))

    return True


def run_worker_loop(settings: Settings, stop_event: threading.Event | None = None) -> None:
    configure_pil_decompression_guard()
    settings.ensure_local_dirs()
    store = JobStore(database_url=settings.effective_database_url)
    worker_id = f"{socket.gethostname()}-{int(time.time())}"
    logger.info("VisionOps worker %s started (db=%s)", worker_id, settings.effective_database_url)

    while stop_event is None or not stop_event.is_set():
        did_work = process_one_job(settings, store, worker_id)
        if not did_work:
            if stop_event is not None:
                stop_event.wait(settings.worker_poll_seconds)
            else:
                time.sleep(settings.worker_poll_seconds)
    logger.info("VisionOps worker %s stopped cleanly", worker_id)
