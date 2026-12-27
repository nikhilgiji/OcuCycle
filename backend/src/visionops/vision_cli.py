"""Unified `vision` CLI for VisionOps Studio × VisionVCS (Apache-2.0 · Frontier Lab Data Engine).

Supports local workspace & CI automation across:
  - status, projects (list / create), scan
  - blobs ingest, fsck, gc (--dry-run default)
  - sample-video (motion-gated), redact (PII face/plate), dedup (SemDeDup coreset)
  - export shards (WebDataset .tar + Polars Parquet + formula-safe CSV + SQLite)
  - audit label-noise, eval regression, eval flicker, eval parity (with CI exit codes)
  - arena export (DPO / RLHF-V JSONL)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from visionops.benchmarks.suite import run_frontier_benchmarks
from visionops.config import Settings
from visionops.core.curation.frontier import extract_motion_gated_keyframes, sample_semdedup_coreset
from visionops.core.curation.mixtures import compute_slice_histograms
from visionops.core.curation.pii_redaction import redact_images_pii_batch
from visionops.core.curation.scale_accelerators import (
    accelerated_ann_dedup,
    run_dual_pass_vl_funnel,
    run_local_vlm_recaption_and_ocr,
)
from visionops.core.curation.scale_ingest import filter_metadata_archive
from visionops.core.curation.sft_rlhf import (
    build_multimodal_sft_dataset,
    build_rlvr_grpo_and_bon_dataset,
    validate_sft_dataset,
)
from visionops.core.evaluation.frontier_eval import (
    audit_label_noise,
    audit_quantization_parity,
    evaluate_slice_regression,
    mine_temporal_flicker,
)
from visionops.core.evaluation.preference_arena import PreferenceArenaStore
from visionops.core.similarity.engine import SimilarityEngine
from visionops.storage.catalog import DEFAULT_PROJECT_ID, MediaCatalog
from visionops.storage.episodes import EpisodeStore
from visionops.storage.sharding import ContentAddressedBlobStore, export_webdataset_shards
from visionops.storage.streaming_and_ray import get_scale_accelerators_status, probe_shard_stream, run_distributed_hash_profile
from visionops.storage.vcs import VisionVCSRepo
from visionops.storage.versioning import VersioningStore


def _build_settings(args: argparse.Namespace) -> Settings:
    kwargs: dict[str, Any] = {}
    if getattr(args, "input_root", None):
        kwargs["input_root"] = Path(args.input_root)
    if getattr(args, "output_root", None):
        kwargs["output_root"] = Path(args.output_root)
    if getattr(args, "state_dir", None):
        kwargs["state_dir"] = Path(args.state_dir)
    cfg = Settings(**kwargs)
    cfg.ensure_local_dirs()
    return cfg


def _artifacts_dir(cfg: Settings, catalog: MediaCatalog, project_id: str) -> Path:
    if project_id == DEFAULT_PROJECT_ID:
        d = cfg.state_dir.resolve()
    else:
        proj = catalog.get_project(project_id)
        if not proj:
            raise SystemExit(f"Error: Unknown project {project_id!r}")
        d = Path(proj["artifacts_root_path"]).resolve()
    d.mkdir(parents=True, exist_ok=True)
    return d


def _load_json_file(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _emit(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, sort_keys=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vision",
        description="VisionOps Studio × VisionVCS — Pure Apache-2.0 Frontier Vision Data Engine CLI",
    )
    parser.add_argument("--project", default=DEFAULT_PROJECT_ID, help="Active project ID/slug (default: 'default')")
    parser.add_argument("--input-root", default=None, help="Override input root path")
    parser.add_argument("--output-root", default=None, help="Override output root path")
    parser.add_argument("--state-dir", default=None, help="Override state directory path")

    sub = parser.add_subparsers(dest="command", required=True)

    # status
    sub.add_parser("status", help="Show workspace projects, catalog stats, and blob store health")

    # projects
    proj_p = sub.add_parser("projects", help="Manage isolated local projects")
    proj_sub = proj_p.add_subparsers(dest="proj_cmd", required=True)
    proj_sub.add_parser("list", help="List all local projects")
    pc = proj_sub.add_parser("create", help="Create a new isolated local project")
    pc.add_argument("name", help="Project display name")
    pc.add_argument("--description", default="", help="Optional project description")
    pc.add_argument("--slug", default=None, help="Optional custom slug")

    # scan
    sc_p = sub.add_parser("scan", help="Streaming directory scan into SQLite WAL catalog")
    sc_p.add_argument("--root", choices=["output", "input"], default="output")
    sc_p.add_argument("--media-type", choices=["image", "video", "all"], default="all")
    sc_p.add_argument("--dir", default="", dest="relative_dir")

    # blobs
    bl_p = sub.add_parser("blobs", help="Content-addressed blob store commands")
    bl_sub = bl_p.add_subparsers(dest="blobs_cmd", required=True)
    bi = bl_sub.add_parser("ingest", help="Ingest images into deduplicated content-addressed blob store")
    bi.add_argument("--root", choices=["output", "input"], default="output")
    bi.add_argument("--dir", default="", dest="parent_dir")
    bi.add_argument("--algo", choices=["auto", "blake3", "blake2b", "sha256"], default="auto")

    # fsck & gc
    sub.add_parser("fsck", help="Verify checksum integrity of every blob in the project store")
    gc_p = sub.add_parser("gc", help="Mark-and-sweep garbage collection (dry-run by default)")
    gc_p.add_argument("--apply", action="store_true", help="Actually delete unreferenced orphan blobs")

    # sample-video (F114)
    sv_p = sub.add_parser("sample-video", help="Motion-gated & sharpness-filtered keyframe extraction (F114)")
    sv_p.add_argument("video", type=Path, help="Path to source video file")
    sv_p.add_argument("--output", "-o", type=Path, required=True, help="Output directory for keyframes")
    sv_p.add_argument("--motion-threshold", type=float, default=0.04)
    sv_p.add_argument("--blur-threshold", type=float, default=15.0)
    sv_p.add_argument("--min-gap", type=int, default=3)
    sv_p.add_argument("--max-keyframes", type=int, default=300)
    sv_p.add_argument("--format", choices=["jpg", "png", "webp"], default="jpg")

    # redact (F116)
    rd_p = sub.add_parser("redact", help="Deterministic PII face/license-plate redaction + audit receipt (F116)")
    rd_p.add_argument("input_dir", type=Path, help="Folder of images to redact")
    rd_p.add_argument("--output", "-o", type=Path, required=True, help="Output folder for redacted images & receipt")
    rd_p.add_argument("--style", choices=["gaussian_blur", "pixelate", "solid_black"], default="gaussian_blur")
    rd_p.add_argument("--no-faces", action="store_true")
    rd_p.add_argument("--no-plates", action="store_true")

    # dedup (F115)
    dd_p = sub.add_parser("dedup", help="SemDeDup + cluster-balanced coreset sampling over project embeddings (F115)")
    dd_p.add_argument("--threshold", type=float, default=0.96)
    dd_p.add_argument("--clusters", type=int, default=8)
    dd_p.add_argument("--target-size", type=int, default=100)
    dd_p.add_argument("--output", "-o", type=Path, default=None, help="Optional JSON manifest path")

    # histograms (F122)
    hg_p = sub.add_parser("histograms", help="Compute lighting, aspect-ratio, resolution & object-size histograms (F122)")
    hg_p.add_argument("--root", choices=["output", "input"], default="output")
    hg_p.add_argument("--dir", default="", dest="parent_dir")
    hg_p.add_argument("--annotations", type=Path, default=None, help="Optional JSON list of box annotations")

    # export shards (F050/F052/F053)
    ex_p = sub.add_parser("export", help="High-speed dataset export commands")
    ex_sub = ex_p.add_subparsers(dest="export_cmd", required=True)
    sh_p = ex_sub.add_parser("shards", help="Pack images into sequential WebDataset (.tar) + Parquet/CSV/SQLite")
    sh_p.add_argument("--root", choices=["output", "input"], default="output")
    sh_p.add_argument("--dir", default="", dest="parent_dir")
    sh_p.add_argument("--output", "-o", type=Path, required=True)
    sh_p.add_argument("--split", default="train")
    sh_p.add_argument("--shard-size-mb", type=float, default=100.0)
    sh_p.add_argument("--algo", choices=["auto", "blake3", "blake2b", "sha256"], default="auto")
    sh_p.add_argument("--no-dedup", action="store_true")

    # audit label-noise (F121)
    au_p = sub.add_parser("audit", help="Dataset & annotation quality audits")
    au_sub = au_p.add_subparsers(dest="audit_cmd", required=True)
    ln_p = au_sub.add_parser("label-noise", help="Audit GT labels vs. teacher/reference predictions (F121)")
    ln_p.add_argument("--gt", type=Path, required=True)
    ln_p.add_argument("--preds", type=Path, required=True)
    ln_p.add_argument("--iou-match", type=float, default=0.50)

    # eval regression / flicker / parity (F130 / F131 / F133)
    ev_p = sub.add_parser("eval", help="Post-training evaluation & CI gates")
    ev_sub = ev_p.add_subparsers(dest="eval_cmd", required=True)

    rg_p = ev_sub.add_parser("regression", help="Slice-by-slice Model A vs. Model B regression matrix (F130)")
    rg_p.add_argument("--gt", type=Path, required=True)
    rg_p.add_argument("--baseline", type=Path, required=True)
    rg_p.add_argument("--candidate", type=Path, required=True)
    rg_p.add_argument("--max-f1-drop", type=float, default=0.02)

    fl_p = ev_sub.add_parser("flicker", help="Mine temporal video blink-out & class-flip frames (F131)")
    fl_p.add_argument("--frames", type=Path, required=True)
    fl_p.add_argument("--iou-track", type=float, default=0.45)

    pr_p = ev_sub.add_parser("parity", help="FP32 vs. FP16/INT8 quantization parity CI gate (F133)")
    pr_p.add_argument("--fp32", type=Path, required=True)
    pr_p.add_argument("--quantized", type=Path, required=True)
    pr_p.add_argument("--gt", type=Path, default=None)
    pr_p.add_argument("--max-iou-drift", type=float, default=0.08)
    pr_p.add_argument("--min-match-rate", type=float, default=0.90)

    # arena export & audit (F132)
    ar_p = sub.add_parser("arena", help="Pairwise Model-A vs. Model-B RLHF/DPO/KTO Preference Arena (F132)")
    ar_sub = ar_p.add_subparsers(dest="arena_cmd", required=True)
    ae_p = ar_sub.add_parser("export", help="Export preferences to VisionOps DPO, TRL DPO, KTO, or Reward-Model JSONL")
    ae_p.add_argument("--output", "-o", type=Path, required=True)
    ae_p.add_argument("--include-ties", action="store_true")
    ae_p.add_argument("--format", choices=["visionops_dpo", "trl_dpo", "kto", "reward_model"], default="visionops_dpo")
    ar_sub.add_parser("audit", help="Audit preference dataset for position bias, verbosity bias, IAA kappa & cycles")

    # Multimodal SFT & Hygiene Gate (F123)
    sft_p = sub.add_parser("sft", help="Multimodal SFT packager (Qwen-VL/ShareGPT/LLaVA) & hygiene gate (F123)")
    sft_sub = sft_p.add_subparsers(dest="sft_cmd", required=True)
    sft_e = sft_sub.add_parser("export", help="Export VisionVCS ref or samples JSON into Multimodal SFT JSONL")
    sft_e.add_argument("--from-vcs", default=None, help="VisionVCS ref (e.g. HEAD, v1.0.0, or INDEX)")
    sft_e.add_argument("--samples", type=Path, default=None, help="JSON file of sample records")
    sft_e.add_argument("--output", "-o", type=Path, required=True)
    sft_e.add_argument("--format", choices=["openai_messages", "sharegpt", "llava"], default="openai_messages")
    sft_e.add_argument("--task", choices=["grounding", "caption", "mixed"], default="grounding")
    sft_e.add_argument("--coords", choices=["norm_1000", "pixel"], default="norm_1000")
    sft_v = sft_sub.add_parser("validate", help="Pre-SFT hygiene & contamination CI gate (exits 2 on FAIL)")
    sft_v.add_argument("sft_jsonl", type=Path)
    sft_v.add_argument("--eval-jsonl", type=Path, default=None)
    sft_v.add_argument("--max-tokens", type=int, default=4096)

    # Verifiable RLVR / GRPO & Best-of-N Builder (F135)
    rl_p = sub.add_parser("rlvr", help="Verifiable RLVR / GRPO & Best-of-N rejection sampling builder (F135)")
    rl_sub = rl_p.add_subparsers(dest="rlvr_cmd", required=True)
    rl_b = rl_sub.add_parser("build", help="Score rollouts with verifiable visual rewards -> BoN SFT + GRPO + Auto-DPO")
    rl_b.add_argument("rollouts_json", type=Path)
    rl_b.add_argument("--output", "-o", type=Path, required=True)
    rl_b.add_argument("--min-bon-reward", type=float, default=0.70)
    rl_b.add_argument("--min-dpo-margin", type=float, default=0.25)

    # Git-Style VisionVCS commands (Wave 2: F020/F021/F030/F060/F070)
    add_p = sub.add_parser("add", help="Stage a directory of media files into VisionVCS CAS index (F020)")
    add_p.add_argument("path", type=Path, nargs="?", default=None, help="Directory to stage (defaults to project output root)")
    add_p.add_argument("--prefix", default="", help="Optional logical path prefix")
    add_p.add_argument("--split", choices=["train", "val", "test"], default=None)
    add_p.add_argument("--algo", choices=["auto", "blake3", "blake2b", "sha256"], default="auto")

    cm_p = sub.add_parser("commit", help="Create an atomic immutable VisionVCS commit (F020)")
    cm_p.add_argument("-m", "--message", required=True, help="Commit message")
    cm_p.add_argument("--author", default="local")
    cm_p.add_argument("--allow-empty", action="store_true")

    lg_p = sub.add_parser("log", help="Show VisionVCS commit ancestry log (F021)")
    lg_p.add_argument("--ref", default="HEAD")
    lg_p.add_argument("--limit", type=int, default=20)

    tg_p = sub.add_parser("tag", help="Create or list immutable VisionVCS release tags (F021)")
    tg_p.add_argument("name", nargs="?", default=None, help="Tag name (omit to list all tags)")
    tg_p.add_argument("--ref", default="HEAD")
    tg_p.add_argument("-m", "--message", default="")

    df_p = sub.add_parser("diff", help="Semantic diff between two commits/refs or HEAD vs INDEX (F060)")
    df_p.add_argument("from_ref", nargs="?", default="HEAD")
    df_p.add_argument("to_ref", nargs="?", default="INDEX")
    df_p.add_argument("--iou", type=float, default=0.50)

    co_p = sub.add_parser("checkout", help="Materialize a commit/tag/branch to an output directory (F021)")
    co_p.add_argument("ref", help="Branch, tag, commit hash, or HEAD~N")
    co_p.add_argument("--output", "-o", type=Path, default=None, help="Target directory for materialization")
    co_p.add_argument("--mode", choices=["full", "metadata_only", "split"], default="full")
    co_p.add_argument("--split", choices=["train", "val", "test"], default=None)
    co_p.add_argument("--detach", action="store_true")

    rv_p = sub.add_parser("revert", help="Create a safe inverse commit undoing a target commit (F021)")
    rv_p.add_argument("ref")
    rv_p.add_argument("--author", default="local")

    rs_p = sub.add_parser("reset", help="Audited reset of branch HEAD to a target ref (F021)")
    rs_p.add_argument("ref")
    rs_p.add_argument("--mode", choices=["soft", "mixed", "hard"], default="hard")
    rs_p.add_argument("--reason", default="cli audited reset")

    br_p = sub.add_parser("branch", help="List, create, or delete VisionVCS dataset branches (F070)")
    br_sub = br_p.add_subparsers(dest="branch_cmd", required=True)
    br_sub.add_parser("list", help="List branches")
    brc = br_sub.add_parser("create", help="Create a branch")
    brc.add_argument("name")
    brc.add_argument("--from", dest="from_ref", default="HEAD")
    brd = br_sub.add_parser("delete", help="Delete a branch")
    brd.add_argument("name")

    sw_p = sub.add_parser("switch", help="Switch active VisionVCS branch (F070)")
    sw_p.add_argument("name")

    mg_p = sub.add_parser("merge", help="Fast-forward or 3-way merge a source branch/ref into HEAD (F070)")
    mg_p.add_argument("source_ref", help="Source branch/tag/commit to merge")
    mg_p.add_argument("--author", default="local")
    mg_p.add_argument("-m", "--message", default=None)

    # Multi-Camera Synchronized Episodes (F011)
    ep_p = sub.add_parser("episodes", help="Multi-camera synchronized robotics/AV episodes (F011)")
    ep_sub = ep_p.add_subparsers(dest="ep_cmd", required=True)
    ep_sub.add_parser("list", help="List episodes in the active project")
    epc = ep_sub.add_parser("create", help="Create & temporally align an episode from a JSON spec")
    epc.add_argument("spec_json", type=Path, help="JSON file describing name, sync_tolerance_ms, and cameras")
    eps = ep_sub.add_parser("split", help="Group-aware leakage-free episode train/val/test split")
    eps.add_argument("--seed", type=int, default=42)
    eps.add_argument("--train", type=float, default=0.70)
    eps.add_argument("--val", type=float, default=0.20)
    eps.add_argument("--test", type=float, default=0.10)

    # Wave 3 Scale & Accelerators CLI (F010/F013/F051/F111/F112/F113)
    sub.add_parser("accelerators", help="Show installed Apache-2.0 scale accelerators (Polars/FAISS/Ray/etc.)")

    mf_p = sub.add_parser("filter-meta", help="Metadata-first pre-download archive filter (F010)")
    mf_p.add_argument("archive", type=Path, help="Parquet, CSV, JSONL, or JSON metadata archive")
    mf_p.add_argument("--output", "-o", type=Path, default=None, help="Output dir for filtered Parquet + JSONL")
    mf_p.add_argument("--min-caption", type=int, default=5)
    mf_p.add_argument("--min-res", type=int, default=128)

    vl_p = sub.add_parser("vl-funnel", help="Dual-Pass Vision-Language curation funnel (F111)")
    vl_p.add_argument("--root", choices=["output", "input"], default="output")
    vl_p.add_argument("--dir", default="", dest="parent_dir")
    vl_p.add_argument("--prompt", default="high quality clear object scene")
    vl_p.add_argument("--drop-ratio", type=float, default=0.70)

    rc_p = sub.add_parser("recaption", help="Local VLM / offline dense recaptioning + text/watermark OCR (F113)")
    rc_p.add_argument("--root", choices=["output", "input"], default="output")
    rc_p.add_argument("--dir", default="", dest="parent_dir")
    rc_p.add_argument("--output", "-o", type=Path, default=None)
    rc_p.add_argument("--vlm-url", default=None, help="Optional local vLLM/SGLang OpenAI-compatible URL")

    sp_p = sub.add_parser("stream-probe", help="Benchmark crash-resumable WebDataset shard streaming (F051)")
    sp_p.add_argument("shards_dir", type=Path)
    sp_p.add_argument("--seed", type=int, default=42)
    sp_p.add_argument("--max-samples", type=int, default=500)
    sp_p.add_argument("--checkpoint", type=Path, default=None)

    dh_p = sub.add_parser("dist-hash", help="Ray Data / parallel multi-core file hash profiler (F013)")
    dh_p.add_argument("directory", type=Path)
    dh_p.add_argument("--workers", type=int, default=4)
    dh_p.add_argument("--algo", choices=["auto", "blake3", "blake2b", "sha256"], default="auto")

    bm_p = sub.add_parser("benchmark", help="Run real-hardware speed, latency & RSS benchmark suite (Section 9)")
    bm_p.add_argument("--profile", choices=["quick", "standard"], default="quick")
    bm_p.add_argument("--output", "-o", type=Path, default=None, help="Optional JSON report path")
    bm_p.add_argument("--markdown", "-m", type=Path, default=None, help="Optional Markdown report path")

    return parser


def run_cli(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = _build_settings(args)
    catalog = MediaCatalog(cfg)
    pid = str(args.project or DEFAULT_PROJECT_ID)

    if args.command == "status":
        projects = catalog.list_projects()
        stats = catalog.get_stats(pid)
        art_dir = _artifacts_dir(cfg, catalog, pid)
        bstore = ContentAddressedBlobStore(art_dir / "blob_store")
        vcs = VisionVCSRepo(art_dir / "visionvcs", blob_store=bstore)
        _emit(
            {
                "active_project": pid,
                "projects_count": len(projects),
                "catalog": stats,
                "blob_store": bstore.fsck(),
                "vcs": vcs.status(),
            }
        )
        return 0

    if args.command == "projects":
        if args.proj_cmd == "list":
            items = catalog.list_projects()
            _emit({"count": len(items), "items": items})
            return 0
        if args.proj_cmd == "create":
            proj = catalog.create_project(args.name, slug=args.slug, description=args.description)
            _emit({"project": proj})
            return 0

    if args.command == "scan":
        res = catalog.scan_directory_streaming(
            project_id=pid,
            root_alias=args.root,
            media_type=args.media_type,
            relative_dir=args.relative_dir,
            batch_size=cfg.catalog_scan_batch_size,
        )
        _emit(res)
        return 0

    if args.command == "blobs" and args.blobs_cmd == "ingest":
        rm = catalog.get_root_manager(pid)
        entries = rm.scan_images(args.root, args.parent_dir, recursive=True, limit=50000)
        pairs = [(rm.resolve(args.root, e.relative_path, require_writable=False), e.relative_path) for e in entries]
        bstore = ContentAddressedBlobStore(_artifacts_dir(cfg, catalog, pid) / "blob_store")
        _emit(bstore.ingest_files(pairs, algorithm=args.algo))
        return 0

    if args.command == "fsck":
        bstore = ContentAddressedBlobStore(_artifacts_dir(cfg, catalog, pid) / "blob_store")
        res = bstore.fsck()
        _emit(res)
        return 0 if res["healthy"] else 1

    if args.command == "gc":
        bstore = ContentAddressedBlobStore(_artifacts_dir(cfg, catalog, pid) / "blob_store")
        _emit(bstore.gc(dry_run=not args.apply))
        return 0

    if args.command == "sample-video":
        res = extract_motion_gated_keyframes(
            video_path=args.video.resolve(),
            output_dir=args.output.resolve(),
            motion_threshold=args.motion_threshold,
            blur_threshold=args.blur_threshold,
            min_frame_gap=args.min_gap,
            max_keyframes=args.max_keyframes,
            image_format=args.format,
        )
        _emit(res)
        return 0

    if args.command == "redact":
        in_dir = args.input_dir.resolve()
        pairs = [
            (p, p.relative_to(in_dir).as_posix())
            for p in sorted(in_dir.rglob("*"))
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        ]
        res = redact_images_pii_batch(
            items=pairs,
            output_dir=args.output.resolve(),
            detect_faces=not args.no_faces,
            detect_plates=not args.no_plates,
            style=args.style,
            models_dir=cfg.models_dir,
        )
        _emit(res)
        return 0

    if args.command == "dedup":
        versioning = VersioningStore(cfg, catalog)
        sim = SimilarityEngine(cfg, catalog, versioning)
        catalog.scan_directory_streaming(project_id=pid, root_alias="output", media_type="image")
        sim.index_catalog_embeddings(project_id=pid, root_alias="output")
        rows = sim.load_project_vectors(pid)
        if not rows:
            _emit({"error": "No indexed images found"})
            return 1
        assets = [{"asset_id": r["asset_id"], "root_alias": r["root_alias"], "relative_path": r["relative_path"], "sha256": r["sha256"]} for r in rows]
        vecs = np.stack([r["vector"] for r in rows], axis=0).astype(np.float32)
        res = sample_semdedup_coreset(
            assets=assets,
            vectors=vecs,
            dedup_threshold=args.threshold,
            num_clusters=args.clusters,
            target_size=args.target_size,
            output_manifest_path=args.output.resolve() if args.output else None,
        )
        _emit(res)
        return 0

    if args.command == "histograms":
        rm = catalog.get_root_manager(pid)
        entries = rm.scan_images(args.root, args.parent_dir, recursive=True, limit=5000)
        pairs = [(rm.resolve(args.root, e.relative_path, require_writable=False), e.relative_path) for e in entries]
        anns = _load_json_file(args.annotations) if args.annotations else None
        _emit(compute_slice_histograms(image_paths=pairs, annotations=anns))
        return 0

    if args.command == "export" and args.export_cmd == "shards":
        rm = catalog.get_root_manager(pid)
        entries = rm.scan_images(args.root, args.parent_dir, recursive=True, limit=50000)
        items = [
            {
                "abs_path": str(rm.resolve(args.root, e.relative_path, require_writable=False)),
                "relative_path": e.relative_path,
                "root_alias": args.root,
                "split": args.split,
            }
            for e in entries
        ]
        res = export_webdataset_shards(
            items=items,
            output_dir=args.output.resolve(),
            shard_max_mb=args.shard_size_mb,
            hash_algorithm=args.algo,
            deduplicate_exact=not args.no_dedup,
            split_name=args.split,
        )
        _emit(res)
        return 0

    if args.command == "audit" and args.audit_cmd == "label-noise":
        res = audit_label_noise(
            ground_truth=_load_json_file(args.gt),
            reference_predictions=_load_json_file(args.preds),
            iou_match=args.iou_match,
        )
        _emit(res)
        return 0

    if args.command == "eval":
        if args.eval_cmd == "regression":
            res = evaluate_slice_regression(
                ground_truth=_load_json_file(args.gt),
                model_a_predictions=_load_json_file(args.baseline),
                model_b_predictions=_load_json_file(args.candidate),
                max_f1_regression=args.max_f1_drop,
            )
            _emit(res)
            return 0 if res["overall_gate"] == "PASS" else 2
        if args.eval_cmd == "flicker":
            res = mine_temporal_flicker(frames=_load_json_file(args.frames), iou_track=args.iou_track)
            _emit(res)
            return 0
        if args.eval_cmd == "parity":
            res = audit_quantization_parity(
                fp32_predictions=_load_json_file(args.fp32),
                quantized_predictions=_load_json_file(args.quantized),
                ground_truth=_load_json_file(args.gt) if args.gt else None,
                max_iou_drift=args.max_iou_drift,
                min_match_rate=args.min_match_rate,
            )
            _emit(res)
            return 0 if res["gate_status"] != "FAIL" else 2

    if args.command == "arena":
        arena = PreferenceArenaStore(_artifacts_dir(cfg, catalog, pid) / "preference_arena.jsonl")
        if args.arena_cmd == "audit":
            _emit(arena.audit_preference_quality())
            return 0
        if args.arena_cmd == "export":
            fname_map = {
                "visionops_dpo": "dpo_preferences.jsonl",
                "trl_dpo": "trl_chat_dpo.jsonl",
                "kto": "trl_kto_binary.jsonl",
                "reward_model": "reward_model_pairs.jsonl",
            }
            _emit(
                arena.export_dpo_jsonl(
                    args.output.resolve(),
                    include_ties=args.include_ties,
                    filename=fname_map[args.format],
                    export_format=args.format,
                )
            )
            return 0

    if args.command == "sft":
        if args.sft_cmd == "export":
            if args.samples:
                samples_in = _load_json_file(args.samples)
            elif args.from_vcs:
                art = _artifacts_dir(cfg, catalog, pid)
                vcs = VisionVCSRepo(art / "visionvcs", blob_store=ContentAddressedBlobStore(art / "blob_store"))
                if args.from_vcs == "INDEX":
                    smap = dict(vcs._load_index().get("samples") or {})
                else:
                    smap, _ = vcs.get_commit_tree(vcs.resolve_ref(args.from_vcs))
                samples_in = [smap[k] for k in sorted(smap.keys())]
            else:
                raise SystemExit("Error: specify either --from-vcs <ref> or --samples <path>")
            _emit(
                build_multimodal_sft_dataset(
                    samples=samples_in,
                    output_dir=args.output.resolve(),
                    sft_format=args.format,
                    task_mode=args.task,
                    coord_mode=args.coords,
                )
            )
            return 0
        if args.sft_cmd == "validate":
            rows = [json.loads(ln) for ln in args.sft_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            eval_rows = (
                [json.loads(ln) for ln in args.eval_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if args.eval_jsonl
                else None
            )
            res = validate_sft_dataset(records=rows, eval_records=eval_rows, max_estimated_tokens=args.max_tokens)
            _emit(res)
            return 0 if res["gate_status"] != "FAIL" else 2

    if args.command == "rlvr" and args.rlvr_cmd == "build":
        res = build_rlvr_grpo_and_bon_dataset(
            rollout_groups=_load_json_file(args.rollouts_json),
            output_dir=args.output.resolve(),
            min_bon_reward=args.min_bon_reward,
            min_dpo_margin=args.min_dpo_margin,
        )
        _emit(res)
        return 0

    def _vcs() -> VisionVCSRepo:
        art = _artifacts_dir(cfg, catalog, pid)
        return VisionVCSRepo(art / "visionvcs", blob_store=ContentAddressedBlobStore(art / "blob_store"))

    if args.command == "add":
        target = args.path.resolve() if args.path else catalog.get_root_manager(pid).resolve("output", "", require_writable=False)
        _emit(_vcs().stage_directory(target, prefix=args.prefix, split=args.split, algorithm=args.algo))
        return 0

    if args.command == "commit":
        _emit(_vcs().commit(message=args.message, author=args.author, allow_empty=args.allow_empty))
        return 0

    if args.command == "log":
        commits = _vcs().log(ref=args.ref, limit=args.limit)
        _emit({"ref": args.ref, "count": len(commits), "items": commits})
        return 0

    if args.command == "tag":
        vcs = _vcs()
        if not args.name:
            tags = vcs.list_tags()
            _emit({"count": len(tags), "items": tags})
        else:
            _emit(vcs.create_tag(args.name, ref=args.ref, message=args.message))
        return 0

    if args.command == "diff":
        _emit(_vcs().diff(args.from_ref, args.to_ref, iou_threshold=args.iou))
        return 0

    if args.command == "checkout":
        _emit(
            _vcs().checkout(
                args.ref,
                output_dir=args.output.resolve() if args.output else None,
                mode=args.mode,
                split_filter=args.split,
                detach_head=args.detach,
            )
        )
        return 0

    if args.command == "revert":
        _emit(_vcs().revert(args.ref, author=args.author))
        return 0

    if args.command == "reset":
        _emit(_vcs().reset(args.ref, mode=args.mode, reason=args.reason))
        return 0

    if args.command == "branch":
        vcs = _vcs()
        if args.branch_cmd == "list":
            items = vcs.list_branches()
            _emit({"count": len(items), "items": items})
        elif args.branch_cmd == "create":
            _emit(vcs.create_branch(args.name, from_ref=args.from_ref))
        elif args.branch_cmd == "delete":
            _emit(vcs.delete_branch(args.name))
        return 0

    if args.command == "switch":
        _emit(_vcs().switch_branch(args.name))
        return 0

    if args.command == "merge":
        res = _vcs().merge(args.source_ref, author=args.author, message=args.message)
        _emit(res)
        return 0 if res.get("status") != "conflicts" else 3

    if args.command == "episodes":
        store = EpisodeStore(_artifacts_dir(cfg, catalog, pid) / "episodes")
        if args.ep_cmd == "list":
            items = store.list_episodes()
            _emit({"count": len(items), "items": items})
        elif args.ep_cmd == "create":
            spec = _load_json_file(args.spec_json)
            _emit(
                store.create_episode(
                    name=str(spec.get("name") or args.spec_json.stem),
                    cameras=spec["cameras"],
                    reference_camera=spec.get("reference_camera"),
                    sync_tolerance_ms=float(spec.get("sync_tolerance_ms", 25.0)),
                    description=str(spec.get("description") or ""),
                    metadata=spec.get("metadata") or {},
                    episode_id=spec.get("episode_id"),
                )
            )
        elif args.ep_cmd == "split":
            _emit(
                store.split_episodes(
                    train_ratio=args.train,
                    val_ratio=args.val,
                    test_ratio=args.test,
                    seed=args.seed,
                )
            )
        return 0

    if args.command == "accelerators":
        _emit(get_scale_accelerators_status())
        return 0

    if args.command == "filter-meta":
        _emit(
            filter_metadata_archive(
                source_path=args.archive.resolve(),
                output_dir=args.output.resolve() if args.output else None,
                min_caption_chars=args.min_caption,
                min_width=args.min_res,
                min_height=args.min_res,
            )
        )
        return 0

    if args.command == "vl-funnel":
        rm = catalog.get_root_manager(pid)
        entries = rm.scan_images(args.root, args.parent_dir, recursive=True, limit=5000)
        pairs = [(rm.resolve(args.root, e.relative_path, require_writable=False), e.relative_path) for e in entries]
        _emit(
            run_dual_pass_vl_funnel(
                image_items=pairs,
                target_prompt=args.prompt,
                pass1_drop_ratio=args.drop_ratio,
                models_dir=cfg.models_dir,
            )
        )
        return 0

    if args.command == "recaption":
        rm = catalog.get_root_manager(pid)
        entries = rm.scan_images(args.root, args.parent_dir, recursive=True, limit=5000)
        pairs = [(rm.resolve(args.root, e.relative_path, require_writable=False), e.relative_path) for e in entries]
        _emit(
            run_local_vlm_recaption_and_ocr(
                image_items=pairs,
                output_dir=args.output.resolve() if args.output else None,
                vlm_endpoint_url=args.vlm_url,
            )
        )
        return 0

    if args.command == "stream-probe":
        _emit(
            probe_shard_stream(
                shards_dir=args.shards_dir.resolve(),
                seed=args.seed,
                max_samples=args.max_samples,
                checkpoint_path=args.checkpoint.resolve() if args.checkpoint else None,
            )
        )
        return 0

    if args.command == "dist-hash":
        base_d = args.directory.resolve()
        paths = [p for p in sorted(base_d.rglob("*")) if p.is_file()]
        _emit(run_distributed_hash_profile(file_paths=paths, algorithm=args.algo, workers=args.workers))
        return 0

    if args.command == "benchmark":
        res = run_frontier_benchmarks(
            profile=args.profile,
            output_json_path=args.output,
            output_md_path=args.markdown,
        )
        _emit(res)
        return 0

    return 1


def main() -> None:
    raise SystemExit(run_cli())


if __name__ == "__main__":
    main()
