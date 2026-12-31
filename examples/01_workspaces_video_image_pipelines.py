"""Example 01 — Workspaces, GPU/Drive Doctor, Image Studio, Dataset QC, Split & Safe Batch Rename.

When to use:
  Start here to learn how OcuCycle isolates projects on disk, verifies GPU/storage readiness,
  runs EXIF-safe image transforms with coordinate provenance, audits image quality (duplicates,
  blur, corrupt files), builds zero-leakage source-grouped splits, and previews atomic renames.

Run locally:
  python examples/01_workspaces_video_image_pipelines.py

Studio UI equivalents:
  - Workspace Overview -> + New Project
  - Image Studio -> Batch Transform
  - Dataset & QC -> Quality Check & Split Builder
  - Pipelines & Files -> Safe Batch Rename (Dry-Run Preview -> Execute)
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from visionops.api.app import create_app
from visionops.config import Settings
from visionops.core.datasets.builder import build_dataset_split
from visionops.core.datasets.qc import run_dataset_qc
from visionops.core.image.transform import ImageTransformConfig, transform_single_image


def _seed_sample_frames(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for clip in ("camA", "camB"):
        for idx in range(3):
            img = Image.new("RGB", (320, 240), color=(30 + idx * 25, 60, 110))
            draw = ImageDraw.Draw(img)
            draw.rectangle([40 + idx * 20, 50, 150 + idx * 20, 170], outline=(255, 220, 60), width=4)
            img.save(folder / f"{clip}_{idx:04d}.jpg", quality=92)
    # Exact SHA-256 duplicate for QC duplicate detection
    (folder / "camA_0000_dup.jpg").write_bytes((folder / "camA_0000.jpg").read_bytes())


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="ocucycle_ex01_") as td:
        root = Path(td)
        cfg = Settings(
            input_root=root / "input",
            output_root=root / "output",
            state_dir=root / "state",
            models_dir=root / "models",
        )
        cfg.ensure_local_dirs()
        client = TestClient(create_app(cfg))

        # 1. Verify GPU (CUDA / Apple MPS), ONNX Runtime, FFmpeg & Mounted Drives
        diag = client.get("/api/v1/devices?verify=true").json()
        print("[1] Hardware & GPU Doctor:")
        print(f"    mode={diag['mode']} | gpu_available={diag['gpu_available']} | devices={diag['devices']}")
        print(f"    ffmpeg={diag['media_tools']['ffmpeg_available']} | ORT={diag['onnxruntime']['available_providers']}")
        if diag.get("gpu_smoke_test"):
            print(f"    live tensor probe: {diag['gpu_smoke_test']}")

        # 2. Create an isolated project workspace
        proj = client.post(
            "/api/v1/v3/projects",
            json={"name": "Factory Line A", "description": "Isolated workspace example"},
        ).json()["project"]
        pid = proj["id"]
        hdr = {"X-OcuCycle-Project": pid}
        raw_dir = Path(proj["output_root_path"]) / "raw_frames"
        _seed_sample_frames(raw_dir)
        print(f"[2] Created isolated project: id={pid} root={proj['output_root_path']}")

        # 3. Image Studio EXIF-safe letterbox transform with exact coordinate provenance
        tf_dir = Path(proj["output_root_path"]) / "transformed_webp"
        tf_dir.mkdir(parents=True, exist_ok=True)
        cfg_tf = ImageTransformConfig(resize_mode="letterbox", width=256, height=256, output_format="webp")
        with Image.open(raw_dir / "camA_0000.jpg") as src_im:
            out_im, prov = transform_single_image(src_im, cfg_tf)
            out_im.save(tf_dir / "camA_0000.webp", format="WEBP", quality=90)
        print(
            f"[3] Image Studio Transform: {prov.orig_width}x{prov.orig_height} -> "
            f"{prov.out_width}x{prov.out_height} (scale_x={prov.scale_x:.3f}, pad_top={prov.pad_top})"
        )

        # 4. Dataset QC (corrupt files, SHA-256 duplicates, sharpness/blur)
        sources = [(p, f"raw_frames/{p.name}") for p in sorted(raw_dir.glob("*.jpg"))]
        qc_res = run_dataset_qc(sources, output_dir=Path(proj["output_root_path"]) / "qc", blur_threshold=15.0)
        qc_sum = qc_res.get("summary", qc_res)
        print(
            f"[4] Dataset QC: total={qc_sum.get('total_checked', len(sources))} | "
            f"duplicates={qc_sum.get('duplicate_count', len(qc_res.get('duplicates', [])))} | "
            f"corrupt={qc_sum.get('corrupt_count', len(qc_res.get('corrupt', [])))}"
        )

        # 5. Source-grouped zero-leakage train/val/test split (no file duplication)
        split_out = Path(proj["output_root_path"]) / "splits"
        rel_paths = [rel for _, rel in sources]
        split_res = build_dataset_split(rel_paths, split_out, train_ratio=0.5, val_ratio=0.25, test_ratio=0.25, seed=42)
        print(f"[5] Source-Grouped Split counts: {split_res['counts']} -> {split_out / 'split_manifest.json'}")

        # 6. Safe Two-Phase Atomic Batch Rename (Dry-Run Preview -> Execute)
        r_prev = client.post(
            "/api/v1/files/rename/preview",
            headers=hdr,
            json={
                "root_alias": "output",
                "relative_paths": rel_paths[:3],
                "prefix": "lineA_",
                "sequential": True,
                "start_index": 1,
                "zero_pad": 4,
            },
        )
        assert r_prev.status_code == 200, r_prev.text
        plan = r_prev.json()
        print(
            f"[6] Safe Batch Rename Preview: {plan.get('count', len(plan.get('entries', [])))} files planned | "
            f"has_collisions={plan.get('has_collisions', False)}"
        )
        print("SUCCESS: Example 01 completed cleanly.")


if __name__ == "__main__":
    main()
