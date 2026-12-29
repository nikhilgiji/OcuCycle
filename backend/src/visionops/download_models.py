"""Bootstrap CLI to download OcuCycle's default open-source foundation models into ./models/.

Weights are NEVER packaged into the repository or Docker images; users run:
    ocucycle-download-models
or:
    python -m visionops.download_models --only all

Every downloaded weight file is hashed with SHA-256 and verified against any pinned
checksum in ``DEFAULT_MODELS`` or an operator-supplied ``--checksums`` manifest.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from visionops.core.security.guards import (
    compute_file_sha256,
    validate_outbound_url,
    verify_file_sha256,
)

DEFAULT_MODELS: dict[str, dict[str, Any]] = {
    "sam2": {
        "filename": "model.safetensors",
        "url": "https://huggingface.co/facebook/sam2-hiera-large/resolve/main/model.safetensors",
        "description": "SAM 2 Hiera Large (.safetensors · Auto Segment · Default)",
    },
    "sam3": {
        "hf_repo": "facebook/sam3",
        "local_dir": "sam3",
        "gated": True,
        "description": "SAM 3 (Auto Segment · Text/Exemplar · requires HF_TOKEN)",
    },
    "dinov3": {
        "hf_repo": "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "local_dir": "dinov3",
        "gated": True,
        "description": "DINOv3 ViT-L/16 (Auto Segment · DINOv3 + SAM 2 · requires HF_TOKEN)",
    },
    "depth": {
        "hf_repo": "depth-anything/Depth-Anything-V2-Small-hf",
        "local_dir": "depth-anything-v2-small-hf",
        "required_files": ["config.json", "preprocessor_config.json"],
        "description": "Depth Anything V2 Small HF (Auto Depth & Live Depth · Relative)",
    },
    "depth-metric": {
        "hf_repo": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
        "local_dir": "depth-anything-v2-metric-large-hf",
        "required_files": ["config.json", "preprocessor_config.json"],
        "description": "Depth Anything V2 Metric Outdoor Large HF (Auto Depth · Metric)",
    },
    "grounding-dino": {
        "hf_repo": "IDEA-Research/grounding-dino-tiny",
        "local_dir": "grounding-dino-tiny",
        "required_files": ["config.json", "preprocessor_config.json"],
        "description": "Grounding DINO Tiny (Auto Detect · Zero-Shot)",
    },
    "rtdetr": {
        "hf_repo": "PekingU/rtdetr_r50vd",
        "local_dir": "rtdetr-r50vd",
        "required_files": ["config.json", "preprocessor_config.json"],
        "description": "RT-DETR R50VD HuggingFace (Auto Detect · Apache-2.0 Transformer)",
    },
}


def load_checksum_manifest(manifest_path: Path | None) -> dict[str, str]:
    """Load expected SHA-256 digests from a JSON map or standard ``sha256sum`` text file."""
    if manifest_path is None:
        return {}
    p = Path(manifest_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Checksum manifest not found: {p}")
    raw = p.read_text(encoding="utf-8").strip()
    if not raw:
        return {}
    if raw.startswith("{"):
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("JSON checksum manifest must be a {filename_or_key: sha256} object.")
        return {str(k): str(v).strip().lower() for k, v in parsed.items() if isinstance(v, str) and v.strip()}
    out: dict[str, str] = {}
    for line in raw.splitlines():
        clean = line.strip()
        if not clean or clean.startswith("#"):
            continue
        parts = clean.split()
        if len(parts) >= 2:
            out[parts[1].lstrip("*")] = parts[0].strip().lower()
    return out


def record_model_checksum(models_dir: Path, key: str, relative_path: str, sha256_hex: str) -> None:
    """Persist verified SHA-256 digest into ``<models_dir>/checksums_manifest.json``."""
    manifest_file = models_dir / "checksums_manifest.json"
    data: dict[str, Any] = {}
    if manifest_file.is_file():
        try:
            loaded = json.loads(manifest_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except Exception:
            data = {}
    data[relative_path] = {
        "model_key": key,
        "sha256": sha256_hex,
        "verified_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_file.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def _download_file(
    url: str,
    dest: Path,
    *,
    expected_sha256: str | None = None,
    models_dir: Path | None = None,
    model_key: str = "custom",
) -> str:
    if dest.exists() and dest.stat().st_size > 0:
        if expected_sha256:
            try:
                res = verify_file_sha256(dest, expected_sha256)
                print(f"[verified] {dest.name} SHA-256 {res['sha256'][:16]}...")
                if models_dir is not None:
                    record_model_checksum(models_dir, model_key, dest.name, res["sha256"])
                return "ready"
            except ValueError as exc:
                print(f"[error] Checksum mismatch on existing {dest.name}: {exc}")
                return "failed"
        digest = compute_file_sha256(dest)
        if models_dir is not None:
            record_model_checksum(models_dir, model_key, dest.name, digest)
        print(f"[skip] {dest.name} already exists ({dest.stat().st_size / (1024 * 1024):.1f} MB · sha256:{digest[:12]})")
        return "ready"

    print(f"[download] {url} -> {dest}")
    tmp = dest.with_name(f".{dest.name}.downloading")
    try:
        safe_url = validate_outbound_url(url, allow_private_lan=False)
        req = urllib.request.Request(safe_url, headers={"User-Agent": "OcuCycle-ModelBootstrap/4.1"})
        # Scheme and SSRF checks are enforced by validate_outbound_url above.
        with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out_fh:  # nosec B310
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out_fh.write(chunk)
        if expected_sha256:
            res = verify_file_sha256(tmp, expected_sha256)
            digest = res["sha256"]
            print(f"[verified] {dest.name} SHA-256 {digest[:16]}...")
        else:
            digest = compute_file_sha256(tmp)
        tmp.replace(dest)
        if models_dir is not None:
            record_model_checksum(models_dir, model_key, dest.name, digest)
        print(f"[done] {dest.name} ({dest.stat().st_size / (1024 * 1024):.1f} MB · sha256:{digest[:12]})")
        return "ready"
    except Exception as exc:  # noqa: BLE001
        print(f"[error] Failed to download/verify {dest.name}: {exc}")
        return "failed"
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def is_snapshot_complete(dest_dir: Path, required_files: list[str] | None = None) -> bool:
    """Validate that a Hugging Face snapshot contains weights, required config files, and completion metadata."""
    if not dest_dir.exists() or not dest_dir.is_dir():
        return False
    has_weights = any(
        p.is_file() and p.stat().st_size > 0
        for pattern in ("*.safetensors", "*.bin", "*.pt")
        for p in dest_dir.glob(pattern)
    )
    if not has_weights:
        return False
    for req in (required_files or ["config.json"]):
        req_path = dest_dir / req
        if not req_path.is_file() or req_path.stat().st_size == 0:
            return False
    marker = dest_dir / ".snapshot_complete.json"
    return marker.is_file() and marker.stat().st_size > 0


def _collect_weight_checksums(dest_dir: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    for pattern in ("*.safetensors", "*.onnx", "*.bin", "*.pt"):
        for p in sorted(dest_dir.glob(pattern)):
            if p.is_file() and p.stat().st_size > 0:
                digests[p.name] = compute_file_sha256(p)
    return digests


def _download_hf_snapshot(
    repo_id: str,
    dest_dir: Path,
    *,
    gated: bool = False,
    required_files: list[str] | None = None,
    expected_checksums: dict[str, str] | None = None,
    models_dir: Path | None = None,
    model_key: str = "hf",
) -> str:
    if is_snapshot_complete(dest_dir, required_files=required_files):
        if expected_checksums:
            for fname, exp in expected_checksums.items():
                candidate = dest_dir / fname
                if candidate.is_file():
                    verify_file_sha256(candidate, exp)
        print(f"[skip] {dest_dir.name}/ verified complete")
        return "ready"
    if dest_dir.exists():
        print(f"[repair] {dest_dir.name}/ is incomplete (missing required config/marker); resuming download...")
    token = os.environ.get("HF_TOKEN") or None
    if gated and not token:
        print(f"[skip] {repo_id} is gated on Hugging Face. Set HF_TOKEN (after accepting license) or upload weights via UI.")
        return "skipped_gated"
    print(f"[download] Hugging Face snapshot {repo_id} -> {dest_dir}")
    try:
        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]
    except ImportError as exc:
        print(f"[error] huggingface-hub is not installed: {exc}")
        return "failed"

    dest_dir.mkdir(parents=True, exist_ok=True)
    marker = dest_dir / ".snapshot_complete.json"
    marker.unlink(missing_ok=True)
    try:
        snapshot_download(repo_id=repo_id, local_dir=str(dest_dir), token=token)
        missing = [r for r in (required_files or ["config.json"]) if not (dest_dir / r).is_file()]
        file_checksums = _collect_weight_checksums(dest_dir)
        if not file_checksums or missing:
            print(f"[error] Snapshot {repo_id} incomplete after download (weights={len(file_checksums)}, missing={missing})")
            return "failed"
        if expected_checksums:
            for fname, exp in expected_checksums.items():
                candidate = dest_dir / fname
                if candidate.is_file():
                    verify_file_sha256(candidate, exp)
        marker.write_text(
            json.dumps(
                {
                    "repo_id": repo_id,
                    "verified_utc": datetime.now(timezone.utc).isoformat(),
                    "file_checksums_sha256": file_checksums,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        if models_dir is not None:
            for fname, digest in file_checksums.items():
                record_model_checksum(models_dir, model_key, f"{dest_dir.name}/{fname}", digest)
        print(f"[done] {dest_dir.name}/ verified ready ({len(file_checksums)} weight file(s) SHA-256 hashed)")
        return "ready"
    except Exception as exc:  # noqa: BLE001
        print(f"[error] Could not download/verify {repo_id}: {exc}")
        return "failed"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ocucycle-download-models",
        description="Download & SHA-256 verify default open-source OcuCycle foundation models into ./models/ (never packaged in git/Docker).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("./models"),
        help="Target directory for downloaded models (default: ./models)",
    )
    parser.add_argument(
        "--only",
        choices=["all", "sam2", "sam3", "dinov3", "depth", "depth-metric", "grounding-dino", "rtdetr"],
        default="all",
        help="Download all default models or a single model family (default: all)",
    )
    parser.add_argument(
        "--checksums",
        type=Path,
        default=None,
        help="Optional JSON or sha256sum manifest file of expected SHA-256 digests to strictly verify against.",
    )
    args = parser.parse_args(argv)
    models_dir = args.models_dir.resolve()
    models_dir.mkdir(parents=True, exist_ok=True)
    checksum_map = load_checksum_manifest(args.checksums)

    targets = ["sam2", "sam3", "dinov3", "depth", "depth-metric", "grounding-dino", "rtdetr"] if args.only == "all" else [args.only]
    ready: list[str] = []
    skipped_gated: list[str] = []
    failed: list[str] = []

    for key in targets:
        spec = DEFAULT_MODELS[key]
        print(f"\n==> {spec['description']}")
        if "url" in spec:
            fname = spec["filename"]
            expected = checksum_map.get(fname) or checksum_map.get(key) or spec.get("sha256")
            status = _download_file(
                spec["url"],
                models_dir / fname,
                expected_sha256=expected,
                models_dir=models_dir,
                model_key=key,
            )
        else:
            local_dir = spec["local_dir"]
            scoped_checks = {
                k.split("/", 1)[1]: v
                for k, v in checksum_map.items()
                if k.startswith(f"{local_dir}/") and "/" in k
            }
            status = _download_hf_snapshot(
                spec["hf_repo"],
                models_dir / local_dir,
                gated=bool(spec.get("gated", False)),
                required_files=spec.get("required_files"),
                expected_checksums=scoped_checks or None,
                models_dir=models_dir,
                model_key=key,
            )
        if status == "ready":
            ready.append(key)
        elif status == "skipped_gated":
            skipped_gated.append(key)
        else:
            failed.append(key)

    print(
        f"\nOcuCycle model download summary ({models_dir}): "
        f"{len(ready)} ready ({', '.join(ready) or 'none'}), "
        f"{len(skipped_gated)} gated/skipped ({', '.join(skipped_gated) or 'none'}), "
        f"{len(failed)} failed ({', '.join(failed) or 'none'})."
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
