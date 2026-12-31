"""Hardware, GPU (CUDA / Apple MPS / ONNX Runtime) & Mounted Storage Diagnostics.

Powers both ``GET /api/v1/devices`` (with optional ``?verify=true`` live GPU compute probe)
and the ``ocucycle doctor`` CLI command across Solo Native, Solo Docker, Team Native, and
Team GPU Server deployments.
"""

from __future__ import annotations

import os
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from visionops.config import Settings


def _is_in_container() -> bool:
    if Path("/.dockerenv").exists() or Path("/run/.containerenv").exists():
        return True
    try:
        cg = Path("/proc/1/cgroup")
        if cg.is_file():
            txt = cg.read_text(encoding="utf-8", errors="ignore")
            if any(tok in txt for tok in ("docker", "kubepods", "containerd", "podman")):
                return True
    except OSError:
        pass
    return False


def _probe_dir(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    exists = resolved.exists() and resolved.is_dir()
    return {
        "path": str(resolved),
        "exists": exists,
        "readable": bool(exists and os.access(resolved, os.R_OK)),
        "writable": bool(exists and os.access(resolved, os.W_OK)),
    }


def collect_device_diagnostics(
    cfg: Settings | None = None,
    *,
    verify_gpu: bool = False,
) -> dict[str, Any]:
    """Inspect PyTorch CUDA/MPS GPUs, ONNX Runtime execution providers, FFmpeg & mounted drives."""
    in_container = _is_in_container() or bool(cfg and cfg.server_mode in {"docker", "team"})
    sys_os = platform.system().lower()
    arch = platform.machine().lower()

    torch_info: dict[str, Any] = {
        "installed": False,
        "version": None,
        "cuda_version": None,
        "cuda_available": False,
        "mps_available": False,
        "device_count": 0,
        "gpus": [],
    }
    ort_info: dict[str, Any] = {
        "installed": False,
        "version": None,
        "available_providers": [],
        "cuda_provider_active": False,
        "coreml_provider_active": False,
    }
    smoke: dict[str, Any] | None = None

    cuda_ok = False
    mps_ok = False
    device_ids: list[str] = []

    try:
        import torch  # type: ignore[import-not-found]

        torch_info["installed"] = True
        torch_info["version"] = str(getattr(torch, "__version__", "unknown"))
        torch_info["cuda_version"] = getattr(torch.version, "cuda", None)
        cuda_ok = bool(torch.cuda.is_available())
        mps_ok = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        torch_info["cuda_available"] = cuda_ok
        torch_info["mps_available"] = mps_ok

        if cuda_ok:
            cnt = int(torch.cuda.device_count())
            torch_info["device_count"] = cnt
            gpus: list[dict[str, Any]] = []
            for idx in range(cnt):
                device_ids.append(f"cuda:{idx}")
                props = torch.cuda.get_device_properties(idx)
                vram_gb = round(float(getattr(props, "total_memory", 0)) / (1024**3), 2)
                cc = f"{getattr(props, 'major', 0)}.{getattr(props, 'minor', 0)}"
                gpus.append(
                    {
                        "index": idx,
                        "device": f"cuda:{idx}",
                        "name": str(torch.cuda.get_device_name(idx)),
                        "total_vram_gb": vram_gb,
                        "compute_capability": cc,
                    }
                )
            torch_info["gpus"] = gpus
        elif mps_ok:
            torch_info["device_count"] = 1
            device_ids.append("mps")
            torch_info["gpus"] = [
                {
                    "index": 0,
                    "device": "mps",
                    "name": f"Apple Silicon Metal GPU ({arch})",
                    "total_vram_gb": None,
                    "compute_capability": "metal-mps",
                }
            ]

        if verify_gpu:
            target = "cuda:0" if cuda_ok else ("mps" if mps_ok else "cpu")
            t0 = time.perf_counter()
            try:
                dev = torch.device(target)
                a = torch.randn((128, 128), dtype=torch.float32, device=dev)
                b = torch.randn((128, 128), dtype=torch.float32, device=dev)
                c = a @ b
                if target.startswith("cuda"):
                    torch.cuda.synchronize()
                elif target == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
                    torch.mps.synchronize()
                checksum = float(c.sum().item())
                smoke = {
                    "ran": True,
                    "device": target,
                    "passed": bool(checksum == checksum),
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                    "error": None,
                }
            except Exception as exc:  # noqa: BLE001
                smoke = {
                    "ran": True,
                    "device": target,
                    "passed": False,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                    "error": str(exc),
                }
    except ImportError:
        if verify_gpu:
            smoke = {
                "ran": False,
                "device": "cpu",
                "passed": False,
                "latency_ms": 0.0,
                "error": "PyTorch is not installed. Install with: pip install 'ocucycle[ai,scale]' (or '[gpu,scale]' on Linux CUDA).",
            }

    try:
        import onnxruntime as ort  # type: ignore[import-not-found]

        provs = [str(p) for p in ort.get_available_providers()]
        ort_info["installed"] = True
        ort_info["version"] = str(getattr(ort, "__version__", "unknown"))
        ort_info["available_providers"] = provs
        ort_info["cuda_provider_active"] = "CUDAExecutionProvider" in provs
        ort_info["coreml_provider_active"] = "CoreMLExecutionProvider" in provs
    except ImportError:
        pass

    if cuda_ok:
        mode = "cuda"
        gpu_names = ", ".join(g["name"] for g in torch_info["gpus"]) or "NVIDIA CUDA GPU"
        note = f"NVIDIA CUDA GPU detected ({torch_info['device_count']}x: {gpu_names})."
        guidance = "NVIDIA CUDA acceleration is active. Use OCUCYCLE_GPU_DEVICES (e.g. 0 or 0,1) in Docker Compose to pin specific GPUs."
    elif mps_ok:
        mode = "apple_mps"
        note = "Apple Silicon Metal (MPS) GPU detected. Keep 1 heavy model loaded at a time on 24 GB unified memory."
        guidance = "Apple Metal/MPS acceleration is active natively."
    else:
        mode = "cpu_only"
        note = "No CUDA/MPS PyTorch runtime detected. CPU data-engineering workflows are active; install torch for Apple Silicon MPS or NVIDIA CUDA."
        if in_container and arch in {"aarch64", "arm64"}:
            guidance = (
                "Running inside a Linux ARM64 container (e.g. Docker/Colima on Apple Silicon). "
                "macOS Docker VMs cannot pass through Apple Metal/MPS; run natively via `pip install 'ocucycle[ai,scale]'` for Apple GPU acceleration, "
                "or deploy on an NVIDIA Linux/WSL2 host with `--profile gpu` / `--profile team-gpu`."
            )
        elif in_container:
            guidance = (
                "No NVIDIA GPU visible inside container. Start with `docker compose -f docker/compose.solo.yml --profile gpu up` "
                "(or `--profile team-gpu`) on a Linux/WSL2 host with NVIDIA Container Toolkit installed."
            )
        elif sys_os == "windows":
            guidance = (
                "For NVIDIA GPU on Windows native Python, install PyTorch CUDA wheels first: "
                "`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124 && pip install 'ocucycle[gpu,scale]'`."
            )
        else:
            guidance = (
                "Install GPU acceleration via `pip install 'ocucycle[gpu,scale]'` (Linux NVIDIA CUDA) "
                "or `pip install 'ocucycle[ai,scale]'` (Apple Silicon macOS MPS)."
            )

    ffmpeg_path = shutil.which("ffmpeg")
    ffprobe_path = shutil.which("ffprobe")

    storage: dict[str, Any] = {}
    mounted_drives: list[dict[str, Any]] = []
    if cfg is not None:
        storage = {
            "input": _probe_dir(cfg.input_root),
            "output": _probe_dir(cfg.output_root),
            "models": _probe_dir(cfg.models_dir),
            "state": _probe_dir(cfg.state_dir),
        }
        for slug, label, mpath in cfg.parsed_browse_roots():
            mounted_drives.append({"id": slug, "label": label, **_probe_dir(mpath)})

    return {
        "gpu_available": bool(cuda_ok or mps_ok),
        "mode": mode,
        "devices": device_ids,
        "note": note,
        "gpu_guidance": guidance,
        "platform": {
            "os": sys_os,
            "release": platform.release(),
            "arch": arch,
            "python_version": sys.version.split()[0],
            "cpu_cores": os.cpu_count() or 1,
            "in_container": in_container,
            "server_mode": cfg.server_mode if cfg else "local",
            "auth_mode": cfg.auth_mode if cfg else "off",
        },
        "pytorch": torch_info,
        "onnxruntime": ort_info,
        "gpu_smoke_test": smoke,
        "media_tools": {
            "ffmpeg_available": ffmpeg_path is not None,
            "ffprobe_available": ffprobe_path is not None,
            "ffmpeg_path": ffmpeg_path,
        },
        "storage_roots": storage,
        "mounted_drives": mounted_drives,
    }
