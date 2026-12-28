"""Live Video Inference & MLflow-Style Metrics Tracking Studio (VO-049)."""

from __future__ import annotations

import csv
import io
import json
import statistics
import subprocess
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, ImageStat

from visionops.core.video.extract import ExtractionConfig, extract_frames
from visionops.core.video.naming import NamingConfig

SUPPORTED_MODEL_EXTENSIONS = {
    ".onnx",
    ".pt",
    ".pth",
    ".safetensors",
    ".torchscript",
    ".jit",
    ".engine",
    ".plan",
    ".tflite",
    ".mlpackage",
    ".mlmodel",
    ".gguf",
    ".bin",
    ".h5",
    ".pb",
}

SUPPORTED_MODEL_TASKS = {
    "detection",
    "segmentation",
    "classification",
    "ocr",
    "vlm",
    "depth",
    "custom",
}

SUPPORTED_CONFIG_EXTENSIONS = {".yaml", ".yml", ".json", ".toml", ".cfg", ".ini"}


def list_local_config_files(models_dir: Path) -> list[dict[str, Any]]:
    if not models_dir.exists() or not models_dir.is_dir():
        return []
    items = []
    for p in sorted(models_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in SUPPORTED_CONFIG_EXTENSIONS:
            items.append({"name": p.name, "size_bytes": p.stat().st_size, "format": p.suffix.lower().lstrip(".")})
    return items


def parse_inference_config(config_path: Path) -> dict[str, Any]:
    """Parse a YAML, JSON, or TOML model config file into normalized inference overrides."""
    ext = config_path.suffix.lower()
    raw_text = config_path.read_text(encoding="utf-8")
    data: Any = {}
    if ext == ".json":
        data = json.loads(raw_text)
    elif ext in {".yaml", ".yml"}:
        import yaml

        data = yaml.safe_load(raw_text) or {}
    elif ext == ".toml":
        import tomllib

        data = tomllib.loads(raw_text)
    else:
        # Attempt JSON then YAML fallback for .cfg/.ini
        try:
            data = json.loads(raw_text)
        except Exception:  # noqa: BLE001
            import yaml

            data = yaml.safe_load(raw_text) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file '{config_path.name}' must parse to a key-value mapping.")
    return data


def list_local_weight_files(models_dir: Path) -> list[dict[str, Any]]:
    if not models_dir.exists() or not models_dir.is_dir():
        return []
    items = []
    for p in sorted(models_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in SUPPORTED_MODEL_EXTENSIONS:
            size_bytes = p.stat().st_size
            items.append(
                {
                    "name": p.name,
                    "size_bytes": size_bytes,
                    "size_mb": round(size_bytes / (1024 * 1024), 2),
                    "format": p.suffix.lower().lstrip("."),
                }
            )
        elif p.is_dir() and "depth" in p.name.lower() and (p / "config.json").exists():
            size_bytes = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
            items.append(
                {
                    "name": p.name,
                    "size_bytes": size_bytes,
                    "size_mb": round(size_bytes / (1024 * 1024), 2),
                    "format": "hf",
                }
            )
    return items


class InferenceRunStore:
    """Lightweight local MLflow-style run logger stored as JSON under var/state/."""

    def __init__(self, store_path: Path) -> None:
        self.store_path = store_path
        self.store_path.parent.mkdir(parents=True, exist_ok=True)

    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        if not self.store_path.exists():
            return []
        try:
            runs = json.loads(self.store_path.read_text(encoding="utf-8")).get("runs", [])
            return runs[:limit]
        except Exception:  # noqa: BLE001
            return []

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        for r in self.list_runs(limit=200):
            if r.get("run_id") == run_id:
                return r
        return None

    def append_run(self, run: dict[str, Any]) -> None:
        runs = self.list_runs(limit=200)
        runs.insert(0, run)
        self.store_path.write_text(json.dumps({"schema_version": 1, "runs": runs[:200]}, indent=2), encoding="utf-8")


def _resize_frame(im: Image.Image, target_w: int, target_h: int, mode: str) -> Image.Image:
    if mode == "stretch":
        return im.resize((target_w, target_h), Image.Resampling.BILINEAR)
    return ImageOps.pad(im, (target_w, target_h), method=Image.Resampling.BILINEAR, color=(0, 0, 0))


def _stitch_annotated_video(annotated_dir: Path, out_mp4: Path, fps: int = 8) -> bool:
    frames = sorted(annotated_dir.glob("ann_*.jpg"))
    if not frames:
        return False
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-framerate",
                str(max(1, fps)),
                "-i",
                str(annotated_dir / "ann_%05d.jpg"),
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out_mp4),
            ],
            check=True,
        )
        return out_mp4.exists()
    except Exception:  # noqa: BLE001
        return False


def _load_open_inference_backend(model_path: Path, task: str) -> tuple[dict[str, Any] | None, str | None]:
    """Load an inference checkpoint using 100% permissive runtimes (ONNX Runtime / HuggingFace Transformers / PyTorch)."""
    if not model_path.exists():
        return None, None

    # 1. HuggingFace Transformers Directory (Apache-2.0: RT-DETR, DETR, RF-DETR, ViT/ConvNeXt)
    if model_path.is_dir() and (model_path / "config.json").is_file():
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForImageClassification, AutoModelForObjectDetection

            device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
            processor = AutoImageProcessor.from_pretrained(str(model_path))
            if task == "classification":
                model = AutoModelForImageClassification.from_pretrained(str(model_path)).to(device).eval()
                return {"kind": "hf_cls", "model": model, "processor": processor, "device": device, "backend": f"transformers_cls ({device})"}, None
            model = AutoModelForObjectDetection.from_pretrained(str(model_path)).to(device).eval()
            return {"kind": "hf_det", "model": model, "processor": processor, "device": device, "backend": f"transformers_det ({device})"}, None
        except Exception as exc:  # noqa: BLE001
            return None, str(exc)

    ext = model_path.suffix.lower()
    # 2. ONNX Runtime (MIT — works with any exported YOLO, RF-DETR, RT-DETR, or PyTorch ONNX graph!)
    if ext == ".onnx":
        try:
            import onnxruntime as ort

            avail = ort.get_available_providers()
            providers = [p for p in ("CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider") if p in avail] or ["CPUExecutionProvider"]
            sess = ort.InferenceSession(str(model_path), providers=providers)
            inp = sess.get_inputs()[0]
            return {
                "kind": "onnx",
                "session": sess,
                "input_name": inp.name,
                "input_shape": inp.shape,
                "backend": f"onnxruntime ({providers[0]})",
            }, None
        except Exception as exc:  # noqa: BLE001
            return None, str(exc)

    # 3. Native PyTorch TorchScript / safe nn.Module (BSD-3, blocks legacy pickle by default)
    if ext in {".pt", ".pth", ".torchscript"}:
        try:
            import torch
            from visionops.core.security.guards import safe_torch_load

            device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
            obj, loader_kind = safe_torch_load(model_path, map_location=device)
            if loader_kind == "torchscript":
                obj.eval()
                return {"kind": "torchscript", "model": obj, "device": device, "backend": f"torchscript ({device})"}, None
            if hasattr(obj, "eval") and callable(obj):
                obj.eval()
                return {"kind": "torchscript", "model": obj, "device": device, "backend": f"pytorch_module ({device}, {loader_kind})"}, None
            return None, (
                "Checkpoint appears to be a raw state_dict or external framework bundle rather than a standalone TorchScript/ONNX graph. "
                "Export your model to ONNX (.onnx) or TorchScript (.torchscript) for pure Apache-2.0 live inference."
            )
        except Exception as exc:  # noqa: BLE001
            return None, str(exc)

    return None, f"Unsupported format '{ext}'."


def _parse_onnx_or_tensor_detections(
    raw_out: Any,
    img_w: int,
    img_h: int,
    in_w: int,
    in_h: int,
    conf_threshold: float,
    names: dict[Any, Any],
) -> list[dict[str, Any]]:
    """Decode standard ONNX / TorchScript detector outputs ([1,N,6], [1,84,8400], or [1,C] classifier)."""
    import numpy as np

    arr = np.asarray(raw_out, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    dets: list[dict[str, Any]] = []
    sx, sy = img_w / max(1, in_w), img_h / max(1, in_h)

    # End-to-end NMS-baked ONNX output: [N, 6] => (x1, y1, x2, y2, score, class_id)
    if arr.ndim == 2 and arr.shape[1] == 6:
        for row in arr:
            sc = float(row[4])
            if sc < conf_threshold:
                continue
            cid = int(row[5])
            lbl = str(names.get(cid, names.get(str(cid), f"class_{cid}")))
            x1, y1, x2, y2 = float(row[0]) * sx, float(row[1]) * sy, float(row[2]) * sx, float(row[3]) * sy
            dets.append({"label": lbl, "score": round(sc, 3), "bbox_xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]})
        return dets[:100]

    # Transposed YOLO-style ONNX output: [4 + C, N]
    if arr.ndim == 2 and arr.shape[0] >= 5 and arr.shape[1] > arr.shape[0]:
        arr = arr.T  # [N, 4 + C]
        boxes_cxcywh = arr[:, :4]
        cls_scores = arr[:, 4:]
        best_cls = np.argmax(cls_scores, axis=1)
        best_conf = cls_scores[np.arange(len(arr)), best_cls]
        keep = np.where(best_conf >= conf_threshold)[0]
        if len(keep) > 0:
            order = keep[np.argsort(-best_conf[keep])][:50]
            for idx in order:
                cx, cy, bw, bh = [float(v) for v in boxes_cxcywh[idx]]
                # Handle normalized [0..1] vs pixel [0..in_w]
                if max(cx, cy, bw, bh) <= 1.5:
                    cx, cy, bw, bh = cx * img_w, cy * img_h, bw * img_w, bh * img_h
                else:
                    cx, cy, bw, bh = cx * sx, cy * sy, bw * sx, bh * sy
                cid = int(best_cls[idx])
                lbl = str(names.get(cid, names.get(str(cid), f"class_{cid}")))
                dets.append(
                    {
                        "label": lbl,
                        "score": round(float(best_conf[idx]), 3),
                        "bbox_xyxy": [round(max(0.0, cx - bw / 2), 1), round(max(0.0, cy - bh / 2), 1), round(min(float(img_w), cx + bw / 2), 1), round(min(float(img_h), cy + bh / 2), 1)],
                    }
                )
        return dets

    # Classification logits [1, C] or [C]
    flat = arr.reshape(-1)
    if flat.size >= 2:
        exps = np.exp(flat - float(np.max(flat)))
        probs = exps / max(1e-9, float(np.sum(exps)))
        top_i = int(np.argmax(probs))
        sc = float(probs[top_i])
        if sc >= conf_threshold:
            lbl = str(names.get(top_i, names.get(str(top_i), f"class_{top_i}")))
            dets.append({"label": lbl, "score": round(sc, 3), "bbox_xyxy": [0.0, 0.0, float(img_w), float(img_h)]})
    return dets


def export_run_csv(run: dict[str, Any]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=["run_id", "model_name", "video_relative_path", "frame_index", "filename", "latency_ms", "fps", "detections", "avg_confidence"],
    )
    writer.writeheader()
    for row in run.get("series", []):
        writer.writerow(
            {
                "run_id": run.get("run_id", ""),
                "model_name": run.get("model_name", ""),
                "video_relative_path": run.get("video_relative_path", ""),
                "frame_index": row.get("frame_index", 0),
                "filename": row.get("filename", ""),
                "latency_ms": row.get("latency_ms", 0.0),
                "fps": row.get("fps", 0.0),
                "detections": row.get("detections", 0),
                "avg_confidence": row.get("avg_confidence", 0.0),
            }
        )
    return buf.getvalue()


def export_run_plotly_html(run: dict[str, Any]) -> str:
    """Generate a self-contained interactive Plotly dashboard HTML for a tracked inference run."""
    series = run.get("series", [])
    frames = [r.get("frame_index", i) for i, r in enumerate(series)]
    latencies = [r.get("latency_ms", 0.0) for r in series]
    confs = [r.get("avg_confidence", 0.0) for r in series]
    dets = [r.get("detections", 0) for r in series]
    classes = run.get("class_counts") or {}
    title = f"{run.get('run_name') or run.get('run_id')} — {run.get('model_name')} ({run.get('video_relative_path')})"
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>VisionOps Interactive Plotly Dashboard — {title}</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 24px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 20px; margin-top: 20px; }}
    .card {{ background: #1e293b; border-radius: 14px; padding: 16px; border: 1px solid #334155; }}
    h1 {{ font-size: 18px; margin: 0 0 6px 0; }}
    p {{ font-size: 12px; color: #94a3b8; margin: 0; }}
  </style>
</head>
<body>
  <h1>VisionOps Studio · Interactive Plotly Inference Dashboard</h1>
  <p>{title}</p>
  <div class="grid">
    <div class="card"><div id="lat"></div></div>
    <div class="card"><div id="conf"></div></div>
    <div class="card"><div id="dets"></div></div>
    <div class="card"><div id="cls"></div></div>
  </div>
  <script>
    const frames = {json.dumps(frames)};
    const dark = {{ paper_bgcolor: '#1e293b', plot_bgcolor: '#0f172a', font: {{ color: '#e2e8f0' }}, margin: {{ t: 40, r: 20, b: 40, l: 50 }} }};
    Plotly.newPlot('lat', [{{ x: frames, y: {json.dumps(latencies)}, type: 'scatter', mode: 'lines+markers', name: 'Latency (ms)', line: {{ color: '#818cf8' }} }}], {{ ...dark, title: 'Per-Frame Latency (ms)', xaxis: {{ title: 'Frame' }}, yaxis: {{ title: 'ms' }} }});
    Plotly.newPlot('conf', [{{ x: frames, y: {json.dumps(confs)}, type: 'scatter', mode: 'lines+markers', name: 'Confidence', line: {{ color: '#34d399' }} }}], {{ ...dark, title: 'Mean Confidence Over Time', xaxis: {{ title: 'Frame' }}, yaxis: {{ title: 'Confidence', range: [0, 1] }} }});
    Plotly.newPlot('dets', [{{ x: frames, y: {json.dumps(dets)}, type: 'bar', name: 'Detections', marker: {{ color: '#38bdf8' }} }}], {{ ...dark, title: 'Detections Per Frame', xaxis: {{ title: 'Frame' }}, yaxis: {{ title: 'Count' }} }});
    Plotly.newPlot('cls', [{{ x: {json.dumps(list(classes.keys()))}, y: {json.dumps(list(classes.values()))}, type: 'bar', marker: {{ color: '#f472b6' }} }}], {{ ...dark, title: 'Detected Class Distribution', xaxis: {{ title: 'Class' }}, yaxis: {{ title: 'Total Detections' }} }});
  </script>
</body>
</html>"""


def run_video_inference_session(
    video_path: Path,
    video_relative_path: str,
    work_dir: Path,
    *,
    output_relative_dir: str = ".inference_runs",
    models_dir: Path | None = None,
    model_name: str = "builtin_telemetry_probe",
    config_name: str | None = None,
    run_name: str = "",
    model_task: str = "detection",
    prompt: str = "",
    every_nth: int = 15,
    conf_threshold: float = 0.5,
    max_frames: int = 40,
    input_width: int | None = None,
    input_height: int | None = None,
    auto_resize: bool = False,
    resize_mode: str = "letterbox",
    save_frames: bool = False,
) -> dict[str, Any]:
    """Run frame-by-frame inference on a video and return MLflow-style metrics + annotated preview."""
    applied_config: dict[str, Any] = {}
    filter_classes: list[int] | None = None
    iou_threshold: float | None = None
    plot_boxes = True
    plot_masks = True

    if config_name and models_dir is not None:
        cfg_path = (models_dir / Path(config_name).name).resolve()
        if cfg_path.exists() and cfg_path.is_file() and cfg_path.parent == models_dir.resolve():
            applied_config = parse_inference_config(cfg_path)
            if "conf" in applied_config or "conf_threshold" in applied_config or "confidence" in applied_config:
                conf_threshold = float(applied_config.get("conf_threshold", applied_config.get("conf", applied_config.get("confidence", conf_threshold))))
            if "iou" in applied_config or "iou_threshold" in applied_config:
                iou_threshold = float(applied_config.get("iou_threshold", applied_config.get("iou")))
            if "every_nth" in applied_config:
                every_nth = int(applied_config["every_nth"])
            if "max_frames" in applied_config:
                max_frames = int(applied_config["max_frames"])
            if "model_task" in applied_config or "task" in applied_config:
                model_task = str(applied_config.get("model_task", applied_config.get("task", model_task)))
            if "prompt" in applied_config:
                prompt = str(applied_config["prompt"])
            if "classes" in applied_config and isinstance(applied_config["classes"], list):
                filter_classes = [int(c) for c in applied_config["classes"]]
            if "boxes" in applied_config:
                plot_boxes = bool(applied_config["boxes"])
            if "masks" in applied_config:
                plot_masks = bool(applied_config["masks"])
            if "auto_resize" in applied_config:
                auto_resize = bool(applied_config["auto_resize"])
            if "resize_mode" in applied_config:
                resize_mode = str(applied_config["resize_mode"])
            if "imgsz" in applied_config:
                imgsz = applied_config["imgsz"]
                if isinstance(imgsz, int) and imgsz > 0:
                    input_width, input_height = imgsz, imgsz
                elif isinstance(imgsz, list) and len(imgsz) == 2:
                    input_width, input_height = int(imgsz[0]), int(imgsz[1])
            if "input_width" in applied_config:
                input_width = int(applied_config["input_width"])
            if "input_height" in applied_config:
                input_height = int(applied_config["input_height"])

    task = model_task if model_task in SUPPORTED_MODEL_TASKS else "custom"
    run_id = f"inf_{uuid.uuid4().hex[:8]}"
    effective_run_name = run_name.strip() or run_id
    run_dir = work_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # Extract sampled frames cleanly via FFmpeg
    ext_res = extract_frames(
        source_path=video_path,
        source_relative_path=video_relative_path,
        output_dir=run_dir,
        config=ExtractionConfig(mode="every_nth", every_nth=max(1, every_nth), naming=NamingConfig(image_format="jpg")),
    )
    frame_files = sorted(run_dir.glob("*.jpg"))[:max_frames]

    native_w, native_h = 0, 0
    if frame_files:
        with Image.open(frame_files[0]) as first_im:
            native_w, native_h = first_im.size

    needs_resize = False
    target_w = input_width if (input_width and input_width > 0) else None
    target_h = input_height if (input_height and input_height > 0) else None
    if target_w and target_h and (native_w, native_h) != (0, 0) and (native_w != target_w or native_h != target_h):
        if not auto_resize:
            raise ValueError(
                f"Input size mismatch: video is {native_w}x{native_h}, but model requires {target_w}x{target_h}. "
                "Enable 'Auto-Resize to Model Input Size' or provide a matching video."
            )
        needs_resize = True

    effective_w = target_w if needs_resize and target_w else native_w
    effective_h = target_h if needs_resize and target_h else native_h

    # Load pure permissive inference runtime (ONNX Runtime / HuggingFace Transformers / PyTorch / DepthPredictor)
    open_backend: dict[str, Any] | None = None
    depth_predictor = None
    runtime_backend = "builtin_telemetry_probe"
    runtime_note: str | None = None
    is_depth_run = task == "depth" or "depth" in model_name.lower()
    if is_depth_run:
        from visionops.core.depth.estimator import DepthPredictor, save_depth_visuals

        try:
            depth_predictor = DepthPredictor(model_name, models_dir or Path("./models"))
            runtime_backend = depth_predictor.backend_name
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"Depth model '{model_name}' failed to load: {exc}") from exc
    elif model_name != "builtin_telemetry_probe" and models_dir is not None:
        candidate = models_dir / model_name
        ext = candidate.suffix.lower()
        open_exts = {".onnx", ".torchscript", ".pt", ".pth"}
        if candidate.exists() and candidate.is_file() and ext not in open_exts:
            raise ValueError(
                f"Unsupported model weight format '{ext}' for live '{task}' inference ('{model_name}'). "
                f"Supported Apache-2.0/MIT/BSD formats: {', '.join(sorted(open_exts))} or a HuggingFace Transformers model directory. "
                "For Depth models, choose task 'depth' with Depth Anything V2 (HF directory) or a *depth*.onnx weight."
            )
        open_backend, load_err = _load_open_inference_backend(candidate, task)
        if open_backend is not None:
            runtime_backend = str(open_backend["backend"])
        elif candidate.exists():
            raise ValueError(
                f"Could not load weight '{model_name}' for task '{task}': "
                f"{load_err or 'incompatible checkpoint format or missing runtime dependency (onnxruntime/transformers/torch)'}. "
                "Export custom models to ONNX (.onnx), TorchScript (.torchscript), or HuggingFace Transformers format."
            )
        else:
            runtime_backend = "telemetry_probe_fallback"
            runtime_note = (
                f"Weight '{model_name}' not found locally in '{models_dir}'; running built-in telemetry probe. "
                "Upload an ONNX, TorchScript, or HuggingFace model to run real model inference."
            )

    annotated_dir = run_dir / "annotated"
    depth_16_dir = run_dir / "depth_16bit"
    if open_backend is not None or depth_predictor is not None:
        annotated_dir.mkdir(parents=True, exist_ok=True)
    if depth_predictor is not None:
        depth_16_dir.mkdir(parents=True, exist_ok=True)

    series: list[dict[str, Any]] = []
    latencies: list[float] = []
    confs: list[float] = []
    class_counts: Counter[str] = Counter()
    total_detections = 0

    for idx, fpath in enumerate(frame_files):
        t0 = time.perf_counter()
        if open_backend is not None:
            import numpy as np
            from PIL import ImageDraw

            with Image.open(fpath) as im:
                proc_im = _resize_frame(im.convert("RGB"), target_w, target_h, resize_mode) if (needs_resize and target_w and target_h) else im.convert("RGB")
            img_w, img_h = proc_im.size
            cfg_names = applied_config.get("names") if isinstance(applied_config.get("names"), dict) else {}
            frame_dets: list[dict[str, Any]] = []

            if open_backend["kind"] == "hf_det":
                import torch

                processor = open_backend["processor"]
                model = open_backend["model"]
                device = open_backend["device"]
                inputs = processor(images=proc_im, return_tensors="pt").to(device)
                with torch.no_grad():
                    outputs = model(**inputs)
                post = processor.post_process_object_detection(outputs, threshold=conf_threshold, target_sizes=torch.tensor([[img_h, img_w]]))[0]
                id2label = getattr(model.config, "id2label", {}) or {}
                for sc_t, lbl_t, box_t in zip(post["scores"], post["labels"], post["boxes"]):
                    cid = int(lbl_t.item())
                    if filter_classes is not None and cid not in filter_classes:
                        continue
                    lbl = str(cfg_names.get(cid, cfg_names.get(str(cid), id2label.get(cid, id2label.get(str(cid), cid)))))
                    frame_dets.append({"label": lbl, "score": round(float(sc_t.item()), 3), "bbox_xyxy": [round(float(v), 1) for v in box_t.tolist()]})
            elif open_backend["kind"] == "hf_cls":
                import torch

                processor = open_backend["processor"]
                model = open_backend["model"]
                device = open_backend["device"]
                inputs = processor(images=proc_im, return_tensors="pt").to(device)
                with torch.no_grad():
                    logits = model(**inputs).logits[0]
                    probs = torch.softmax(logits, dim=-1)
                    sc, cid_t = torch.max(probs, dim=-1)
                cid = int(cid_t.item())
                id2label = getattr(model.config, "id2label", {}) or {}
                lbl = str(cfg_names.get(cid, id2label.get(cid, f"class_{cid}")))
                if float(sc.item()) >= conf_threshold:
                    frame_dets.append({"label": lbl, "score": round(float(sc.item()), 3), "bbox_xyxy": [0.0, 0.0, float(img_w), float(img_h)]})
            elif open_backend["kind"] == "onnx":
                in_shape = open_backend["input_shape"]
                in_h = int(in_shape[2]) if len(in_shape) >= 4 and isinstance(in_shape[2], int) and in_shape[2] > 0 else (target_h or 640)
                in_w = int(in_shape[3]) if len(in_shape) >= 4 and isinstance(in_shape[3], int) and in_shape[3] > 0 else (target_w or 640)
                arr = np.asarray(proc_im.resize((in_w, in_h)), dtype=np.float32) / 255.0
                tensor = np.transpose(arr, (2, 0, 1))[None, ...]
                outs = open_backend["session"].run(None, {open_backend["input_name"]: tensor})
                frame_dets = _parse_onnx_or_tensor_detections(outs[0], img_w, img_h, in_w, in_h, conf_threshold, cfg_names)
            elif open_backend["kind"] == "torchscript":
                import torch

                in_w, in_h = target_w or 640, target_h or 640
                arr = np.asarray(proc_im.resize((in_w, in_h)), dtype=np.float32) / 255.0
                ten = torch.from_numpy(np.transpose(arr, (2, 0, 1))[None, ...]).to(open_backend["device"])
                with torch.no_grad():
                    raw = open_backend["model"](ten)
                if isinstance(raw, (list, tuple)):
                    raw = raw[0]
                frame_dets = _parse_onnx_or_tensor_detections(raw.detach().cpu().numpy(), img_w, img_h, in_w, in_h, conf_threshold, cfg_names)

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            dets = len(frame_dets)
            if frame_dets:
                for d_item in frame_dets:
                    class_counts[str(d_item["label"])] += 1
                est_conf = round(float(statistics.mean(d_item["score"] for d_item in frame_dets)), 3)
            else:
                est_conf = 0.0

            draw_im = proc_im.copy()
            if plot_boxes and frame_dets:
                draw = ImageDraw.Draw(draw_im)
                for d_item in frame_dets:
                    x1, y1, x2, y2 = d_item["bbox_xyxy"]
                    draw.rectangle([x1, y1, x2, y2], outline=(56, 189, 248), width=3)
                    draw.text((max(2, x1 + 4), max(2, y1 + 4)), f"{d_item['label']} {d_item['score']:.2f}", fill=(255, 255, 255))
            draw_im.save(annotated_dir / f"ann_{idx:05d}.jpg", quality=90)
        elif depth_predictor is not None:
            import shutil

            with Image.open(fpath) as im:
                proc_im = _resize_frame(im.convert("RGB"), target_w, target_h, resize_mode) if (needs_resize and target_w and target_h) else im.convert("RGB")
            depth_f32 = depth_predictor.predict(proc_im)
            raw_16_path, color_path, d_min, d_max = save_depth_visuals(
                depth_f32, depth_16_dir, f"depth_{idx:05d}", colormap_name="inferno"
            )
            shutil.copy2(color_path, annotated_dir / f"ann_{idx:05d}.jpg")
            color_path.unlink(missing_ok=True)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            est_conf = round(float(d_max - d_min), 3)
            dets = 1
            class_counts["depth_map"] += 1
        else:
            with Image.open(fpath) as im:
                proc_im = _resize_frame(im, target_w, target_h, resize_mode) if (needs_resize and target_w and target_h) else im
                gray = proc_im.convert("L")
                stat = ImageStat.Stat(gray)
                mean_val = float(stat.mean[0])
                std_val = float(stat.stddev[0])
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            est_conf = round(min(0.99, max(0.15, (std_val / 80.0))), 3)
            dets = 1 if est_conf >= conf_threshold else 0
            if mean_val > 140 and est_conf >= conf_threshold:
                dets += 1

        latencies.append(latency_ms)
        confs.append(est_conf)
        total_detections += dets
        series.append(
            {
                "frame_index": idx,
                "filename": fpath.name,
                "latency_ms": latency_ms,
                "fps": round(1000.0 / latency_ms, 1) if latency_ms > 0 else 0.0,
                "detections": dets,
                "avg_confidence": est_conf,
            }
        )

    annotated_video_rel: str | None = None
    if open_backend is not None or depth_predictor is not None:
        out_mp4 = run_dir / "annotated_preview.mp4"
        if _stitch_annotated_video(annotated_dir, out_mp4, fps=8):
            if Path(output_relative_dir).is_absolute():
                annotated_video_rel = str(out_mp4)
            else:
                annotated_video_rel = f"{output_relative_dir.strip('/')}/{run_id}/annotated_preview.mp4"
            if not save_frames:
                import shutil

                for f in frame_files:
                    f.unlink(missing_ok=True)
                shutil.rmtree(annotated_dir, ignore_errors=True)
                shutil.rmtree(depth_16_dir, ignore_errors=True)

    sorted_lat = sorted(latencies)
    p50_idx = min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.50)) if sorted_lat else 0
    p95_idx = min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.95)) if sorted_lat else 0
    mean_lat = round(statistics.mean(latencies), 2) if latencies else 0.0
    p50_lat = round(sorted_lat[p50_idx], 2) if sorted_lat else 0.0
    p95_lat = round(sorted_lat[p95_idx], 2) if sorted_lat else 0.0
    non_zero_confs = [c for c in confs if c > 0]
    mean_conf = round(statistics.mean(non_zero_confs), 3) if non_zero_confs else 0.0
    # 5-bin confidence histogram (0.0-0.2 .. 0.8-1.0) for MLflow-style distribution charts
    conf_bins = {"0.0–0.2": 0, "0.2–0.4": 0, "0.4–0.6": 0, "0.6–0.8": 0, "0.8–1.0": 0}
    for c in non_zero_confs:
        if c < 0.2:
            conf_bins["0.0–0.2"] += 1
        elif c < 0.4:
            conf_bins["0.2–0.4"] += 1
        elif c < 0.6:
            conf_bins["0.4–0.6"] += 1
        elif c < 0.8:
            conf_bins["0.6–0.8"] += 1
        else:
            conf_bins["0.8–1.0"] += 1

    run_payload = {
        "run_id": run_id,
        "run_name": effective_run_name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": model_name,
        "model_task": task,
        "runtime_backend": runtime_backend,
        "runtime_note": runtime_note,
        "video_relative_path": video_relative_path,
        "annotated_video_relative_path": annotated_video_rel,
        "class_counts": dict(class_counts.most_common(20)),
        "params": {
            "config_name": config_name or None,
            "every_nth": every_nth,
            "conf_threshold": conf_threshold,
            "max_frames": max_frames,
            "model_task": task,
            "prompt": prompt or None,
            "native_resolution": f"{native_w}x{native_h}" if native_w and native_h else None,
            "effective_resolution": f"{effective_w}x{effective_h}" if effective_w and effective_h else None,
            "auto_resized": needs_resize,
            "resize_mode": resize_mode if needs_resize else None,
        },
        "output_dir": str(run_dir),
        "conf_histogram": conf_bins,
        "metrics": {
            "frames_evaluated": len(series),
            "extract_seconds": ext_res.elapsed_seconds,
            "mean_latency_ms": mean_lat,
            "p50_latency_ms": p50_lat,
            "p95_latency_ms": p95_lat,
            "min_latency_ms": round(min(latencies), 2) if latencies else 0.0,
            "max_latency_ms": round(max(latencies), 2) if latencies else 0.0,
            "mean_fps": round(1000.0 / mean_lat, 1) if mean_lat > 0 else 0.0,
            "mean_confidence": mean_conf,
            "total_detections": total_detections,
        },
        "series": series,
    }
    # Persist per-frame CSV & JSON directly inside the run output folder
    (run_dir / "per_frame_results.json").write_text(json.dumps(run_payload, indent=2), encoding="utf-8")
    (run_dir / "per_frame_results.csv").write_text(export_run_csv(run_payload), encoding="utf-8")
    return run_payload
