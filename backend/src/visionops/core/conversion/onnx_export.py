"""Open-source Conversion Studio core: PyTorch -> ONNX -> TensorRT capability check & exporter (VO-011 / VO-012)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ConversionCapabilities:
    torch_available: bool
    onnx_available: bool
    onnxruntime_available: bool
    tensorrt_available: bool
    cuda_available: bool


CONVERSION_COMPATIBILITY_MATRIX: list[dict] = [
    {
        "source_ext": ".pt / .torchscript",
        "model_family": "PyTorch TorchScript / nn.Module Checkpoints (BSD / Apache-2.0)",
        "supported_targets": ["onnx", "torchscript", "jit"],
        "supported_precisions": ["fp32", "fp16", "int8"],
        "notes": "Native torch.onnx.export & torch.jit tracing with automatic ONNX Runtime parity verification and INT8 dynamic quantization.",
    },
    {
        "source_ext": ".onnx",
        "model_family": "ONNX Computation Graph (Apache-2.0 / MIT ORT)",
        "supported_targets": ["onnx"],
        "supported_precisions": ["int8"],
        "notes": "Direct ONNX -> INT8 dynamic quantized ONNX via ONNX Runtime without re-exporting from PyTorch.",
    },
    {
        "source_ext": ".safetensors / .pth / .bin",
        "model_family": "Raw Weight-Only State Dicts (SAM 2 / Depth Anything / HF)",
        "supported_targets": [],
        "supported_precisions": [],
        "notes": "State-dict weights lack computation graphs; export via HuggingFace Optimum or trace your nn.Module to TorchScript/ONNX first.",
    },
    {
        "source_ext": ".engine / .plan / .tflite / .mlpackage / .gguf",
        "model_family": "Pre-Compiled Target Runtime Artifacts",
        "supported_targets": [],
        "supported_precisions": [],
        "notes": "Already compiled for a specific edge/GPU runtime and cannot be re-exported to another format.",
    },
]


def get_conversion_capabilities() -> dict:
    def _has(mod: str) -> bool:
        try:
            __import__(mod)
            return True
        except ImportError:
            return False

    torch_ok = _has("torch")
    cuda_ok = False
    if torch_ok:
        import torch  # type: ignore[import-not-found]
        cuda_ok = bool(torch.cuda.is_available())

    return asdict(
        ConversionCapabilities(
            torch_available=torch_ok,
            onnx_available=_has("onnx"),
            onnxruntime_available=_has("onnxruntime"),
            tensorrt_available=_has("tensorrt"),
            cuda_available=cuda_ok,
        )
    )


def export_torch_to_onnx_and_verify(
    model: object,
    input_shape: tuple[int, ...],
    output_path: str,
    *,
    opset: int = 17,
    atol: float = 1e-4,
) -> dict:
    """Export an eval-mode PyTorch nn.Module to ONNX and verify output parity with ONNX Runtime."""
    caps = get_conversion_capabilities()
    if not caps["torch_available"]:
        raise RuntimeError("PyTorch is required for ONNX export. Install with: uv pip install torch")

    import numpy as np  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]

    model.eval()  # type: ignore[attr-defined]
    dummy = torch.randn(*input_shape)
    with torch.no_grad():
        ref_out = model(dummy).detach().cpu().numpy()  # type: ignore[operator]

    torch.onnx.export(
        model,
        dummy,
        output_path,
        opset_version=opset,
        input_names=["input"],
        output_names=["output"],
        do_constant_folding=True,
    )

    parity: dict = {"verified": False, "max_abs_diff": None}
    if caps["onnxruntime_available"]:
        import onnxruntime as ort  # type: ignore[import-not-found]

        sess = ort.InferenceSession(output_path, providers=["CPUExecutionProvider"])
        ort_out = sess.run(["output"], {"input": dummy.numpy()})[0]
        max_diff = float(np.max(np.abs(ref_out - ort_out)))
        parity = {"verified": max_diff <= atol, "max_abs_diff": round(max_diff, 8), "atol": atol}

    return {
        "output_path": output_path,
        "opset": opset,
        "input_shape": list(input_shape),
        "parity": parity,
    }


def detect_output_head_nodes(onnx_path: str, *, hops: int = 2) -> list[str]:
    """Identify terminal detection/regression head nodes within `hops` of graph outputs.

    Keeping final box-regression / classification head nodes in FP32/FP16 while quantizing
    the backbone to Static INT8 preserves bounding-box coordinate precision cleanly.
    """
    import onnx  # type: ignore[import-not-found]

    model = onnx.load(onnx_path)
    producer_of: dict[str, Any] = {}
    for node in model.graph.node:
        for out_name in node.output:
            producer_of[out_name] = node

    frontier = [o.name for o in model.graph.output]
    protected: list[str] = []
    seen_names: set[str] = set()

    for _ in range(max(1, int(hops))):
        next_frontier: list[str] = []
        for tensor_name in frontier:
            node = producer_of.get(tensor_name)
            if node is None:
                continue
            node_name = node.name or f"{node.op_type}_{len(protected)}"
            if node_name not in seen_names and node.name:
                seen_names.add(node_name)
                protected.append(node.name)
            for inp in node.input:
                next_frontier.append(inp)
        frontier = next_frontier
    return protected


def quantize_onnx_static_mixed_precision(
    onnx_path: str,
    output_path: str,
    calibration_inputs: list[dict[str, Any]] | None = None,
    *,
    calibration_method: str = "minmax",
    protect_head_nodes: bool = True,
    head_hops: int = 1,
    custom_exclude_nodes: list[str] | None = None,
) -> dict[str, Any]:
    """Static INT8 Post-Training Quantization (PTQ) with calibration data and automatic
    FP32/FP16 detection-head protection (INT8 backbone + full-precision regression head).
    """
    import math
    import os
    import time
    from pathlib import Path

    import numpy as np
    import onnxruntime as ort  # type: ignore[import-not-found]
    from onnxruntime.quantization import (  # type: ignore[import-not-found]
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    max_onnx_bytes = 512 * 1024 * 1024  # 512 MiB cap for synchronous static PTQ
    max_calib_tensor_elems = 16_777_216  # 64 MB float32 max per calibration tensor
    max_calib_batches = 32
    max_head_hops = 8

    t0 = time.perf_counter()
    src = Path(onnx_path).resolve()
    dst = Path(output_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
    src_size = src.stat().st_size
    if src_size <= 0 or src_size > max_onnx_bytes:
        raise ValueError(
            f"ONNX model size ({src_size} bytes) exceeds static PTQ limit ({max_onnx_bytes} bytes)."
        )
    if int(head_hops) < 0 or int(head_hops) > max_head_hops:
        raise ValueError(f"head_hops ({head_hops}) must be within [0..{max_head_hops}].")
    cm_key = calibration_method.strip().lower()
    if cm_key not in {"minmax", "entropy", "percentile"}:
        raise ValueError(f"Unsupported calibration_method: {calibration_method!r}")
    if calibration_inputs is not None and len(calibration_inputs) > max_calib_batches:
        raise ValueError(f"calibration_inputs count ({len(calibration_inputs)}) exceeds max ({max_calib_batches}).")

    dst.parent.mkdir(parents=True, exist_ok=True)

    ref_sess = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
    input_meta = ref_sess.get_inputs()
    output_names = [o.name for o in ref_sess.get_outputs()]

    # Build representative calibration batches (or deterministic synthetic fallback if caller didn't pass arrays)
    cal_batches: list[dict[str, np.ndarray]] = []
    if calibration_inputs:
        for batch in calibration_inputs:
            feed: dict[str, np.ndarray] = {}
            for k, v in batch.items():
                arr = np.asarray(v, dtype=np.float32)
                if arr.size > max_calib_tensor_elems:
                    raise ValueError(
                        f"Calibration tensor {k!r} elements ({arr.size:,}) exceeds limit ({max_calib_tensor_elems:,})."
                    )
                feed[k] = arr
            cal_batches.append(feed)
    else:
        validated_shapes: list[tuple[str, list[int]]] = []
        for inp in input_meta:
            shape = [int(d) if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
            elems = math.prod(shape) if shape else 1
            if elems > max_calib_tensor_elems:
                raise ValueError(
                    f"Model input {inp.name!r} static shape {shape} ({elems:,} elements) exceeds "
                    f"safe calibration allocation budget ({max_calib_tensor_elems:,} elements)."
                )
            validated_shapes.append((inp.name, shape))
        rng = np.random.default_rng(42)
        for _ in range(8):
            sample_feed: dict[str, np.ndarray] = {}
            for name, shape in validated_shapes:
                sample_feed[name] = rng.standard_normal(shape).astype(np.float32)
            cal_batches.append(sample_feed)

    class _ArrayCalibrationReader(CalibrationDataReader):
        def __init__(self, batches: list[dict[str, np.ndarray]]) -> None:
            self._iter = iter(batches)

        def get_next(self) -> dict[str, np.ndarray] | None:
            return next(self._iter, None)

        def rewind(self) -> None:
            self._iter = iter(cal_batches)

    exclude: list[str] = list(custom_exclude_nodes or [])
    head_protected: list[str] = []
    if protect_head_nodes:
        head_protected = detect_output_head_nodes(str(src), hops=head_hops)
        for n in head_protected:
            if n not in exclude:
                exclude.append(n)

    cm_map = {
        "minmax": CalibrationMethod.MinMax,
        "entropy": CalibrationMethod.Entropy,
        "percentile": CalibrationMethod.Percentile,
    }
    cal_enum = cm_map.get(calibration_method.strip().lower(), CalibrationMethod.MinMax)

    quantize_static(
        model_input=str(src),
        model_output=str(dst),
        calibration_data_reader=_ArrayCalibrationReader(cal_batches),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=cal_enum,
        nodes_to_exclude=exclude,
    )

    # Verify numerical parity & latency on calibration probe
    q_sess = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
    probe = cal_batches[0]

    t_ref0 = time.perf_counter()
    ref_out = ref_sess.run(output_names, probe)[0]
    ref_ms = (time.perf_counter() - t_ref0) * 1000.0

    t_q0 = time.perf_counter()
    q_out = q_sess.run(output_names, probe)[0]
    q_ms = (time.perf_counter() - t_q0) * 1000.0

    diff = np.abs(ref_out.astype(np.float64) - q_out.astype(np.float64))
    max_abs = float(np.max(diff))
    mean_abs = float(np.mean(diff))
    r_flat = ref_out.astype(np.float64).reshape(-1)
    q_flat = q_out.astype(np.float64).reshape(-1)
    cos_sim = float(np.dot(r_flat, q_flat) / max(1e-12, np.linalg.norm(r_flat) * np.linalg.norm(q_flat)))

    orig_bytes = os.path.getsize(src)
    quant_bytes = os.path.getsize(dst)
    size_red_pct = ((orig_bytes - quant_bytes) / max(1, orig_bytes)) * 100.0

    return {
        "operation": "conversion.static_int8_mixed_precision_ptq",
        "source_path": str(src),
        "output_path": str(dst),
        "calibration_samples": len(cal_batches),
        "calibration_method": calibration_method.strip().lower(),
        "protect_head_nodes": protect_head_nodes,
        "protected_head_nodes": head_protected,
        "excluded_nodes_total": len(exclude),
        "orig_size_bytes": orig_bytes,
        "quant_size_bytes": quant_bytes,
        "size_reduction_pct": round(size_red_pct, 2),
        "fp32_latency_ms": round(ref_ms, 3),
        "int8_latency_ms": round(q_ms, 3),
        "max_abs_diff": round(max_abs, 6),
        "mean_abs_diff": round(mean_abs, 6),
        "cosine_similarity": round(cos_sim, 6),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
