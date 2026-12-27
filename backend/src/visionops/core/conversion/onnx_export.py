"""Open-source Conversion Studio core: PyTorch -> ONNX -> TensorRT capability check & exporter (VO-011 / VO-012)."""

from __future__ import annotations

from dataclasses import asdict, dataclass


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
