"""Production OCR Detect-Then-Read, Perspective Deskew, Deterministic Validation & CER/WER Evaluation."""

from visionops.core.ocr.pipeline import (
    crop_and_deskew_roi,
    evaluate_ocr,
    generate_synthetic_ocr_crops,
    validate_ocr_text,
)

__all__ = [
    "crop_and_deskew_roi",
    "evaluate_ocr",
    "generate_synthetic_ocr_crops",
    "validate_ocr_text",
]
