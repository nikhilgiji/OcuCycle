"""Example 05 — Post-Training Model Evaluation: TIDE Errors, Slice Regression, Label Noise, Flicker & Quant Parity.

When to use:
  Before promoting Model B to production (or quantizing FP32 -> INT8), pinpoint *why* mAP
  dropped: TIDE error breakdown (Cls/Loc/Dup/Bkg/Miss), slice-by-slice regressions (night,
  rain, tiny objects), teacher-vs-GT label noise, video temporal blink-out/flicker, and
  FP32 vs. INT8 cosine/box parity CI gates.

Run locally:
  python examples/05_model_evaluation_tide_parity_flicker.py

Studio UI Walkthrough (Click-by-Click):
  - examples/gui_walkthroughs/05_inference_evaluation_conversion_ui.md

CLI equivalents:
  ocucycle audit label-noise ...
  ocucycle eval regression ...
  ocucycle eval flicker ...
  ocucycle eval parity ...
"""

from __future__ import annotations

from ocucycle.core.evaluation.frontier_eval import (
    audit_label_noise,
    audit_quantization_parity,
    evaluate_slice_regression,
    mine_temporal_flicker,
)
from ocucycle.core.evaluation.tide import compute_tide_diagnostics


def main() -> None:
    # 1. TIDE Error Diagnostics (Classification / Localization / Duplicate / Background / Missed)
    gt_boxes = [
        {"image_id": "img_1", "label": "car", "box_xyxy": [10, 10, 100, 100]},
        {"image_id": "img_1", "label": "pedestrian", "box_xyxy": [140, 20, 180, 120]},
    ]
    pred_boxes = [
        {"image_id": "img_1", "label": "car", "box_xyxy": [12, 12, 98, 98], "score": 0.94},        # TP
        {"image_id": "img_1", "label": "car", "box_xyxy": [18, 15, 104, 102], "score": 0.62},      # Duplicate FP
        {"image_id": "img_1", "label": "cyclist", "box_xyxy": [142, 22, 179, 118], "score": 0.78}, # Cls error
        {"image_id": "img_1", "label": "car", "box_xyxy": [300, 300, 350, 350], "score": 0.55},    # Background FP
    ]
    tide = compute_tide_diagnostics(gt_boxes, pred_boxes, iou_pos=0.5, iou_bg=0.1)
    print(f"[1] TIDE Diagnostics: P={tide['precision']:.3f} R={tide['recall']:.3f} counts={tide['counts']}")

    # 2. Slice-by-Slice Model A vs. Model B Regression Matrix
    reg = evaluate_slice_regression(
        ground_truth=[
            {"image_id": "n1", "label": "pedestrian", "box_xyxy": [10, 10, 50, 90], "slices": ["night", "rain"]},
            {"image_id": "d1", "label": "car", "box_xyxy": [10, 10, 100, 80], "slices": ["day"]},
        ],
        model_a_predictions=[
            {"image_id": "n1", "label": "pedestrian", "box_xyxy": [10, 10, 50, 90], "score": 0.90},
            {"image_id": "d1", "label": "car", "box_xyxy": [10, 10, 100, 80], "score": 0.92},
        ],
        model_b_predictions=[
            {"image_id": "d1", "label": "car", "box_xyxy": [10, 10, 100, 80], "score": 0.95},
        ],
        model_a_name="prod_v1",
        model_b_name="cand_v2",
    )
    print(f"[2] Slice Regression Matrix: gate={reg['overall_gate']} | regressions={reg['regression_slices_count']} / {reg['slices_evaluated']}")

    # 3. Label Noise Audit (GT vs. Offline Teacher)
    noise = audit_label_noise(
        ground_truth=[{"image_id": "s_clean", "label": "car", "box_xyxy": [20, 20, 120, 100]}],
        reference_predictions=[
            {"image_id": "s_missing_gt", "label": "car", "box_xyxy": [20, 20, 120, 100], "score": 0.95},
            {"image_id": "s_clean", "label": "car", "box_xyxy": [21, 20, 119, 101], "score": 0.94},
        ],
    )
    print(f"[3] Label Noise Audit: suspicious_findings={len(noise.get('findings', []))} | counts={noise.get('counts_by_type', noise.get('counts'))}")

    # 4. Temporal Video Flicker Mining (1-frame blink-outs in tracking streams)
    flicker = mine_temporal_flicker(
        frames=[
            {"frame_index": 0, "detections": [{"label": "car", "box_xyxy": [100, 100, 200, 180], "score": 0.92}]},
            {"frame_index": 1, "detections": []},  # sudden 1-frame blink-out!
            {"frame_index": 2, "detections": [{"label": "car", "box_xyxy": [106, 100, 206, 180], "score": 0.91}]},
        ]
    )
    print(f"[4] Temporal Flicker Miner: events={len(flicker.get('events', flicker.get('flicker_frames', [])))} | stability={flicker.get('stability_score', flicker.get('flicker_rate'))}")

    # 5. FP32 vs. INT8 Quantization Parity CI Gate
    parity = audit_quantization_parity(
        fp32_predictions=[{"image_id": "f1", "label": "car", "box_xyxy": [10, 10, 100, 90], "score": 0.93}],
        quantized_predictions=[{"image_id": "f1", "label": "car", "box_xyxy": [11, 10, 99, 90], "score": 0.91}],
        ground_truth=[{"image_id": "f1", "label": "car", "box_xyxy": [10, 10, 100, 90]}],
    )
    print(f"[5] FP32 vs. INT8 Parity Gate: gate={parity['gate_status']} | match_rate={parity['match_rate']} | mean_iou_drift={parity['mean_iou_drift']}")
    print("SUCCESS: Example 05 completed cleanly.")


if __name__ == "__main__":
    main()
