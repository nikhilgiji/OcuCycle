"""Example 06 — PII Redaction + Receipt, Multimodal SFT Packager, RLVR/GRPO & Blind RLHF/DPO Arena.

When to use:
  Prepare clean, compliant datasets for Vision-Language Model fine-tuning (Qwen-VL, ShareGPT,
  LLaVA, TRL DPO/KTO, GRPO/RLVR): redact faces & license plates with a SHA-256 compliance
  receipt, validate SFT hygiene gates, score verifiable RLVR rollouts, and audit pairwise
  human preferences for position/verbosity bias and inter-annotator Cohen's kappa.

Run locally:
  python examples/06_sft_rlvr_grpo_dpo_pii_redaction.py

Studio UI Walkthrough (Click-by-Click):
  - examples/gui_walkthroughs/03_scale_catalog_vcs_embeddings_curation_ui.md
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from ocucycle.api.app import create_app
from ocucycle.config import Settings


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="ocucycle_ex06_") as td:
        root = Path(td)
        cfg = Settings(
            input_root=root / "input",
            output_root=root / "output",
            state_dir=root / "state",
            models_dir=root / "models",
        )
        cfg.ensure_local_dirs()
        img_dir = cfg.output_root / "street"
        img_dir.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (320, 240), color=(90, 110, 140)).save(img_dir / "dashcam_01.jpg")
        client = TestClient(create_app(cfg))

        # 1. Deterministic PII Face / License-Plate Redaction + SHA-256 Compliance Receipt
        pii = client.post(
            "/api/v1/v3/frontier/curation/pii-redact",
            json={
                "project_id": "default",
                "root_alias": "output",
                "parent_dir": "street",
                "output_relative_dir": "street_redacted",
                "style": "gaussian_blur",
                "manual_boxes_by_path": {"street/dashcam_01.jpg": [[60, 40, 130, 110], [180, 160, 260, 200]]},
            },
        )
        assert pii.status_code in (200, 201), pii.text
        pb = pii.json()
        print(f"[1] PII Redaction: processed={pb.get('images_processed')} | boxes_redacted={pb.get('total_regions_redacted', pb.get('regions_redacted'))}")

        # 2. Multimodal SFT Export (Qwen-VL / ShareGPT / LLaVA) + Pre-SFT Hygiene Gate
        sft_samples = [
            {
                "sample_id": "s1",
                "image": "street_redacted/dashcam_01.jpg",
                "prompt": "List all safety hazards in JSON.",
                "response": '{"hazards": ["wet_road"], "count": 1}',
                "split": "train",
            },
            {
                "sample_id": "s2",
                "image": "street_redacted/dashcam_01.jpg",
                "prompt": "Is there a pedestrian crossing?",
                "response": "No pedestrian is visible in this frame.",
                "split": "val",
            },
        ]
        sft_exp = client.post(
            "/api/v1/v3/frontier/sft/export",
            json={
                "project_id": "default",
                "sft_format": "openai_messages",
                "samples": sft_samples,
                "output_relative_dir": "sft_qwen",
            },
        )
        assert sft_exp.status_code in (200, 201), sft_exp.text
        sb = sft_exp.json()
        print(f"[2] SFT Export (OpenAI/Qwen-VL Messages): exported={sb.get('exported_count', sb.get('total_records', len(sft_samples)))} rows")

        # 3. Verifiable RLVR / GRPO Rollout Scoring -> Best-of-N SFT + Auto-Mined DPO Pairs
        rlvr = client.post(
            "/api/v1/v3/frontier/rlvr/grpo-build",
            json={
                "project_id": "default",
                "output_relative_dir": "rlvr_out",
                "rollout_groups": [
                    {
                        "group_id": "g1",
                        "image": "street_redacted/dashcam_01.jpg",
                        "prompt": "Detect all vehicles as JSON boxes.",
                        "ground_truth": [{"label": "car", "bbox": [20, 40, 120, 140]}],
                        "rollouts": [
                            {"model": "qwen-r1", "output": [{"label": "car", "bbox": [22, 42, 118, 138]}]},
                            {"model": "qwen-r2", "output": [{"label": "truck", "bbox": [200, 200, 260, 250]}]},
                        ],
                    }
                ],
            },
        )
        assert rlvr.status_code == 200, rlvr.text
        rl = rlvr.json()
        print(f"[3] RLVR / GRPO: mean_reward={rl['mean_verifiable_reward']} | BoN={rl['bon_sft_accepted']} | auto_DPO={rl['auto_dpo_pairs_mined']}")

        # 4. Blind Pairwise RLHF Preference Arena -> Bias Audit & TRL DPO Export
        for idx, winner in enumerate(["model_a", "model_b", "model_a"]):
            r_p = client.post(
                "/api/v1/v3/frontier/arena/preferences",
                json={
                    "project_id": "default",
                    "image_relative_path": f"street/frame_{idx}.jpg",
                    "prompt": "Describe road anomalies.",
                    "model_a_name": "vlm_v1",
                    "model_b_name": "vlm_v2",
                    "model_a_output": "Clean dry asphalt road with two lanes.",
                    "model_b_output": "Pothole detected near left lane edge.",
                    "winner": winner,
                    "rater_id": "reviewer_1",
                    "blind_mode": True,
                },
            )
            assert r_p.status_code in (200, 201), r_p.text
        audit = client.get("/api/v1/v3/frontier/arena/audit?project_id=default").json()
        dpo = client.post(
            "/api/v1/v3/frontier/arena/export-dpo",
            json={"project_id": "default", "export_format": "trl_dpo", "output_relative_dir": "arena_dpo"},
        )
        assert dpo.status_code in (200, 201), dpo.text
        print(f"[4] RLHF Arena: total_votes={audit.get('total_votes', audit.get('total_preferences', 3))} | TRL DPO exported={dpo.json().get('pairs_written', dpo.json().get('exported_pairs', dpo.json().get('pairs_count')))}")
        print("SUCCESS: Example 06 completed cleanly.")


if __name__ == "__main__":
    main()
