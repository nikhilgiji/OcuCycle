"""End-to-End Tests for the SFT & RLHF/GRPO Data Engine Pack (F123 / F132-Pro / F135 · Apache-2.0)."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from visionops.api.app import create_app
from visionops.config import Settings
from visionops.vision_cli import run_cli


def _test_client(tmp_path: Path) -> tuple[TestClient, Settings]:
    cfg = Settings(
        input_root=tmp_path / "data" / "input",
        output_root=tmp_path / "data" / "output",
        state_dir=tmp_path / "var" / "state",
        models_dir=tmp_path / "models",
    )
    cfg.ensure_local_dirs()
    return TestClient(create_app(cfg)), cfg


def test_sft_multimodal_packager_formats_abstention_and_hygiene_gate(tmp_path: Path) -> None:
    client, cfg = _test_client(tmp_path)
    samples = [
        {
            "sample_id": "dock_01.jpg",
            "relative_path": "dock_01.jpg",
            "width": 1000,
            "height": 500,
            "split": "train",
            "label_state": "annotated",
            "caption": "Forklift approaching bay 3.",
            "annotations": [{"ann_id": "b1", "kind": "bbox", "class_name": "forklift", "bbox_xyxy": [100, 100, 500, 400]}],
        },
        {
            "sample_id": "dock_empty_02.jpg",
            "relative_path": "dock_empty_02.jpg",
            "width": 1000,
            "height": 500,
            "split": "train",
            "label_state": "reviewed_negative",
            "caption": "Empty warehouse floor.",
            "annotations": [],
        },
        {
            "sample_id": "dock_val_03.jpg",
            "relative_path": "dock_val_03.jpg",
            "width": 1000,
            "height": 500,
            "split": "val",
            "label_state": "annotated",
            "annotations": [{"ann_id": "b2", "kind": "bbox", "class_name": "pallet", "bbox_xyxy": [200, 50, 600, 250]}],
        },
    ]

    # Export across all 3 standard SFT formats
    for fmt in ("openai_messages", "sharegpt", "llava"):
        r = client.post(
            "/api/v1/v3/frontier/sft/export",
            json={
                "project_id": "default",
                "samples": samples,
                "sft_format": fmt,
                "task_mode": "mixed",
                "coord_mode": "norm_1000",
                "output_relative_dir": f"sft_{fmt}",
            },
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["grounding_turns"] == 2
        assert body["abstention_turns"] == 1
        assert body["caption_turns"] == 2
        assert body["total_records"] == 5
        assert body["hygiene"]["gate_status"] == "PASS"
        assert Path(body["files"]["all"]).exists()
        assert Path(body["files"]["train"]).exists()
        assert Path(body["files"]["val"]).exists()

        # Verify [0..1000] normalized coords on first grounding turn
        first = body["preview"][0]
        asst = first["messages"][-1]["content"] if fmt == "openai_messages" else first["conversations"][-1]["value"]
        parsed = json.loads(asst)
        assert parsed["detections"][0]["box_xyxy"] == [100, 200, 500, 800]

    # Also test exporting directly from a VisionVCS HEAD commit!
    Image.new("RGB", (100, 100), (40, 80, 120)).save(cfg.output_root / "vcs_img.png")
    assert client.post(
        "/api/v1/v3/vcs/stage-samples",
        json={
            "project_id": "default",
            "samples": [
                {
                    "sample_id": "vcs_img.png",
                    "relative_path": "vcs_img.png",
                    "metadata": {"width": 100, "height": 100},
                    "label_state": "reviewed_negative",
                }
            ],
        },
    ).status_code == 200
    assert client.post("/api/v1/v3/vcs/commit", json={"project_id": "default", "message": "vcs neg frame"}).status_code == 200
    r_vcs_sft = client.post(
        "/api/v1/v3/frontier/sft/export",
        json={"project_id": "default", "vcs_ref": "HEAD", "sft_format": "sharegpt", "task_mode": "grounding"},
    )
    assert r_vcs_sft.status_code == 200, r_vcs_sft.text
    assert r_vcs_sft.json()["abstention_turns"] == 1

    # Pre-SFT Hygiene Gate catches image-token mismatch, duplicates, AND train-vs-eval contamination
    bad_records = [
        {
            "id": "bad_tok",
            "images": ["a.jpg", "b.jpg"],
            "split": "train",
            "conversations": [{"from": "human", "value": "<image>\nOnly one token!"}, {"from": "gpt", "value": "ok"}],
        },
        {
            "id": "dup_1",
            "images": ["shared_leak.jpg"],
            "split": "train",
            "conversations": [{"from": "human", "value": "<image>\nDescribe"}, {"from": "gpt", "value": "car"}],
        },
        {
            "id": "dup_2",
            "images": ["shared_leak.jpg"],
            "split": "train",
            "conversations": [{"from": "human", "value": "<image>\nDescribe"}, {"from": "gpt", "value": "car"}],
        },
        {
            "id": "eval_leak",
            "images": ["shared_leak.jpg"],
            "split": "val",
            "conversations": [{"from": "human", "value": "<image>\nEval prompt"}, {"from": "gpt", "value": "car"}],
        },
    ]
    r_val = client.post("/api/v1/v3/frontier/sft/validate", json={"project_id": "default", "records": bad_records})
    assert r_val.status_code == 200
    v = r_val.json()
    assert v["gate_status"] == "FAIL"
    assert v["issues_by_type"]["image_token_mismatch"] == 1
    assert v["issues_by_type"]["duplicate_image_prompt_pair"] == 1
    assert v["issues_by_type"]["eval_split_contamination"] == 1
    assert "shared_leak.jpg" in v["contaminated_images"]


def test_rlvr_grpo_verifiable_rewards_bon_sft_and_auto_dpo(tmp_path: Path) -> None:
    client, _ = _test_client(tmp_path)
    groups = [
        {
            "group_id": "g_pos",
            "image": "f1.jpg",
            "prompt": "Detect forklifts in JSON.",
            "ground_truth": [{"label": "forklift", "box_xyxy": [100, 100, 300, 300]}],
            "rollouts": [
                {"model": "m_good", "output": '{"detections": [{"label": "forklift", "box_xyxy": [102, 102, 298, 298]}]}'},
                {"model": "m_wrong", "output": '{"detections": [{"label": "car", "box_xyxy": [10, 10, 80, 80]}]}'},
                {"model": "m_bad_json", "output": "I see a forklift maybe."},
            ],
        },
        {
            "group_id": "g_neg",
            "image": "f2_empty.jpg",
            "prompt": "Detect forklifts in JSON.",
            "ground_truth": [],
            "rollouts": [
                {"model": "m_abstain", "output": '{"detections": []}'},
                {"model": "m_halluc", "output": '{"detections": [{"label": "forklift", "box_xyxy": [50, 50, 200, 200]}]}'},
            ],
        },
    ]
    r = client.post(
        "/api/v1/v3/frontier/rlvr/grpo-build",
        json={"project_id": "default", "rollout_groups": groups, "output_relative_dir": "rlvr_out"},
    )
    assert r.status_code == 200, r.text
    res = r.json()
    assert res["groups_processed"] == 2
    assert res["total_rollouts_scored"] == 5
    assert res["bon_sft_accepted"] == 2
    assert res["auto_dpo_pairs_mined"] == 2

    # Check reward ordering & GRPO advantage polarity on positive & negative groups
    g_pos_rollouts = res["grpo_preview"][0]["rollouts"]
    assert g_pos_rollouts[0]["reward"] > 0.90 and g_pos_rollouts[0]["advantage"] > 0
    assert g_pos_rollouts[2]["reward"] == 0.0 and g_pos_rollouts[2]["advantage"] < 0

    g_neg_rollouts = res["grpo_preview"][1]["rollouts"]
    assert g_neg_rollouts[0]["reward"] == 1.0  # perfect abstention
    assert g_neg_rollouts[1]["hallucination_penalty"] > 0 and g_neg_rollouts[1]["reward"] < 0.25

    for key in ("grpo_jsonl", "bon_sft_jsonl", "auto_dpo_jsonl"):
        assert Path(res["files"][key]).exists()


def test_rlhf_arena_elo_blind_bias_audit_iaa_kappa_and_trl_kto_exports(tmp_path: Path) -> None:
    client, _ = _test_client(tmp_path)

    # Submit 8 votes across 3 models (base, sft-v1, grpo-v2) + multi-rater overlap + both_bad + position bias
    votes = [
        # 6 votes where Left model (grpo-v2) wins with longer output -> tests Elo + position & verbosity warnings
        ("img1.jpg", "grpo-v2", "base", "Detailed accurate detection of 3 forklifts at [10,20,100,120].", "car", "model_a", "rater_1", "grpo-v2"),
        ("img1.jpg", "grpo-v2", "base", "Detailed accurate detection of 3 forklifts at [10,20,100,120].", "car", "model_a", "rater_2", "grpo-v2"),
        ("img2.jpg", "grpo-v2", "sft-v1", "Accurate box + clean mask with zero false positives in bay 2.", "box", "model_a", "rater_1", "grpo-v2"),
        ("img2.jpg", "grpo-v2", "sft-v1", "Accurate box + clean mask with zero false positives in bay 2.", "box", "model_a", "rater_2", "grpo-v2"),
        ("img3.jpg", "sft-v1", "base", "Detected worker wearing hardhat and vest near conveyor.", "none", "model_a", "rater_1", "sft-v1"),
        ("img4.jpg", "sft-v1", "base", "Detected pallet jack and safety cone accurately.", "none", "model_a", "rater_1", "sft-v1"),
        ("img5.jpg", "sft-v1", "base", "Correct count and tight bounding boxes on all 4 bins.", "err", "model_a", "rater_2", "sft-v1"),
        # Plus a `both_bad` vote that KTO recovers as 2 undesirable examples!
        ("img6.jpg", "base", "sft-v1", "hallucinated giraffe", "hallucinated elephant", "both_bad", "rater_1", "base"),
    ]
    for img, ma, mb, oa, ob, w, rater, left_m in votes:
        r = client.post(
            "/api/v1/v3/frontier/arena/preferences",
            json={
                "project_id": "default",
                "image_relative_path": img,
                "prompt": "Detect safety objects.",
                "model_a_name": ma,
                "model_b_name": mb,
                "model_a_output": oa,
                "model_b_output": ob,
                "winner": w,
                "rater_id": rater,
                "displayed_left_model": left_m,
                "blind_mode": True,
            },
        )
        assert r.status_code == 201, r.text

    # Verify Elo ordering: grpo-v2 > sft-v1 > base
    summary = client.get("/api/v1/v3/frontier/arena/preferences?project_id=default").json()
    elo_by_model = {row["model"]: row["elo_rating"] for row in summary["leaderboard"]}
    assert elo_by_model["grpo-v2"] > elo_by_model["sft-v1"] > elo_by_model["base"]

    # Verify Bias & IAA Audit
    audit = client.get("/api/v1/v3/frontier/arena/audit?project_id=default").json()
    assert audit["position_bias"]["status"] == "WARN"
    assert audit["position_bias"]["left_win_rate_pct"] == 100.0
    assert audit["verbosity_bias"]["status"] == "WARN"
    assert audit["inter_annotator_agreement"]["shared_rater_pairs"] == 2
    assert audit["inter_annotator_agreement"]["raw_agreement_pct"] == 100.0

    # Verify TRL Chat-DPO, KTO (recovering both_bad!), and Reward-Model JSONL exports
    r_trl = client.post(
        "/api/v1/v3/frontier/arena/export-dpo",
        json={"project_id": "default", "output_relative_dir": "exp_trl", "export_format": "trl_dpo"},
    )
    assert r_trl.status_code == 201 and r_trl.json()["exported_pairs"] == 7
    first_trl = json.loads(Path(r_trl.json()["output_file"]).read_text(encoding="utf-8").splitlines()[0])
    assert first_trl["prompt"][0]["role"] == "user" and first_trl["chosen"][0]["role"] == "assistant"

    r_kto = client.post(
        "/api/v1/v3/frontier/arena/export-dpo",
        json={"project_id": "default", "output_relative_dir": "exp_kto", "export_format": "kto"},
    )
    # 7 decisive pairs * 2 = 14 + 1 both_bad * 2 = 16 binary KTO examples!
    assert r_kto.status_code == 201 and r_kto.json()["exported_pairs"] == 16

    r_rm = client.post(
        "/api/v1/v3/frontier/arena/export-dpo",
        json={"project_id": "default", "output_relative_dir": "exp_rm", "export_format": "reward_model"},
    )
    assert r_rm.status_code == 201 and r_rm.json()["exported_pairs"] == 7


def test_sft_rlvr_arena_cli_commands(tmp_path: Path) -> None:
    in_dir, out_dir, state_dir = tmp_path / "in", tmp_path / "out", tmp_path / "state"
    base = ["--input-root", str(in_dir), "--output-root", str(out_dir), "--state-dir", str(state_dir)]

    def _run(extra: list[str]) -> tuple[int, dict]:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = run_cli(base + extra)
        return rc, json.loads(buf.getvalue())

    # SFT export + validate (exit 0 on clean, exit 2 on FAIL)
    samples_f = tmp_path / "samples.json"
    samples_f.write_text(
        json.dumps(
            [
                {
                    "sample_id": "x.jpg",
                    "relative_path": "x.jpg",
                    "width": 100,
                    "height": 100,
                    "label_state": "annotated",
                    "annotations": [{"kind": "bbox", "class_name": "cone", "bbox_xyxy": [10, 10, 50, 50]}],
                }
            ]
        ),
        encoding="utf-8",
    )
    sft_out = tmp_path / "sft_cli_out"
    rc, res_sft = _run(["sft", "export", "--samples", str(samples_f), "-o", str(sft_out), "--format", "sharegpt"])
    assert rc == 0 and res_sft["total_records"] == 1

    rc, res_val = _run(["sft", "validate", res_sft["files"]["all"]])
    assert rc == 0 and res_val["gate_status"] == "PASS"

    broken_f = tmp_path / "broken.jsonl"
    broken_f.write_text(
        json.dumps({"id": "bad", "images": ["a.jpg"], "conversations": [{"from": "human", "value": "missing tag"}, {"from": "gpt", "value": "ok"}]}) + "\n",
        encoding="utf-8",
    )
    rc_fail, res_fail = _run(["sft", "validate", str(broken_f)])
    assert rc_fail == 2 and res_fail["gate_status"] == "FAIL"

    # RLVR build CLI
    roll_f = tmp_path / "rollouts.json"
    roll_f.write_text(
        json.dumps(
            [
                {
                    "image": "x.jpg",
                    "prompt": "Detect cones",
                    "ground_truth": [{"label": "cone", "box_xyxy": [10, 10, 50, 50]}],
                    "rollouts": [
                        {"model": "a", "output": '{"detections": [{"label": "cone", "box_xyxy": [10, 10, 50, 50]}]}'},
                        {"model": "b", "output": "invalid"},
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    rc, res_rl = _run(["rlvr", "build", str(roll_f), "-o", str(tmp_path / "rlvr_cli_out")])
    assert rc == 0 and res_rl["bon_sft_accepted"] == 1 and res_rl["auto_dpo_pairs_mined"] == 1

    # Arena audit CLI
    rc, res_aud = _run(["arena", "audit"])
    assert rc == 0 and res_aud["overall_health"] == "HEALTHY"
