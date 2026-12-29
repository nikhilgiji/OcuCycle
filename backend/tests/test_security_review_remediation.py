"""Adversarial Security Regression Suite Covering Findings S01–S08 from docs/security/SECURITY_REVIEW.md."""

from __future__ import annotations

import io
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from visionops.api.app import create_app
from visionops.config import Settings
from visionops.vision_cli import run_cli

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_cfg(tmp_path: Path, **overrides) -> Settings:
    cfg = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
        models_dir=tmp_path / "models",
        **overrides,
    )
    cfg.ensure_local_dirs()
    return cfg


def _bootstrap_admin(client: TestClient, boot_tok: str) -> dict[str, str]:
    r = client.post(
        "/api/v1/auth/bootstrap",
        json={
            "username": "secadmin",
            "email": "secadmin@ocucycle.ai",
            "password": "Admin!Password2026",
            "bootstrap_token": boot_tok,
        },
    )
    assert r.status_code == 201, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


# =============================================================================
# S01 — Object-Level Authorization (Cross-Project BOLA / IDOR Across All IDs)
# =============================================================================
def test_s01_cross_project_job_artifact_and_object_isolation(tmp_path: Path) -> None:
    boot_tok = "ocu_boot_s01_cross_project_test_secret"
    cfg = _make_cfg(tmp_path, auth_mode="local", server_mode="team", bootstrap_token=boot_tok)
    app = create_app(cfg)
    client = TestClient(app)
    admin_h = _bootstrap_admin(client, boot_tok)

    # Create two disjoint isolated projects: projA and projB
    root_a = tmp_path / "proj_a"
    root_b = tmp_path / "proj_b"
    root_a.mkdir()
    root_b.mkdir()
    pid_a = client.post("/api/v1/v3/projects", headers=admin_h, json={"name": "Project A", "root_dir": str(root_a)}).json()["project"]["id"]
    pid_b = client.post("/api/v1/v3/projects", headers=admin_h, json={"name": "Project B", "root_dir": str(root_b)}).json()["project"]["id"]

    # Create disjoint members: alice (Editor in A only), bob (Editor in B only), carol (Viewer in B only)
    alice_id = client.post(
        "/api/v1/auth/users",
        headers=admin_h,
        json={"username": "alice", "email": "alice@ocucycle.ai", "password": "Alice!Password2026", "global_role": "member"},
    ).json()["user"]["id"]
    bob_id = client.post(
        "/api/v1/auth/users",
        headers=admin_h,
        json={"username": "bob", "email": "bob@ocucycle.ai", "password": "Bob!!Password2026", "global_role": "member"},
    ).json()["user"]["id"]
    carol_id = client.post(
        "/api/v1/auth/users",
        headers=admin_h,
        json={"username": "carol", "email": "carol@ocucycle.ai", "password": "Carol!Password2026", "global_role": "member"},
    ).json()["user"]["id"]

    assert client.post(f"/api/v1/v3/projects/{pid_a}/members", headers=admin_h, json={"user_id": alice_id, "role": "editor"}).status_code == 201
    assert client.post(f"/api/v1/v3/projects/{pid_b}/members", headers=admin_h, json={"user_id": bob_id, "role": "editor"}).status_code == 201
    assert client.post(f"/api/v1/v3/projects/{pid_b}/members", headers=admin_h, json={"user_id": carol_id, "role": "viewer"}).status_code == 201

    alice_tok = client.post("/api/v1/auth/login", json={"identifier": "alice", "password": "Alice!Password2026"}).json()["token"]
    bob_tok = client.post("/api/v1/auth/login", json={"identifier": "bob", "password": "Bob!!Password2026"}).json()["token"]
    carol_tok = client.post("/api/v1/auth/login", json={"identifier": "carol", "password": "Carol!Password2026"}).json()["token"]

    alice_h = {"Authorization": f"Bearer {alice_tok}", "X-OcuCycle-Project": pid_a}
    bob_h = {"Authorization": f"Bearer {bob_tok}", "X-OcuCycle-Project": pid_b}
    carol_h = {"Authorization": f"Bearer {carol_tok}", "X-OcuCycle-Project": pid_b}

    # Create a read-only API key for Bob (member of B)
    bob_ro_key = client.post(
        "/api/v1/auth/api-keys",
        headers={"Authorization": f"Bearer {bob_tok}"},
        json={"name": "Bob ReadOnly", "scopes": "read"},
    ).json()["api_key"]["secret"]
    bob_ro_h = {"Authorization": f"Bearer {bob_ro_key}", "X-OcuCycle-Project": pid_b}

    # Bob uploads a source video and submits a job in Project B + writes a sensitive artifact file
    src_vid = root_b / "input" / "secret_b.mp4"
    src_vid.parent.mkdir(parents=True, exist_ok=True)
    src_vid.write_bytes(b"fake-mp4-data")
    art_dir = root_b / "output" / "secret_run_b"
    art_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), (255, 0, 0)).save(art_dir / "confidential.jpg")

    job_res = client.post(
        "/api/v1/jobs",
        headers=bob_h,
        json={
            "operation": "video.extract",
            "input_root_alias": "input",
            "output_root_alias": "output",
            "output_relative_dir": "secret_run_b",
            "source_paths": ["secret_b.mp4"],
        },
    )
    assert job_res.status_code == 202, job_res.text
    job_b_id = job_res.json()["job"]["id"]

    # Bob also creates a Versioned Dataset, Review Item, and 3D Stream in Project B
    ds_b_id = client.post("/api/v1/v3/datasets", headers=bob_h, json={"project_id": pid_b, "name": "Secret DS B"}).json()["dataset"]["id"]
    rev_res = client.post(
        "/api/v1/v3/review/enqueue",
        headers=bob_h,
        json={"project_id": pid_b, "relative_paths": ["secret_run_b/confidential.jpg"]},
    )
    assert rev_res.status_code == 201, rev_res.text
    rev_item_b_id = rev_res.json()["items"][0]["id"]

    mcap_res = client.post(
        "/api/v1/v3/spatial3d/mcap/ingest",
        headers=bob_h,
        json={
            "project_id": pid_b,
            "stream_name": "Secret Lidar B",
            "source_format": "nuscenes",
            "manifest_json": {"frames": [{"timestamp_ns": 1000, "points": [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]}]},
        },
    )
    assert mcap_res.status_code == 201, mcap_res.text
    stream_b_id = mcap_res.json()["stream"]["stream_id"]

    # ATTACK 1: Alice supplies her authorized Project A header and attempts to access Project B's job/artifacts
    assert client.get(f"/api/v1/jobs/{job_b_id}", headers=alice_h).status_code == 404
    assert client.post(f"/api/v1/jobs/{job_b_id}/cancel", headers=alice_h).status_code == 404
    assert client.post(f"/api/v1/jobs/{job_b_id}/retry", headers=alice_h).status_code == 404
    assert client.get(f"/api/v1/jobs/{job_b_id}/artifacts", headers=alice_h).status_code == 404
    assert client.get(f"/api/v1/jobs/{job_b_id}/files/confidential.jpg", headers=alice_h).status_code == 404

    # ATTACK 2: Alice attempts cross-project access to Project B's project metadata, datasets, review items, and 3D streams
    assert client.get(f"/api/v1/v3/projects/{pid_b}", headers=alice_h).status_code == 404
    assert client.patch(f"/api/v1/v3/projects/{pid_b}/root", headers=alice_h, json={"root_dir": str(root_a), "mode": "switch_empty"}).status_code == 404
    assert client.get(f"/api/v1/v3/datasets/{ds_b_id}", headers=alice_h).status_code == 404
    assert client.get(f"/api/v1/v3/review/items/{rev_item_b_id}/comments", headers=alice_h).status_code == 404
    assert client.patch(f"/api/v1/v3/review/items/{rev_item_b_id}", headers=alice_h, json={"status": "approved"}).status_code == 404
    assert client.get(f"/api/v1/v3/spatial3d/stream/{stream_b_id}/status", headers=alice_h).status_code == 404
    assert client.get(f"/api/v1/v3/spatial3d/stream/{stream_b_id}/frame/0", headers=alice_h).status_code == 404

    # ATTACK 3: Conflicting header (projA) vs query/body (projB) is blocked with 403
    assert client.get(f"/api/v1/v3/catalog/assets?project_id={pid_b}", headers=alice_h).status_code == 403
    assert client.post("/api/v1/v3/datasets", headers=alice_h, json={"project_id": pid_b, "name": "Spoofed"}).status_code == 403

    # Verify Job B is still untouched (queued)
    assert client.get(f"/api/v1/jobs/{job_b_id}", headers=bob_h).json()["job"]["status"] == "queued"

    # Viewer Carol in Project B CAN read job & download artifact, CANNOT cancel or retry
    assert client.get(f"/api/v1/jobs/{job_b_id}", headers=carol_h).status_code == 200
    assert client.get(f"/api/v1/jobs/{job_b_id}/artifacts", headers=carol_h).status_code == 200
    assert client.get(f"/api/v1/jobs/{job_b_id}/files/confidential.jpg", headers=carol_h).status_code == 200
    assert client.post(f"/api/v1/jobs/{job_b_id}/cancel", headers=carol_h).status_code == 403

    # Bob's read-only API key CAN read job & download artifact, CANNOT cancel or retry
    assert client.get(f"/api/v1/jobs/{job_b_id}", headers=bob_ro_h).status_code == 200
    assert client.get(f"/api/v1/jobs/{job_b_id}/files/confidential.jpg", headers=bob_ro_h).status_code == 200
    assert client.post(f"/api/v1/jobs/{job_b_id}/cancel", headers=bob_ro_h).status_code == 403

    # Bob (Editor in B) CAN cancel and retry his own project's job
    assert client.post(f"/api/v1/jobs/{job_b_id}/cancel", headers=bob_h).status_code == 200
    assert client.post(f"/api/v1/jobs/{job_b_id}/retry", headers=bob_h).status_code == 200


# =============================================================================
# S02 — Out-of-Band Bootstrap Possession Proof, Concurrency & Local CLI
# =============================================================================
def test_s02_bootstrap_requires_token_is_atomic_and_supports_local_cli(tmp_path: Path) -> None:
    # 1. HTTP bootstrap rejects missing or wrong bootstrap token, consumes token atomically under concurrency
    cfg = _make_cfg(tmp_path / "http_boot", auth_mode="local", server_mode="team")
    app = create_app(cfg)
    client = TestClient(app)

    token_file = cfg.state_dir.resolve() / ".bootstrap_token"
    assert token_file.is_file(), "Server must generate an out-of-band .bootstrap_token file when uninitialized"
    secret_tok = token_file.read_text(encoding="utf-8").strip()
    assert secret_tok.startswith("ocu_boot_")

    # Missing token -> 403
    r_missing = client.post(
        "/api/v1/auth/bootstrap",
        json={"username": "attacker", "email": "att@evil.test", "password": "Valid!Password2026"},
    )
    assert r_missing.status_code == 403

    # Wrong token -> 403
    r_wrong = client.post(
        "/api/v1/auth/bootstrap",
        json={
            "username": "attacker",
            "email": "att@evil.test",
            "password": "Valid!Password2026",
            "bootstrap_token": "ocu_boot_wrong_guess_12345",
        },
    )
    assert r_wrong.status_code == 403

    # Concurrent race with valid token: strictly ONE 201 winner, all others 409
    def _race_attempt(idx: int) -> int:
        c = TestClient(app)
        resp = c.post(
            "/api/v1/auth/bootstrap",
            json={
                "username": f"admin{idx}",
                "email": f"admin{idx}@ocucycle.ai",
                "password": "Valid!Password2026",
                "bootstrap_token": secret_tok,
            },
        )
        return resp.status_code

    with ThreadPoolExecutor(max_workers=6) as pool:
        codes = list(pool.map(_race_attempt, range(6)))
    assert codes.count(201) == 1, f"Expected strictly 1 winner, got {codes}"
    assert codes.count(409) == 5, f"Expected 5 conflict rejections, got {codes}"
    assert not token_file.exists(), "Bootstrap token file must be deleted after consumption"

    # 2. Local CLI `ocucycle auth bootstrap` initializes atomically and disables HTTP bootstrap
    cfg_cli = _make_cfg(tmp_path / "cli_boot", auth_mode="local", server_mode="team")
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = run_cli(
            [
                "--input-root", str(cfg_cli.input_root),
                "--output-root", str(cfg_cli.output_root),
                "--state-dir", str(cfg_cli.state_dir),
                "auth", "bootstrap",
                "--username", "cliadmin",
                "--email", "cliadmin@ocucycle.ai",
                "--password", "CliAdmin!Password2026",
            ]
        )
    assert rc == 0
    out = json.loads(buf.getvalue())
    assert out["ok"] is True and out["user"]["global_role"] == "admin"

    # Subsequent HTTP bootstrap is permanently disabled (409)
    cli_client = TestClient(create_app(cfg_cli))
    assert (
        cli_client.post(
            "/api/v1/auth/bootstrap",
            json={
                "username": "late",
                "email": "late@evil.test",
                "password": "Late!Password2026",
                "bootstrap_token": "anything",
            },
        ).status_code
        == 409
    )


# =============================================================================
# S03 — Reverse-Proxy Auth Peer CIDR Allowlist & Shared Secret Enforcement
# =============================================================================
def test_s03_proxy_auth_rejects_untrusted_direct_ingress(tmp_path: Path) -> None:
    cfg = _make_cfg(
        tmp_path,
        auth_mode="proxy",
        server_mode="team",
        trusted_proxy_cidrs="127.0.0.1/32,::1/128",
        proxy_shared_secret="super-secret-proxy-hmac-token-2026",
    )
    app = create_app(cfg)

    # 1. Untrusted external peer directly forging X-Forwarded-User -> 403
    untrusted = TestClient(app, client=("198.51.100.42", 44321))
    r_direct = untrusted.get(
        "/api/v1/sources",
        headers={
            "X-Forwarded-User": "admin",
            "X-Forwarded-Email": "admin@corp.ai",
            "X-OcuCycle-Proxy-Secret": "super-secret-proxy-hmac-token-2026",
        },
    )
    assert r_direct.status_code == 403

    # 2. Trusted loopback peer WITHOUT shared proxy secret -> 403
    trusted = TestClient(app, client=("127.0.0.1", 51234))
    r_no_secret = trusted.get(
        "/api/v1/sources",
        headers={"X-Forwarded-User": "admin", "X-Forwarded-Email": "admin@corp.ai"},
    )
    assert r_no_secret.status_code == 403

    # 3. Trusted loopback peer WITH valid shared proxy secret & clean identity headers -> 200
    r_ok = trusted.get(
        "/api/v1/auth/me",
        headers={
            "X-Forwarded-User": "alex",
            "X-Forwarded-Email": "alex@corp.ai",
            "X-OcuCycle-Proxy-Secret": "super-secret-proxy-hmac-token-2026",
        },
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["user"]["email"] == "alex@corp.ai"


# =============================================================================
# S04 — Strong Password Policy, Persistent Login Throttling & Body Cap
# =============================================================================
def test_s04_password_policy_rate_limiting_and_auth_body_cap(tmp_path: Path) -> None:
    boot_tok = "ocu_boot_s04_rate_limit_secret"
    cfg = _make_cfg(
        tmp_path,
        auth_mode="local",
        server_mode="team",
        bootstrap_token=boot_tok,
        auth_max_failed_attempts=3,
        auth_lockout_base_seconds=60,
    )
    app = create_app(cfg)
    client = TestClient(app)

    # Weak / short passwords rejected (422)
    for bad_pw in ("short1!", "alllowercasepassword", "12345678901234"):
        r_weak = client.post(
            "/api/v1/auth/bootstrap",
            json={"username": "admin", "email": "a@b.ai", "password": bad_pw, "bootstrap_token": boot_tok},
        )
        assert r_weak.status_code == 422, f"Weak password {bad_pw!r} should be rejected"

    # Oversized auth body (>16 KiB) rejected with 413
    r_big = client.post(
        "/api/v1/auth/login",
        content=b'{"identifier":"admin","password":"' + (b"A" * 20_000) + b'"}',
        headers={"Content-Type": "application/json"},
    )
    assert r_big.status_code == 413

    # Bootstrap valid admin, then hammer login with wrong password to trigger 429 + Retry-After
    _bootstrap_admin(client, boot_tok)
    for _ in range(3):
        r_fail = client.post("/api/v1/auth/login", json={"identifier": "secadmin", "password": "Wrong!Password99"})
        assert r_fail.status_code == 401

    r_locked = client.post("/api/v1/auth/login", json={"identifier": "secadmin", "password": "Admin!Password2026"})
    assert r_locked.status_code == 429
    assert int(r_locked.headers.get("retry-after", "0")) >= 1


# =============================================================================
# S05 — Global Diagnostic Log Admin Gate, Credential Redaction & Export Cap
# =============================================================================
def test_s05_diagnostic_logs_admin_only_redacted_and_capped(tmp_path: Path) -> None:
    boot_tok = "ocu_boot_s05_diag_secret"
    cfg = _make_cfg(tmp_path, auth_mode="local", server_mode="team", bootstrap_token=boot_tok)
    app = create_app(cfg)
    client = TestClient(app)
    admin_h = _bootstrap_admin(client, boot_tok)

    # Create ordinary member (viewer on default)
    client.post(
        "/api/v1/auth/users",
        headers=admin_h,
        json={"username": "viewer1", "email": "viewer1@ocucycle.ai", "password": "Viewer!Password2026", "global_role": "member"},
    )
    v_tok = client.post("/api/v1/auth/login", json={"identifier": "viewer1", "password": "Viewer!Password2026"}).json()["token"]
    v_h = {"Authorization": f"Bearer {v_tok}"}

    # Seed diagnostic log with sensitive tokens + bulky lines
    diag_file = cfg.state_dir.resolve() / "visionops_diagnostics.log"
    diag_file.write_text(
        ("2026-12-28 INFO padding line\n" * 120)
        + "2026-12-28 ERROR Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.signature123456\n"
        + "2026-12-28 ERROR api_key=ocu_live_supersecretkey999999 password=MySecretPass!99\n"
        + "2026-12-28 ERROR postgresql://ocucycle:DbSecretPass99@postgres:5432/ocucycle\n",
        encoding="utf-8",
    )

    # Non-admin viewer MUST be forbidden (403)
    assert client.get("/api/v1/diagnostics/logs/export", headers=v_h).status_code == 403

    # Global Admin succeeds, sees redacted output, and respects max_bytes tail cap
    r_adm = client.get("/api/v1/diagnostics/logs/export?max_bytes=1024", headers=admin_h)
    assert r_adm.status_code == 200
    text = r_adm.text
    assert "eyJhbGciOiJIUzI1NiJ9" not in text
    assert "ocu_live_supersecretkey999999" not in text
    assert "MySecretPass!99" not in text
    assert "DbSecretPass99" not in text
    assert "[REDACTED" in text
    assert "Truncated to last 1024 bytes" in text


# =============================================================================
# S06 & S07 — Supply-Chain, Frozen Constraints & Unmasked Dockerfile Checks
# =============================================================================
def test_s06_and_s07_docker_supply_chain_and_dependency_hygiene() -> None:
    constraints = (REPO_ROOT / "docker" / "constraints.txt").read_text(encoding="utf-8")
    assert "fastapi==" in constraints and "duckdb==" in constraints and "psycopg==" in constraints

    for df_name in ("Dockerfile.cpu", "Dockerfile.gpu"):
        df = (REPO_ROOT / "docker" / df_name).read_text(encoding="utf-8")
        # S07: OS package install must NOT be chained with blanket `|| true`
        for line in df.splitlines():
            if "apk add" in line or "apt-get" in line:
                assert "|| true" not in line, f"{df_name} masks OS package install failures"
        assert "command -v ffmpeg" in df and "command -v ffprobe" in df and "command -v python3.12" in df
        # S06: Frozen constraint installation
        assert "--constraint docker/constraints.txt" in df

    # S06: Workflow builds candidate once, scans every platform digest, promotes exact digest (zero second build)
    wf = (REPO_ROOT / ".github" / "workflows" / "docker-release.yml").read_text(encoding="utf-8")
    assert "build-candidate" in wf
    assert "docker buildx imagetools inspect --raw" in wf
    assert "docker buildx imagetools create" in wf
    assert "--severity HIGH,CRITICAL" in wf
    assert ".trivyignore.yaml" in wf
    assert "ignore-unfixed: true" not in wf
    assert wf.count("docker/build-push-action@") == 1, "Image must be built ONCE and promoted by digest"

    # Expiring exception file & clean pyproject ranges + zero ImageMath usage
    trivy_ign = (REPO_ROOT / ".trivyignore.yaml").read_text(encoding="utf-8")
    assert "CVE-2026-137940" in trivy_ign and "expired_at:" in trivy_ign
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "pytest>=9.0.3" in pyproject
    assert "transformers>=5.25.0" in pyproject
    for pyf in (REPO_ROOT / "backend" / "src").rglob("*.py"):
        assert "ImageMath" not in pyf.read_text(encoding="utf-8")


# =============================================================================
# S08 — Upload Quotas, Overwrite Policy, Symlinks, Concurrency & Bounded Predict
# =============================================================================
def test_s08_upload_quotas_overwrite_symlinks_and_bounded_predict(tmp_path: Path) -> None:
    cfg = _make_cfg(
        tmp_path,
        max_upload_bytes=1024,
        max_project_storage_bytes=1500,
        max_predict_batch_size=3,
        max_concurrent_inference=1,
    )
    app = create_app(cfg)
    client = TestClient(app)

    # 1. Explicit overwrite policy: first upload succeeds (201), repeat without overwrite=true returns 409, overwrite=true succeeds
    r1 = client.post("/api/v1/videos/uploads?filename=clip1.mp4", content=b"A" * 600)
    assert r1.status_code == 201
    r_dup = client.post("/api/v1/videos/uploads?filename=clip1.mp4", content=b"B" * 600)
    assert r_dup.status_code == 409
    r_ow = client.post("/api/v1/videos/uploads?filename=clip1.mp4&overwrite=true", content=b"C" * 600)
    assert r_ow.status_code == 201
    assert (cfg.input_root / "uploads" / "clip1.mp4").read_bytes() == b"C" * 600

    # 2. Per-project storage quota enforcement (600 existing + 1000 new > 1500 quota -> 413)
    r_quota = client.post("/api/v1/videos/uploads?filename=clip2.mp4", content=b"D" * 1000)
    assert r_quota.status_code == 413
    assert "quota" in r_quota.json()["detail"].lower()

    # 3. Symlink destination rejected with 400
    outside = tmp_path / "outside_target.txt"
    outside.write_text("do-not-overwrite", encoding="utf-8")
    sym_dest = cfg.input_root / "uploads" / "evil_link.mp4"
    sym_dest.symlink_to(outside)
    r_sym = client.post("/api/v1/videos/uploads?filename=evil_link.mp4&overwrite=true", content=b"XYZ")
    assert r_sym.status_code == 400
    assert outside.read_text(encoding="utf-8") == "do-not-overwrite"

    # 4. Typed bounded predict payloads reject excessive batch size (422) and invalid types
    for ep in ("/api/v1/depth/predict", "/api/v1/detection/predict", "/api/v1/segmentation/predict"):
        r_batch = client.post(
            ep,
            json={"relative_paths": ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]},
        )
        assert r_batch.status_code == 422, f"{ep} failed to bound batch size: {r_batch.status_code}"

    # 5. Concurrent uploads to identical filename don't corrupt or leave orphan temp files
    def _upload_same(i: int) -> int:
        c = TestClient(app)
        return c.post(
            "/api/v1/videos/uploads?filename=race_clip.mp4&overwrite=true",
            content=bytes([65 + (i % 10)]) * 200,
        ).status_code

    with ThreadPoolExecutor(max_workers=4) as pool:
        race_codes = list(pool.map(_upload_same, range(4)))
    assert all(code in {201, 413, 429} for code in race_codes)
    assert 201 in race_codes
    leftover_tmps = [p for p in (cfg.input_root / "uploads").iterdir() if p.name.startswith(".upload_")]
    assert not leftover_tmps


# =============================================================================
# R01 — True ASGI-Level Streaming Body Cap & Receive Deadline (No Pre-Buffering)
# =============================================================================
def test_r01_asgi_streaming_body_limit_aborts_early_and_enforces_deadline() -> None:
    import asyncio
    import time

    from visionops.api.upload_guard import StreamingBodyLimitMiddleware

    downstream_called = False

    async def _dummy_app(scope, receive, send):
        nonlocal downstream_called
        downstream_called = True
        msg = await receive()
        body = msg.get("body", b"")
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": body, "more_body": False})

    mw = StreamingBodyLimitMiddleware(
        _dummy_app,
        max_auth_body_bytes=1024,
        max_json_body_bytes=2048,
        body_receive_timeout_seconds=0.15,
    )

    async def _run_cases() -> None:
        nonlocal downstream_called

        # 1. Chunked transfer WITHOUT Content-Length exceeding auth cap stops EARLY (never drains all chunks)
        downstream_called = False
        receive_calls = 0
        sent_messages: list[dict] = []

        async def _chunked_oversize_receive():
            nonlocal receive_calls
            receive_calls += 1
            return {
                "type": "http.request",
                "body": b"X" * 400,
                "more_body": receive_calls < 10,
            }

        async def _capture_send(msg):
            sent_messages.append(msg)

        scope_chunked = {
            "type": "http",
            "method": "POST",
            "path": "/api/v1/auth/login",
            "headers": [(b"content-type", b"application/json")],
        }
        await mw(scope_chunked, _chunked_oversize_receive, _capture_send)
        assert not downstream_called
        assert sent_messages[0]["status"] == 413
        assert receive_calls == 3, f"Expected early abort on 3rd 400B chunk (>1024B), got {receive_calls} reads"

        # 2. False tiny Content-Length header on non-auth API JSON route still aborts early at 2048B
        downstream_called = False
        receive_calls = 0
        sent_messages.clear()

        async def _false_cl_receive():
            nonlocal receive_calls
            receive_calls += 1
            return {"type": "http.request", "body": b"J" * 800, "more_body": receive_calls < 10}

        scope_false_cl = {
            "type": "http",
            "method": "POST",
            "path": "/api/v1/jobs",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", b"10"),  # forged tiny length
            ],
        }
        await mw(scope_false_cl, _false_cl_receive, _capture_send)
        assert not downstream_called
        assert sent_messages[0]["status"] == 413
        assert receive_calls == 3, f"Expected early abort on 3rd 800B chunk (>2048B), got {receive_calls}"

        # 3. Stalled chunked body triggers absolute receive deadline -> 408 promptly
        downstream_called = False
        sent_messages.clear()
        never_set = asyncio.Event()
        stalled_calls = 0

        async def _stalled_receive():
            nonlocal stalled_calls
            stalled_calls += 1
            if stalled_calls == 1:
                return {"type": "http.request", "body": b'{"a":', "more_body": True}
            await never_set.wait()
            return {"type": "http.request", "body": b"}", "more_body": False}

        t0 = time.monotonic()
        await mw(scope_chunked, _stalled_receive, _capture_send)
        elapsed = time.monotonic() - t0
        assert not downstream_called
        assert sent_messages[0]["status"] == 408
        assert elapsed < 1.5, f"Receive deadline did not interrupt stalled body promptly ({elapsed:.2f}s)"

        # 4. Valid small body replays cleanly to downstream handler
        downstream_called = False
        sent_messages.clear()
        valid_sent = False

        async def _valid_receive():
            nonlocal valid_sent
            if not valid_sent:
                valid_sent = True
                return {"type": "http.request", "body": b'{"ok":true}', "more_body": False}
            return {"type": "http.disconnect"}

        await mw(scope_chunked, _valid_receive, _capture_send)
        assert downstream_called
        assert sent_messages[0]["status"] == 200
        assert sent_messages[1]["body"] == b'{"ok":true}'

    asyncio.run(_run_cases())


# =============================================================================
# R02 — Interruptible Upload Deadline, Semaphore Release & Temp Cleanup
# =============================================================================
def test_r02_stalled_upload_stream_interrupted_by_deadline_and_cleans_up(tmp_path: Path) -> None:
    import asyncio
    import time

    from fastapi import HTTPException

    from visionops.api.upload_guard import stream_upload_to_destination
    from visionops.storage.quota import ProjectStorageQuotaLedger

    ledger = ProjectStorageQuotaLedger(tmp_path / "quota.db")
    sem = asyncio.Semaphore(1)
    upload_dir = tmp_path / "in" / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / "stalled.mp4"

    class _StalledRequest:
        async def stream(self):
            yield b"partial-bytes"
            await asyncio.Event().wait()  # hangs forever unless interrupted by deadline!

    async def _run() -> None:
        t0 = time.monotonic()
        with pytest.raises(HTTPException) as exc_info:
            await stream_upload_to_destination(
                request=_StalledRequest(),  # type: ignore[arg-type]
                dest=dest,
                scope_key="project:default",
                quota_roots=[tmp_path / "in", tmp_path / "out"],
                quota_limit=10_000,
                quota_ledger=ledger,
                upload_semaphore=sem,
                max_file_bytes=5_000,
                upload_timeout_seconds=0.15,
                tmp_prefix=".upload_stalled",
                overwrite=False,
            )
        elapsed = time.monotonic() - t0
        assert exc_info.value.status_code == 408
        assert elapsed < 1.5, f"Upload deadline did not interrupt stalled stream ({elapsed:.2f}s)"
        # Semaphore MUST be released immediately
        await asyncio.wait_for(sem.acquire(), timeout=0.1)
        sem.release()

    asyncio.run(_run())
    # Temp file removed, destination not created, reservation cleanly released
    assert not dest.exists()
    assert list(upload_dir.iterdir()) == []
    assert ledger.get_usage(scope_key="project:default", roots=[tmp_path / "in", tmp_path / "out"])["active_reserved_bytes"] == 0


# =============================================================================
# R03 — Unified Cross-Root Project Quota, Cross-Process Atomicity & Job Ceiling
# =============================================================================
def test_r03_cross_process_atomic_quota_unified_roots_and_job_accounting(tmp_path: Path) -> None:
    import subprocess
    import sys

    from visionops.storage.quota import ProjectStorageQuotaLedger

    # 1. Unified ceiling across BOTH input/ (videos) and output/ (images/3D) + job pre-flight check
    cfg = _make_cfg(
        tmp_path / "unified",
        max_upload_bytes=1024,
        max_project_storage_bytes=1200,
    )
    app = create_app(cfg)
    client = TestClient(app)

    # Upload 700B video into input/ -> succeeds (700 / 1200)
    r_vid = client.post("/api/v1/videos/uploads?filename=v1.mp4", content=b"V" * 700)
    assert r_vid.status_code == 201

    # Upload 600B image into output/ -> MUST fail with 413 (700 input + 600 output = 1300 > 1200 unified ceiling!)
    r_img_over = client.post("/api/v1/images/uploads?filename=i1.jpg", content=b"I" * 600)
    assert r_img_over.status_code == 413

    # Upload 500B image into output/ -> reaches exact 1200 ceiling
    r_img_ok = client.post("/api/v1/images/uploads?filename=i1.jpg", content=b"I" * 500)
    assert r_img_ok.status_code == 201

    # Output-generating job submission & predict routes MUST reject once project is at quota ceiling (413)
    r_job = client.post(
        "/api/v1/jobs",
        json={
            "operation": "video.extract",
            "input_root_alias": "input",
            "source_paths": ["uploads/v1.mp4"],
            "output_root_alias": "output",
            "output_relative_dir": "frames_out",
        },
    )
    assert r_job.status_code == 413
    r_pred = client.post("/api/v1/depth/predict", json={"relative_paths": ["uploads_images/i1.jpg"]})
    assert r_pred.status_code == 413

    # 2. True multi-process atomic contention: 2 separate OS Python processes each reserving 700B under 1000B limit
    mp_dir = tmp_path / "mp_quota"
    mp_dir.mkdir(parents=True, exist_ok=True)
    db_path = mp_dir / "storage_quota.db"
    ProjectStorageQuotaLedger(db_path)  # initialize schema
    root_dir = mp_dir / "proj_data"
    root_dir.mkdir(parents=True, exist_ok=True)
    barrier = mp_dir / "go.flag"
    out_a = mp_dir / "res_a.txt"
    out_b = mp_dir / "res_b.txt"

    script = (
        "import sys, time\n"
        "from pathlib import Path\n"
        "from visionops.storage.quota import ProjectStorageQuotaLedger, StorageQuotaExceededError\n"
        "db, root, barrier, rid, outf = sys.argv[1:6]\n"
        "ledger = ProjectStorageQuotaLedger(Path(db))\n"
        "t0 = time.monotonic()\n"
        "while not Path(barrier).exists() and time.monotonic() - t0 < 5.0:\n"
        "    time.sleep(0.01)\n"
        "try:\n"
        "    ledger.reserve(reservation_id=rid, scope_key='project:mp', roots=[Path(root)], delta_bytes=700, quota_limit=1000, ttl_seconds=60.0)\n"
        "    Path(outf).write_text('OK', encoding='utf-8')\n"
        "except StorageQuotaExceededError:\n"
        "    Path(outf).write_text('QUOTA_EXCEEDED', encoding='utf-8')\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "backend" / "src")
    p1 = subprocess.Popen([sys.executable, "-c", script, str(db_path), str(root_dir), str(barrier), "res-1", str(out_a)], env=env)
    p2 = subprocess.Popen([sys.executable, "-c", script, str(db_path), str(root_dir), str(barrier), "res-2", str(out_b)], env=env)
    import time as _t

    _t.sleep(0.15)
    barrier.write_text("go", encoding="utf-8")
    assert p1.wait(timeout=15) == 0
    assert p2.wait(timeout=15) == 0

    results = sorted([out_a.read_text(encoding="utf-8"), out_b.read_text(encoding="utf-8")])
    assert results == ["OK", "QUOTA_EXCEEDED"], f"Cross-process quota race allowed both! {results}"

    # Combined accounted usage MUST NOT exceed 1000B, and releasing restores budget to 0
    ledger_check = ProjectStorageQuotaLedger(db_path)
    usage = ledger_check.get_usage(scope_key="project:mp", roots=[root_dir])
    assert usage["active_reserved_bytes"] == 700
    ledger_check.release("res-1")
    ledger_check.release("res-2")
    assert ledger_check.get_usage(scope_key="project:mp", roots=[root_dir])["active_reserved_bytes"] == 0


# =============================================================================
# R04 & Bandit Hardening — Pinned Trivy Actions, Clean Dockerfiles & XXE/URL Guard
# =============================================================================
def test_r04_trivy_pins_dockerfile_hygiene_and_xxe_url_guards(tmp_path: Path) -> None:
    from visionops.core.datasets.formats import import_cvat_xml, import_pascal_voc_xml
    from visionops.download_models import _download_file

    # 1. R04 + CVE-2026-33634: No mutable Trivy container tags and no legacy v0.28.0 action pins
    for wf_path in sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml")):
        txt = wf_path.read_text(encoding="utf-8")
        assert "ghcr.io/aquasecurity/trivy:" not in txt, f"Tag-pinned Trivy image remains in {wf_path.name}"
        assert "915b19bbe73b92a6cf82a1bc12b087c9a19a5fe2" not in txt, f"Legacy trivy-action SHA remains in {wf_path.name}"

    dr = (REPO_ROOT / ".github" / "workflows" / "docker-release.yml").read_text(encoding="utf-8")
    assert "aquasecurity/setup-trivy@3fb12ec12f41e471780db15c232d5dd185dcb514" in dr
    assert "aquasecurity/trivy-action@57a97c7e7821a5776cebc9bb87c984fa69cba8f1" in dr

    # 2. Dockerfiles exclude backend/tests and GPU Dockerfile uses locked PyTorch 2.16.0
    for name in ("Dockerfile.cpu", "Dockerfile.gpu"):
        df = (REPO_ROOT / "docker" / name).read_text(encoding="utf-8")
        assert "COPY backend/src ./backend/src" in df
        assert "COPY backend ./backend" not in df
    gpu_df = (REPO_ROOT / "docker" / "Dockerfile.gpu").read_text(encoding="utf-8")
    assert "torch==2.16.0" in gpu_df and "torch==2.6.0" not in gpu_df
    dignore = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8")
    assert "backend/tests/" in dignore and "docs/security/" in dignore

    # 3. XXE & Billion-Laughs DTD attacks blocked in Pascal VOC & CVAT XML importers (Bandit B314)
    xxe_payload = (
        '<?xml version="1.0"?>'
        '<!DOCTYPE annotation [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
        "<annotation><filename>&xxe;</filename></annotation>"
    )
    with pytest.raises(ValueError, match="DOCTYPE or ENTITY"):
        import_pascal_voc_xml(xxe_payload)
    with pytest.raises(ValueError, match="DOCTYPE or ENTITY"):
        import_cvat_xml(xxe_payload)

    # 4. Model downloader rejects non-HTTP(S) / file:// URLs (Bandit B310)
    assert _download_file("file:///etc/passwd", tmp_path / "stolen.bin") == "failed"
    assert not (tmp_path / "stolen.bin").exists()
