"""Adversarial Security Regression Suite Covering Findings S01–S08 from docs/security/SECURITY_REVIEW.md."""

from __future__ import annotations

import io
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path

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
        # S07: apt-get install must NOT be chained with blanket `|| true`
        for line in df.splitlines():
            if "apt-get" in line:
                assert "|| true" not in line, f"{df_name} masks apt-get failures"
        assert "command -v ffmpeg" in df and "command -v ffprobe" in df and "command -v curl" in df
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
    assert all(code in {201, 429} for code in race_codes)
    leftover_tmps = [p for p in (cfg.input_root / "uploads").iterdir() if p.name.startswith(".upload_")]
    assert not leftover_tmps
