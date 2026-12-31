"""End-to-End Tests for Stage 5 — Security, Supply-Chain & Dual-Registry Docker Hardening."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tarfile
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from visionops.api.app import create_app
from visionops.config import Settings
from visionops.core.security.guards import (
    DEFAULT_MAX_IMAGE_PIXELS,
    ArchiveSafetyError,
    SSRFSecurityError,
    UnsafeWeightDeserializationError,
    compute_file_sha256,
    configure_pil_decompression_guard,
    safe_extract_archive,
    safe_torch_load,
    validate_archive_member_path,
    validate_outbound_url,
    verify_file_sha256,
)
from visionops.download_models import _download_file, load_checksum_manifest
from visionops.storage.audit_log import SecurityAuditLog
from visionops.storage.auth import issue_jwt, verify_jwt
from visionops.storage.streaming_and_ray import DeterministicShardStreamer
from visionops.vision_cli import run_cli

REPO_ROOT = Path(__file__).resolve().parents[2]


class _UntrustedPicklePayload:
    """Custom class that torch.load(..., weights_only=True) must reject by default."""

    def __init__(self, marker: str = "legacy") -> None:
        self.marker = marker


def test_security_audit_log_hash_chain_redaction_and_tamper_detection(tmp_path: Path) -> None:
    log_path = tmp_path / "security_audit.jsonl"
    audit = SecurityAuditLog(log_path)

    e1 = audit.append(
        "auth.bootstrap",
        actor="admin@lab.ai",
        details={"username": "admin", "password": "super-secret-password", "api_key_prefix": "ocu_live_1234"},
    )
    e2 = audit.append(
        "privacy.pii_redact",
        actor="admin@lab.ai",
        project_id="proj_a",
        details={"audit_receipt_sha256": "a" * 64, "token": "hf_secret_token"},
    )
    e3 = audit.append("vcs.merge", actor="admin@lab.ai", project_id="proj_a", details={"source_ref": "feat-x"})

    assert e1["seq"] == 1 and e1["prev_hash"] == "GENESIS"
    assert e2["prev_hash"] == e1["entry_hash"]
    assert e3["prev_hash"] == e2["entry_hash"]
    # Secrets redacted while safe identifiers/hashes remain visible
    assert e1["details"]["password"] == "[REDACTED]"
    assert e1["details"]["api_key_prefix"] == "ocu_live_1234"
    assert e2["details"]["token"] == "[REDACTED]"
    assert e2["details"]["audit_receipt_sha256"] == "a" * 64

    verified = audit.verify_chain()
    assert verified["valid"] is True
    assert verified["total_entries"] == 3
    assert verified["head_hash"] == e3["entry_hash"]

    # Tamper with line 2 -> chain verification MUST fail
    lines = log_path.read_text(encoding="utf-8").splitlines()
    lines[1] = lines[1].replace("proj_a", "proj_tampered")
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    tampered = audit.verify_chain()
    assert tampered["valid"] is False
    assert any(err["error"] == "entry_hash_mismatch" for err in tampered["errors"])


def test_security_audit_rest_hooks_and_cli_gates(tmp_path: Path) -> None:
    cfg = Settings(
        input_root=tmp_path / "in",
        output_root=tmp_path / "out",
        state_dir=tmp_path / "state",
        models_dir=tmp_path / "models",
        auth_mode="local",
        jwt_secret="stage5-test-jwt-secret-key-at-least-32-chars",
        bootstrap_token="ocu_boot_stage5_audit_test_token",
    )
    cfg.ensure_local_dirs()
    # Create a tiny test image in output/ for PII redaction + VCS
    img_dir = cfg.output_root / "sample_imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (160, 160), color=(90, 120, 180)).save(img_dir / "img01.jpg")

    client = TestClient(create_app(cfg))

    # 1. Bootstrap admin + create member + create & revoke API key + assign RBAC member
    r_boot = client.post(
        "/api/v1/auth/bootstrap",
        json={
            "username": "admin",
            "email": "admin@ocucycle.dev",
            "password": "AdminPassword123!",
            "bootstrap_token": "ocu_boot_stage5_audit_test_token",
        },
    )
    assert r_boot.status_code == 201, r_boot.text
    admin_tok = r_boot.json()["token"]
    admin_hdr = {"Authorization": f"Bearer {admin_tok}"}

    r_mem = client.post(
        "/api/v1/auth/users",
        headers=admin_hdr,
        json={"username": "reviewer", "email": "rev@ocucycle.dev", "password": "MemberPassword123!", "global_role": "member"},
    )
    assert r_mem.status_code == 201, r_mem.text
    member_id = r_mem.json()["user"]["id"]

    r_login_mem = client.post(
        "/api/v1/auth/login",
        json={"identifier": "reviewer", "password": "MemberPassword123!"},
    )
    assert r_login_mem.status_code == 200
    mem_hdr = {"Authorization": f"Bearer {r_login_mem.json()['token']}"}

    # Non-admin must be forbidden from reading security audit log
    assert client.get("/api/v1/security/audit-log", headers=mem_hdr).status_code == 403

    r_key = client.post("/api/v1/auth/api-keys", headers=admin_hdr, json={"name": "CI Bot", "scopes": "read"})
    assert r_key.status_code == 201
    key_id = r_key.json()["api_key"]["id"]
    assert client.delete(f"/api/v1/auth/api-keys/{key_id}", headers=admin_hdr).status_code == 200

    assert client.post(
        "/api/v1/v3/projects/default/members",
        headers=admin_hdr,
        json={"user_id": member_id, "role": "viewer"},
    ).status_code == 201

    # 2. PII Redaction audit event
    r_pii = client.post(
        "/api/v1/v3/frontier/curation/pii-redact",
        headers=admin_hdr,
        json={
            "project_id": "default",
            "root_alias": "output",
            "parent_dir": "sample_imgs",
            "output_relative_dir": "pii_out",
            "style": "gaussian_blur",
            "manual_boxes_by_path": {"sample_imgs/img01.jpg": [[10, 10, 50, 50]]},
        },
    )
    assert r_pii.status_code == 201, r_pii.text

    # 3. Export format audit event
    r_exp = client.post(
        "/api/v1/v3/interop/export",
        headers=admin_hdr,
        json={
            "project_id": "default",
            "format": "pascal_voc",
            "output_relative_dir": "voc_out",
            "source": "custom",
            "samples": {
                "img01.jpg": {
                    "width": 160,
                    "height": 160,
                    "annotations": [{"label": "car", "bbox_xyxy": [10, 10, 80, 80]}],
                }
            },
            "ontology": {"classes": [{"id": 0, "name": "car"}]},
        },
    )
    assert r_exp.status_code == 200, r_exp.text

    # 4. VisionVCS reset audit event
    assert client.post(
        "/api/v1/v3/vcs/stage-dir",
        headers=admin_hdr,
        json={"project_id": "default", "root_alias": "output", "parent_dir": "sample_imgs"},
    ).status_code == 200
    r_c1 = client.post(
        "/api/v1/v3/vcs/commit",
        headers=admin_hdr,
        json={"project_id": "default", "message": "initial commit", "author": "admin"},
    )
    assert r_c1.status_code == 200
    c1_body = r_c1.json()
    cid = c1_body.get("commit_id") or (c1_body.get("commit") or {}).get("commit_id")
    assert cid, c1_body
    assert client.post(
        "/api/v1/v3/vcs/reset",
        headers=admin_hdr,
        json={"project_id": "default", "target_ref": cid, "mode": "soft", "reason": "QA audit check"},
    ).status_code == 200

    # 5. Verify REST security endpoints
    r_st = client.get("/api/v1/security/status", headers=admin_hdr)
    assert r_st.status_code == 200
    st = r_st.json()
    assert st["license"] == "Apache-2.0"
    assert st["safe_torch_weights_only_default"] is True
    assert st["pil_max_image_pixels"] == DEFAULT_MAX_IMAGE_PIXELS
    assert st["audit_log"]["valid"] is True

    r_log = client.get("/api/v1/security/audit-log?limit=50", headers=admin_hdr)
    assert r_log.status_code == 200
    body = r_log.json()
    assert body["chain_verification"]["valid"] is True
    recorded_types = {item["event_type"] for item in body["items"]}
    for expected_evt in (
        "auth.bootstrap",
        "auth.user.create",
        "auth.login",
        "auth.api_key.create",
        "auth.api_key.revoke",
        "rbac.member.assign",
        "privacy.pii_redact",
        "export.format",
        "vcs.reset",
    ):
        assert expected_evt in recorded_types, f"Missing audit event {expected_evt!r} in {recorded_types}"

    # 6. CLI security verify-audit (0 on intact chain, 2 on tampered chain)
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = run_cli(
            [
                "--input-root", str(cfg.input_root),
                "--output-root", str(cfg.output_root),
                "--state-dir", str(cfg.state_dir),
                "security",
                "verify-audit",
            ]
        )
    assert rc == 0
    assert json.loads(buf.getvalue())["valid"] is True

    audit_file = cfg.state_dir / "security_audit.jsonl"
    audit_file.write_text(audit_file.read_text(encoding="utf-8").replace("QA audit check", "TAMPERED"), encoding="utf-8")
    buf2 = io.StringIO()
    with redirect_stdout(buf2):
        rc2 = run_cli(
            [
                "--input-root", str(cfg.input_root),
                "--output-root", str(cfg.output_root),
                "--state-dir", str(cfg.state_dir),
                "security",
                "verify-audit",
            ]
        )
    assert rc2 == 2
    assert json.loads(buf2.getvalue())["valid"] is False


def test_safe_torch_load_blocks_untrusted_pickle_and_allows_safe_formats(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.delenv("OCUCYCLE_ALLOW_UNSAFE_PICKLE", raising=False)
    monkeypatch.delenv("VISIONOPS_ALLOW_UNSAFE_PICKLE", raising=False)

    # 1. Pure tensor state_dict loads cleanly via weights_only=True
    safe_pt = tmp_path / "safe_weights.pt"
    torch.save({"w": torch.zeros(2, 2)}, safe_pt)
    obj, kind = safe_torch_load(safe_pt)
    assert kind == "weights_only"
    assert "w" in obj

    # 2. TorchScript archive loads cleanly via torch.jit.load (when TorchScript is available in this PyTorch build)
    if hasattr(torch.jit, "load") and (hasattr(torch.jit, "trace") or hasattr(torch.jit, "script")):
        class TinyMod(torch.nn.Module):
            def forward(self, x):
                return x * 2.0

        import warnings as _warnings

        ts_path = tmp_path / "tiny.torchscript"
        with _warnings.catch_warnings():
            _warnings.filterwarnings("ignore", category=FutureWarning)
            if hasattr(torch.jit, "trace"):
                torch.jit.trace(TinyMod(), torch.randn(1, 3)).save(str(ts_path))
            else:
                torch.jit.script(TinyMod()).save(str(ts_path))
        ts_obj, ts_kind = safe_torch_load(ts_path)
        assert ts_kind == "torchscript"
        assert hasattr(ts_obj, "eval")

    # 3. Legacy arbitrary Python pickle is BLOCKED by default
    legacy_pt = tmp_path / "legacy_pickle.pt"
    torch.save(_UntrustedPicklePayload("danger"), legacy_pt)
    with pytest.raises(UnsafeWeightDeserializationError, match="Blocked legacy pickle"):
        safe_torch_load(legacy_pt)

    # 4. Explicit opt-in succeeds and records a security audit event
    audit = SecurityAuditLog(tmp_path / "audit.jsonl")
    loaded, legacy_kind = safe_torch_load(legacy_pt, allow_unsafe_pickle=True, audit_log=audit, actor="tester")
    assert legacy_kind == "legacy_pickle_opt_in"
    assert isinstance(loaded, _UntrustedPicklePayload)
    assert loaded.marker == "danger"
    entries = audit.list_entries()["items"]
    assert len(entries) == 1 and entries[0]["event_type"] == "security.unsafe_pickle_opt_in"


def test_pil_guard_and_archive_zip_tar_slip_protection(tmp_path: Path) -> None:
    cap = configure_pil_decompression_guard()
    assert cap == DEFAULT_MAX_IMAGE_PIXELS
    assert Image.MAX_IMAGE_PIXELS == DEFAULT_MAX_IMAGE_PIXELS

    # Path traversal checks
    for bad in ("../escape.txt", "sub/../../escape.txt", "/etc/passwd", "C:\\Windows\\win.ini", "bad\x00name.jpg"):
        with pytest.raises(ArchiveSafetyError):
            validate_archive_member_path(bad, tmp_path / "dest")

    # Malicious Zip-Slip archive
    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../../pwned.txt", "bad")
    with pytest.raises(ArchiveSafetyError):
        safe_extract_archive(bad_zip, tmp_path / "unzip_out")
    assert not (tmp_path / "pwned.txt").exists()

    # Malicious ZIP symlink archive
    sym_zip = tmp_path / "symlink.zip"
    with zipfile.ZipFile(sym_zip, "w") as zf:
        zi = zipfile.ZipInfo("link_to_etc")
        zi.external_attr = (0o120777 << 16)
        zf.writestr(zi, "/etc/passwd")
    with pytest.raises(ArchiveSafetyError, match="Symlink"):
        safe_extract_archive(sym_zip, tmp_path / "unzip_sym")

    # Malicious Tar-Slip archive + WebDataset shard traversal protection
    bad_tar = tmp_path / "evil.tar"
    with tarfile.open(bad_tar, "w") as tf:
        info = tarfile.TarInfo(name="../escape.jpg")
        payload = b"fake-jpeg"
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    with pytest.raises(ArchiveSafetyError):
        safe_extract_archive(bad_tar, tmp_path / "untar_out")
    with pytest.raises(ArchiveSafetyError):
        list(DeterministicShardStreamer._iter_tar_samples(bad_tar))

    # Clean archive + archive-bomb size limit check
    good_zip = tmp_path / "good.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("nested/hello.txt", "hello ocucycle")
    res = safe_extract_archive(good_zip, tmp_path / "good_out")
    assert res["extracted_files"] == 1
    assert (tmp_path / "good_out" / "nested" / "hello.txt").read_text(encoding="utf-8") == "hello ocucycle"

    with pytest.raises(ArchiveSafetyError, match="maximum uncompressed size"):
        safe_extract_archive(good_zip, tmp_path / "bomb_out", max_total_bytes=4)


def test_download_models_sha256_verification_and_manifest(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    weight_file = models_dir / "model.safetensors"
    weight_file.write_bytes(b"ocucycle-safetensors-payload")
    real_digest = compute_file_sha256(weight_file)

    assert verify_file_sha256(weight_file, real_digest)["verified"] is True
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        verify_file_sha256(weight_file, "0" * 64)

    # JSON and sha256sum manifest loaders
    j_path = tmp_path / "sums.json"
    j_path.write_text(json.dumps({"model.safetensors": real_digest}), encoding="utf-8")
    assert load_checksum_manifest(j_path)["model.safetensors"] == real_digest

    t_path = tmp_path / "SHA256SUMS"
    t_path.write_text(f"{real_digest}  model.safetensors\n", encoding="utf-8")
    assert load_checksum_manifest(t_path)["model.safetensors"] == real_digest

    # Existing file passes with matching expected_sha256 and records checksums_manifest.json
    assert _download_file(
        "https://example.invalid/model.safetensors",
        weight_file,
        expected_sha256=real_digest,
        models_dir=models_dir,
        model_key="sam2",
    ) == "ready"
    manifest_data = json.loads((models_dir / "checksums_manifest.json").read_text(encoding="utf-8"))
    assert manifest_data["model.safetensors"]["sha256"] == real_digest

    # Existing file FAILS when expected_sha256 mismatches
    assert _download_file(
        "https://example.invalid/model.safetensors",
        weight_file,
        expected_sha256="f" * 64,
        models_dir=models_dir,
        model_key="sam2",
    ) == "failed"


def test_stage5_docker_supply_chain_compose_deploy_workflows_and_license_gate() -> None:
    # 1. Hash-locked uv.lock exists
    uv_lock = REPO_ROOT / "uv.lock"
    assert uv_lock.is_file(), "uv.lock must be committed for reproducible builds"
    lock_text = uv_lock.read_text(encoding="utf-8")
    assert "sha256:" in lock_text

    # 2. Dockerfiles digest-pinned (Chainguard Wolfi runtime), non-root, no build compilers, no secrets in ENV/ARG
    for name in ("Dockerfile.cpu", "Dockerfile.gpu"):
        df = (REPO_ROOT / "docker" / name).read_text(encoding="utf-8")
        assert "FROM node:22-slim@sha256:" in df
        assert "FROM cgr.dev/chainguard/wolfi-base@sha256:" in df
        assert "USER 10001:10001" in df
        assert "COPY LICENSE NOTICE /licenses/" in df
        assert "build-essential" not in df
        assert "apk add --no-cache" in df and "gcc" not in df
        assert "ARG HF_TOKEN" not in df and "ENV HF_TOKEN" not in df and "ENV OCUCYCLE_JWT_SECRET" not in df

    # 3. Hardened docker-compose.yml
    compose = (REPO_ROOT / "docker" / "docker-compose.yml").read_text(encoding="utf-8")
    assert "postgres:16-alpine@sha256:" in compose
    assert "cap_drop:" in compose and "- ALL" in compose
    assert "no-new-privileges:true" in compose
    assert "read_only: true" in compose
    assert "tmpfs:" in compose
    assert "mem_limit:" in compose
    assert "pids_limit:" in compose
    assert "127.0.0.1" in compose
    assert "ocucycle_backend:" in compose and "internal: true" in compose
    assert "ocucycle_edge:" in compose
    assert "/var/run/docker.sock" not in compose

    # 4. Strict .dockerignore
    dignore = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8")
    for pattern in (".env", ".git", "*.key", "data/", "models/", "var/", ".venv/", "node_modules/"):
        assert pattern in dignore, f"Missing {pattern!r} in .dockerignore"

    # 5. Drop-in deploy templates
    deploy_dir = REPO_ROOT / "docker" / "deploy"
    for fname in ("Caddyfile", "nginx.conf", "cloudflare-authentik-proxy.env.example", "README.md"):
        assert (deploy_dir / fname).is_file(), f"Missing docker/deploy/{fname}"
    assert "OCUCYCLE_AUTH_MODE=proxy" in (deploy_dir / "cloudflare-authentik-proxy.env.example").read_text(encoding="utf-8")

    # 6. Dual-registry release + weekly security workflows + CI transitive license gate
    dr = (REPO_ROOT / ".github" / "workflows" / "docker-release.yml").read_text(encoding="utf-8")
    assert "ghcr.io/" in dr and "docker.io/" in dr
    assert "cosign sign" in dr
    assert "sbom: true" in dr and "provenance: mode=max" in dr
    assert "trivy-action" in dr and "CRITICAL" in dr
    assert "packages: write" in dr and "id-token: write" in dr
    # Never reference secrets.* inside GitHub Actions `if:` expressions (workflow parse error)
    for wf_file in sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml")):
        for line_no, raw_line in enumerate(wf_file.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = raw_line.strip()
            if stripped.startswith("if:") and "secrets." in stripped:
                raise AssertionError(f"Illegal secrets.* inside if: expression at {wf_file.name}:{line_no}: {stripped}")

    sw = (REPO_ROOT / ".github" / "workflows" / "security-weekly.yml").read_text(encoding="utf-8")
    assert "schedule:" in sw and "trivy-action" in sw and "check_licenses.py" in sw

    ci = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "check_licenses.py" in ci

    # 7. Live execution of Full-Stack Transitive License Gate (must pass exit code 0)
    env = dict(os.environ)
    if sys.platform == "darwin":
        env["PATH"] = f"/opt/homebrew/bin{os.pathsep}{env.get('PATH', '')}"
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "check_licenses.py")],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"License gate failed:\n{proc.stdout}\n{proc.stderr}"
    report = json.loads(proc.stdout)
    assert report["status"] == "pass"
    assert report["violations_count"] == 0


def test_security_checklist_ssrf_jwt_cookies_no_dup_routes_and_sha_pinned_actions(tmp_path: Path) -> None:
    import base64
    import re

    # 1. SSRF guard blocks non-HTTP schemes, cloud metadata & private IPs (when allow_private_lan=False)
    for bad in (
        "file:///etc/passwd",
        "gopher://127.0.0.1:6379/_INFO",
        "ftp://example.com/file.jpg",
        "http://169.254.169.254/latest/meta-data/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://[fe80::1]/secret",
        "http://0.0.0.0:8080/",
    ):
        with pytest.raises(SSRFSecurityError):
            validate_outbound_url(bad, allow_private_lan=True)

    for priv in ("http://127.0.0.1:8080/a.jpg", "http://10.0.0.5/img.png", "http://localhost/test"):
        with pytest.raises(SSRFSecurityError):
            validate_outbound_url(priv, allow_private_lan=False)
        # Local LAN/loopback allowed explicitly when allow_private_lan=True (e.g. Ollama/MLflow)
        assert validate_outbound_url(priv, allow_private_lan=True) == priv

    # scale_ingest must disable blind redirects
    si_src = (REPO_ROOT / "backend" / "src" / "visionops" / "core" / "curation" / "scale_ingest.py").read_text(encoding="utf-8")
    assert "follow_redirects=False" in si_src
    assert "allow_redirects=False" in si_src

    # 2. JWT algorithm confusion guard: alg=none or alg=HS512 must be rejected even with matching HMAC
    secret = "super-strong-test-secret-0123456789"
    valid_tok = issue_jwt({"sub": "u1"}, secret, ttl_seconds=600)
    assert verify_jwt(valid_tok, secret)["sub"] == "u1"
    import hashlib as _hl
    import hmac as _hm

    forged_hdr = base64.urlsafe_b64encode(b'{"alg":"none","typ":"JWT"}').rstrip(b"=").decode("ascii")
    payload_part = valid_tok.split(".")[1]
    sig = base64.urlsafe_b64encode(
        _hm.new(secret.encode(), f"{forged_hdr}.{payload_part}".encode(), _hl.sha256).digest()
    ).rstrip(b"=").decode("ascii")
    assert verify_jwt(f"{forged_hdr}.{payload_part}.{sig}", secret) is None

    # 3. HTTPS Secure cookie flag + /api/v1/agent/test-connection SSRF block + zero duplicate routes
    cfg = Settings(
        input_root=tmp_path / "in",
        output_root=tmp_path / "out",
        state_dir=tmp_path / "state",
        models_dir=tmp_path / "models",
        auth_mode="local",
        jwt_secret="stage5-https-cookie-test-secret-32-chars",
        bootstrap_token="ocu_boot_stage5_cookie_test_token",
    )
    cfg.ensure_local_dirs()
    app = create_app(cfg)
    client = TestClient(app)

    # Zero duplicate (method, path) routes in app.py
    app_src = (REPO_ROOT / "backend" / "src" / "visionops" / "api" / "app.py").read_text(encoding="utf-8")
    seen_routes: dict[tuple[str, str], int] = {}
    for m in re.finditer(r'@app\.(get|post|put|patch|delete)\(\s*"([^"]+)"', app_src):
        k = (m.group(1), m.group(2))
        seen_routes[k] = seen_routes.get(k, 0) + 1
    assert not {k: v for k, v in seen_routes.items() if v > 1}

    # Bootstrap over X-Forwarded-Proto: https sets Secure cookie
    r_boot = client.post(
        "/api/v1/auth/bootstrap",
        headers={"X-Forwarded-Proto": "https"},
        json={
            "username": "secadmin",
            "email": "sec@ocucycle.dev",
            "password": "StrongPassword123!",
            "bootstrap_token": "ocu_boot_stage5_cookie_test_token",
        },
    )
    assert r_boot.status_code == 201
    set_cookie = r_boot.headers.get("set-cookie", "")
    assert "HttpOnly" in set_cookie and "Secure" in set_cookie
    hdr = {"Authorization": f"Bearer {r_boot.json()['token']}"}

    # Agent connection probe MUST block AWS/GCP cloud metadata SSRF
    r_ssrf = client.post(
        "/api/v1/agent/test-connection",
        headers=hdr,
        json={"provider": "ollama", "endpoint": "http://169.254.169.254"},
    )
    assert r_ssrf.status_code == 400

    # 4. Dockerfiles UID 10001, setuid strip, OCI version; Compose no default weak password; gitignore keys
    for name in ("Dockerfile.cpu", "Dockerfile.gpu"):
        df = (REPO_ROOT / "docker" / name).read_text(encoding="utf-8")
        assert "10001" in df and "USER 10001:10001" in df
        assert "chmod a-s" in df
        assert 'org.opencontainers.image.version="4.1.0"' in df

    compose = (REPO_ROOT / "docker" / "docker-compose.yml").read_text(encoding="utf-8")
    assert "ocucycle_change_me" not in compose
    assert "POSTGRES_PASSWORD:?" in compose

    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    for pat in ("*.pem", "*.key", "id_rsa*", "credentials.json"):
        assert pat in gitignore

    # 5. Dependabot + CodeQL + ALL GitHub Actions pinned to 40-char commit SHAs + zero secrets in run:
    assert (REPO_ROOT / ".github" / "dependabot.yml").is_file()
    assert (REPO_ROOT / ".github" / "workflows" / "codeql.yml").is_file()
    sha_action_re = re.compile(r"uses:\s*([A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+)@([0-9a-f]{40})\b")
    any_uses_re = re.compile(r"uses:\s*([^\s]+)")
    for wf in sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml")):
        txt = wf.read_text(encoding="utf-8")
        assert "permissions:" in txt, f"{wf.name} missing least-privilege permissions"
        assert "pull_request_target" not in txt, f"{wf.name} must not use pull_request_target"
        for line in txt.splitlines():
            m = any_uses_re.search(line)
            if m and not line.strip().startswith("#"):
                assert sha_action_re.search(line), f"Unpinned GitHub Action in {wf.name}: {line.strip()}"
        # Ensure secrets are not directly interpolated inside shell `if [ -n "${{ secrets..."`
        assert '"${{ secrets.' not in txt, f"Secret interpolated in shell quotes in {wf.name}"

    # 6. README includes Cosign verification commands
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "cosign verify" in readme
    assert "ocucycle security verify-audit" in readme


def test_dynamic_browse_roots_security_and_nested_video_upload(tmp_path: Path) -> None:
    """Verify Option A cross-OS OCUCYCLE_BROWSE_ROOTS, dotfile/secret blocking, symlink containment & nested upload."""
    downloads_dir = tmp_path / "Downloads"
    datasets_dir = downloads_dir / "vision_pack"
    datasets_dir.mkdir(parents=True)
    (datasets_dir / "sample.jpg").write_bytes(b"\xff\xd8\xff\xd9")

    # Sensitive directories that MUST be hidden and blocked even if present inside a mounted folder
    (downloads_dir / ".ssh").mkdir()
    (downloads_dir / ".ssh" / "id_rsa").write_text("dummy", encoding="utf-8")
    (downloads_dir / ".aws").mkdir()
    (downloads_dir / "Keychains").mkdir()

    # Forbidden root directories that MUST be ignored when configured via OCUCYCLE_BROWSE_ROOTS
    bad_ssh_root = tmp_path / ".ssh"
    bad_ssh_root.mkdir()
    outside_dir = tmp_path / "outside_secret"
    outside_dir.mkdir()
    escape_link = downloads_dir / "escape_link"
    try:
        escape_link.symlink_to(outside_dir, target_is_directory=True)
    except OSError:
        pass  # Windows runners without CreateSymbolicLink privilege skip symlink creation

    cfg = Settings(
        input_root=tmp_path / "in",
        output_root=tmp_path / "out",
        state_dir=tmp_path / "state",
        models_dir=tmp_path / "models",
        server_mode="docker",
        auth_mode="off",
        browse_roots=f"Downloads={downloads_dir},Root=/,Etc=/etc,BadSSH={bad_ssh_root},Missing={tmp_path / 'nope'}",
    )
    cfg.ensure_local_dirs()
    app = create_app(cfg)
    client = TestClient(app)

    # 1. Only safe, existing host browse roots are exposed (never /, /etc, .ssh, or missing paths)
    r_list = client.get("/api/v1/system/browse-fs?root=downloads&include_files=true")
    assert r_list.status_code == 200
    body = r_list.json()
    root_ids = {r["id"] for r in body["roots"]}
    assert "downloads" in root_ids
    assert not (root_ids & {"root", "etc", "badssh", "missing"})
    dl_meta = next(r for r in body["roots"] if r["id"] == "downloads")
    assert dl_meta["kind"] == "host"
    assert dl_meta["label"] == "Downloads"
    assert body["server_mode"] == "docker"

    # 2. Listing hides dotfiles, sensitive credential folders, and symlink escapes
    dir_names = {d["name"] for d in body["dirs"]}
    assert "vision_pack" in dir_names
    assert ".ssh" not in dir_names
    assert ".aws" not in dir_names
    assert "Keychains" not in dir_names
    assert "escape_link" not in dir_names

    # 3. Direct access to hidden/sensitive/traversal paths is strictly rejected (403)
    for bad_rel in (".ssh", ".aws", "Keychains", "../outside_secret", "escape_link"):
        r_bad = client.get(f"/api/v1/system/browse-fs?root=downloads&rel={bad_rel}")
        assert r_bad.status_code == 403, f"Expected 403 for rel={bad_rel!r}, got {r_bad.status_code}"

    # 4. Creating a hidden/sensitive subfolder via mkdir is blocked
    r_mk_bad = client.post("/api/v1/system/mkdir", json={"root": "downloads", "rel": "", "name": "Keychains"})
    assert r_mk_bad.status_code == 403

    # 5. Legitimate subdirectory browsing and nested video upload succeed; traversal upload is blocked
    r_sub = client.get("/api/v1/system/browse-fs?root=downloads&rel=vision_pack&include_files=true")
    assert r_sub.status_code == 200
    assert any(f["name"] == "sample.jpg" for f in r_sub.json()["files"])

    r_vid_ok = client.post(
        "/api/v1/videos/uploads?filename=clip.mp4&sub_dir=uploads/trip_01/cam_left&overwrite=true",
        content=b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32,
    )
    assert r_vid_ok.status_code == 201
    assert r_vid_ok.json()["relative_path"] == "uploads/trip_01/cam_left/clip.mp4"

    r_vid_esc = client.post(
        "/api/v1/videos/uploads?filename=clip.mp4&sub_dir=../../escape",
        content=b"\x00\x00\x00\x18ftypmp42",
    )
    assert r_vid_esc.status_code == 400


def test_gpu_doctor_drive_mounts_isolation_and_examples_compile(tmp_path: Path) -> None:
    import py_compile

    extra_drive = tmp_path / "mounted_ssd"
    extra_drive.mkdir(parents=True, exist_ok=True)
    cfg = Settings(
        input_root=tmp_path / "in",
        output_root=tmp_path / "out",
        state_dir=tmp_path / "state",
        models_dir=tmp_path / "models",
        browse_roots=f"SSD={extra_drive}",
    )
    cfg.ensure_local_dirs()
    client = TestClient(create_app(cfg))

    # 1. GET /api/v1/devices?verify=true returns full GPU, ORT, FFmpeg, storage & mounted drive telemetry
    r_dev = client.get("/api/v1/devices?verify=true")
    assert r_dev.status_code == 200, r_dev.text
    dev = r_dev.json()
    assert dev["mode"] in {"cuda", "apple_mps", "cpu_only"}
    assert "pytorch" in dev and "onnxruntime" in dev and "platform" in dev
    assert dev["gpu_smoke_test"] is not None
    assert any(m["id"] == "ssd" and m["readable"] for m in dev["mounted_drives"])

    # 2. CLI `ocucycle doctor --verify-gpu` exits cleanly and emits JSON diagnostics
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = run_cli(
            [
                "--input-root", str(cfg.input_root),
                "--output-root", str(cfg.output_root),
                "--state-dir", str(cfg.state_dir),
                "doctor",
                "--verify-gpu",
            ]
        )
    assert rc == 0
    cli_diag = json.loads(buf.getvalue())
    assert cli_diag["mode"] == dev["mode"]

    # 3. Solo, Team & Drives Compose files preserve hardened container isolation (ZERO CAP_SYS_ADMIN / privileged)
    import yaml

    solo_txt = (REPO_ROOT / "docker" / "compose.solo.yml").read_text(encoding="utf-8")
    team_txt = (REPO_ROOT / "docker" / "docker-compose.yml").read_text(encoding="utf-8")
    drives_txt = (REPO_ROOT / "docker" / "compose.drives.example.yml").read_text(encoding="utf-8")
    for label, txt in (("compose.solo.yml", solo_txt), ("docker-compose.yml", team_txt), ("compose.drives.example.yml", drives_txt)):
        active_lines = "\n".join(line for line in txt.splitlines() if not line.lstrip().startswith("#"))
        assert "SYS_ADMIN" not in active_lines, f"Container isolation broken by CAP_SYS_ADMIN in {label}"
        assert "privileged: true" not in active_lines, f"Container isolation broken by privileged: true in {label}"
        parsed = yaml.safe_load(txt) or {}
        for svc_name, svc in (parsed.get("services") or {}).items():
            assert isinstance(svc, dict)
            assert svc.get("privileged") is not True, f"{label}:{svc_name} must not set privileged: true"
            cap_add = [str(c).upper() for c in (svc.get("cap_add") or [])]
            assert not any("SYS_ADMIN" in c or c == "ALL" for c in cap_add), f"{label}:{svc_name} must not add {cap_add}"
            if label != "compose.drives.example.yml" and svc_name.startswith("ocucycle"):
                assert "ALL" in [str(c).upper() for c in (svc.get("cap_drop") or [])]
                assert "no-new-privileges:true" in [str(o) for o in (svc.get("security_opt") or [])]
                assert svc.get("read_only") is True
    assert "OCUCYCLE_NFS_HOST" in solo_txt and "OCUCYCLE_GPU_DEVICES" in solo_txt and "shm_size:" in solo_txt
    assert "OCUCYCLE_GPU_DEVICES" in team_txt and "shm_size:" in team_txt
    assert "type: nfs" in drives_txt and "type: cifs" in drives_txt

    # 4. All 10 runnable feature & integration examples exist and compile cleanly
    ex_files = sorted((REPO_ROOT / "examples").glob("[0-9][0-9]_*.py"))
    assert len(ex_files) == 10
    for exf in ex_files:
        py_compile.compile(str(exf), doraise=True)


