"""End-to-End Tests for OcuCycle V3.5 Team Collaboration: Auth, Project RBAC, Attribution & Docker Browse."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from visionops.api.app import create_app
from visionops.config import Settings


def _make_settings(tmp_path: Path, **overrides) -> Settings:
    cfg = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
        models_dir=tmp_path / "models",
        **overrides,
    )
    cfg.ensure_local_dirs()
    return cfg


def test_local_team_auth_bootstrap_rbac_attribution_and_api_keys(tmp_path: Path) -> None:
    boot_tok = "ocu_boot_test_team_rbac_secret_token_2026"
    cfg = _make_settings(tmp_path, auth_mode="local", server_mode="team", bootstrap_token=boot_tok)
    app = create_app(cfg)
    anon = TestClient(app)

    # 1. Public auth status reports uninitialized & requires_login (and requires out-of-band bootstrap token)
    st = anon.get("/api/v1/auth/status")
    assert st.status_code == 200
    assert st.json()["auth_mode"] == "local"
    assert st.json()["initialized"] is False
    assert st.json()["requires_login"] is True
    assert st.json()["bootstrap_token_required"] is True

    # 2. Protected routes reject unauthenticated requests with 401
    assert anon.get("/api/v1/v3/projects").status_code == 401
    assert anon.get("/api/v1/sources").status_code == 401

    # 3. Bootstrap first Global Admin with out-of-band bootstrap token & strong password (S02/S04)
    admin_client = TestClient(app)
    boot = admin_client.post(
        "/api/v1/auth/bootstrap",
        json={
            "username": "lead",
            "email": "lead@visionlab.ai",
            "display_name": "Lead Admin",
            "password": "SuperSecure!Password2026",
            "bootstrap_token": boot_tok,
        },
    )
    assert boot.status_code == 201, boot.text
    assert boot.json()["user"]["global_role"] == "admin"

    # Second bootstrap attempt is rejected cleanly
    assert (
        anon.post(
            "/api/v1/auth/bootstrap",
            json={
                "username": "hacker",
                "email": "h@x.ai",
                "password": "AnotherStrong!Pass2026",
                "bootstrap_token": boot_tok,
            },
        ).status_code
        == 409
    )

    # 4. Admin creates an isolated project & two team accounts (Editor + Viewer)
    proj_root = tmp_path / "team_proj"
    proj_root.mkdir()
    proj_res = admin_client.post(
        "/api/v1/v3/projects",
        json={"name": "Factory Safety", "root_dir": str(proj_root)},
    )
    assert proj_res.status_code == 201, proj_res.text
    pid = proj_res.json()["project"]["id"]

    ed_u = admin_client.post(
        "/api/v1/auth/users",
        json={"username": "priya", "email": "priya@visionlab.ai", "password": "EditorPass!2026", "global_role": "member"},
    )
    vw_u = admin_client.post(
        "/api/v1/auth/users",
        json={"username": "sam", "email": "sam@visionlab.ai", "password": "ViewerPass!2026", "global_role": "member"},
    )
    assert ed_u.status_code == 201 and vw_u.status_code == 201
    editor_id = ed_u.json()["user"]["id"]
    viewer_id = vw_u.json()["user"]["id"]

    # Assign project-level RBAC roles
    assert admin_client.post(f"/api/v1/v3/projects/{pid}/members", json={"user_id": editor_id, "role": "editor"}).status_code == 201
    assert admin_client.post(f"/api/v1/v3/projects/{pid}/members", json={"user_id": viewer_id, "role": "viewer"}).status_code == 201

    # 5. Viewer can read project & run read-only evaluations, but CANNOT mutate or delete
    viewer_client = TestClient(app)
    assert viewer_client.post("/api/v1/auth/login", json={"identifier": "sam@visionlab.ai", "password": "ViewerPass!2026"}).status_code == 200
    vh = {"X-VisionOps-Project": pid}
    assert viewer_client.get("/api/v1/sources", headers=vh).status_code == 200
    assert (
        viewer_client.post(
            "/api/v1/evaluation/classification",
            json={"samples": [{"gt_label": "ok", "pred_label": "ok"}]},
            headers=vh,
        ).status_code
        == 200
    )
    # Mutating endpoints blocked with 403 for Viewer
    deny_mkdir = viewer_client.post("/api/v1/system/mkdir", json={"root": "output", "rel": "", "name": "forbidden"}, headers=vh)
    assert deny_mkdir.status_code == 403
    assert "read-only" in deny_mkdir.json()["detail"].lower()
    assert viewer_client.delete(f"/api/v1/v3/projects/{pid}").status_code == 403

    # 6. Editor can write, commit VisionVCS (auto-attributed to priya@visionlab.ai!), and vote in RLHF Arena
    editor_client = TestClient(app)
    assert editor_client.post("/api/v1/auth/login", json={"identifier": "priya", "password": "EditorPass!2026"}).status_code == 200
    eh = {"X-VisionOps-Project": pid}
    assert editor_client.post("/api/v1/system/mkdir", json={"root": "output", "rel": "", "name": "batch_a"}, headers=eh).status_code == 201

    # Automatic VisionVCS author attribution
    c_res = editor_client.post(
        "/api/v1/v3/vcs/commit",
        json={"project_id": pid, "message": "Initial team milestone", "allow_empty": True},
        headers=eh,
    )
    assert c_res.status_code == 200, c_res.text
    assert c_res.json()["author"] == "priya@visionlab.ai"

    # Automatic RLHF Arena rater attribution
    a_res = editor_client.post(
        "/api/v1/v3/frontier/arena/preferences",
        json={
            "project_id": pid,
            "image_relative_path": "batch_a/sample.jpg",
            "prompt": "Detect hardhats",
            "model_a_name": "model_a",
            "model_b_name": "model_b",
            "model_a_output": "box1",
            "model_b_output": "box2",
            "winner": "model_a",
        },
        headers=eh,
    )
    assert a_res.status_code == 201, a_res.text
    assert a_res.json()["vote"]["rater_id"] == "priya@visionlab.ai"

    # Editor still cannot delete project or create global users (Admin only)
    assert editor_client.delete(f"/api/v1/v3/projects/{pid}").status_code == 403
    assert (
        editor_client.post(
            "/api/v1/auth/users",
            json={"username": "alex2", "email": "alex2@visionlab.ai", "password": "AnotherUser!2026"},
        ).status_code
        == 403
    )

    # 7. Personal API Keys (read-only scope + revocation)
    ro_key_res = editor_client.post("/api/v1/auth/api-keys", json={"name": "CI Reader", "scopes": "read"})
    assert ro_key_res.status_code == 201
    ro_secret = ro_key_res.json()["api_key"]["secret"]
    ro_id = ro_key_res.json()["api_key"]["id"]
    assert ro_secret.startswith("ocu_live_")

    key_headers = {"Authorization": f"Bearer {ro_secret}", "X-VisionOps-Project": pid}
    assert anon.get("/api/v1/sources", headers=key_headers).status_code == 200
    assert anon.post("/api/v1/system/mkdir", json={"root": "output", "rel": "", "name": "blocked"}, headers=key_headers).status_code == 403

    assert editor_client.delete(f"/api/v1/auth/api-keys/{ro_id}").status_code == 200
    assert anon.get("/api/v1/sources", headers=key_headers).status_code == 401


def test_proxy_sso_auth_and_docker_safe_browse_fs(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path, auth_mode="proxy", server_mode="docker")
    # S03: Requests from trusted loopback proxy peer (127.0.0.1) are accepted
    client = TestClient(create_app(cfg), client=("127.0.0.1", 50000))

    # Without proxy header -> 401
    assert client.get("/api/v1/sources").status_code == 401

    # With reverse-proxy SSO header -> auto-provisions first user as Admin
    sso_h = {"X-Forwarded-User": "alex", "X-Forwarded-Email": "alex@enterprise.ai"}
    me = client.get("/api/v1/auth/me", headers=sso_h)
    assert me.status_code == 200
    assert me.json()["user"]["email"] == "alex@enterprise.ai"
    assert me.json()["user"]["global_role"] == "admin"

    # Docker mode reports native_picker_available=False and pick-folder returns native_unavailable=True cleanly
    pick = client.post("/api/v1/system/pick-folder", json={"title": "Test"}, headers=sso_h)
    assert pick.status_code == 200
    assert pick.json()["native_unavailable"] is True

    # Docker-safe Server FS browse + mkdir + traversal protection
    mk = client.post("/api/v1/system/mkdir", json={"root": "output", "rel": "", "name": "team_frames"}, headers=sso_h)
    assert mk.status_code == 201
    assert mk.json()["rel_path"] == "team_frames"

    br = client.get("/api/v1/system/browse-fs?root=output&rel=&include_files=true", headers=sso_h)
    assert br.status_code == 200
    body = br.json()
    assert body["native_picker_available"] is False
    assert any(d["name"] == "team_frames" for d in body["dirs"])

    # Path traversal attempt blocked with 403
    bad = client.get("/api/v1/system/browse-fs?root=output&rel=../../etc", headers=sso_h)
    assert bad.status_code == 403


def test_project_visibility_private_vs_team_shared(tmp_path: Path) -> None:
    boot_tok = "ocu_boot_visibility_test_secret_2026"
    cfg = _make_settings(tmp_path, auth_mode="local", server_mode="team", bootstrap_token=boot_tok)
    app = create_app(cfg)
    admin = TestClient(app)
    member = TestClient(app)

    # Bootstrap admin & create one team member
    r_boot = admin.post(
        "/api/v1/auth/bootstrap",
        json={
            "username": "lead",
            "email": "lead@ocucycle.ai",
            "password": "Lead!Password2026",
            "bootstrap_token": boot_tok,
        },
    )
    assert r_boot.status_code == 201
    admin_h = {"Authorization": f"Bearer {r_boot.json()['token']}"}

    r_u = admin.post(
        "/api/v1/auth/users",
        headers=admin_h,
        json={
            "username": "teammate",
            "email": "teammate@ocucycle.ai",
            "password": "Team!Password2026",
            "global_role": "member",
        },
    )
    assert r_u.status_code == 201
    m_tok = member.post("/api/v1/auth/login", json={"identifier": "teammate", "password": "Team!Password2026"}).json()["token"]
    member_h = {"Authorization": f"Bearer {m_tok}"}

    # 1. Private project -> hidden from teammate (404 + absent from project list)
    r_priv = admin.post(
        "/api/v1/v3/projects",
        headers=admin_h,
        json={"name": "Private Lab", "root_dir": str(tmp_path / "p_priv"), "visibility": "private"},
    )
    assert r_priv.status_code == 201
    assert r_priv.json()["shared_with_count"] == 0
    priv_id = r_priv.json()["project"]["id"]
    assert member.get(f"/api/v1/v3/projects/{priv_id}", headers=member_h).status_code == 404

    # 2. Shared (Viewer) -> immediately visible read-only to teammate
    r_view = admin.post(
        "/api/v1/v3/projects",
        headers=admin_h,
        json={"name": "Shared Readonly", "root_dir": str(tmp_path / "p_view"), "visibility": "team_viewer"},
    )
    assert r_view.status_code == 201
    assert r_view.json()["shared_with_count"] == 1
    view_id = r_view.json()["project"]["id"]
    assert member.get(f"/api/v1/v3/projects/{view_id}", headers=member_h).status_code == 200
    assert member.post(
        "/api/v1/videos/uploads?filename=blocked.mp4",
        headers={**member_h, "X-OcuCycle-Project": view_id},
        content=b"abc",
    ).status_code == 403

    # 3. Shared (Editor) -> immediately visible with write access to teammate
    r_edit = admin.post(
        "/api/v1/v3/projects",
        headers=admin_h,
        json={"name": "Shared Team", "root_dir": str(tmp_path / "p_edit"), "visibility": "team_editor"},
    )
    assert r_edit.status_code == 201
    assert r_edit.json()["shared_with_count"] == 1
    edit_id = r_edit.json()["project"]["id"]
    listed = {p["id"]: p for p in member.get("/api/v1/v3/projects", headers=member_h).json()["items"]}
    assert priv_id not in listed
    assert listed[view_id]["visibility"] == "team_viewer" and listed[view_id]["my_role"] == "viewer"
    assert listed[edit_id]["visibility"] == "team_editor" and listed[edit_id]["my_role"] == "editor"
    assert member.post(
        "/api/v1/videos/uploads?filename=collab.mp4",
        headers={**member_h, "X-OcuCycle-Project": edit_id},
        content=b"collab-bytes",
    ).status_code == 201
