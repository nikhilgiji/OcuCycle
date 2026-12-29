"""FastAPI Router for Self-Hosted Team Authentication, Project RBAC & API Keys (V4.1 Hardened)."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

from visionops.config import Settings
from visionops.core.security.guards import is_trusted_proxy_peer
from visionops.storage.audit_log import SecurityAuditLog
from visionops.storage.auth import (
    MIN_PASSWORD_LENGTH,
    SESSION_COOKIE_NAME,
    AlreadyInitializedError,
    BootstrapTokenError,
    TeamAuthStore,
    get_current_actor,
    get_current_user,
)
from visionops.storage.catalog import MediaCatalog

MAX_AUTH_BODY_BYTES = 16 * 1024  # 16 KiB cap on auth JSON bodies (S04)


class BootstrapAdminPayload(BaseModel):
    username: str = Field(min_length=2, max_length=64)
    email: str = Field(min_length=5, max_length=160)
    display_name: str | None = Field(default=None, max_length=120)
    password: str = Field(min_length=MIN_PASSWORD_LENGTH, max_length=128)
    bootstrap_token: str | None = Field(default=None, max_length=256)


class LoginPayload(BaseModel):
    identifier: str = Field(min_length=2, max_length=160)
    password: str = Field(min_length=1, max_length=128)


class CreateUserPayload(BaseModel):
    username: str = Field(min_length=2, max_length=64)
    email: str = Field(min_length=5, max_length=160)
    display_name: str | None = Field(default=None, max_length=120)
    password: str = Field(min_length=MIN_PASSWORD_LENGTH, max_length=128)
    global_role: Literal["admin", "member"] = "member"


class UpdateUserPayload(BaseModel):
    global_role: Literal["admin", "member"] | None = None
    is_active: bool | None = None
    display_name: str | None = None


class CreateApiKeyPayload(BaseModel):
    name: str = Field(default="CLI / SDK Key", min_length=1, max_length=120)
    scopes: Literal["all", "read"] = "all"


class ProjectMemberPayload(BaseModel):
    user_id: str = Field(min_length=2, max_length=64)
    role: Literal["admin", "editor", "viewer"] = "editor"


def _set_session_cookie(response: Response, token: str, ttl_hours: int, request: Request | None = None) -> None:
    is_https = False
    if request is not None:
        fwd_proto = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
        is_https = request.url.scheme == "https" or fwd_proto == "https"
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        secure=is_https,
        samesite="lax",
        max_age=max(300, int(ttl_hours) * 3600),
        path="/",
    )


def _extract_client_ip(request: Request, cfg: Settings) -> str:
    """Resolve client IP without trusting spoofable X-Forwarded-For from untrusted peers (S03/S04)."""
    peer = (request.client.host if request.client else "") or "unknown"
    if is_trusted_proxy_peer(peer, cfg.trusted_proxy_cidrs):
        xff = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
        if xff:
            return xff[:64]
        xri = (request.headers.get("x-real-ip") or "").strip()
        if xri:
            return xri[:64]
    return peer[:64]


def create_auth_router(
    cfg: Settings,
    auth_store: TeamAuthStore,
    catalog: MediaCatalog,
    audit_log: SecurityAuditLog | None = None,
) -> APIRouter:
    router = APIRouter(tags=["Team Auth & RBAC"])

    def _audit(event_type: str, *, project_id: str = "default", actor: str | None = None, details: dict | None = None) -> None:
        if audit_log is not None:
            audit_log.append(
                event_type,
                actor=actor or get_current_actor("local"),
                project_id=project_id,
                details=details or {},
            )

    @router.get("/api/v1/auth/status")
    def auth_status(request: Request) -> dict:
        user = get_current_user()
        if user is None and auth_store.auth_mode == "local":
            cookie_tok = request.cookies.get(SESSION_COOKIE_NAME)
            if cookie_tok:
                user = auth_store.resolve_session_token(cookie_tok)
        count = auth_store.user_count()
        initialized = auth_store.is_initialized()
        roles = auth_store.user_project_roles(user["id"]) if user else {}
        return {
            "auth_mode": auth_store.auth_mode,
            "server_mode": cfg.server_mode,
            "initialized": initialized,
            "user_count": count,
            "requires_login": auth_store.auth_mode == "local" and user is None,
            "bootstrap_token_required": not initialized,
            "min_password_length": MIN_PASSWORD_LENGTH,
            "user": user,
            "project_roles": roles,
        }

    @router.post("/api/v1/auth/bootstrap", status_code=201)
    def bootstrap_first_admin(payload: BootstrapAdminPayload, request: Request, response: Response) -> dict:
        client_ip = _extract_client_ip(request, cfg)
        rl_keys = [f"boot_ip:{client_ip}"]
        retry_after = auth_store.check_rate_limit(rl_keys)
        if retry_after > 0:
            raise HTTPException(
                status_code=429,
                detail=f"Too many failed bootstrap attempts. Retry in {retry_after}s.",
                headers={"Retry-After": str(retry_after)},
            )

        supplied_token = (
            payload.bootstrap_token
            or request.headers.get("x-ocucycle-bootstrap-token")
            or request.headers.get("x-bootstrap-token")
            or ""
        ).strip()

        try:
            user = auth_store.bootstrap_initial_admin(
                username=payload.username,
                email=payload.email,
                display_name=payload.display_name,
                password=payload.password,
                bootstrap_token=supplied_token,
                require_token=True,
            )
        except AlreadyInitializedError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except BootstrapTokenError as exc:
            lock_s = auth_store.record_auth_failure(rl_keys)
            _audit("auth.bootstrap.rejected", actor=client_ip, details={"reason": "invalid_bootstrap_token", "locked_seconds": lock_s})
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        auth_store.clear_auth_failures(rl_keys)
        token = auth_store.issue_session_token(user)
        _set_session_cookie(response, token, cfg.session_ttl_hours, request=request)
        _audit(
            "auth.bootstrap",
            actor=user["email"],
            details={"user_id": user["id"], "username": user["username"], "global_role": user["global_role"]},
        )
        return {"user": user, "token": token, "project_roles": auth_store.user_project_roles(user["id"])}

    @router.post("/api/v1/auth/login")
    def login_user(payload: LoginPayload, request: Request, response: Response) -> dict:
        client_ip = _extract_client_ip(request, cfg)
        ident_norm = payload.identifier.strip().lower()
        rl_keys = [f"login_ip:{client_ip}", f"login_acct:{ident_norm}"]

        retry_after = auth_store.check_rate_limit(rl_keys)
        if retry_after > 0:
            _audit(
                "auth.login.rate_limited",
                actor=ident_norm,
                details={"client_ip": client_ip, "retry_after_seconds": retry_after},
            )
            raise HTTPException(
                status_code=429,
                detail=f"Too many failed login attempts. Retry in {retry_after}s.",
                headers={"Retry-After": str(retry_after)},
            )

        user = auth_store.authenticate_password(payload.identifier, payload.password)
        if user is None:
            lock_s = auth_store.record_auth_failure(rl_keys)
            _audit(
                "auth.login.failed",
                actor=ident_norm,
                details={"client_ip": client_ip, "locked_seconds": lock_s},
            )
            raise HTTPException(status_code=401, detail="Invalid username/email or password.")

        auth_store.clear_auth_failures([f"login_acct:{ident_norm}"])
        token = auth_store.issue_session_token(user)
        _set_session_cookie(response, token, cfg.session_ttl_hours, request=request)
        _audit(
            "auth.login",
            actor=user["email"],
            details={"user_id": user["id"], "username": user["username"], "global_role": user["global_role"]},
        )
        return {"user": user, "token": token, "project_roles": auth_store.user_project_roles(user["id"])}

    @router.post("/api/v1/auth/logout")
    def logout_user(response: Response) -> dict:
        response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
        return {"ok": True}

    @router.get("/api/v1/auth/me")
    def auth_me() -> dict:
        user = get_current_user()
        if user is None:
            if auth_store.auth_mode == "off":
                return {"auth_mode": "off", "user": None, "project_roles": {}}
            raise HTTPException(status_code=401, detail="Authentication required.")
        return {
            "auth_mode": auth_store.auth_mode,
            "user": user,
            "project_roles": auth_store.user_project_roles(user["id"]),
        }

    @router.get("/api/v1/auth/users")
    def list_team_users() -> dict:
        user = get_current_user()
        if auth_store.auth_mode != "off" and user is None:
            raise HTTPException(status_code=401, detail="Authentication required.")
        items = auth_store.list_users()
        return {"count": len(items), "items": items}

    @router.post("/api/v1/auth/users", status_code=201)
    def create_team_user(payload: CreateUserPayload) -> dict:
        user = get_current_user()
        if auth_store.auth_mode != "off":
            if user is None:
                raise HTTPException(status_code=401, detail="Authentication required.")
            if user.get("global_role") != "admin":
                raise HTTPException(status_code=403, detail="Only Global Admins can create team accounts.")
        try:
            created = auth_store.create_user(
                username=payload.username,
                email=payload.email,
                display_name=payload.display_name,
                password=payload.password,
                global_role=payload.global_role,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        _audit(
            "auth.user.create",
            details={"target_user_id": created["id"], "username": created["username"], "global_role": created["global_role"]},
        )
        return {"user": created}

    @router.patch("/api/v1/auth/users/{user_id}")
    def update_team_user(user_id: str, payload: UpdateUserPayload) -> dict:
        user = get_current_user()
        if auth_store.auth_mode != "off":
            if user is None:
                raise HTTPException(status_code=401, detail="Authentication required.")
            if user.get("global_role") != "admin":
                raise HTTPException(status_code=403, detail="Only Global Admins can update user roles.")
        try:
            updated = auth_store.update_user(
                user_id,
                global_role=payload.global_role,
                is_active=payload.is_active,
                display_name=payload.display_name,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        _audit(
            "auth.user.update",
            details={
                "target_user_id": user_id,
                "global_role": updated.get("global_role"),
                "is_active": updated.get("is_active"),
            },
        )
        return {"user": updated}

    @router.get("/api/v1/auth/api-keys")
    def list_my_api_keys() -> dict:
        user = get_current_user()
        if user is None:
            return {"count": 0, "items": []}
        items = auth_store.list_api_keys(user["id"])
        return {"count": len(items), "items": items}

    @router.post("/api/v1/auth/api-keys", status_code=201)
    def create_my_api_key(payload: CreateApiKeyPayload) -> dict:
        user = get_current_user()
        if user is None:
            raise HTTPException(status_code=401, detail="Sign in to create a Personal API Key.")
        created = auth_store.create_api_key(user["id"], payload.name, payload.scopes)
        _audit(
            "auth.api_key.create",
            details={"key_id": created.get("id"), "key_name": payload.name, "scopes": payload.scopes},
        )
        return {"api_key": created}

    @router.delete("/api/v1/auth/api-keys/{key_id}")
    def revoke_my_api_key(key_id: str) -> dict:
        user = get_current_user()
        if user is None:
            raise HTTPException(status_code=401, detail="Authentication required.")
        try:
            ok = auth_store.revoke_api_key(key_id, user["id"], is_admin=(user.get("global_role") == "admin"))
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if not ok:
            raise HTTPException(status_code=404, detail=f"API key not found: {key_id}")
        _audit("auth.api_key.revoke", details={"key_id": key_id})
        return {"revoked": True, "id": key_id}

    @router.get("/api/v1/v3/projects/{project_id}/members")
    def list_project_members(project_id: str) -> dict:
        if catalog.get_project(project_id) is None:
            raise HTTPException(status_code=404, detail=f"Unknown project: {project_id!r}")
        user = get_current_user()
        if auth_store.auth_mode != "off":
            if user is None:
                raise HTTPException(status_code=401, detail="Authentication required.")
            if not auth_store.has_project_role(user, project_id, "viewer"):
                raise HTTPException(status_code=404, detail=f"Unknown project: {project_id!r}")
        members = auth_store.list_project_members(project_id)
        return {"project_id": project_id, "count": len(members), "items": members}

    @router.post("/api/v1/v3/projects/{project_id}/members", status_code=201)
    def assign_project_member(project_id: str, payload: ProjectMemberPayload) -> dict:
        if catalog.get_project(project_id) is None:
            raise HTTPException(status_code=404, detail=f"Unknown project: {project_id!r}")
        user = get_current_user()
        actor = "local"
        if auth_store.auth_mode != "off":
            if user is None:
                raise HTTPException(status_code=401, detail="Authentication required.")
            if not auth_store.has_project_role(user, project_id, "admin"):
                raise HTTPException(status_code=403, detail="Project Admin role required to manage members.")
            actor = user["email"]
        try:
            member = auth_store.set_project_member(
                project_id=project_id,
                user_id=payload.user_id,
                role=payload.role,
                added_by=actor,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        _audit(
            "rbac.member.assign",
            project_id=project_id,
            actor=actor,
            details={"target_user_id": payload.user_id, "role": payload.role},
        )
        return {"member": member}

    @router.delete("/api/v1/v3/projects/{project_id}/members/{user_id}")
    def remove_project_member(project_id: str, user_id: str) -> dict:
        user = get_current_user()
        if auth_store.auth_mode != "off":
            if user is None:
                raise HTTPException(status_code=401, detail="Authentication required.")
            if not auth_store.has_project_role(user, project_id, "admin"):
                raise HTTPException(status_code=403, detail="Project Admin role required to remove members.")
        ok = auth_store.remove_project_member(project_id, user_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Project membership not found.")
        _audit(
            "rbac.member.remove",
            project_id=project_id,
            details={"target_user_id": user_id},
        )
        return {"removed": True, "project_id": project_id, "user_id": user_id}

    return router
