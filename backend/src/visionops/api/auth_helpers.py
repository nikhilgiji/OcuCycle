"""Centralized object-level authorization helpers (S01 & S05)."""

from __future__ import annotations

from fastapi import HTTPException

from visionops.storage.auth import TeamAuthStore, get_current_api_key_scope, get_current_user


def ensure_project_object_access(
    auth_store: TeamAuthStore | None,
    object_project_id: str,
    min_role: str = "viewer",
    *,
    not_found_detail: str = "Resource not found",
) -> None:
    """Enforce RBAC against an object's stored ``project_id`` rather than caller headers (S01).

    - When ``auth_mode == "off"``, this is a no-op.
    - When the caller has NO membership on ``object_project_id``, raises ``404`` so foreign
      object existence is never disclosed.
    - When the caller is a member with insufficient privilege (e.g. a ``viewer`` attempting
      an ``editor``/``admin`` mutation, or a read-only API key attempting a mutation), raises ``403``.
    """
    if auth_store is None or auth_store.auth_mode == "off":
        return

    user = get_current_user()
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required.")

    eff_role = auth_store.effective_project_role(user, object_project_id)
    if eff_role is None:
        raise HTTPException(status_code=404, detail=not_found_detail)

    if min_role != "viewer" and get_current_api_key_scope() == "read":
        raise HTTPException(status_code=403, detail="This Personal API Key is read-only.")

    if not auth_store.has_project_role(user, object_project_id, min_role):
        raise HTTPException(
            status_code=403,
            detail=f"{min_role.title()} role required on project {object_project_id!r}.",
        )


def ensure_global_admin(
    auth_store: TeamAuthStore | None,
    *,
    detail: str = "Global Admin role required.",
) -> None:
    """Require global administrator privilege whenever team authentication is enabled (S05)."""
    if auth_store is None or auth_store.auth_mode == "off":
        return

    user = get_current_user()
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required.")
    if user.get("global_role") != "admin":
        raise HTTPException(status_code=403, detail=detail)
