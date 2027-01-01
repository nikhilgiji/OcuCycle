"""Self-hosted Team Authentication, Project RBAC, and Personal API Key store (V3.5).

Uses Python standard-library cryptography (PBKDF2-HMAC-SHA256 password hashing +
RFC 7519 HS256 JWT + SHA-256 API keys) over SQLAlchemy 2.0 (works identically on
SQLite WAL and PostgreSQL) with zero external SaaS or C-extension dependencies.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
import uuid
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import Boolean, DateTime, Integer, String, Text, UniqueConstraint, func, select, update
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from visionops.config import Settings
from visionops.storage.catalog import DEFAULT_PROJECT_ID

SESSION_COOKIE_NAME = "ocucycle_session"
PBKDF2_ITERATIONS = 260_000
MIN_PASSWORD_LENGTH = 12
VALID_GLOBAL_ROLES = {"admin", "member"}
VALID_PROJECT_ROLES = {"admin", "editor", "viewer"}
ROLE_RANK = {"viewer": 1, "editor": 2, "admin": 3}

# Request-scoped active user & API key scope contexts.
_CURRENT_USER: ContextVar[dict[str, Any] | None] = ContextVar("ocucycle_current_user", default=None)
_CURRENT_API_KEY_SCOPE: ContextVar[str | None] = ContextVar("ocucycle_current_api_key_scope", default=None)


class BootstrapTokenError(PermissionError):
    """Raised when first-admin bootstrap is attempted without a valid out-of-band bootstrap token (S02)."""


class AlreadyInitializedError(RuntimeError):
    """Raised when first-admin bootstrap is attempted after initialization has already completed (S02)."""


def get_current_user() -> dict[str, Any] | None:
    return _CURRENT_USER.get()


def get_current_api_key_scope() -> str | None:
    return _CURRENT_API_KEY_SCOPE.get()


def set_current_api_key_scope(scope: str | None):
    return _CURRENT_API_KEY_SCOPE.set(scope)


def reset_current_api_key_scope(token: Any) -> None:
    _CURRENT_API_KEY_SCOPE.reset(token)


def get_current_actor(default: str = "local") -> str:
    user = _CURRENT_USER.get()
    if not user:
        return default
    return str(user.get("email") or user.get("username") or default)


def set_current_user(user: dict[str, Any] | None):
    return _CURRENT_USER.set(user)


def reset_current_user(token: Any) -> None:
    _CURRENT_USER.reset(token)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    pad = "=" * ((4 - len(data) % 4) % 4)
    return base64.urlsafe_b64decode(data + pad)


def validate_password_strength(password: str) -> None:
    """Enforce strong password policy (>=12 chars and at least 3 character classes) (S04)."""
    if not isinstance(password, str) or len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters long.")
    if len(password) > 128:
        raise ValueError("Password must be at most 128 characters long.")
    classes = sum(
        [
            any(c.islower() for c in password),
            any(c.isupper() for c in password),
            any(c.isdigit() for c in password),
            any(not c.isalnum() for c in password),
        ]
    )
    if classes < 3:
        raise ValueError(
            "Password must include at least 3 of: lowercase letters, uppercase letters, digits, and symbols."
        )


def _hash_secret_token(raw_token: str) -> str:
    """Hash high-entropy API keys and bootstrap tokens using salted PBKDF2-HMAC-SHA256."""
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", raw_token.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${_b64url_encode(salt)}${_b64url_encode(dk)}"


def hash_password(password: str) -> str:
    validate_password_strength(password)
    return _hash_secret_token(password)


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        scheme, iter_s, salt_b64, dk_b64 = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iters = int(iter_s)
        salt = _b64url_decode(salt_b64)
        expected = _b64url_decode(dk_b64)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iters)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def issue_jwt(payload: dict[str, Any], secret: str, *, ttl_seconds: int) -> str:
    now = int(time.time())
    body = {**payload, "iat": now, "exp": now + max(60, int(ttl_seconds))}
    header_b64 = _b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8"))
    payload_b64 = _b64url_encode(json.dumps(body, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header_b64}.{payload_b64}.{_b64url_encode(sig)}"


def verify_jwt(token: str, secret: str) -> dict[str, Any] | None:
    try:
        parts = token.split(".")
        if len(parts) != 3:
            return None
        header_b64, payload_b64, sig_b64 = parts
        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
        if not isinstance(header, dict) or header.get("alg") != "HS256":
            return None
        if header.get("typ") not in (None, "JWT"):
            return None
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
        actual_sig = _b64url_decode(sig_b64)
        if not hmac.compare_digest(actual_sig, expected_sig):
            return None
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        return payload
    except Exception:
        return None


class AuthBase(DeclarativeBase):
    pass


class UserRow(AuthBase):
    __tablename__ = "auth_users"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    email: Mapped[str] = mapped_column(String(160), unique=True, nullable=False, index=True)
    display_name: Mapped[str] = mapped_column(String(120), nullable=False)
    password_hash: Mapped[str] = mapped_column(Text, nullable=False)
    global_role: Mapped[str] = mapped_column(String(24), default="member", nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "username": self.username,
            "email": self.email,
            "display_name": self.display_name,
            "global_role": self.global_role,
            "is_active": bool(self.is_active),
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "last_login_at": self.last_login_at.isoformat() if self.last_login_at else None,
        }


class ProjectMemberRow(AuthBase):
    __tablename__ = "auth_project_members"
    __table_args__ = (UniqueConstraint("project_id", "user_id", name="uq_auth_project_member"),)

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    user_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    role: Mapped[str] = mapped_column(String(24), default="editor", nullable=False)
    added_by: Mapped[str] = mapped_column(String(160), default="system", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class ApiKeyRow(AuthBase):
    __tablename__ = "auth_api_keys"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    key_prefix: Mapped[str] = mapped_column(String(24), nullable=False)
    key_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    scopes: Mapped[str] = mapped_column(String(32), default="all", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "user_id": self.user_id,
            "name": self.name,
            "key_prefix": self.key_prefix,
            "scopes": self.scopes,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "last_used_at": self.last_used_at.isoformat() if self.last_used_at else None,
            "revoked_at": self.revoked_at.isoformat() if self.revoked_at else None,
            "active": self.revoked_at is None,
        }


class AuthBootstrapRow(AuthBase):
    """Singleton transactional gate for out-of-band first-admin bootstrap (S02)."""

    __tablename__ = "auth_bootstrap"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    initialized: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    bootstrap_token_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    consumed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    initialized_by: Mapped[str | None] = mapped_column(String(160), nullable=True)


class AuthRateLimitRow(AuthBase):
    """DB-backed sliding-window login/bootstrap throttle shared across workers (S04)."""

    __tablename__ = "auth_rate_limits"

    key: Mapped[str] = mapped_column(String(192), primary_key=True)
    failures: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    window_started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    locked_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class TeamAuthStore:
    """SQLAlchemy-backed Team Auth, Project RBAC & Personal API Key store."""

    def __init__(self, settings: Settings, engine: Any) -> None:
        self.settings = settings
        self.engine = engine
        AuthBase.metadata.create_all(self.engine)
        self._jwt_secret = self._load_or_create_secret()
        self._bootstrap_token_path = self.settings.state_dir.resolve() / ".bootstrap_token"
        self._ensure_bootstrap_state()

    @property
    def bootstrap_token_path(self) -> Path:
        return self._bootstrap_token_path

    def _ensure_bootstrap_state(self) -> None:
        """Initialize singleton bootstrap token hash out-of-band (never exposed via HTTP) (S02)."""
        with Session(self.engine) as s:
            existing_users = int(s.scalar(select(func.count()).select_from(UserRow)) or 0)
            row = s.get(AuthBootstrapRow, "singleton")
            if existing_users > 0:
                if row is None:
                    s.add(AuthBootstrapRow(id="singleton", initialized=True, consumed_at=_utcnow()))
                elif not row.initialized:
                    row.initialized = True
                    row.bootstrap_token_hash = None
                    row.consumed_at = _utcnow()
                s.commit()
                self._bootstrap_token_path.unlink(missing_ok=True)
                return

            env_token = (self.settings.bootstrap_token or "").strip()
            if env_token:
                if row is None or not row.bootstrap_token_hash or not verify_password(env_token, row.bootstrap_token_hash):
                    token_hash = _hash_secret_token(env_token)
                    if row is None:
                        s.add(AuthBootstrapRow(id="singleton", initialized=False, bootstrap_token_hash=token_hash))
                    else:
                        row.bootstrap_token_hash = token_hash
                    s.commit()
                return

            if row is not None and row.bootstrap_token_hash:
                return

            raw_token = f"ocu_boot_{secrets.token_urlsafe(24)}"
            token_hash = _hash_secret_token(raw_token)
            if row is None:
                s.add(AuthBootstrapRow(id="singleton", initialized=False, bootstrap_token_hash=token_hash))
            else:
                row.bootstrap_token_hash = token_hash
            s.commit()
            if self.auth_mode == "local":
                self._bootstrap_token_path.parent.mkdir(parents=True, exist_ok=True)
                self._bootstrap_token_path.write_text(raw_token + "\n", encoding="utf-8")
                try:
                    os.chmod(self._bootstrap_token_path, 0o600)
                except Exception:
                    pass

    def is_initialized(self) -> bool:
        with Session(self.engine) as s:
            row = s.get(AuthBootstrapRow, "singleton")
            if row is not None and row.initialized:
                return True
            return int(s.scalar(select(func.count()).select_from(UserRow)) or 0) > 0

    def bootstrap_initial_admin(
        self,
        *,
        username: str,
        email: str,
        password: str,
        display_name: str | None = None,
        bootstrap_token: str | None = None,
        require_token: bool = True,
    ) -> dict[str, Any]:
        """Atomically consume singleton bootstrap state and create the first Global Admin (S02)."""
        uname = username.strip().lower()
        mail = email.strip().lower()
        if not uname or len(uname) < 2:
            raise ValueError("Username must be at least 2 characters.")
        if "@" not in mail or "." not in mail.split("@")[-1]:
            raise ValueError("Please provide a valid email address.")

        # Validate password strength before touching DB state
        pw_hash = hash_password(password)

        provided_tok: str | None = None
        if require_token:
            tok = (bootstrap_token or "").strip()
            if not tok:
                raise BootstrapTokenError(
                    "Out-of-band bootstrap token is required. Supply OCUCYCLE_BOOTSTRAP_TOKEN, "
                    "read var/state/.bootstrap_token on the server host, or run `ocucycle auth bootstrap` locally."
                )
            provided_tok = tok

        now = _utcnow()
        uid = uuid.uuid4().hex[:16]

        with Session(self.engine) as s:
            boot_row = s.get(AuthBootstrapRow, "singleton")
            if boot_row is None:
                boot_row = AuthBootstrapRow(id="singleton", initialized=False)
                s.add(boot_row)
                s.flush()

            if boot_row.initialized or int(s.scalar(select(func.count()).select_from(UserRow)) or 0) > 0:
                raise AlreadyInitializedError(
                    "Workspace already initialized. Sign in with an existing admin account."
                )

            expected_hash = boot_row.bootstrap_token_hash or ""
            if require_token:
                if not expected_hash or not provided_tok or not verify_password(provided_tok, expected_hash):
                    raise BootstrapTokenError("Invalid bootstrap token.")

            # Atomic single-initializer CAS update: only one concurrent caller can flip initialized 0 -> 1
            stmt = (
                update(AuthBootstrapRow)
                .where(AuthBootstrapRow.id == "singleton", AuthBootstrapRow.initialized.is_(False))
                .values(
                    initialized=True,
                    bootstrap_token_hash=None,
                    consumed_at=now,
                    initialized_by=mail,
                )
            )
            if require_token and expected_hash:
                stmt = stmt.where(AuthBootstrapRow.bootstrap_token_hash == expected_hash)

            res = s.execute(stmt)
            if (res.rowcount or 0) != 1:
                s.rollback()
                raise AlreadyInitializedError(
                    "Workspace already initialized. Sign in with an existing admin account."
                )

            # Double-check zero users inside same transaction before inserting
            if int(s.scalar(select(func.count()).select_from(UserRow)) or 0) > 0:
                s.rollback()
                raise AlreadyInitializedError(
                    "Workspace already initialized. Sign in with an existing admin account."
                )

            row = UserRow(
                id=uid,
                username=uname,
                email=mail,
                display_name=(display_name or uname).strip(),
                password_hash=pw_hash,
                global_role="admin",
                is_active=True,
            )
            s.add(row)
            s.add(
                ProjectMemberRow(
                    id=uuid.uuid4().hex[:16],
                    project_id=DEFAULT_PROJECT_ID,
                    user_id=uid,
                    role="admin",
                    added_by="bootstrap",
                )
            )
            s.commit()
            s.refresh(row)
            user_dict = row.to_dict()

        self._bootstrap_token_path.unlink(missing_ok=True)
        return user_dict

    @staticmethod
    def _ensure_utc(dt: datetime | None) -> datetime | None:
        if dt is None:
            return None
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    def check_rate_limit(self, keys: list[str]) -> int:
        """Return remaining lockout seconds (>0) if any rate-limit key is currently throttled (S04)."""
        clean_keys = [k[:192] for k in dict.fromkeys(keys) if k]
        if not clean_keys:
            return 0
        now = _utcnow()
        retry_after = 0
        with Session(self.engine) as s:
            rows = s.scalars(select(AuthRateLimitRow).where(AuthRateLimitRow.key.in_(clean_keys))).all()
            for r in rows:
                lu = self._ensure_utc(r.locked_until)
                if lu is not None and lu > now:
                    retry_after = max(retry_after, max(1, int((lu - now).total_seconds()) + 1))
        return retry_after

    def record_auth_failure(self, keys: list[str]) -> int:
        """Record a failed login/bootstrap attempt across keys; returns lockout seconds if triggered (S04)."""
        clean_keys = [k[:192] for k in dict.fromkeys(keys) if k]
        if not clean_keys:
            return 0
        now = _utcnow()
        max_attempts = max(1, int(self.settings.auth_max_failed_attempts))
        window_secs = max(60, int(self.settings.auth_rate_window_seconds))
        base_lock = max(5, int(self.settings.auth_lockout_base_seconds))
        triggered_lock = 0

        with Session(self.engine) as s:
            for k in clean_keys:
                row = s.get(AuthRateLimitRow, k)
                if row is None:
                    row = AuthRateLimitRow(key=k, failures=1, window_started_at=now, updated_at=now)
                    s.add(row)
                else:
                    ws = self._ensure_utc(row.window_started_at) or now
                    if (now - ws).total_seconds() > window_secs:
                        row.failures = 1
                        row.window_started_at = now
                        row.locked_until = None
                    else:
                        row.failures += 1
                    row.updated_at = now

                if row.failures >= max_attempts:
                    over = row.failures - max_attempts
                    lock_secs = min(900, base_lock * (2 ** min(over, 5)))
                    row.locked_until = now + timedelta(seconds=lock_secs)
                    triggered_lock = max(triggered_lock, lock_secs)
            s.commit()
        return triggered_lock

    def clear_auth_failures(self, keys: list[str]) -> None:
        clean_keys = [k[:192] for k in dict.fromkeys(keys) if k]
        if not clean_keys:
            return
        with Session(self.engine) as s:
            rows = s.scalars(select(AuthRateLimitRow).where(AuthRateLimitRow.key.in_(clean_keys))).all()
            for r in rows:
                s.delete(r)
            s.commit()

    def _load_or_create_secret(self) -> str:
        if self.settings.jwt_secret and len(self.settings.jwt_secret.strip()) >= 16:
            return self.settings.jwt_secret.strip()
        secret_path = self.settings.state_dir.resolve() / ".jwt_secret"
        secret_path.parent.mkdir(parents=True, exist_ok=True)
        if secret_path.exists():
            existing = secret_path.read_text(encoding="utf-8").strip()
            if len(existing) >= 32:
                return existing
        generated = secrets.token_hex(32)
        secret_path.write_text(generated, encoding="utf-8")
        try:
            os.chmod(secret_path, 0o600)
        except Exception:
            pass
        return generated

    @property
    def auth_mode(self) -> str:
        mode = (self.settings.auth_mode or "off").strip().lower()
        return mode if mode in {"off", "local", "proxy"} else "off"

    def user_count(self) -> int:
        with Session(self.engine) as s:
            return int(s.scalar(select(func.count()).select_from(UserRow)) or 0)

    def create_user(
        self,
        *,
        username: str,
        email: str,
        password: str,
        display_name: str | None = None,
        global_role: str = "member",
    ) -> dict[str, Any]:
        uname = username.strip().lower()
        mail = email.strip().lower()
        role = global_role.strip().lower()
        if not uname or len(uname) < 2:
            raise ValueError("Username must be at least 2 characters.")
        if "@" not in mail or "." not in mail.split("@")[-1]:
            raise ValueError("Please provide a valid email address.")
        if role not in VALID_GLOBAL_ROLES:
            raise ValueError(f"Invalid global role: {role!r}")

        pw_hash = hash_password(password)
        uid = uuid.uuid4().hex[:16]
        with Session(self.engine) as s:
            dup = s.scalar(select(UserRow).where((UserRow.username == uname) | (UserRow.email == mail)))
            if dup is not None:
                raise ValueError("A user with that username or email already exists.")
            row = UserRow(
                id=uid,
                username=uname,
                email=mail,
                display_name=(display_name or uname).strip(),
                password_hash=pw_hash,
                global_role=role,
                is_active=True,
            )
            s.add(row)
            # Grant new members editor access to Default Workspace so onboarding is smooth
            s.add(
                ProjectMemberRow(
                    id=uuid.uuid4().hex[:16],
                    project_id=DEFAULT_PROJECT_ID,
                    user_id=uid,
                    role="admin" if role == "admin" else "editor",
                    added_by="system",
                )
            )
            s.commit()
            s.refresh(row)
            return row.to_dict()

    def ensure_proxy_user(self, username: str, email: str | None = None) -> dict[str, Any]:
        uname = username.strip().lower()
        mail = (email or f"{uname}@local.team").strip().lower()
        with Session(self.engine) as s:
            row = s.scalar(select(UserRow).where((UserRow.username == uname) | (UserRow.email == mail)))
            if row is not None:
                return row.to_dict()
            is_first = (s.scalar(select(func.count()).select_from(UserRow)) or 0) == 0
            role = "admin" if is_first else "member"
            uid = uuid.uuid4().hex[:16]
            row = UserRow(
                id=uid,
                username=uname,
                email=mail,
                display_name=uname,
                password_hash=hash_password(secrets.token_urlsafe(24)),
                global_role=role,
                is_active=True,
                last_login_at=_utcnow(),
            )
            s.add(row)
            s.add(
                ProjectMemberRow(
                    id=uuid.uuid4().hex[:16],
                    project_id=DEFAULT_PROJECT_ID,
                    user_id=uid,
                    role="admin" if role == "admin" else "editor",
                    added_by="proxy_sso",
                )
            )
            s.commit()
            s.refresh(row)
            return row.to_dict()

    def authenticate_password(self, identifier: str, password: str) -> dict[str, Any] | None:
        ident = identifier.strip().lower()
        with Session(self.engine) as s:
            row = s.scalar(select(UserRow).where((UserRow.username == ident) | (UserRow.email == ident)))
            if row is None or not row.is_active:
                return None
            if not verify_password(password, row.password_hash):
                return None
            row.last_login_at = _utcnow()
            s.commit()
            s.refresh(row)
            return row.to_dict()

    def issue_session_token(self, user: dict[str, Any]) -> str:
        ttl = int(self.settings.session_ttl_hours) * 3600
        return issue_jwt(
            {"sub": user["id"], "username": user["username"], "global_role": user["global_role"]},
            self._jwt_secret,
            ttl_seconds=ttl,
        )

    def resolve_session_token(self, token: str) -> dict[str, Any] | None:
        claims = verify_jwt(token, self._jwt_secret)
        if not claims or not claims.get("sub"):
            return None
        return self.get_user(str(claims["sub"]))

    def create_api_key(self, user_id: str, name: str, scopes: str = "all") -> dict[str, Any]:
        clean_name = name.strip() or "CLI / SDK Key"
        clean_scope = scopes if scopes in {"all", "read"} else "all"
        raw_secret = f"ocu_live_{secrets.token_urlsafe(24)}"
        key_hash = _hash_secret_token(raw_secret)
        key_prefix = raw_secret[:14]
        kid = uuid.uuid4().hex[:16]
        with Session(self.engine) as s:
            row = ApiKeyRow(
                id=kid,
                user_id=user_id,
                name=clean_name,
                key_prefix=key_prefix,
                key_hash=key_hash,
                scopes=clean_scope,
            )
            s.add(row)
            s.commit()
            s.refresh(row)
            data = row.to_dict()
            data["secret"] = raw_secret  # Shown once upon creation
            return data

    def resolve_api_key(self, raw_key: str) -> tuple[dict[str, Any], str] | None:
        if not raw_key.startswith("ocu_live_"):
            return None
        prefix = raw_key[:14]
        with Session(self.engine) as s:
            candidates = s.scalars(
                select(ApiKeyRow).where(ApiKeyRow.key_prefix == prefix, ApiKeyRow.revoked_at.is_(None))
            ).all()
            key_row = next((r for r in candidates if verify_password(raw_key, r.key_hash)), None)
            if key_row is None:
                return None
            user_row = s.get(UserRow, key_row.user_id)
            if user_row is None or not user_row.is_active:
                return None
            key_row.last_used_at = _utcnow()
            s.commit()
            return user_row.to_dict(), key_row.scopes

    def list_api_keys(self, user_id: str) -> list[dict[str, Any]]:
        with Session(self.engine) as s:
            rows = s.scalars(select(ApiKeyRow).where(ApiKeyRow.user_id == user_id).order_by(ApiKeyRow.created_at.desc())).all()
            return [r.to_dict() for r in rows]

    def revoke_api_key(self, key_id: str, user_id: str, *, is_admin: bool = False) -> bool:
        with Session(self.engine) as s:
            row = s.get(ApiKeyRow, key_id)
            if row is None:
                return False
            if not is_admin and row.user_id != user_id:
                raise PermissionError("Cannot revoke another user's API key.")
            row.revoked_at = _utcnow()
            s.commit()
            return True

    def get_user(self, user_id: str) -> dict[str, Any] | None:
        with Session(self.engine) as s:
            row = s.get(UserRow, user_id)
            if row is None or not row.is_active:
                return None
            return row.to_dict()

    def list_users(self) -> list[dict[str, Any]]:
        with Session(self.engine) as s:
            rows = s.scalars(select(UserRow).order_by(UserRow.created_at.asc())).all()
            return [r.to_dict() for r in rows]

    def update_user(
        self,
        user_id: str,
        *,
        global_role: str | None = None,
        is_active: bool | None = None,
        display_name: str | None = None,
    ) -> dict[str, Any]:
        with Session(self.engine) as s:
            row = s.get(UserRow, user_id)
            if row is None:
                raise KeyError(f"Unknown user: {user_id}")
            if global_role is not None:
                gr = global_role.strip().lower()
                if gr not in VALID_GLOBAL_ROLES:
                    raise ValueError(f"Invalid global role: {gr!r}")
                row.global_role = gr
            if is_active is not None:
                row.is_active = bool(is_active)
            if display_name is not None and display_name.strip():
                row.display_name = display_name.strip()
            s.commit()
            s.refresh(row)
            return row.to_dict()

    def set_project_member(
        self,
        *,
        project_id: str,
        user_id: str,
        role: str,
        added_by: str = "system",
    ) -> dict[str, Any]:
        clean_role = role.strip().lower()
        if clean_role not in VALID_PROJECT_ROLES:
            raise ValueError(f"Invalid project role: {clean_role!r}. Expected admin, editor, or viewer.")
        with Session(self.engine) as s:
            user = s.get(UserRow, user_id)
            if user is None:
                raise KeyError(f"Unknown user: {user_id}")
            existing = s.scalar(
                select(ProjectMemberRow).where(
                    ProjectMemberRow.project_id == project_id,
                    ProjectMemberRow.user_id == user_id,
                )
            )
            if existing is not None:
                existing.role = clean_role
                existing.added_by = added_by
                row = existing
            else:
                row = ProjectMemberRow(
                    id=uuid.uuid4().hex[:16],
                    project_id=project_id,
                    user_id=user_id,
                    role=clean_role,
                    added_by=added_by,
                )
                s.add(row)
            s.commit()
            return {
                "project_id": project_id,
                "user_id": user.id,
                "username": user.username,
                "email": user.email,
                "display_name": user.display_name,
                "global_role": user.global_role,
                "role": row.role,
                "added_by": row.added_by,
            }

    def remove_project_member(self, project_id: str, user_id: str) -> bool:
        with Session(self.engine) as s:
            existing = s.scalar(
                select(ProjectMemberRow).where(
                    ProjectMemberRow.project_id == project_id,
                    ProjectMemberRow.user_id == user_id,
                )
            )
            if existing is None:
                return False
            s.delete(existing)
            s.commit()
            return True

    def list_project_members(self, project_id: str) -> list[dict[str, Any]]:
        with Session(self.engine) as s:
            members = s.scalars(
                select(ProjectMemberRow).where(ProjectMemberRow.project_id == project_id)
            ).all()
            out: list[dict[str, Any]] = []
            for m in members:
                u = s.get(UserRow, m.user_id)
                if u is None:
                    continue
                out.append(
                    {
                        "project_id": project_id,
                        "user_id": u.id,
                        "username": u.username,
                        "email": u.email,
                        "display_name": u.display_name,
                        "global_role": u.global_role,
                        "role": m.role,
                        "added_by": m.added_by,
                    }
                )
            return out

    def user_project_roles(self, user_id: str) -> dict[str, str]:
        with Session(self.engine) as s:
            rows = s.scalars(select(ProjectMemberRow).where(ProjectMemberRow.user_id == user_id)).all()
            return {r.project_id: r.role for r in rows}

    def effective_project_role(self, user: dict[str, Any], project_id: str) -> str | None:
        if user.get("global_role") == "admin":
            return "admin"
        with Session(self.engine) as s:
            row = s.scalar(
                select(ProjectMemberRow).where(
                    ProjectMemberRow.project_id == project_id,
                    ProjectMemberRow.user_id == user["id"],
                )
            )
            if row is not None:
                return row.role
            if project_id == DEFAULT_PROJECT_ID:
                return "viewer"
            return None

    def has_project_role(self, user: dict[str, Any], project_id: str, min_role: str) -> bool:
        eff = self.effective_project_role(user, project_id)
        if eff is None:
            return False
        return ROLE_RANK.get(eff, 0) >= ROLE_RANK.get(min_role, 99)
