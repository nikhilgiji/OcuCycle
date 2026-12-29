"""ASGI streaming body limits (R01) & interruptible quota-enforced uploads (R02/R03)."""
from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from fastapi import HTTPException, Request

from visionops.storage.quota import ProjectStorageQuotaLedger, StorageQuotaExceededError

STREAMING_UPLOAD_PATHS: frozenset[str] = frozenset(
    {
        "/api/v1/videos/uploads",
        "/api/v1/images/uploads",
        "/api/v1/inference/configs/upload",
        "/api/v1/inference/models/upload",
        "/api/v1/v3/spatial3d/upload-pointcloud",
    }
)


async def _send_json_error(send: Any, status_code: int, detail: str) -> None:
    payload = json.dumps({"detail": detail}).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": status_code,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(payload)).encode("ascii")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": payload, "more_body": False})


class StreamingBodyLimitMiddleware:
    """Pure ASGI middleware enforcing running byte limits & receive deadlines BEFORE buffering (R01).

    Prevents unbounded memory allocation from chunked/missing/false Content-Length requests
    by inspecting every ASGI `http.request` chunk as it arrives and aborting immediately
    once the cap is crossed or the absolute receive deadline expires.
    """

    def __init__(
        self,
        app: Any,
        *,
        max_auth_body_bytes: int = 16 * 1024,
        max_json_body_bytes: int = 5 * 1024 * 1024,
        max_upload_bytes: int = 500 * 1024 * 1024,
        body_receive_timeout_seconds: float = 15.0,
    ) -> None:
        self.app = app
        self.max_auth_body_bytes = max(256, int(max_auth_body_bytes))
        self.max_json_body_bytes = max(1024, int(max_json_body_bytes))
        self.max_upload_bytes = max(1024, int(max_upload_bytes))
        self.body_receive_timeout_seconds = max(0.05, float(body_receive_timeout_seconds))

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        method = str(scope.get("method", "GET")).upper()
        if method not in {"POST", "PUT", "PATCH", "DELETE"}:
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path", ""))
        headers = {k.lower(): v for k, v in (scope.get("headers") or [])}
        raw_cl = headers.get(b"content-length", b"").decode("latin1").strip()
        declared_cl: int | None = int(raw_cl) if raw_cl.isdigit() else None

        # Binary streaming upload routes: enforce declared max_upload_bytes fast-fail,
        # then let stream_upload_to_destination handle chunked streaming + quota + deadline.
        if path in STREAMING_UPLOAD_PATHS:
            if declared_cl is not None and declared_cl > self.max_upload_bytes:
                await _send_json_error(
                    send,
                    413,
                    f"Upload exceeds limit of {self.max_upload_bytes} bytes",
                )
                return
            await self.app(scope, receive, send)
            return

        # Determine strict cap for non-upload API requests
        if path.startswith("/api/v1/auth/"):
            limit = self.max_auth_body_bytes
            err_msg = "Auth request payload too large."
        elif path.startswith("/api/"):
            limit = self.max_json_body_bytes
            err_msg = f"Request payload exceeds limit of {self.max_json_body_bytes} bytes."
        else:
            await self.app(scope, receive, send)
            return

        # Fast-fail on declared oversized Content-Length before touching receive()
        if declared_cl is not None and declared_cl > limit:
            await _send_json_error(send, 413, err_msg)
            return

        # Stream-read with running byte cap AND absolute receive deadline
        chunks: list[bytes] = []
        total_bytes = 0
        deadline = time.monotonic() + self.body_receive_timeout_seconds
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                await _send_json_error(send, 408, "Request body receive deadline exceeded.")
                return
            try:
                message = await asyncio.wait_for(receive(), timeout=remaining)
            except asyncio.TimeoutError:
                await _send_json_error(send, 408, "Request body receive deadline exceeded.")
                return

            msg_type = message.get("type")
            if msg_type == "http.disconnect":
                return
            if msg_type != "http.request":
                continue

            body_part = message.get("body") or b""
            if body_part:
                total_bytes += len(body_part)
                if total_bytes > limit:
                    # Abort immediately without calling receive() again!
                    await _send_json_error(send, 413, err_msg)
                    return
                chunks.append(body_part)

            if not message.get("more_body", False):
                break

        full_body = b"".join(chunks)
        body_sent = False

        async def _replay_receive() -> dict[str, Any]:
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": full_body, "more_body": False}
            return await receive()

        await self.app(scope, _replay_receive, send)


async def stream_upload_to_destination(
    *,
    request: Request,
    dest: Path,
    scope_key: str,
    quota_roots: Sequence[Path],
    quota_limit: int,
    quota_ledger: ProjectStorageQuotaLedger,
    upload_semaphore: asyncio.Semaphore,
    max_file_bytes: int,
    upload_timeout_seconds: float,
    tmp_prefix: str,
    overwrite: bool = False,
    verify_image_decompression: bool = False,
    pil_max_pixels: int = 0,
) -> int:
    """Race-safe, interruptible, cross-process-quota-enforced streaming upload (S08/R02/R03).

    - Interrupts stalled senders via per-chunk `asyncio.wait_for(..., timeout=remaining)`.
    - Reserves incoming bytes atomically in `ProjectStorageQuotaLedger` across threads & processes.
    - Guarantees UUID temp-file cleanup, quota release, and semaphore release on timeout,
      disconnect, cancellation (`BaseException`), or error.
    - Enforces kernel-atomic `overwrite=False` via `os.link` where supported.
    """
    if dest.is_symlink() or dest.parent.is_symlink():
        raise HTTPException(status_code=400, detail="Refusing to write through symbolic link destination")
    if dest.exists() and not overwrite:
        raise HTTPException(
            status_code=409,
            detail=f"File '{dest.name}' already exists (pass overwrite=true to replace)",
        )

    try:
        await asyncio.wait_for(upload_semaphore.acquire(), timeout=0.05)
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=429,
            detail="Too many concurrent uploads in progress. Retry shortly.",
        ) from exc

    reservation_id = uuid.uuid4().hex
    tmp_dest = dest.parent / f"{tmp_prefix}_{reservation_id}{dest.suffix}"
    total_bytes = 0
    timeout_budget = max(0.05, float(upload_timeout_seconds))
    deadline = time.monotonic() + timeout_budget
    reservation_ttl = max(30.0, timeout_budget * 2.0)

    try:
        stream_iter = request.stream().__aiter__()
        with tmp_dest.open("wb") as fh:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise HTTPException(status_code=408, detail="Upload exceeded stream deadline")
                try:
                    chunk = await asyncio.wait_for(stream_iter.__anext__(), timeout=remaining)
                except StopAsyncIteration:
                    break
                except asyncio.TimeoutError as exc:
                    raise HTTPException(status_code=408, detail="Upload exceeded stream deadline") from exc

                if not chunk:
                    continue
                chunk_len = len(chunk)
                total_bytes += chunk_len
                if total_bytes > max_file_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Upload exceeds limit of {max_file_bytes} bytes",
                    )
                try:
                    quota_ledger.reserve(
                        reservation_id=reservation_id,
                        scope_key=scope_key,
                        roots=quota_roots,
                        delta_bytes=chunk_len,
                        quota_limit=quota_limit,
                        ttl_seconds=reservation_ttl,
                    )
                except StorageQuotaExceededError as exc:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Project storage quota exceeded ({quota_limit} bytes limit)",
                    ) from exc

                fh.write(chunk)

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Empty upload body")

        if verify_image_decompression:
            from PIL import Image

            try:
                with Image.open(tmp_dest) as im:
                    im.verify()
            except Image.DecompressionBombError as exc:
                raise HTTPException(
                    status_code=413,
                    detail=f"Image exceeds decompression pixel limit ({pil_max_pixels} pixels): {exc}",
                ) from exc
            except Exception:
                # Non-bomb decode errors are tolerated only if downstream studio handles/flags corrupt files
                pass

        if dest.is_symlink():
            raise HTTPException(status_code=400, detail="Refusing to overwrite symbolic link destination")

        if not overwrite:
            try:
                os.link(tmp_dest, dest)
                tmp_dest.unlink(missing_ok=True)
            except FileExistsError as exc:
                raise HTTPException(
                    status_code=409,
                    detail=f"File '{dest.name}' already exists (pass overwrite=true to replace)",
                ) from exc
            except OSError:
                # Filesystem without hardlink support: fallback with explicit check
                if dest.exists():
                    raise HTTPException(
                        status_code=409,
                        detail=f"File '{dest.name}' already exists (pass overwrite=true to replace)",
                    )
                tmp_dest.replace(dest)
        else:
            tmp_dest.replace(dest)

        return total_bytes
    except BaseException:
        tmp_dest.unlink(missing_ok=True)
        raise
    finally:
        quota_ledger.release(reservation_id)
        upload_semaphore.release()
