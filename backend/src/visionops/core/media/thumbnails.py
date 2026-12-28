"""Content-addressed 2-level sharded disk cache for thumbnails, video posters & web proxies (V3.0).

Built for million-scale media browsing:
- 2-level hex sharding (cache/ab/cd/<hash>.webp) prevents flat-directory OS slowdown at 1M+ files
- Fast Pillow draft decoding + EXIF orientation normalization -> compact WebP/JPEG (~10-25 KB)
- Atomic temp-file write + os.replace() for lock-free concurrent tile requests
- Content-addressed ETags for 304 Not Modified & immutable browser caching
- Bounded LRU disk budget eviction so caches never grow unbounded
"""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from PIL import Image, ImageOps


@dataclass(frozen=True)
class CachedArtifact:
    path: Path
    etag: str
    media_type: str
    size_bytes: int
    cache_hit: bool


class ShardedMediaCache:
    """Thread-safe, 2-level sharded disk cache with bounded LRU eviction."""

    def __init__(
        self,
        cache_root: Path,
        *,
        max_thumb_bytes: int = 2 * 1024 * 1024 * 1024,  # 2 GB
        max_proxy_bytes: int = 4 * 1024 * 1024 * 1024,  # 4 GB
        max_total_bytes: int | None = None,  # Global quota across thumbs + posters + proxies (VISIONOPS_CACHE_MAX_GB)
        evict_every_n_writes: int = 100,
    ) -> None:
        self.cache_root = cache_root.resolve()
        self.thumb_dir = self.cache_root / "thumbs"
        self.poster_dir = self.cache_root / "posters"
        self.proxy_dir = self.cache_root / "proxies"
        self.max_total_bytes = max(1024, int(max_total_bytes)) if max_total_bytes is not None else max(
            1024, int(max_thumb_bytes) + int(max_proxy_bytes)
        )
        self.max_thumb_bytes = min(max(1024, int(max_thumb_bytes)), self.max_total_bytes)
        self.max_proxy_bytes = min(max(1024, int(max_proxy_bytes)), self.max_total_bytes)
        self.evict_every_n_writes = max(1, int(evict_every_n_writes))
        self._evict_lock = threading.Lock()
        self._writes_since_evict = 0
        self._last_evicted_files = 0
        self._last_freed_bytes = 0
        self._janitor_stop = threading.Event()
        self._janitor_thread: threading.Thread | None = None
        self.thumb_dir.mkdir(parents=True, exist_ok=True)
        self.poster_dir.mkdir(parents=True, exist_ok=True)
        self.proxy_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _content_key(source_path: Path, size_bytes: int, mtime_ns: int, variant: str) -> str:
        raw = f"{source_path.resolve()}|{size_bytes}|{mtime_ns}|{variant}".encode("utf-8", errors="replace")
        return hashlib.sha256(raw).hexdigest()

    @staticmethod
    def _sharded_path(base_dir: Path, key: str, ext: str) -> Path:
        return base_dir / key[:2] / key[2:4] / f"{key}.{ext}"

    def _touch_async_safe(self, path: Path) -> None:
        try:
            now = time.time()
            os.utime(path, (now, now))
        except OSError:
            pass

    def get_or_create_image_thumbnail(
        self,
        source_path: Path,
        *,
        width: int = 320,
        fmt: Literal["webp", "jpeg"] = "webp",
        quality: int = 80,
    ) -> CachedArtifact:
        """Generate or retrieve a sharded WebP/JPEG thumbnail with ETag."""
        w = max(64, min(int(width), 1024))
        st = source_path.stat()
        ext = "webp" if fmt == "webp" else "jpg"
        mime = "image/webp" if fmt == "webp" else "image/jpeg"
        key = self._content_key(source_path, st.st_size, st.st_mtime_ns, f"img_w{w}_{ext}_q{quality}")
        etag = f'"{key[:24]}"'
        target = self._sharded_path(self.thumb_dir, key, ext)

        if target.exists() and target.is_file():
            self._touch_async_safe(target)
            return CachedArtifact(
                path=target,
                etag=etag,
                media_type=mime,
                size_bytes=target.stat().st_size,
                cache_hit=True,
            )

        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_name(f".{key}_{uuid.uuid4().hex[:8]}.tmp")
        try:
            with Image.open(source_path) as im:
                # Fast JPEG/MPO subsampled decode when shrinking large photos
                try:
                    im.draft("RGB", (w * 2, w * 2))
                except Exception:
                    pass
                im = ImageOps.exif_transpose(im)
                if im.mode not in ("RGB", "RGBA"):
                    im = im.convert("RGB")
                elif fmt == "jpeg" and im.mode != "RGB":
                    im = im.convert("RGB")
                im.thumbnail((w, w), Image.Resampling.LANCZOS)
                save_kwargs = {"quality": quality}
                if fmt == "webp":
                    save_kwargs["method"] = 4
                    im.save(tmp_path, format="WEBP", **save_kwargs)
                else:
                    save_kwargs["optimize"] = True
                    im.save(tmp_path, format="JPEG", **save_kwargs)
            os.replace(tmp_path, target)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

        self._maybe_evict_thumbs()
        return CachedArtifact(
            path=target,
            etag=etag,
            media_type=mime,
            size_bytes=target.stat().st_size,
            cache_hit=False,
        )

    @staticmethod
    def _virtual_content_key(virtual_uri: str, size_bytes: int, mtime_ns: int, variant: str) -> str:
        raw = f"{virtual_uri}|{size_bytes}|{mtime_ns}|{variant}".encode("utf-8", errors="replace")
        return hashlib.sha256(raw).hexdigest()

    def get_cached_virtual_thumbnail(
        self,
        virtual_uri: str,
        *,
        size_bytes: int,
        mtime_ns: int,
        width: int = 320,
        fmt: Literal["webp", "jpeg"] = "webp",
        quality: int = 80,
    ) -> CachedArtifact | None:
        """Check sharded thumbnail cache for a virtual cloud URI without making any remote S3 call."""
        w = max(64, min(int(width), 1024))
        ext = "webp" if fmt == "webp" else "jpg"
        mime = "image/webp" if fmt == "webp" else "image/jpeg"
        key = self._virtual_content_key(virtual_uri, size_bytes, mtime_ns, f"img_w{w}_{ext}_q{quality}")
        target = self._sharded_path(self.thumb_dir, key, ext)
        if target.exists() and target.is_file():
            self._touch_async_safe(target)
            return CachedArtifact(
                path=target,
                etag=f'"{key[:24]}"',
                media_type=mime,
                size_bytes=target.stat().st_size,
                cache_hit=True,
            )
        return None

    def get_or_create_image_thumbnail_from_bytes(
        self,
        virtual_uri: str,
        raw_bytes: bytes,
        *,
        size_bytes: int,
        mtime_ns: int,
        width: int = 320,
        fmt: Literal["webp", "jpeg"] = "webp",
        quality: int = 80,
    ) -> CachedArtifact:
        """Generate & cache a compact WebP/JPEG thumbnail directly from streamed cloud bytes (zero raw disk copy)."""
        existing = self.get_cached_virtual_thumbnail(
            virtual_uri, size_bytes=size_bytes, mtime_ns=mtime_ns, width=width, fmt=fmt, quality=quality
        )
        if existing is not None:
            return existing

        w = max(64, min(int(width), 1024))
        ext = "webp" if fmt == "webp" else "jpg"
        mime = "image/webp" if fmt == "webp" else "image/jpeg"
        key = self._virtual_content_key(virtual_uri, size_bytes, mtime_ns, f"img_w{w}_{ext}_q{quality}")
        etag = f'"{key[:24]}"'
        target = self._sharded_path(self.thumb_dir, key, ext)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_name(f".{key}_{uuid.uuid4().hex[:8]}.tmp")
        try:
            with Image.open(io.BytesIO(raw_bytes)) as im:
                try:
                    im.draft("RGB", (w * 2, w * 2))
                except Exception:
                    pass
                im = ImageOps.exif_transpose(im)
                if im.mode not in ("RGB", "RGBA"):
                    im = im.convert("RGB")
                elif fmt == "jpeg" and im.mode != "RGB":
                    im = im.convert("RGB")
                im.thumbnail((w, w), Image.Resampling.LANCZOS)
                save_kwargs = {"quality": quality}
                if fmt == "webp":
                    save_kwargs["method"] = 4
                    im.save(tmp_path, format="WEBP", **save_kwargs)
                else:
                    save_kwargs["optimize"] = True
                    im.save(tmp_path, format="JPEG", **save_kwargs)
            os.replace(tmp_path, target)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

        self._maybe_evict_thumbs()
        return CachedArtifact(
            path=target,
            etag=etag,
            media_type=mime,
            size_bytes=target.stat().st_size,
            cache_hit=False,
        )

    def get_or_create_video_poster(
        self,
        source_path: Path,
        *,
        width: int = 360,
        timestamp_seconds: float | None = None,
        fmt: Literal["webp", "jpeg"] = "webp",
    ) -> CachedArtifact:
        """Extract & cache a single keyframe poster from a video clip using fast input-seeking FFmpeg."""
        if not shutil.which("ffmpeg"):
            raise RuntimeError("ffmpeg is not available on PATH for video poster extraction")

        w = max(96, min(int(width), 1280))
        st = source_path.stat()
        ext = "webp" if fmt == "webp" else "jpg"
        mime = "image/webp" if fmt == "webp" else "image/jpeg"
        ts_label = f"{timestamp_seconds:.2f}" if timestamp_seconds is not None else "auto"
        key = self._content_key(source_path, st.st_size, st.st_mtime_ns, f"vid_poster_w{w}_t{ts_label}_{ext}")
        etag = f'"{key[:24]}"'
        target = self._sharded_path(self.poster_dir, key, ext)

        if target.exists() and target.is_file():
            self._touch_async_safe(target)
            return CachedArtifact(
                path=target,
                etag=etag,
                media_type=mime,
                size_bytes=target.stat().st_size,
                cache_hit=True,
            )

        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_jpg = target.with_name(f".{key}_{uuid.uuid4().hex[:8]}.jpg")
        tmp_out = target.with_name(f".{key}_{uuid.uuid4().hex[:8]}.tmp")

        seek_candidates = [max(0.0, float(timestamp_seconds))] if timestamp_seconds is not None else [1.0, 0.0]
        extracted = False
        try:
            for seek_sec in seek_candidates:
                cmd = [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-ss",
                    f"{seek_sec:.3f}",
                    "-i",
                    str(source_path),
                    "-frames:v",
                    "1",
                    "-vf",
                    f"scale='min({w},iw)':-2",
                    str(tmp_jpg),
                ]
                res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=20)
                if res.returncode == 0 and tmp_jpg.exists() and tmp_jpg.stat().st_size > 0:
                    extracted = True
                    break
            if not extracted:
                raise RuntimeError(f"Could not extract poster frame from {source_path.name}")

            if fmt == "webp":
                with Image.open(tmp_jpg) as im:
                    im.convert("RGB").save(tmp_out, format="WEBP", quality=82, method=4)
                os.replace(tmp_out, target)
            else:
                os.replace(tmp_jpg, target)
        finally:
            tmp_jpg.unlink(missing_ok=True)
            tmp_out.unlink(missing_ok=True)

        self._maybe_evict_thumbs()
        return CachedArtifact(
            path=target,
            etag=etag,
            media_type=mime,
            size_bytes=target.stat().st_size,
            cache_hit=False,
        )

    def get_or_create_video_proxy(
        self,
        source_path: Path,
        *,
        max_height: int = 720,
    ) -> CachedArtifact:
        """On-demand H.264 +faststart 720p web proxy cache for massive/non-web video formats."""
        if not shutil.which("ffmpeg"):
            raise RuntimeError("ffmpeg is not available on PATH for video proxy generation")

        mh = max(240, min(int(max_height), 1080))
        st = source_path.stat()
        key = self._content_key(source_path, st.st_size, st.st_mtime_ns, f"vid_proxy_h{mh}_mp4")
        etag = f'"{key[:24]}"'
        target = self._sharded_path(self.proxy_dir, key, "mp4")

        if target.exists() and target.is_file():
            self._touch_async_safe(target)
            return CachedArtifact(
                path=target,
                etag=etag,
                media_type="video/mp4",
                size_bytes=target.stat().st_size,
                cache_hit=True,
            )

        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_mp4 = target.with_name(f".{key}_{uuid.uuid4().hex[:8]}.mp4")
        try:
            cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(source_path),
                "-vf",
                f"scale=-2:'min({mh},ih)'",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "25",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-an",
                str(tmp_mp4),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=180)
            if res.returncode != 0 or not tmp_mp4.exists():
                raise RuntimeError(f"Video proxy transcode failed: {res.stderr.strip()[:240]}")
            os.replace(tmp_mp4, target)
        finally:
            tmp_mp4.unlink(missing_ok=True)

        self.evict_directory_lru(self.proxy_dir, self.max_proxy_bytes)
        self.enforce_global_quota_lru()
        return CachedArtifact(
            path=target,
            etag=etag,
            media_type="video/mp4",
            size_bytes=target.stat().st_size,
            cache_hit=False,
        )

    def _maybe_evict_thumbs(self) -> None:
        self._writes_since_evict += 1
        if self._writes_since_evict < self.evict_every_n_writes:
            return
        self._writes_since_evict = 0
        if self._evict_lock.acquire(blocking=False):
            try:
                self.evict_directory_lru(self.thumb_dir, self.max_thumb_bytes)
                self.evict_directory_lru(self.poster_dir, max(1024, self.max_thumb_bytes // 2))
                self._enforce_global_quota_locked()
            finally:
                self._evict_lock.release()

    def start_background_janitor(self, interval_seconds: int = 300) -> None:
        """Start a lightweight daemon thread that periodically enforces the global LRU disk quota."""
        if self._janitor_thread is not None and self._janitor_thread.is_alive():
            return
        step = max(10, int(interval_seconds))
        self._janitor_stop.clear()

        def _loop() -> None:
            while not self._janitor_stop.wait(step):
                try:
                    self.enforce_global_quota_lru()
                except Exception:
                    pass

        self._janitor_thread = threading.Thread(target=_loop, name="ocucycle-cache-janitor", daemon=True)
        self._janitor_thread.start()

    def stop_background_janitor(self) -> None:
        self._janitor_stop.set()

    def _prune_empty_shard_dirs(self, root_dir: Path) -> None:
        if not root_dir.exists():
            return
        for dirpath, _dirnames, _filenames in os.walk(root_dir, topdown=False):
            p = Path(dirpath)
            if p == root_dir:
                continue
            try:
                if not any(p.iterdir()):
                    p.rmdir()
            except OSError:
                pass

    def _collect_cache_entries(self, directories: list[Path]) -> tuple[list[tuple[float, int, Path]], int]:
        entries: list[tuple[float, int, Path]] = []
        total_bytes = 0
        for d in directories:
            if not d.exists():
                continue
            stack = [d]
            while stack:
                cur = stack.pop()
                try:
                    with os.scandir(cur) as it:
                        for e in it:
                            if e.is_dir(follow_symlinks=False):
                                stack.append(Path(e.path))
                            elif e.is_file(follow_symlinks=False) and not e.name.startswith("."):
                                try:
                                    st = e.stat(follow_symlinks=False)
                                    total_bytes += st.st_size
                                    # Use the most recent of atime/mtime so recently served tiles stay hot
                                    recency = max(st.st_mtime, st.st_atime)
                                    entries.append((recency, st.st_size, Path(e.path)))
                                except OSError:
                                    continue
                except OSError:
                    continue
        return entries, total_bytes

    def _enforce_global_quota_locked(
        self,
        *,
        max_bytes: int | None = None,
        target_ratio: float = 0.85,
        clear_all: bool = False,
    ) -> dict[str, int]:
        limit = self.max_total_bytes if max_bytes is None else max(0, int(max_bytes))
        dirs = [self.thumb_dir, self.poster_dir, self.proxy_dir]
        entries, total_bytes = self._collect_cache_entries(dirs)

        if not clear_all and total_bytes <= limit:
            return {
                "evicted_files": 0,
                "freed_bytes": 0,
                "remaining_bytes": total_bytes,
                "max_total_bytes": limit,
            }

        target_bytes = 0 if clear_all else int(limit * max(0.0, min(1.0, target_ratio)))
        entries.sort(key=lambda item: item[0])  # oldest / least recently used first
        evicted = 0
        freed = 0
        for _recency, sz, p in entries:
            if not clear_all and total_bytes <= target_bytes:
                break
            try:
                p.unlink(missing_ok=True)
                total_bytes -= sz
                freed += sz
                evicted += 1
            except OSError:
                continue

        if evicted > 0:
            self._last_evicted_files = evicted
            self._last_freed_bytes = freed
            for d in dirs:
                self._prune_empty_shard_dirs(d)

        return {
            "evicted_files": evicted,
            "freed_bytes": freed,
            "remaining_bytes": max(0, total_bytes),
            "max_total_bytes": limit,
        }

    def enforce_global_quota_lru(
        self,
        *,
        max_bytes: int | None = None,
        target_ratio: float = 0.85,
        clear_all: bool = False,
    ) -> dict[str, int]:
        """Thread-safe global LRU eviction across thumbs, posters, and 720p video proxies."""
        with self._evict_lock:
            return self._enforce_global_quota_locked(
                max_bytes=max_bytes,
                target_ratio=target_ratio,
                clear_all=clear_all,
            )

    def evict_directory_lru(self, directory: Path, max_bytes: int) -> dict[str, int]:
        """Evict least-recently-used files from a sharded cache directory down to 85% of max_bytes."""
        if not directory.exists():
            return {"evicted_files": 0, "freed_bytes": 0, "remaining_bytes": 0}

        entries, total_bytes = self._collect_cache_entries([directory])
        if total_bytes <= max_bytes:
            return {"evicted_files": 0, "freed_bytes": 0, "remaining_bytes": total_bytes}

        target_bytes = int(max_bytes * 0.85)
        entries.sort(key=lambda item: item[0])  # oldest first
        evicted = 0
        freed = 0
        for _mtime, sz, p in entries:
            if total_bytes <= target_bytes:
                break
            try:
                p.unlink(missing_ok=True)
                total_bytes -= sz
                freed += sz
                evicted += 1
            except OSError:
                continue
        if evicted > 0:
            self._prune_empty_shard_dirs(directory)
        return {"evicted_files": evicted, "freed_bytes": freed, "remaining_bytes": max(0, total_bytes)}

    def get_cache_stats(self) -> dict[str, int | float]:
        def _dir_size(d: Path) -> tuple[int, int]:
            cnt = 0
            sz = 0
            if not d.exists():
                return 0, 0
            stack = [d]
            while stack:
                cur = stack.pop()
                try:
                    with os.scandir(cur) as it:
                        for e in it:
                            if e.is_dir(follow_symlinks=False):
                                stack.append(Path(e.path))
                            elif e.is_file(follow_symlinks=False) and not e.name.startswith("."):
                                cnt += 1
                                try:
                                    sz += e.stat(follow_symlinks=False).st_size
                                except OSError:
                                    pass
                except OSError:
                    continue
            return cnt, sz

        tc, tb = _dir_size(self.thumb_dir)
        pc, pb = _dir_size(self.poster_dir)
        xc, xb = _dir_size(self.proxy_dir)
        total_b = tb + pb + xb
        util_pct = round((total_b / self.max_total_bytes) * 100.0, 2) if self.max_total_bytes > 0 else 0.0
        return {
            "thumbnail_files": tc,
            "thumbnail_bytes": tb,
            "poster_files": pc,
            "poster_bytes": pb,
            "proxy_files": xc,
            "proxy_bytes": xb,
            "total_cache_bytes": total_b,
            "max_thumb_bytes": self.max_thumb_bytes,
            "max_proxy_bytes": self.max_proxy_bytes,
            "max_total_bytes": self.max_total_bytes,
            "cache_max_gb": round(self.max_total_bytes / (1024 ** 3), 2),
            "utilization_pct": util_pct,
            "last_evicted_files": self._last_evicted_files,
            "last_freed_bytes": self._last_freed_bytes,
        }
