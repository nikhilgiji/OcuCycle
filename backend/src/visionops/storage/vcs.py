"""Git-Style Dataset Version Control Core — VisionVCS (F020/F021/F030/F060/F070 · Apache-2.0).

Provides crash-safe, content-addressed Git semantics for visual datasets:
  - Staging area (`index.json`) with `stage_samples`, `stage_directory`, `unstage`, `status`
  - Atomic immutable commits (`tmp -> fsync -> os.replace`) anchored to `ContentAddressedBlobStore`
  - Unambiguous ref resolution (`HEAD`, `HEAD~N`, branches, immutable tags, unique short-hex prefixes)
  - Materializing checkouts (`full`, `metadata_only`, `split` modes) + safe `revert` + audited `reset`
  - Semantic diff (`added`, `removed`, `renamed` by blob digest, `asset_replaced`, `metadata_changed`
    distinguishing missing vs null, `annotation_changed` via stable UUID + IoU fallback, `split_changed`)
  - Branching, LCA merge-base discovery, Fast-Forward & 3-Way Merge with automatic disjoint merging
    and persisted conflict records requiring explicit resolution before merge commit
"""

from __future__ import annotations

import json
import os
import re
import shutil
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from visionops.storage.annotations import (
    annotation_bbox_xyxy,
    bbox_iou_xyxy,
    canonical_json_hash,
    default_ontology,
    ensure_ontology_class,
    export_coco_annotations,
    normalize_ontology,
    resolve_label_state,
    validate_and_normalize_annotation,
)
from visionops.storage.roots import ALLOWED_IMAGE_EXTENSIONS, ALLOWED_VIDEO_EXTENSIONS
from visionops.storage.sharding import ContentAddressedBlobStore, get_preferred_hash_algorithm

_REF_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,79}$")
_MEDIA_EXTS = ALLOWED_IMAGE_EXTENSIONS | ALLOWED_VIDEO_EXTENSIONS


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_ref_name(name: str, kind: str = "ref") -> str:
    clean = name.strip()
    if (
        not clean
        or not _REF_NAME_RE.match(clean)
        or ".." in clean
        or clean.startswith("/")
        or clean.endswith("/")
        or clean in {"HEAD", "FETCH_HEAD"}
    ):
        raise ValueError(f"Invalid {kind} name: {name!r}")
    return clean


class VisionVCSRepo:
    """Local, crash-safe Git-style dataset VCS repository backed by a ContentAddressedBlobStore."""

    def __init__(self, repo_root: Path, blob_store: ContentAddressedBlobStore | None = None) -> None:
        self.root = repo_root.resolve()
        self.commits_dir = self.root / "commits"
        self.trees_dir = self.root / "trees"
        self.heads_dir = self.root / "refs" / "heads"
        self.tags_dir = self.root / "refs" / "tags"
        self.conflicts_dir = self.root / "conflicts"
        self.tmp_dir = self.root / "tmp"
        self.head_file = self.root / "HEAD"
        self.index_file = self.root / "index.json"
        self.audit_log_file = self.root / "audit_log.jsonl"
        self.blob_store = blob_store or ContentAddressedBlobStore(self.root / "blob_store")

        self.ensure_initialized()

    # ------------------------------------------------------------------
    # Atomic JSON I/O (crash-safe tmp -> fsync -> os.replace)
    # ------------------------------------------------------------------
    def _atomic_write_bytes(self, target: Path, data: bytes) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.tmp_dir / f"{target.name}.{uuid.uuid4().hex[:8]}.tmp"
        try:
            with tmp.open("wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, target)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

    def _atomic_write_json(self, target: Path, payload: Any) -> None:
        data = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8")
        self._atomic_write_bytes(target, data)

    def _read_json(self, path: Path) -> Any:
        return json.loads(path.read_text(encoding="utf-8"))

    def _append_audit(self, action: str, details: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        line = json.dumps({"timestamp": _utcnow_iso(), "action": action, **details}, sort_keys=True) + "\n"
        with self.audit_log_file.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())

    # ------------------------------------------------------------------
    # Repository Initialization & HEAD / Branch Helpers
    # ------------------------------------------------------------------
    def ensure_initialized(self, default_branch: str = "main") -> dict[str, Any]:
        for d in (
            self.commits_dir,
            self.trees_dir,
            self.heads_dir,
            self.tags_dir,
            self.conflicts_dir,
            self.tmp_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

        if not self.head_file.exists():
            branch = _validate_ref_name(default_branch, "branch")
            self._atomic_write_bytes(self.head_file, f"ref: refs/heads/{branch}\n".encode("utf-8"))
        if not self.index_file.exists():
            self._atomic_write_json(
                self.index_file,
                {
                    "schema_version": 1,
                    "ontology": default_ontology(),
                    "samples": {},
                    "updated_at": _utcnow_iso(),
                },
            )
        return {"repo_root": str(self.root), "initialized": True}

    def _read_head_raw(self) -> str:
        return self.head_file.read_text(encoding="utf-8").strip()

    def current_branch(self) -> str | None:
        raw = self._read_head_raw()
        prefix = "ref: refs/heads/"
        if raw.startswith(prefix):
            return raw[len(prefix) :].strip()
        return None

    def _branch_path(self, branch: str) -> Path:
        clean = _validate_ref_name(branch, "branch")
        return self.heads_dir / f"{clean.replace('/', '__')}.ref"

    def _tag_path(self, tag: str) -> Path:
        clean = _validate_ref_name(tag, "tag")
        return self.tags_dir / f"{clean.replace('/', '__')}.json"

    def _get_branch_commit(self, branch: str) -> str | None:
        p = self._branch_path(branch)
        if not p.exists():
            return None
        val = p.read_text(encoding="utf-8").strip()
        return val or None

    def _set_branch_commit(self, branch: str, commit_id: str) -> None:
        self._atomic_write_bytes(self._branch_path(branch), (commit_id + "\n").encode("utf-8"))

    def head_commit_id(self) -> str | None:
        raw = self._read_head_raw()
        prefix = "ref: refs/heads/"
        if raw.startswith(prefix):
            return self._get_branch_commit(raw[len(prefix) :].strip())
        return raw or None

    def _load_index(self) -> dict[str, Any]:
        idx = self._read_json(self.index_file)
        idx.setdefault("ontology", default_ontology())
        idx.setdefault("samples", {})
        return idx

    def _save_index(self, idx: dict[str, Any]) -> None:
        idx["updated_at"] = _utcnow_iso()
        self._atomic_write_json(self.index_file, idx)

    def _load_commit(self, commit_id: str) -> dict[str, Any]:
        p = self.commits_dir / f"{commit_id}.json"
        if not p.exists():
            raise ValueError(f"Commit not found: {commit_id!r}")
        return self._read_json(p)

    def _load_tree(self, tree_hash: str) -> dict[str, Any]:
        p = self.trees_dir / f"{tree_hash}.json"
        if not p.exists():
            raise ValueError(f"Tree object not found: {tree_hash!r}")
        return self._read_json(p)

    def _write_tree(self, samples: dict[str, dict[str, Any]], ontology: dict[str, Any]) -> str:
        ont = normalize_ontology(ontology)
        canonical_samples = {k: samples[k] for k in sorted(samples.keys())}
        tree_obj = {
            "schema_version": 1,
            "ontology": ont,
            "samples": canonical_samples,
        }
        tree_hash = canonical_json_hash(tree_obj)
        tree_path = self.trees_dir / f"{tree_hash}.json"
        if not tree_path.exists():
            self._atomic_write_json(tree_path, tree_obj)
        return tree_hash

    def get_commit_tree(self, commit_id: str | None) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
        if not commit_id:
            return {}, default_ontology()
        c = self._load_commit(commit_id)
        t = self._load_tree(c["tree_hash"])
        return dict(t.get("samples") or {}), normalize_ontology(t.get("ontology"))

    # ------------------------------------------------------------------
    # Unambiguous Ref Resolution (F021)
    # ------------------------------------------------------------------
    def resolve_ref(self, ref: str) -> str:
        """Resolve HEAD, HEAD~N, branch, tag, full commit_id, or unique short-hex prefix."""
        token = ref.strip()
        if not token:
            raise ValueError("Reference cannot be empty")

        # Support HEAD~N or <ref>~N ancestry walk
        tilde_steps = 0
        if "~" in token:
            base_ref, steps_str = token.rsplit("~", 1)
            if not steps_str.isdigit():
                raise ValueError(f"Invalid ancestry expression: {ref!r}")
            tilde_steps = int(steps_str)
            token = base_ref

        if token == "HEAD":
            cid = self.head_commit_id()
            if not cid:
                raise ValueError("Repository has no commits yet (unborn HEAD)")
        else:
            cid = None
            # 1. Exact branch
            try:
                b_cid = self._get_branch_commit(token)
                if b_cid:
                    cid = b_cid
            except ValueError:
                pass
            # 2. Exact tag
            if cid is None:
                try:
                    tp = self._tag_path(token)
                    if tp.exists():
                        cid = str(self._read_json(tp)["commit_id"])
                except ValueError:
                    pass
            # 3. Full or unambiguous short commit hash prefix
            if cid is None:
                exact = self.commits_dir / f"{token}.json"
                if exact.exists():
                    cid = token
                else:
                    matches = sorted(
                        p.stem for p in self.commits_dir.glob(f"{token}*.json") if p.is_file()
                    )
                    if len(matches) == 1:
                        cid = matches[0]
                    elif len(matches) > 1:
                        raise ValueError(
                            f"Ambiguous ref prefix {token!r}: matches {len(matches)} commits ({', '.join(matches[:5])})"
                        )
            if cid is None:
                raise ValueError(f"Unknown ref: {ref!r}")

        cur = cid
        for _ in range(tilde_steps):
            c = self._load_commit(cur)
            parents = c.get("parents") or []
            if not parents:
                raise ValueError(f"Cannot walk {ref!r}: commit {cur[:10]} has no parent")
            cur = str(parents[0])
        return cur

    # ------------------------------------------------------------------
    # Staging & Ontology Management (F020 / F030)
    # ------------------------------------------------------------------
    def _build_sample_entry(
        self,
        *,
        sample_id: str,
        root_alias: str,
        relative_path: str,
        blob_ref: dict[str, Any] | None,
        metadata: dict[str, Any] | None,
        annotations: list[dict[str, Any]] | None,
        label_state: str | None,
        split: str | None,
        ontology: dict[str, Any],
        media_type: str = "image",
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        clean_id = sample_id.strip().replace("\\", "/").lstrip("/")
        if not clean_id or ".." in Path(clean_id).parts:
            raise ValueError(f"Invalid sample_id: {sample_id!r}")

        ont = normalize_ontology(ontology)
        norm_anns: list[dict[str, Any]] = []
        for raw_ann in annotations or []:
            ca, ont_next = validate_and_normalize_annotation(raw_ann, ontology=ont, auto_register_classes=True)
            if ont_next is not None:
                ont = ont_next
            norm_anns.append(ca)
        norm_anns.sort(key=lambda a: a["ann_id"])

        resolved_state = resolve_label_state(norm_anns, label_state)
        clean_split = split.strip().lower() if isinstance(split, str) and split.strip() else None
        if clean_split is not None and clean_split not in {"train", "val", "test"}:
            raise ValueError(f"Invalid split: {split!r}. Allowed: train, val, test")

        entry = {
            "sample_id": clean_id,
            "root_alias": root_alias,
            "relative_path": relative_path,
            "media_type": media_type,
            "blob_ref": blob_ref,
            "metadata": dict(metadata) if metadata is not None else {},
            "label_state": resolved_state,
            "annotations": norm_anns,
            "split": clean_split,
        }
        entry["entry_hash"] = canonical_json_hash(entry)
        return entry, ont

    def stage_samples(
        self,
        samples: list[dict[str, Any]],
        *,
        source_base_dir: Path | None = None,
        algorithm: str = "auto",
    ) -> dict[str, Any]:
        """Stage one or more samples (with optional physical files, metadata, canonical annotations, and splits)."""
        idx = self._load_index()
        ont = normalize_ontology(idx.get("ontology"))
        staged_map: dict[str, dict[str, Any]] = dict(idx.get("samples") or {})
        used_algo = get_preferred_hash_algorithm(algorithm)

        staged_ids: list[str] = []
        dedup_hits = 0
        for item in samples:
            sid = str(item.get("sample_id") or item.get("relative_path") or "").strip()
            if not sid:
                raise ValueError("Each staged sample requires sample_id or relative_path")
            existing = staged_map.get(sid)

            blob_ref = item.get("blob_ref")
            src_path_raw = item.get("source_path")
            if src_path_raw:
                sp = Path(src_path_raw)
                if not sp.is_absolute() and source_base_dir is not None:
                    sp = (source_base_dir / sp).resolve()
                if not sp.exists() or not sp.is_file():
                    raise ValueError(f"Source file does not exist for sample {sid!r}: {sp}")
                put_res = self.blob_store.put_file(sp, logical_key=sid, algorithm=used_algo)
                if put_res["deduplicated"]:
                    dedup_hits += 1
                blob_ref = {
                    "algorithm": put_res["algorithm"],
                    "digest": put_res["digest"],
                    "size_bytes": put_res["size_bytes"],
                }
                # Ensure blob store ref table tracks this logical key
                refs = self.blob_store._load_refs()
                rk = f"{put_res['algorithm']}:{put_res['digest']}"
                ent = refs.setdefault(
                    rk,
                    {
                        "algorithm": put_res["algorithm"],
                        "digest": put_res["digest"],
                        "size_bytes": put_res["size_bytes"],
                        "logical_keys": [],
                    },
                )
                if sid not in ent["logical_keys"]:
                    ent["logical_keys"].append(sid)
                self.blob_store._save_refs(refs)
            elif blob_ref is None and existing is not None:
                blob_ref = existing.get("blob_ref")

            # Preserve existing fields if caller is updating only metadata/annotations/split
            merged_meta = dict(existing.get("metadata") or {}) if existing and item.get("merge_metadata") else {}
            if "metadata" in item and item["metadata"] is not None:
                if item.get("merge_metadata"):
                    merged_meta.update(item["metadata"])
                else:
                    merged_meta = dict(item["metadata"])
            elif existing is not None and "metadata" not in item:
                merged_meta = dict(existing.get("metadata") or {})

            anns = item["annotations"] if "annotations" in item else (existing.get("annotations") if existing else [])
            lstate = item.get("label_state") if "label_state" in item else (
                existing.get("label_state") if existing and "annotations" not in item else None
            )
            split_val = item["split"] if "split" in item else (existing.get("split") if existing else None)

            entry, ont = self._build_sample_entry(
                sample_id=sid,
                root_alias=str(item.get("root_alias") or (existing.get("root_alias") if existing else "output")),
                relative_path=str(item.get("relative_path") or (existing.get("relative_path") if existing else sid)),
                blob_ref=blob_ref,
                metadata=merged_meta,
                annotations=anns,
                label_state=lstate,
                split=split_val,
                ontology=ont,
                media_type=str(item.get("media_type") or (existing.get("media_type") if existing else "image")),
            )
            staged_map[entry["sample_id"]] = entry
            staged_ids.append(entry["sample_id"])

        idx["ontology"] = ont
        idx["samples"] = staged_map
        self._save_index(idx)
        return {
            "staged_count": len(staged_ids),
            "deduplicated_blob_hits": dedup_hits,
            "total_index_samples": len(staged_map),
            "ontology_version": ont["ontology_version"],
            "sample_ids": staged_ids[:50],
        }

    def stage_directory(
        self,
        directory: Path,
        *,
        root_alias: str = "output",
        prefix: str = "",
        split: str | None = None,
        algorithm: str = "auto",
        max_files: int = 5000,
    ) -> dict[str, Any]:
        """Scan a directory and stage all media files into the CAS blob store + VCS index."""
        base = directory.resolve()
        if not base.exists() or not base.is_dir():
            raise ValueError(f"Directory does not exist: {base}")

        files: list[tuple[Path, str]] = []
        for p in sorted(base.rglob("*")):
            if not p.is_file() or p.is_symlink():
                continue
            rel = p.relative_to(base).as_posix()
            if any(part.startswith(".") for part in Path(rel).parts):
                continue
            if p.suffix.lower() not in _MEDIA_EXTS:
                continue
            sample_id = f"{prefix.strip('/')}/{rel}" if prefix.strip("/") else rel
            files.append((p, sample_id))
            if len(files) >= max_files:
                break

        if not files:
            return {
                "staged_count": 0,
                "deduplicated_blob_hits": 0,
                "total_index_samples": len(self._load_index().get("samples") or {}),
                "sample_ids": [],
            }

        # Batch-ingest blobs once for maximum I/O throughput
        ingest_res = self.blob_store.ingest_files(files, algorithm=algorithm)
        refs = self.blob_store._load_refs()
        key_to_ref: dict[str, dict[str, Any]] = {}
        for info in refs.values():
            for lk in info.get("logical_keys") or []:
                key_to_ref[lk] = {
                    "algorithm": info["algorithm"],
                    "digest": info["digest"],
                    "size_bytes": info["size_bytes"],
                }

        batch_items: list[dict[str, Any]] = []
        for p, sid in files:
            mtype = "video" if p.suffix.lower() in ALLOWED_VIDEO_EXTENSIONS else "image"
            batch_items.append(
                {
                    "sample_id": sid,
                    "root_alias": root_alias,
                    "relative_path": sid,
                    "media_type": mtype,
                    "blob_ref": key_to_ref.get(sid),
                    "metadata": {"ext": p.suffix.lower(), "size_bytes": p.stat().st_size},
                    "split": split,
                }
            )
        res = self.stage_samples(batch_items, algorithm=algorithm)
        res["deduplicated_blob_hits"] = ingest_res["deduplicated_hits"]
        res["throughput_mb_per_sec"] = ingest_res["throughput_mb_per_sec"]
        return res

    def remove_staged_samples(self, sample_ids: list[str]) -> dict[str, Any]:
        idx = self._load_index()
        samples = dict(idx.get("samples") or {})
        removed: list[str] = []
        for sid in sample_ids:
            clean = sid.strip().replace("\\", "/").lstrip("/")
            if clean in samples:
                del samples[clean]
                removed.append(clean)
        idx["samples"] = samples
        self._save_index(idx)
        return {"removed_count": len(removed), "removed": removed, "total_index_samples": len(samples)}

    def update_ontology(self, classes: list[dict[str, Any]]) -> dict[str, Any]:
        idx = self._load_index()
        ont = normalize_ontology(idx.get("ontology"))
        for c in classes:
            ont, _ = ensure_ontology_class(
                ont,
                class_name=str(c.get("name") or "object"),
                class_id=c.get("class_id"),
                supercategory=str(c.get("supercategory") or "object"),
            )
            if c.get("deprecated") is not None:
                for entry in ont["classes"]:
                    if entry["class_id"] == c.get("class_id") or entry["name"] == c.get("name"):
                        entry["deprecated"] = bool(c["deprecated"])
        ont["ontology_hash"] = canonical_json_hash(ont["classes"])
        idx["ontology"] = ont
        self._save_index(idx)
        return ont

    # ------------------------------------------------------------------
    # Status, Atomic Commit, History & Tags (F020 / F021)
    # ------------------------------------------------------------------
    def list_conflicts(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for p in sorted(self.conflicts_dir.glob("*.json")):
            try:
                rec = self._read_json(p)
                if rec.get("status") != "completed":
                    out.append(rec)
            except Exception:
                continue
        return out

    def status(self) -> dict[str, Any]:
        branch = self.current_branch()
        head_cid = self.head_commit_id()
        head_samples, head_ont = self.get_commit_tree(head_cid)
        idx = self._load_index()
        idx_samples = dict(idx.get("samples") or {})
        idx_ont = normalize_ontology(idx.get("ontology"))

        diff = self._compute_semantic_diff(head_samples, head_ont, idx_samples, idx_ont)
        pending_conflicts = self.list_conflicts()

        return {
            "branch": branch,
            "detached": branch is None,
            "head_commit": head_cid,
            "head_sample_count": len(head_samples),
            "staged_sample_count": len(idx_samples),
            "ontology_version": idx_ont["ontology_version"],
            "ontology_classes_count": len(idx_ont["classes"]),
            "has_staged_changes": diff["has_changes"],
            "staged_summary": diff["summary"],
            "pending_conflicts_count": len(pending_conflicts),
            "pending_conflicts": pending_conflicts,
            "branches": self.list_branches(),
            "tags_count": len(self.list_tags()),
        }

    def commit(
        self,
        *,
        message: str,
        author: str = "local",
        allow_empty: bool = False,
        extra_parents: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        msg = message.strip()
        if not msg:
            raise ValueError("Commit message cannot be empty")
        if self.list_conflicts() and not extra_parents:
            raise ValueError("Cannot commit while unresolved merge conflicts exist. Resolve conflicts first.")

        head_cid = self.head_commit_id()
        head_samples, head_ont = self.get_commit_tree(head_cid)
        idx = self._load_index()
        idx_samples = dict(idx.get("samples") or {})
        idx_ont = normalize_ontology(idx.get("ontology"))

        diff = self._compute_semantic_diff(head_samples, head_ont, idx_samples, idx_ont)
        if not diff["has_changes"] and not allow_empty and not extra_parents:
            raise ValueError("Nothing to commit (staging index matches HEAD)")

        tree_hash = self._write_tree(idx_samples, idx_ont)
        parents: list[str] = []
        if head_cid:
            parents.append(head_cid)
        for p in extra_parents or []:
            if p and p not in parents:
                parents.append(p)

        ts = _utcnow_iso()
        label_counts = {"unlabeled": 0, "reviewed_negative": 0, "annotated": 0}
        total_annotations = 0
        for s in idx_samples.values():
            st = str(s.get("label_state") or "unlabeled")
            label_counts[st] = label_counts.get(st, 0) + 1
            total_annotations += len(s.get("annotations") or [])

        commit_body = {
            "schema_version": 1,
            "parents": parents,
            "tree_hash": tree_hash,
            "ontology_hash": idx_ont["ontology_hash"],
            "ontology_version": idx_ont["ontology_version"],
            "message": msg,
            "author": author.strip() or "local",
            "timestamp": ts,
            "stats": {
                "sample_count": len(idx_samples),
                "total_annotations": total_annotations,
                "label_states": label_counts,
                "diff_summary": diff["summary"],
            },
            "metadata": dict(metadata or {}),
        }
        commit_id = canonical_json_hash(commit_body)
        commit_obj = {"commit_id": commit_id, **commit_body}
        self._atomic_write_json(self.commits_dir / f"{commit_id}.json", commit_obj)

        branch = self.current_branch()
        if branch:
            self._set_branch_commit(branch, commit_id)
        else:
            self._atomic_write_bytes(self.head_file, (commit_id + "\n").encode("utf-8"))

        self._append_audit(
            "commit",
            {"commit_id": commit_id, "branch": branch, "parents": parents, "message": msg, "author": author},
        )
        return commit_obj

    def log(self, *, ref: str = "HEAD", limit: int = 50) -> list[dict[str, Any]]:
        try:
            start_cid = self.resolve_ref(ref)
        except ValueError:
            return []
        visited: set[str] = set()
        queue: deque[str] = deque([start_cid])
        commits: list[dict[str, Any]] = []
        while queue and len(commits) < limit:
            cid = queue.popleft()
            if cid in visited:
                continue
            visited.add(cid)
            c = self._load_commit(cid)
            commits.append(c)
            for p in c.get("parents") or []:
                if p not in visited:
                    queue.append(str(p))
        commits.sort(key=lambda c: str(c.get("timestamp", "")), reverse=True)
        return commits[:limit]

    def create_tag(self, name: str, *, ref: str = "HEAD", message: str = "") -> dict[str, Any]:
        clean = _validate_ref_name(name, "tag")
        tp = self._tag_path(clean)
        if tp.exists():
            raise ValueError(f"Immutable tag {clean!r} already exists")
        cid = self.resolve_ref(ref)
        record = {
            "tag": clean,
            "commit_id": cid,
            "message": message.strip(),
            "created_at": _utcnow_iso(),
        }
        self._atomic_write_json(tp, record)
        self._append_audit("tag.create", record)
        return record

    def list_tags(self) -> list[dict[str, Any]]:
        tags: list[dict[str, Any]] = []
        for p in sorted(self.tags_dir.glob("*.json")):
            try:
                tags.append(self._read_json(p))
            except Exception:
                continue
        return tags

    # ------------------------------------------------------------------
    # Checkout, Revert & Audited Reset (F021)
    # ------------------------------------------------------------------
    def checkout(
        self,
        ref: str,
        *,
        output_dir: Path | None = None,
        mode: Literal["full", "metadata_only", "split"] = "full",
        split_filter: str | None = None,
        detach_head: bool = False,
    ) -> dict[str, Any]:
        """Materialize a commit/tag/branch to an output directory and/or switch HEAD."""
        cid = self.resolve_ref(ref)
        samples, ont = self.get_commit_tree(cid)

        selected: dict[str, dict[str, Any]] = {}
        for sid, entry in samples.items():
            if mode == "split" and split_filter:
                if (entry.get("split") or "").lower() != split_filter.strip().lower():
                    continue
            selected[sid] = entry

        if detach_head:
            self._atomic_write_bytes(self.head_file, (cid + "\n").encode("utf-8"))
            self._save_index({"schema_version": 1, "ontology": ont, "samples": samples})
            self._append_audit("checkout.detached", {"ref": ref, "commit_id": cid})

        files_materialized = 0
        missing_blobs = 0
        receipt_path: str | None = None
        if output_dir is not None:
            out = output_dir.resolve()
            out.mkdir(parents=True, exist_ok=True)
            media_dir = out / "media"
            if mode != "metadata_only":
                media_dir.mkdir(parents=True, exist_ok=True)

            jsonl_lines: list[str] = []
            for sid in sorted(selected.keys()):
                entry = selected[sid]
                jsonl_lines.append(json.dumps(entry, sort_keys=True, ensure_ascii=False))
                if mode != "metadata_only" and entry.get("blob_ref"):
                    br = entry["blob_ref"]
                    blob_p = self.blob_store._blob_path(str(br["algorithm"]), str(br["digest"]))
                    if blob_p.exists():
                        dest_p = (media_dir / sid).resolve()
                        dest_p.relative_to(media_dir.resolve())
                        dest_p.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(blob_p, dest_p)
                        files_materialized += 1
                    else:
                        missing_blobs += 1

            self._atomic_write_json(out / "ontology.json", ont)
            self._atomic_write_json(out / "annotations_coco.json", export_coco_annotations(selected, ont))
            self._atomic_write_bytes(
                out / "metadata.jsonl",
                ("\n".join(jsonl_lines) + ("\n" if jsonl_lines else "")).encode("utf-8"),
            )
            receipt = {
                "ref": ref,
                "commit_id": cid,
                "mode": mode,
                "split_filter": split_filter,
                "sample_count": len(selected),
                "files_materialized": files_materialized,
                "missing_blobs": missing_blobs,
                "checked_out_at": _utcnow_iso(),
            }
            self._atomic_write_json(out / "CHECKOUT_RECEIPT.json", receipt)
            receipt_path = str(out / "CHECKOUT_RECEIPT.json")
            self._append_audit("checkout.materialize", receipt)

        return {
            "ref": ref,
            "commit_id": cid,
            "mode": mode,
            "split_filter": split_filter,
            "detached": detach_head,
            "sample_count": len(selected),
            "files_materialized": files_materialized,
            "missing_blobs": missing_blobs,
            "output_dir": str(output_dir.resolve()) if output_dir is not None else None,
            "receipt_path": receipt_path,
        }

    def revert(self, target_ref: str, *, author: str = "local") -> dict[str, Any]:
        """Safely revert a target commit by creating a new inverse commit (never rewrites history)."""
        target_cid = self.resolve_ref(target_ref)
        target_commit = self._load_commit(target_cid)
        parents = target_commit.get("parents") or []
        parent_cid = str(parents[0]) if parents else None

        parent_samples, parent_ont = self.get_commit_tree(parent_cid)
        target_samples, target_ont = self.get_commit_tree(target_cid)

        head_cid = self.head_commit_id()
        cur_samples, cur_ont = self.get_commit_tree(head_cid)
        reverted_samples = dict(cur_samples)

        # Undo additions, deletions, and modifications introduced by target_cid
        all_keys = set(parent_samples.keys()) | set(target_samples.keys())
        for sid in all_keys:
            in_parent = sid in parent_samples
            in_target = sid in target_samples
            if not in_parent and in_target:
                reverted_samples.pop(sid, None)
            elif in_parent and not in_target:
                reverted_samples[sid] = parent_samples[sid]
            elif in_parent and in_target and parent_samples[sid].get("entry_hash") != target_samples[sid].get("entry_hash"):
                reverted_samples[sid] = parent_samples[sid]

        # Restore parent ontology if target changed it
        reverted_ont = parent_ont if target_ont["ontology_hash"] != parent_ont["ontology_hash"] else cur_ont
        self._save_index({"schema_version": 1, "ontology": reverted_ont, "samples": reverted_samples})

        new_commit = self.commit(
            message=f"Revert {target_cid[:10]}: {target_commit.get('message', '')}",
            author=author,
            allow_empty=True,
            metadata={"reverted_commit_id": target_cid},
        )
        self._append_audit("revert", {"reverted_commit_id": target_cid, "new_commit_id": new_commit["commit_id"]})
        return new_commit

    def reset(
        self,
        target_ref: str,
        *,
        mode: Literal["soft", "mixed", "hard"] = "hard",
        reason: str = "audited reset",
        author: str = "local",
    ) -> dict[str, Any]:
        """Audited reset of the current branch pointer (and staging index for mixed/hard)."""
        target_cid = self.resolve_ref(target_ref)
        prev_cid = self.head_commit_id()
        branch = self.current_branch()
        if branch:
            self._set_branch_commit(branch, target_cid)
        else:
            self._atomic_write_bytes(self.head_file, (target_cid + "\n").encode("utf-8"))

        if mode in {"mixed", "hard"}:
            samples, ont = self.get_commit_tree(target_cid)
            self._save_index({"schema_version": 1, "ontology": ont, "samples": samples})

        rec = {
            "branch": branch,
            "previous_commit_id": prev_cid,
            "target_commit_id": target_cid,
            "mode": mode,
            "reason": reason,
            "author": author,
        }
        self._append_audit("reset", rec)
        return rec

    # ------------------------------------------------------------------
    # Semantic Diff Engine (F060)
    # ------------------------------------------------------------------
    @staticmethod
    def _diff_metadata(old_meta: dict[str, Any], new_meta: dict[str, Any]) -> list[dict[str, Any]]:
        """Field-level metadata diff explicitly distinguishing missing keys vs explicit null values."""
        changes: list[dict[str, Any]] = []
        for key in sorted(set(old_meta.keys()) | set(new_meta.keys())):
            in_old = key in old_meta
            in_new = key in new_meta
            old_val = old_meta.get(key)
            new_val = new_meta.get(key)
            if in_old != in_new or old_val != new_val:
                changes.append(
                    {
                        "field": key,
                        "old_state": "missing" if not in_old else ("null" if old_val is None else "value"),
                        "old_value": old_val if in_old else None,
                        "new_state": "missing" if not in_new else ("null" if new_val is None else "value"),
                        "new_value": new_val if in_new else None,
                    }
                )
        return changes

    @staticmethod
    def _diff_annotations(
        old_anns: list[dict[str, Any]],
        new_anns: list[dict[str, Any]],
        *,
        iou_threshold: float = 0.50,
    ) -> dict[str, Any]:
        """Compare annotations by stable ann_id UUID first, falling back to greedy IoU box matching."""
        old_by_id = {str(a.get("ann_id")): a for a in old_anns}
        new_by_id = {str(a.get("ann_id")): a for a in new_anns}

        matched_old_ids: set[str] = set()
        matched_new_ids: set[str] = set()
        modified: list[dict[str, Any]] = []

        # Pass 1: exact stable UUID matches
        for aid in sorted(set(old_by_id.keys()) & set(new_by_id.keys())):
            matched_old_ids.add(aid)
            matched_new_ids.add(aid)
            if canonical_json_hash(old_by_id[aid]) != canonical_json_hash(new_by_id[aid]):
                box_a = annotation_bbox_xyxy(old_by_id[aid])
                box_b = annotation_bbox_xyxy(new_by_id[aid])
                iou = bbox_iou_xyxy(box_a, box_b) if (box_a and box_b) else None
                modified.append(
                    {
                        "match_type": "ann_id",
                        "old_ann_id": aid,
                        "new_ann_id": aid,
                        "iou": iou,
                        "old_class": old_by_id[aid].get("class_name"),
                        "new_class": new_by_id[aid].get("class_name"),
                    }
                )

        # Pass 2: IoU fallback for unmatched annotations without shared stable IDs
        unmatched_old = [a for aid, a in old_by_id.items() if aid not in matched_old_ids]
        unmatched_new = [a for aid, a in new_by_id.items() if aid not in matched_new_ids]
        candidates: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
        for oa in unmatched_old:
            ba = annotation_bbox_xyxy(oa)
            if not ba:
                continue
            for na in unmatched_new:
                bn = annotation_bbox_xyxy(na)
                if not bn:
                    continue
                iou = bbox_iou_xyxy(ba, bn)
                if iou >= iou_threshold:
                    candidates.append((iou, oa, na))
        candidates.sort(key=lambda t: t[0], reverse=True)

        used_old: set[str] = set()
        used_new: set[str] = set()
        for iou, oa, na in candidates:
            oid = str(oa["ann_id"])
            nid = str(na["ann_id"])
            if oid in used_old or nid in used_new:
                continue
            used_old.add(oid)
            used_new.add(nid)
            matched_old_ids.add(oid)
            matched_new_ids.add(nid)
            modified.append(
                {
                    "match_type": "iou_fallback",
                    "old_ann_id": oid,
                    "new_ann_id": nid,
                    "iou": iou,
                    "old_class": oa.get("class_name"),
                    "new_class": na.get("class_name"),
                }
            )

        added = [new_by_id[aid] for aid in sorted(new_by_id.keys()) if aid not in matched_new_ids]
        removed = [old_by_id[aid] for aid in sorted(old_by_id.keys()) if aid not in matched_old_ids]
        return {
            "added_count": len(added),
            "removed_count": len(removed),
            "modified_count": len(modified),
            "added": added,
            "removed": removed,
            "modified": modified,
        }

    def _compute_semantic_diff(
        self,
        from_samples: dict[str, dict[str, Any]],
        from_ont: dict[str, Any],
        to_samples: dict[str, dict[str, Any]],
        to_ont: dict[str, Any],
        *,
        iou_threshold: float = 0.50,
    ) -> dict[str, Any]:
        from_keys = set(from_samples.keys())
        to_keys = set(to_samples.keys())

        raw_added = sorted(to_keys - from_keys)
        raw_removed = sorted(from_keys - to_keys)

        # Detect renames: removed sample whose exact content digest reappeared under an added sample_id
        removed_by_digest: dict[str, list[str]] = {}
        for sid in raw_removed:
            br = from_samples[sid].get("blob_ref")
            if isinstance(br, dict) and br.get("digest"):
                dk = f"{br.get('algorithm')}:{br.get('digest')}"
                removed_by_digest.setdefault(dk, []).append(sid)

        renamed: list[dict[str, Any]] = []
        matched_added: set[str] = set()
        matched_removed: set[str] = set()
        for sid in raw_added:
            br = to_samples[sid].get("blob_ref")
            if isinstance(br, dict) and br.get("digest"):
                dk = f"{br.get('algorithm')}:{br.get('digest')}"
                candidates = removed_by_digest.get(dk) or []
                if candidates:
                    old_sid = candidates.pop(0)
                    renamed.append({"from_sample_id": old_sid, "to_sample_id": sid, "blob_key": dk})
                    matched_added.add(sid)
                    matched_removed.add(old_sid)

        added = [sid for sid in raw_added if sid not in matched_added]
        removed = [sid for sid in raw_removed if sid not in matched_removed]

        asset_replaced: list[dict[str, Any]] = []
        metadata_changed: list[dict[str, Any]] = []
        annotation_changed: list[dict[str, Any]] = []
        split_changed: list[dict[str, Any]] = []

        for sid in sorted(from_keys & to_keys):
            old_e = from_samples[sid]
            new_e = to_samples[sid]
            if old_e.get("entry_hash") == new_e.get("entry_hash"):
                continue

            if old_e.get("blob_ref") != new_e.get("blob_ref"):
                asset_replaced.append(
                    {"sample_id": sid, "old_blob": old_e.get("blob_ref"), "new_blob": new_e.get("blob_ref")}
                )

            md_diff = self._diff_metadata(old_e.get("metadata") or {}, new_e.get("metadata") or {})
            if md_diff:
                metadata_changed.append({"sample_id": sid, "fields": md_diff})

            old_state = old_e.get("label_state", "unlabeled")
            new_state = new_e.get("label_state", "unlabeled")
            ann_diff = self._diff_annotations(
                old_e.get("annotations") or [],
                new_e.get("annotations") or [],
                iou_threshold=iou_threshold,
            )
            if (
                old_state != new_state
                or ann_diff["added_count"] > 0
                or ann_diff["removed_count"] > 0
                or ann_diff["modified_count"] > 0
            ):
                annotation_changed.append(
                    {
                        "sample_id": sid,
                        "old_label_state": old_state,
                        "new_label_state": new_state,
                        **ann_diff,
                    }
                )

            if old_e.get("split") != new_e.get("split"):
                split_changed.append(
                    {"sample_id": sid, "old_split": old_e.get("split"), "new_split": new_e.get("split")}
                )

        # Ontology diff
        from_cls = {c["class_id"]: c for c in from_ont.get("classes") or []}
        to_cls = {c["class_id"]: c for c in to_ont.get("classes") or []}
        ont_changed = {
            "added": [to_cls[k] for k in sorted(set(to_cls) - set(from_cls))],
            "removed": [from_cls[k] for k in sorted(set(from_cls) - set(to_cls))],
            "modified": [
                {"class_id": k, "old": from_cls[k], "new": to_cls[k]}
                for k in sorted(set(from_cls) & set(to_cls))
                if from_cls[k] != to_cls[k]
            ],
        }
        has_ont_changes = bool(ont_changed["added"] or ont_changed["removed"] or ont_changed["modified"])

        summary = {
            "added": len(added),
            "removed": len(removed),
            "renamed": len(renamed),
            "asset_replaced": len(asset_replaced),
            "metadata_changed": len(metadata_changed),
            "annotation_changed": len(annotation_changed),
            "split_changed": len(split_changed),
            "ontology_changed": len(ont_changed["added"]) + len(ont_changed["removed"]) + len(ont_changed["modified"]),
        }
        has_changes = any(v > 0 for v in summary.values()) or has_ont_changes

        return {
            "has_changes": has_changes,
            "summary": summary,
            "added": added,
            "removed": removed,
            "renamed": renamed,
            "asset_replaced": asset_replaced,
            "metadata_changed": metadata_changed,
            "annotation_changed": annotation_changed,
            "split_changed": split_changed,
            "ontology_changed": ont_changed,
        }

    def diff(self, from_ref: str, to_ref: str = "INDEX", *, iou_threshold: float = 0.50) -> dict[str, Any]:
        """Compute semantic diff between any two refs (or between a ref and staging 'INDEX')."""
        from_cid = self.resolve_ref(from_ref)
        from_samples, from_ont = self.get_commit_tree(from_cid)

        if to_ref == "INDEX":
            idx = self._load_index()
            to_samples = dict(idx.get("samples") or {})
            to_ont = normalize_ontology(idx.get("ontology"))
            to_cid: str | None = "INDEX"
        else:
            to_cid = self.resolve_ref(to_ref)
            to_samples, to_ont = self.get_commit_tree(to_cid)

        res = self._compute_semantic_diff(from_samples, from_ont, to_samples, to_ont, iou_threshold=iou_threshold)
        return {"from_ref": from_ref, "from_commit": from_cid, "to_ref": to_ref, "to_commit": to_cid, **res}

    # ------------------------------------------------------------------
    # Branching, LCA Merge-Base & 3-Way Merge with Conflicts (F070)
    # ------------------------------------------------------------------
    def list_branches(self) -> list[dict[str, Any]]:
        cur = self.current_branch()
        branches: list[dict[str, Any]] = []
        seen: set[str] = set()
        for p in sorted(self.heads_dir.glob("*.ref")):
            bname = p.stem.replace("__", "/")
            seen.add(bname)
            branches.append(
                {
                    "name": bname,
                    "commit_id": p.read_text(encoding="utf-8").strip() or None,
                    "current": bname == cur,
                }
            )
        if cur and cur not in seen:
            branches.append({"name": cur, "commit_id": None, "current": True})
        return branches

    def create_branch(self, name: str, *, from_ref: str = "HEAD") -> dict[str, Any]:
        clean = _validate_ref_name(name, "branch")
        if self._branch_path(clean).exists():
            raise ValueError(f"Branch {clean!r} already exists")
        cid = self.resolve_ref(from_ref)
        self._set_branch_commit(clean, cid)
        self._append_audit("branch.create", {"branch": clean, "commit_id": cid})
        return {"name": clean, "commit_id": cid, "current": False}

    def switch_branch(self, name: str) -> dict[str, Any]:
        clean = _validate_ref_name(name, "branch")
        cid = self._get_branch_commit(clean)
        if cid is None and clean != self.current_branch():
            raise ValueError(f"Branch {clean!r} does not exist")
        if self.list_conflicts():
            raise ValueError("Cannot switch branches while unresolved merge conflicts exist")

        self._atomic_write_bytes(self.head_file, f"ref: refs/heads/{clean}\n".encode("utf-8"))
        samples, ont = self.get_commit_tree(cid)
        self._save_index({"schema_version": 1, "ontology": ont, "samples": samples})
        self._append_audit("branch.switch", {"branch": clean, "commit_id": cid})
        return {"branch": clean, "commit_id": cid, "sample_count": len(samples)}

    def delete_branch(self, name: str) -> dict[str, Any]:
        clean = _validate_ref_name(name, "branch")
        if clean == self.current_branch():
            raise ValueError("Cannot delete the currently active branch")
        if clean == "main":
            raise ValueError("Cannot delete default branch 'main'")
        p = self._branch_path(clean)
        if not p.exists():
            raise ValueError(f"Branch {clean!r} does not exist")
        p.unlink()
        self._append_audit("branch.delete", {"branch": clean})
        return {"deleted": clean}

    def find_merge_base(self, commit_a: str, commit_b: str) -> str | None:
        """Find lowest common ancestor (LCA) across the commit parent DAG."""
        anc_a: dict[str, int] = {}
        qa: deque[tuple[str, int]] = deque([(commit_a, 0)])
        while qa:
            cid, dist = qa.popleft()
            if cid in anc_a:
                continue
            anc_a[cid] = dist
            for p in self._load_commit(cid).get("parents") or []:
                qa.append((str(p), dist + 1))

        best_cid: str | None = None
        best_score = 10**9
        seen_b: set[str] = set()
        qb: deque[tuple[str, int]] = deque([(commit_b, 0)])
        while qb:
            cid, dist = qb.popleft()
            if cid in seen_b:
                continue
            seen_b.add(cid)
            if cid in anc_a:
                score = anc_a[cid] + dist
                if score < best_score:
                    best_score = score
                    best_cid = cid
            for p in self._load_commit(cid).get("parents") or []:
                qb.append((str(p), dist + 1))
        return best_cid

    @staticmethod
    def _three_way_merge_annotations(
        base_anns: list[dict[str, Any]],
        ours_anns: list[dict[str, Any]],
        theirs_anns: list[dict[str, Any]],
        *,
        iou_conflict_threshold: float = 0.50,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Auto-merge independent annotation edits; emit conflict records for overlapping/contradictory edits."""
        base_map = {a["ann_id"]: a for a in base_anns}
        ours_map = {a["ann_id"]: a for a in ours_anns}
        theirs_map = {a["ann_id"]: a for a in theirs_anns}

        merged: dict[str, dict[str, Any]] = {}
        conflicts: list[dict[str, Any]] = []

        all_ids = sorted(set(base_map) | set(ours_map) | set(theirs_map))
        newly_added_ours: list[dict[str, Any]] = []
        newly_added_theirs: list[dict[str, Any]] = []

        for aid in all_ids:
            b = base_map.get(aid)
            o = ours_map.get(aid)
            t = theirs_map.get(aid)

            if o == t:
                if o is not None:
                    merged[aid] = o
                continue
            if o == b:
                if t is not None:
                    merged[aid] = t
                    if b is None:
                        newly_added_theirs.append(t)
                continue
            if t == b:
                if o is not None:
                    merged[aid] = o
                    if b is None:
                        newly_added_ours.append(o)
                continue

            # Both sides changed the same stable ann_id differently (or edit vs delete)
            conflicts.append(
                {
                    "reason": "annotation_id_conflict",
                    "ann_id": aid,
                    "base": b,
                    "ours": o,
                    "theirs": t,
                }
            )
            if o is not None:
                merged[aid] = o

        # Check overlapping newly-added boxes across ours vs theirs
        for oa in newly_added_ours:
            ba = annotation_bbox_xyxy(oa)
            if not ba:
                continue
            for ta in newly_added_theirs:
                bt = annotation_bbox_xyxy(ta)
                if not bt:
                    continue
                iou = bbox_iou_xyxy(ba, bt)
                if iou >= iou_conflict_threshold:
                    conflicts.append(
                        {
                            "reason": "overlapping_box_conflict",
                            "iou": iou,
                            "ours": oa,
                            "theirs": ta,
                        }
                    )

        return sorted(merged.values(), key=lambda a: a["ann_id"]), conflicts

    @staticmethod
    def _three_way_merge_entry(
        base_e: dict[str, Any] | None,
        ours_e: dict[str, Any] | None,
        theirs_e: dict[str, Any] | None,
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        """3-way field-level & annotation-level merge for a single sample."""
        if ours_e == theirs_e:
            return ours_e, []
        if ours_e == base_e:
            return theirs_e, []
        if theirs_e == base_e:
            return ours_e, []

        # Delete vs Modify conflict
        if ours_e is None or theirs_e is None:
            return (
                ours_e or theirs_e,
                [
                    {
                        "reason": "delete_modify_conflict",
                        "ours_deleted": ours_e is None,
                        "theirs_deleted": theirs_e is None,
                    }
                ],
            )

        conflicts: list[dict[str, Any]] = []
        base_blob = base_e.get("blob_ref") if base_e else None
        ours_blob = ours_e.get("blob_ref")
        theirs_blob = theirs_e.get("blob_ref")
        if ours_blob == theirs_blob:
            merged_blob = ours_blob
        elif ours_blob == base_blob:
            merged_blob = theirs_blob
        elif theirs_blob == base_blob:
            merged_blob = ours_blob
        else:
            merged_blob = ours_blob
            conflicts.append({"reason": "asset_blob_conflict", "ours": ours_blob, "theirs": theirs_blob})

        # Split merge
        base_split = base_e.get("split") if base_e else None
        ours_split = ours_e.get("split")
        theirs_split = theirs_e.get("split")
        if ours_split == theirs_split:
            merged_split = ours_split
        elif ours_split == base_split:
            merged_split = theirs_split
        elif theirs_split == base_split:
            merged_split = ours_split
        else:
            merged_split = ours_split
            conflicts.append({"reason": "split_conflict", "ours": ours_split, "theirs": theirs_split})

        # Metadata key-level 3-way merge
        base_m = dict((base_e.get("metadata") if base_e else None) or {})
        ours_m = dict(ours_e.get("metadata") or {})
        theirs_m = dict(theirs_e.get("metadata") or {})
        merged_m: dict[str, Any] = {}
        for k in sorted(set(base_m) | set(ours_m) | set(theirs_m)):
            b_has, o_has, t_has = k in base_m, k in ours_m, k in theirs_m
            bv, ov, tv = base_m.get(k), ours_m.get(k), theirs_m.get(k)
            if o_has == t_has and ov == tv:
                if o_has:
                    merged_m[k] = ov
            elif o_has == b_has and ov == bv:
                if t_has:
                    merged_m[k] = tv
            elif t_has == b_has and tv == bv:
                if o_has:
                    merged_m[k] = ov
            else:
                conflicts.append(
                    {"reason": "metadata_field_conflict", "field": k, "base": bv, "ours": ov, "theirs": tv}
                )
                if o_has:
                    merged_m[k] = ov

        # Annotation 3-way merge
        merged_anns, ann_conflicts = VisionVCSRepo._three_way_merge_annotations(
            (base_e.get("annotations") if base_e else None) or [],
            ours_e.get("annotations") or [],
            theirs_e.get("annotations") or [],
        )
        conflicts.extend(ann_conflicts)

        # Label state resolution
        base_ls = base_e.get("label_state") if base_e else "unlabeled"
        ours_ls = ours_e.get("label_state", "unlabeled")
        theirs_ls = theirs_e.get("label_state", "unlabeled")
        if merged_anns:
            merged_ls = "annotated"
        elif ours_ls == theirs_ls:
            merged_ls = ours_ls
        elif ours_ls == base_ls:
            merged_ls = theirs_ls
        elif theirs_ls == base_ls:
            merged_ls = ours_ls
        else:
            merged_ls = ours_ls
            conflicts.append({"reason": "label_state_conflict", "ours": ours_ls, "theirs": theirs_ls})

        merged_entry = {
            "sample_id": ours_e["sample_id"],
            "root_alias": ours_e.get("root_alias", "output"),
            "relative_path": ours_e.get("relative_path", ours_e["sample_id"]),
            "media_type": ours_e.get("media_type", "image"),
            "blob_ref": merged_blob,
            "metadata": merged_m,
            "label_state": merged_ls,
            "annotations": merged_anns,
            "split": merged_split,
        }
        merged_entry["entry_hash"] = canonical_json_hash(merged_entry)
        return merged_entry, conflicts

    def merge(self, source_ref: str, *, author: str = "local", message: str | None = None) -> dict[str, Any]:
        """Merge source_ref into the current branch using fast-forward or 3-way merge (F070)."""
        target_branch = self.current_branch()
        if not target_branch:
            raise ValueError("Cannot merge while HEAD is detached. Switch to a branch first.")
        if self.list_conflicts():
            raise ValueError("Existing unresolved merge conflicts must be resolved before starting a new merge.")

        ours_cid = self.head_commit_id()
        theirs_cid = self.resolve_ref(source_ref)
        if ours_cid is None:
            self._set_branch_commit(target_branch, theirs_cid)
            samples, ont = self.get_commit_tree(theirs_cid)
            self._save_index({"schema_version": 1, "ontology": ont, "samples": samples})
            return {"status": "fast_forward", "branch": target_branch, "commit_id": theirs_cid}

        if ours_cid == theirs_cid:
            return {"status": "up_to_date", "branch": target_branch, "commit_id": ours_cid}

        base_cid = self.find_merge_base(ours_cid, theirs_cid)
        if base_cid == theirs_cid:
            return {"status": "up_to_date", "branch": target_branch, "commit_id": ours_cid}

        # Fast-forward when current branch is a direct ancestor of source
        if base_cid == ours_cid:
            self._set_branch_commit(target_branch, theirs_cid)
            samples, ont = self.get_commit_tree(theirs_cid)
            self._save_index({"schema_version": 1, "ontology": ont, "samples": samples})
            self._append_audit("merge.fast_forward", {"branch": target_branch, "from": ours_cid, "to": theirs_cid})
            return {"status": "fast_forward", "branch": target_branch, "commit_id": theirs_cid}

        # True 3-way merge
        base_samples, base_ont = self.get_commit_tree(base_cid)
        ours_samples, ours_ont = self.get_commit_tree(ours_cid)
        theirs_samples, theirs_ont = self.get_commit_tree(theirs_cid)

        # Merge ontologies by class_id
        merged_ont = normalize_ontology(ours_ont)
        base_cls = {c["class_id"]: c for c in base_ont["classes"]}
        ours_cls = {c["class_id"]: c for c in ours_ont["classes"]}
        theirs_cls = {c["class_id"]: c for c in theirs_ont["classes"]}
        ont_conflicts: list[dict[str, Any]] = []
        merged_cls_map = dict(ours_cls)
        for cid_k, tc in theirs_cls.items():
            if cid_k not in merged_cls_map:
                merged_cls_map[cid_k] = tc
            elif merged_cls_map[cid_k] != tc:
                if merged_cls_map[cid_k] == base_cls.get(cid_k):
                    merged_cls_map[cid_k] = tc
                elif tc != base_cls.get(cid_k):
                    ont_conflicts.append({"class_id": cid_k, "ours": merged_cls_map[cid_k], "theirs": tc})
        merged_ont["classes"] = sorted(merged_cls_map.values(), key=lambda c: (c["class_id"], c["name"]))
        merged_ont["ontology_version"] = max(ours_ont["ontology_version"], theirs_ont["ontology_version"]) + 1
        merged_ont["ontology_hash"] = canonical_json_hash(merged_ont["classes"])

        merged_samples: dict[str, dict[str, Any]] = {}
        conflict_items: list[dict[str, Any]] = []
        auto_merged_count = 0

        for sid in sorted(set(base_samples) | set(ours_samples) | set(theirs_samples)):
            be = base_samples.get(sid)
            oe = ours_samples.get(sid)
            te = theirs_samples.get(sid)
            me, c_reasons = self._three_way_merge_entry(be, oe, te)
            if me is not None:
                merged_samples[sid] = me
            if c_reasons:
                conflict_items.append(
                    {
                        "sample_id": sid,
                        "resolved": False,
                        "resolution": None,
                        "reasons": c_reasons,
                        "base": be,
                        "ours": oe,
                        "theirs": te,
                    }
                )
            elif oe != te:
                auto_merged_count += 1

        # Stage merged result into index
        self._save_index({"schema_version": 1, "ontology": merged_ont, "samples": merged_samples})

        if conflict_items or ont_conflicts:
            merge_id = f"merge_{uuid.uuid4().hex[:10]}"
            conflict_record = {
                "merge_id": merge_id,
                "status": "conflicts_pending",
                "target_branch": target_branch,
                "source_ref": source_ref,
                "base_commit_id": base_cid,
                "ours_commit_id": ours_cid,
                "theirs_commit_id": theirs_cid,
                "author": author,
                "message": message or f"Merge {source_ref} into {target_branch}",
                "auto_merged_count": auto_merged_count,
                "ontology_conflicts": ont_conflicts,
                "conflicts": conflict_items,
                "created_at": _utcnow_iso(),
            }
            self._atomic_write_json(self.conflicts_dir / f"{merge_id}.json", conflict_record)
            self._append_audit(
                "merge.conflict",
                {"merge_id": merge_id, "target_branch": target_branch, "source_ref": source_ref, "conflict_count": len(conflict_items)},
            )
            return {
                "status": "conflicts",
                "merge_id": merge_id,
                "branch": target_branch,
                "base_commit_id": base_cid,
                "ours_commit_id": ours_cid,
                "theirs_commit_id": theirs_cid,
                "auto_merged_count": auto_merged_count,
                "conflict_count": len(conflict_items),
                "conflicts": conflict_items,
                "ontology_conflicts": ont_conflicts,
            }

        merge_commit = self.commit(
            message=message or f"Merge {source_ref} into {target_branch}",
            author=author,
            allow_empty=True,
            extra_parents=[theirs_cid],
            metadata={"merge_base": base_cid, "source_ref": source_ref, "auto_merged_count": auto_merged_count},
        )
        return {
            "status": "merged",
            "branch": target_branch,
            "commit_id": merge_commit["commit_id"],
            "base_commit_id": base_cid,
            "auto_merged_count": auto_merged_count,
            "commit": merge_commit,
        }

    def resolve_conflict(
        self,
        merge_id: str,
        *,
        sample_id: str,
        resolution: Literal["ours", "theirs", "delete", "custom"],
        custom_entry: dict[str, Any] | None = None,
        auto_complete: bool = True,
    ) -> dict[str, Any]:
        """Resolve a single persisted merge conflict and optionally finalize the 2-parent merge commit."""
        cp = self.conflicts_dir / f"{merge_id}.json"
        if not cp.exists():
            raise ValueError(f"Unknown merge_id: {merge_id!r}")
        rec = self._read_json(cp)
        if rec.get("status") == "completed":
            raise ValueError(f"Merge {merge_id!r} is already completed")

        idx = self._load_index()
        samples = dict(idx.get("samples") or {})
        ont = normalize_ontology(idx.get("ontology"))

        found = False
        for c in rec["conflicts"]:
            if c["sample_id"] == sample_id:
                found = True
                if resolution == "ours":
                    chosen = c.get("ours")
                elif resolution == "theirs":
                    chosen = c.get("theirs")
                elif resolution == "delete":
                    chosen = None
                elif resolution == "custom":
                    if not isinstance(custom_entry, dict):
                        raise ValueError("custom_entry dict is required when resolution='custom'")
                    chosen, ont = self._build_sample_entry(
                        sample_id=sample_id,
                        root_alias=str(custom_entry.get("root_alias") or "output"),
                        relative_path=str(custom_entry.get("relative_path") or sample_id),
                        blob_ref=custom_entry.get("blob_ref") or (c.get("ours") or {}).get("blob_ref"),
                        metadata=custom_entry.get("metadata") or {},
                        annotations=custom_entry.get("annotations") or [],
                        label_state=custom_entry.get("label_state"),
                        split=custom_entry.get("split"),
                        ontology=ont,
                    )
                else:
                    raise ValueError(f"Unsupported resolution: {resolution!r}")

                if chosen is None:
                    samples.pop(sample_id, None)
                else:
                    samples[sample_id] = chosen
                c["resolved"] = True
                c["resolution"] = resolution
                break

        if not found:
            raise ValueError(f"Sample {sample_id!r} not found in conflict set {merge_id!r}")

        idx["ontology"] = ont
        idx["samples"] = samples
        self._save_index(idx)

        remaining = [c for c in rec["conflicts"] if not c.get("resolved")]
        merge_commit: dict[str, Any] | None = None
        if not remaining and auto_complete:
            rec["status"] = "completed"
            rec["completed_at"] = _utcnow_iso()
            self._atomic_write_json(cp, rec)
            merge_commit = self.commit(
                message=str(rec.get("message") or f"Merge {rec.get('source_ref')} into {rec.get('target_branch')}"),
                author=str(rec.get("author") or "local"),
                allow_empty=True,
                extra_parents=[str(rec["theirs_commit_id"])],
                metadata={"merge_id": merge_id, "merge_base": rec.get("base_commit_id")},
            )
            self._append_audit("merge.completed", {"merge_id": merge_id, "commit_id": merge_commit["commit_id"]})
        else:
            self._atomic_write_json(cp, rec)

        return {
            "merge_id": merge_id,
            "sample_id": sample_id,
            "resolution": resolution,
            "remaining_conflicts": len(remaining),
            "completed": merge_commit is not None,
            "commit": merge_commit,
        }
