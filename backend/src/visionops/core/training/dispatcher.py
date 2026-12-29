"""Closed-Loop External Training Webhook & Job Dispatcher (Strict Inference-Only Preserved · Apache-2.0).

OcuCycle never trains neural networks inside the API/worker process; instead, it:
1. Pins an immutable VisionVCS tag / commit SHA for exact dataset reproducibility.
2. Generates ready-to-run provider launch specs for 8 external compute targets:
   - `local_cli`, `docker`, `slurm`, `modal`, `runpod`, `skypilot`, `k8s`, `github_actions` (+ custom `webhook`)
3. Optionally sends an SSRF-validated JSON webhook payload to trigger the external training runner.
4. Closes the active-learning loop via `ingest_predictions(...)`: registers the trained model's
   predictions as a new versioned `v3_model_eval_runs` entry and immediately diffs it against the
   prior baseline run (`fixed_fn`, `regressed_fn`, `ΔF1`) so regressions open directly in Dataset Catalog.
"""

from __future__ import annotations

import ipaddress
import json
import shlex
import socket
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from sqlalchemy import select
from sqlalchemy.orm import Session

from visionops.config import Settings
from visionops.core.analytics.duckdb_engine import CatalogAnalyticsEngine
from visionops.storage.catalog import DEFAULT_PROJECT_ID, MediaCatalog, V3Base, configure_sqlite_pragmas
from visionops.storage.collab_models import TrainingDispatchRow
from visionops.storage.sharding import ContentAddressedBlobStore
from visionops.storage.vcs import VisionVCSRepo

SUPPORTED_TRAINING_PROVIDERS = (
    "local_cli",
    "docker",
    "slurm",
    "modal",
    "runpod",
    "skypilot",
    "k8s",
    "github_actions",
    "webhook",
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _validate_webhook_url(url: str) -> str:
    """Validate outbound webhook URL against SSRF to cloud metadata / link-local ranges."""
    clean = url.strip()
    parsed = urlparse(clean)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Webhook URL must use http:// or https://")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("Webhook URL requires a valid hostname")
    if host in {"169.254.169.254", "metadata.google.internal", "100.100.100.200"}:
        raise ValueError("Webhook URL targets a blocked cloud metadata endpoint")
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_link_local or ip.is_multicast:
            raise ValueError("Webhook URL targets a blocked link-local or multicast IP")
    except ValueError as exc:
        if "blocked" in str(exc):
            raise
        # Hostname — resolve if possible, never block valid external domains when offline
        try:
            resolved = socket.gethostbyname(host)
            rip = ipaddress.ip_address(resolved)
            if rip.is_link_local:
                raise ValueError("Webhook hostname resolves to a blocked link-local IP")
        except OSError:
            pass
    return clean


def generate_provider_launch_spec(
    *,
    dispatch_id: str,
    name: str,
    provider: str,
    project_id: str,
    vcs_ref: str,
    vcs_commit_id: str | None,
    model_arch: str,
    hyperparams: dict[str, Any],
    callback_url: str,
) -> str:
    """Generate a reproducible provider-specific external training manifest / launch script."""
    epochs = int(hyperparams.get("epochs", 50))
    batch_size = int(hyperparams.get("batch_size", 16))
    lr = float(hyperparams.get("lr", 1e-4))
    imgsz = int(hyperparams.get("imgsz", 640))
    gpu = str(hyperparams.get("gpu", "A100:1"))
    safe_name = "".join(c if (c.isalnum() or c in "-_") else "-" for c in name.lower())[:48] or dispatch_id
    commit_tag = vcs_commit_id or vcs_ref

    if provider == "slurm":
        return (
            "#!/bin/bash\n"
            f"#SBATCH --job-name=ocu-{safe_name}\n"
            f"#SBATCH --gres=gpu:{gpu.split(':')[-1]}\n"
            "#SBATCH --cpus-per-task=8\n"
            "#SBATCH --mem=32G\n"
            "#SBATCH --time=08:00:00\n\n"
            f"vision vcs checkout {shlex.quote(commit_tag)} --out ./dataset_run\n"
            f"python train.py --arch {shlex.quote(model_arch)} --data ./dataset_run "
            f"--epochs {epochs} --batch-size {batch_size} --lr {lr} --imgsz {imgsz} "
            f"--export-preds ./preds.json\n"
            f"curl -X POST {shlex.quote(callback_url)} -H 'Content-Type: application/json' -d @./preds.json\n"
        )

    if provider == "docker":
        return (
            f"docker run --rm --gpus all -v $(pwd)/data:/workspace/data \\\n"
            f"  -e OCUCYCLE_DISPATCH_ID={dispatch_id} -e OCUCYCLE_VCS_COMMIT={commit_tag} \\\n"
            f"  ghcr.io/nikhilgiji/ocucycle-trainer:latest \\\n"
            f"  python train.py --arch {model_arch} --epochs {epochs} --batch-size {batch_size} --lr {lr} --imgsz {imgsz} "
            f"--callback-url {callback_url}"
        )

    if provider == "k8s":
        return (
            "apiVersion: batch/v1\n"
            "kind: Job\n"
            "metadata:\n"
            f"  name: ocucycle-train-{safe_name[:32]}\n"
            "spec:\n"
            "  backoffLimit: 1\n"
            "  template:\n"
            "    spec:\n"
            "      restartPolicy: Never\n"
            "      containers:\n"
            "        - name: trainer\n"
            "          image: ghcr.io/nikhilgiji/ocucycle-trainer:latest\n"
            "          resources:\n"
            "            limits:\n"
            "              nvidia.com/gpu: \"1\"\n"
            "          env:\n"
            f"            - name: OCUCYCLE_VCS_REF\n              value: \"{commit_tag}\"\n"
            f"            - name: OCUCYCLE_CALLBACK_URL\n              value: \"{callback_url}\"\n"
            f"          args: [\"--arch\", \"{model_arch}\", \"--epochs\", \"{epochs}\", \"--batch-size\", \"{batch_size}\", \"--lr\", \"{lr}\"]\n"
        )

    if provider == "skypilot":
        return (
            f"name: ocucycle-{safe_name}\n"
            "resources:\n"
            f"  accelerators: {gpu}\n"
            "run: |\n"
            f"  vision vcs checkout {commit_tag} --out ~/dataset\n"
            f"  python train.py --arch {model_arch} --data ~/dataset --epochs {epochs} --batch-size {batch_size} --lr {lr} --imgsz {imgsz}\n"
            f"  curl -X POST {callback_url} -H 'Content-Type: application/json' -d @preds.json\n"
        )

    if provider == "modal":
        return (
            f"modal run ocucycle_modal_train.py::train_from_vcs \\\n"
            f"  --project-id {shlex.quote(project_id)} --vcs-ref {shlex.quote(commit_tag)} \\\n"
            f"  --arch {shlex.quote(model_arch)} --epochs {epochs} --batch-size {batch_size} --lr {lr} \\\n"
            f"  --callback-url {shlex.quote(callback_url)}"
        )

    if provider == "runpod":
        return json.dumps(
            {
                "provider": "runpod",
                "gpuTypeId": gpu,
                "env": {
                    "OCUCYCLE_DISPATCH_ID": dispatch_id,
                    "OCUCYCLE_PROJECT_ID": project_id,
                    "OCUCYCLE_VCS_COMMIT": commit_tag,
                    "MODEL_ARCH": model_arch,
                    "EPOCHS": epochs,
                    "BATCH_SIZE": batch_size,
                    "LR": lr,
                    "CALLBACK_URL": callback_url,
                },
            },
            indent=2,
        )

    if provider == "github_actions":
        return json.dumps(
            {
                "event_type": "ocucycle_train",
                "client_payload": {
                    "dispatch_id": dispatch_id,
                    "project_id": project_id,
                    "vcs_ref": commit_tag,
                    "model_arch": model_arch,
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "lr": lr,
                    "callback_url": callback_url,
                },
            },
            indent=2,
        )

    # local_cli or webhook
    return (
        f"vision vcs checkout {shlex.quote(commit_tag)} --out ./train_checkout_{dispatch_id[:8]} && "
        f"python train.py --arch {shlex.quote(model_arch)} --data ./train_checkout_{dispatch_id[:8]} "
        f"--epochs {epochs} --batch-size {batch_size} --lr {lr} --imgsz {imgsz} "
        f"--callback-url {shlex.quote(callback_url)}"
    )


class ExternalTrainingDispatcher:
    """Manages closed-loop external training dispatches and auto-evaluation prediction ingestion."""

    def __init__(
        self,
        settings: Settings,
        catalog: MediaCatalog,
        analytics: CatalogAnalyticsEngine,
    ) -> None:
        self.settings = settings
        self.catalog = catalog
        self.analytics = analytics
        self.engine = catalog.engine
        configure_sqlite_pragmas(self.engine)
        V3Base.metadata.create_all(self.engine)

    def get_dispatch_project_id(self, dispatch_id: str) -> str | None:
        with Session(self.engine) as session:
            row = session.get(TrainingDispatchRow, dispatch_id)
            return row.project_id if row is not None else None

    def _resolve_vcs_commit(self, project_id: str, vcs_ref: str) -> str | None:
        base = (
            self.settings.state_dir.resolve()
            if project_id == DEFAULT_PROJECT_ID
            else Path(str((self.catalog.get_project(project_id) or {}).get("artifacts_root_path") or self.settings.state_dir)).resolve()
        )
        vcs = VisionVCSRepo(base / "visionvcs", blob_store=ContentAddressedBlobStore(base / "blob_store"))
        try:
            return vcs.resolve_ref(vcs_ref)
        except Exception:
            return vcs.head_commit_id()

    def create_dispatch(
        self,
        *,
        project_id: str = DEFAULT_PROJECT_ID,
        name: str,
        provider: str = "local_cli",
        vcs_ref: str = "HEAD",
        model_arch: str = "rtdetr_l",
        hyperparams: dict[str, Any] | None = None,
        webhook_url: str | None = None,
        baseline_run_id: str | None = None,
        trigger_webhook: bool = False,
        actor: str = "local",
    ) -> dict[str, Any]:
        if provider not in SUPPORTED_TRAINING_PROVIDERS:
            raise ValueError(f"Unsupported training provider: {provider!r}. Allowed: {SUPPORTED_TRAINING_PROVIDERS}")

        dispatch_id = f"trn_{uuid.uuid4().hex[:14]}"
        vcs_commit_id = self._resolve_vcs_commit(project_id, vcs_ref)
        hp = dict(hyperparams or {"epochs": 50, "batch_size": 16, "lr": 1e-4, "imgsz": 640})
        callback_url = f"http://127.0.0.1:{self.settings.port}/api/v1/v3/training/dispatches/{dispatch_id}/ingest-predictions"

        safe_webhook: str | None = None
        if webhook_url and webhook_url.strip():
            safe_webhook = _validate_webhook_url(webhook_url)

        spec = generate_provider_launch_spec(
            dispatch_id=dispatch_id,
            name=name,
            provider=provider,
            project_id=project_id,
            vcs_ref=vcs_ref,
            vcs_commit_id=vcs_commit_id,
            model_arch=model_arch,
            hyperparams=hp,
            callback_url=callback_url,
        )

        status = "queued"
        external_job_id: str | None = None
        webhook_delivery: dict[str, Any] | None = None

        if trigger_webhook and safe_webhook:
            payload = json.dumps(
                {
                    "dispatch_id": dispatch_id,
                    "project_id": project_id,
                    "name": name,
                    "provider": provider,
                    "vcs_ref": vcs_ref,
                    "vcs_commit_id": vcs_commit_id,
                    "model_arch": model_arch,
                    "hyperparams": hp,
                    "callback_url": callback_url,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                safe_webhook,
                data=payload,
                headers={"Content-Type": "application/json", "User-Agent": "OcuCycle-Dispatcher/4.1"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=8) as resp:
                    resp_body = resp.read(4096).decode("utf-8", errors="replace")
                    status = "dispatched"
                    try:
                        parsed_resp = json.loads(resp_body)
                        external_job_id = str(parsed_resp.get("job_id") or parsed_resp.get("id") or "") or None
                    except Exception:
                        pass
                    webhook_delivery = {"ok": True, "http_status": resp.status}
            except Exception as exc:
                status = "failed"
                webhook_delivery = {"ok": False, "error": str(exc)}
        else:
            status = "dispatched" if provider != "webhook" else "queued"

        now = _utcnow()
        row = TrainingDispatchRow(
            id=dispatch_id,
            project_id=project_id,
            name=name.strip() or dispatch_id,
            provider=provider,
            vcs_ref=vcs_ref,
            vcs_commit_id=vcs_commit_id,
            model_arch=model_arch,
            hyperparams_json=json.dumps(hp),
            generated_spec=spec,
            webhook_url=safe_webhook,
            status=status,
            external_job_id=external_job_id,
            baseline_run_id=baseline_run_id,
            created_by=actor,
            created_at=now,
            updated_at=now,
        )
        with Session(self.engine) as session:
            session.add(row)
            session.commit()
            session.refresh(row)
            res = row.to_dict()
        if webhook_delivery is not None:
            res["webhook_delivery"] = webhook_delivery
        res["callback_url"] = callback_url
        return res

    def list_dispatches(self, *, project_id: str = DEFAULT_PROJECT_ID, limit: int = 100) -> list[dict[str, Any]]:
        with Session(self.engine) as session:
            rows = session.scalars(
                select(TrainingDispatchRow)
                .where(TrainingDispatchRow.project_id == project_id)
                .order_by(TrainingDispatchRow.created_at.desc())
                .limit(max(1, min(limit, 500)))
            ).all()
            return [r.to_dict() for r in rows]

    def ingest_predictions(
        self,
        dispatch_id: str,
        *,
        gt_by_sample: dict[str, list[dict[str, Any]]],
        preds_by_sample: dict[str, list[dict[str, Any]]],
        slices_by_sample: dict[str, list[str]] | None = None,
        iou_threshold: float = 0.50,
        baseline_run_id: str | None = None,
    ) -> dict[str, Any]:
        """Close the active-learning loop: register predictions as a new eval run & auto-diff vs baseline."""
        with Session(self.engine) as session:
            row = session.get(TrainingDispatchRow, dispatch_id)
            if row is None:
                raise KeyError(f"Training dispatch not found: {dispatch_id!r}")
            project_id = row.project_id
            run_name = f"{row.name} ({row.model_arch})"
            model_arch = row.model_arch
            vcs_commit = row.vcs_commit_id
            eff_baseline = baseline_run_id or row.baseline_run_id

        eval_run = self.analytics.register_eval_run(
            project_id=project_id,
            run_name=run_name,
            model_name=model_arch,
            gt_by_sample=gt_by_sample,
            preds_by_sample=preds_by_sample,
            slices_by_sample=slices_by_sample,
            iou_threshold=iou_threshold,
            source_commit_id=vcs_commit,
        )

        # Auto-pick prior baseline run if none explicitly supplied
        if not eff_baseline:
            existing_runs = self.analytics.list_eval_runs(project_id=project_id)
            others = [r for r in existing_runs if r["id"] != eval_run["id"]]
            if others:
                eff_baseline = str(others[0]["id"])

        diff_report: dict[str, Any] | None = None
        if eff_baseline:
            try:
                diff_report = self.analytics.diff_eval_runs(
                    project_id=project_id,
                    run_a_id=eff_baseline,
                    run_b_id=eval_run["id"],
                )
            except Exception:
                diff_report = None

        with Session(self.engine) as session:
            row = session.get(TrainingDispatchRow, dispatch_id)
            assert row is not None
            row.status = "completed"
            row.eval_run_id = eval_run["id"]
            row.baseline_run_id = eff_baseline
            row.diff_summary_json = json.dumps(diff_report) if diff_report else None
            row.updated_at = _utcnow()
            session.commit()
            session.refresh(row)
            dispatch_dict = row.to_dict()

        return {
            "dispatch": dispatch_dict,
            "eval_run": eval_run,
            "baseline_diff": diff_report,
        }
