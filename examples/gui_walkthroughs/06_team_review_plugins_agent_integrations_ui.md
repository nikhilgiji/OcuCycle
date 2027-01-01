# GUI Walkthrough 06 — Team Review Queues, External Training, Plugins, Agent/MCP & Integrations

> **Covers Sidebar Sections:** `Review, Train & Plugins` · `Agent & MCP` · `Integrations Hub` · `Jobs & Gallery`
>
> **Real-World Scenario:** Running a 5-engineer vision team with Maker-Checker label review consensus (Cohen's κ), dispatching external training jobs on Modal/Slurm/GitHub Actions from a frozen VisionVCS tag, extending Studio with a Python `@ocucycle_operator` plugin, and safely orchestrating workflows via MCP AI Copilot.
>
> **Matching Code Examples:** [`examples/07_team_review_multicam_training_plugins.py`](../07_team_review_multicam_training_plugins.py) · [`examples/09_integrations_hub_all_connectors.py`](../09_integrations_hub_all_connectors.py) · [`examples/10_agent_mcp_byom_and_sdk_parity.py`](../10_agent_mcp_byom_and_sdk_parity.py)

---

## 1. Team Review Queues, Multi-Cam Scrubber, External Training & Plugins (**Sidebar → `Review, Train & Plugins`**)

### A. Multi-Camera Synchronized Video Scrubber
1. Open the **Multi-Cam Scrubber** tab inside **`Review, Train & Plugins`**.
2. Select a multi-camera episode (2×2 or 3×2 grid, e.g. `cam_front`, `cam_left`, `cam_right`, `cam_rear`).
3. Scrub the unified timeline — inspect live **`±ms` inter-camera skew telemetry** and click **`Extract Synced Hard Frame`** to capture all camera views at the exact synchronized timestamp in 1 click.

### B. Maker-Checker Review Queues & Cohen's κ Consensus
1. Open the **Review Queue** tab → filter samples by state: `unlabeled` → `auto_labeled` → `needs_review` → `approved` / `changes_requested`.
2. Assign batches to reviewers (requires Team mode / RBAC for multi-user attribution).
3. Click any sample to add **threaded sample/box comments**, toggle **`Approve`** or **`Request Changes`**, or click **`Undo / Redo`** to step through edit history.
4. Check the **Consensus Panel** to track multi-reviewer **Cohen's κ** agreement before merging into `main`.

### C. Closed-Loop External Training Dispatch (Inference-Only Preserved)
1. Open the **External Training** tab → click **`+ New Training Dispatch`**.
2. Select a **frozen VisionVCS tag** (e.g. `v2.1-gold`) and target runner: **`local_cli`**, **`docker`**, **`slurm`**, **`modal`**, **`runpod`**, **`skypilot`**, **`k8s`**, **`github_actions`**, or **`webhook`**.
3. Click **`Dispatch`** (generates the exact reproducible launch spec / fires your SSRF-validated webhook).
4. Once external training finishes, click **`Ingest Resulting Predictions`** to automatically run Model B vs. Model A evaluation!

### D. Sandboxed Python Plugins (`@ocucycle_operator`)
1. Drop a `.py` file decorated with `@ocucycle_operator` (with a Pydantic input schema) into `./plugins/`.
2. Open the **Plugins** tab → click **`Reload Plugins`**.
3. OcuCycle auto-generates a **native UI form** from your Pydantic schema — fill the parameters and click **`Run Operator`** (executes in an isolated, secret-stripped subprocess with strict timeout as a durable job).

---

## 2. Agent & MCP Copilot (**Sidebar → `Agent & MCP`**)

1. Click **`Agent & MCP`** under **OPERATIONS** (or click **`Ask Agent`** in the top header bar from any screen).
2. **Configure Planner Backend:**
   - Choose **`Deterministic Local`** (zero external API keys, works 100% offline), or connect local **Ollama / vLLM** (click **`Test Connection`**).
3. **Human-in-the-Loop Approval Gate:**
   - Type a goal such as: *"Extract 2 fps from `dock_a.mp4`, run Dataset QC, and create a grouped 80/10/10 split"*.
   - Click **`Generate Plan`** — OcuCycle displays a **Dry-Run Tool Plan** showing every exact read/write tool call before touching a single file.
   - Review the steps and click **`Approve & Execute`** (mutating tools are strictly blocked until approved).
4. **External MCP Clients (Cursor / Claude Desktop / Windsurf):**
   - Copy the live MCP server endpoint / manifest shown in the **MCP Manifest** tab to expose all OcuCycle tools (plus your custom `@ocucycle_operator` plugins as `plugin.<name>`) to external coding agents.

---

## 3. Integrations Hub (**Sidebar → `Integrations Hub`**)

1. Click **`Integrations Hub`** under **OPERATIONS**.
2. Connect and run 1-click syncs across all supported platforms:
   - **Label Studio / CVAT / Roboflow / FiftyOne:** Push auto-labeled tasks or run 1-click imports (`ocucycle import-from ...`).
   - **MLflow Tracking Server:** Push evaluated runs, parameters, and TIDE metrics via REST API 2.0.
   - **Hugging Face Datasets Hub:** Export Parquet manifests or push/pull datasets cleanly.
   - **S3 / MinIO / GCS / R2:** Manage zero-copy virtual cloud mounts.
   - **SQL Metadata Sink:** Export flat queryable run/frame manifests to SQLite or PostgreSQL.

---

## 4. Jobs & Gallery (**Sidebar → `Jobs & Gallery`**)

1. Click **`Jobs & Gallery`** under **OPERATIONS**.
2. Monitor all queued, running, completed, and failed durable worker jobs (backed by SQLite WAL / PostgreSQL with automatic lease recovery on crash).
3. Click **`Cancel`** on any long-running job, **`Retry`** on failed jobs, or switch to the **Artifacts Gallery** tab to browse, preview, and download every exported dataset, overlay, and report.
