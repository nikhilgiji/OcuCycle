/* ==========================================================================
   OcuCycle V4.1 — Detailed Interactive Product, Architecture & Examples Guide
   Deep walkthrough of every Studio, backend internals, UI/CLI steps & worked
   real-world examples. (Technical SDK/API/CLI spec also on ReadTheDocs.)
   ========================================================================== */

window.OCUCYCLE_DOCS = [
  /* ========================================================================
     GROUP 1 — GETTING STARTED
     ======================================================================== */
  {
    id: 'overview',
    group: 'Getting Started',
    title: 'Platform Overview',
    keywords: 'architecture ocucycle visionops apache-2.0 inference-only loop flywheel',
    lead: 'OcuCycle V4.1 is a pure Apache-2.0, self-hosted, inference-only End-to-End Computer Vision Studio that closes the entire visual data loop — from raw video ingestion, 1M+ DuckDB/WAL cataloging, Git-style VisionVCS, 8-format interop & Lance, and WebGL 1M embeddings to foundation auto-labeling, team review queues, WebGL2 3D LiDAR inspection, live telemetry, multi-task evaluation, and multimodal SFT / RLHF / GRPO post-training.',
    html: `
      <div class="docs-callout safe">
        <strong>Two Complementary Documentation Portals:</strong> You are reading the <strong>Interactive Product &amp; Architecture Guide</strong> (34 deeply explained guides covering <em>what every feature does</em>, <em>backend architecture under the hood</em>, <em>step-by-step usage</em>, and <em>complete worked examples</em>). For terse developer specs of all 271 REST operations, <code>OcuCycleDataset</code> / <code>OcuCycleView</code> / <code>@ocucycle_operator</code> signatures, and CLI flags, open the companion <a href="reference/"><strong>Technical SDK &amp; API Reference ↗</strong></a> — or visit <a href="resources.html"><strong>Resources &amp; Examples ↗</strong></a> to pick the right workflow and run all 10 Python examples &amp; 6 Jupyter notebooks.
      </div>

      <div class="docs-cards-grid">
        <button type="button" class="docs-quick-card" data-doc-jump="onboarding-sdk-jupyter">
          <strong>60s Demo, Migrators &amp; Jupyter SDK →</strong>
          <span>Run <code>ocucycle demo</code>, migrate from FiftyOne/Roboflow/CVAT/Label Studio, and export to PyTorch &amp; HF.</span>
        </button>
        <button type="button" class="docs-quick-card" data-doc-jump="duckdb-analytics-overlays">
          <strong>DuckDB Cross-Filtering, NL-to-SQL &amp; Overlays →</strong>
          <span>Filter 1M+ samples in &lt;10 ms, type English queries, auto-score quality, and drill down into Model A vs. B boxes.</span>
        </button>
        <button type="button" class="docs-quick-card" data-doc-jump="git-vision-vcs">
          <strong>Git-Style VisionVCS &amp; Multi-Cam Episodes →</strong>
          <span>Atomic CAS commits, branches, semantic IoU diffs (0.94 ms), 3-way merges, and leakage-free robotics episodes.</span>
        </button>
        <button type="button" class="docs-quick-card" data-doc-jump="formats-lance-httpfs">
          <strong>8-Format Interop, Lance &amp; Cloud httpfs →</strong>
          <span>Lossless VOC/CVAT/Cityscapes/TFRecord/OBB/Pose/Masks, unified Lance bundles, and zero-copy S3/R2 SQL.</span>
        </button>
        <button type="button" class="docs-quick-card" data-doc-jump="team-review-training-plugins">
          <strong>Team Review, External Training &amp; Plugins →</strong>
          <span>Maker-Checker QA with Cohen’s κ, 8 external trainer webhooks, and sandboxed <code>@ocucycle_operator</code> Python plugins.</span>
        </button>
        <button type="button" class="docs-quick-card" data-doc-jump="spatial-3d-ray">
          <strong>3D LiDAR Viewer, MCAP &amp; Ray Compute →</strong>
          <span>Experimental WebGL2 point clouds + 3D cuboids, MCAP/ROS2 ring-buffer streaming, and multi-node Ray pools.</span>
        </button>
      </div>

      <h2 id="why-ocucycle">Why OcuCycle Exists</h2>
      <p>Computer vision engineering fails far more often because of <strong>data engineering friction</strong> than model architecture. Teams waste weeks writing fragile one-off Python scripts to extract video frames, hunt down blurry or duplicated images, reconcile mismatched bounding boxes, prevent train/test leakage, debug why a model drops frames in video, or pack JSONL shards for VLM fine-tuning.</p>
      <p>OcuCycle unifies every stage of that lifecycle into a single local-first workstation and headless CLI/API server — with <strong>zero cloud lock-in</strong>, <strong>zero proprietary licensing</strong>, and <strong>zero silent data mutations</strong>.</p>

      <h2 id="end-to-end-loop">The Complete OcuCycle Workflow</h2>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead>
            <tr><th>Stage</th><th>Studio Module</th><th>What It Solves</th></tr>
          </thead>
          <tbody>
            <tr><td><strong>1. Isolate</strong></td><td>Projects &amp; Workspaces</td><td>Binds each CV project to its own local folder with strict isolation of videos, frames, catalogs, jobs, and runs.</td></tr>
            <tr><td><strong>2. Ingest</strong></td><td>Video Studio · Image Studio · Pipelines</td><td>Extracts frames (Nth or FPS), transforms images with inverse-coordinate provenance, and chains 4-stage DAGs.</td></tr>
            <tr><td><strong>3. Audit &amp; Curate</strong></td><td>Dataset &amp; QC · Dataset Catalog · Curation</td><td>Removes blur/corrupt files, deduplicates via embeddings, redacts PII faces/plates, mixes weighted sources, and builds WebDataset shards.</td></tr>
            <tr><td><strong>4. Version</strong></td><td>Dataset &amp; Pipeline Versioning</td><td>Tracks every dataset change with Git-style VisionVCS commits, branches, semantic IoU diffs, and reproducible pipeline DAG snapshots.</td></tr>
            <tr><td><strong>5. Auto-Label</strong></td><td>Auto Segment · Depth · Detect · One-Shot</td><td>Generates masks, 16-bit depth maps, and bounding boxes with SAM 2/3, Depth Anything V2, Grounding DINO, RT-DETR, and VLM-verified One-Shot.</td></tr>
            <tr><td><strong>6. Evaluate &amp; Ship</strong></td><td>Live Inference · Model Evaluation · Conversion</td><td>Runs trained checkpoints on video with MLflow-style telemetry, diagnoses errors (TIDE, mIoU, AbsRel, F1, Flicker, Parity), tunes thresholds via Safe RSI, and exports ONNX/CoreML/TorchScript.</td></tr>
            <tr><td><strong>7. Post-Train</strong></td><td>Curation &amp; Post-Training (SFT/RLHF/GRPO)</td><td>Compiles clean multimodal SFT JSONL (Qwen-VL/ShareGPT/LLaVA), collects Blind Elo preferences (TRL DPO/KTO), and builds verifiable RLVR/GRPO rewards.</td></tr>
          </tbody>
        </table>
      </div>

      <h2 id="architecture-principles">Core Architectural Principles</h2>
      <ul>
        <li><strong>Inference-Only &amp; Data-Centric:</strong> OcuCycle prepares, versions, auto-labels, audits, and exports pristine training data — then hands off cleanly to your preferred training stack (RF-DETR, PyTorch, Hugging Face, TRL, Qwen-VL, LLaMA-Factory).</li>
        <li><strong>Apache-2.0 Open-Source License:</strong> Permissively licensed under Apache-2.0, making OcuCycle straightforward to adopt across commercial AI teams, robotics companies, and frontier vision labs.</li>
        <li><strong>Root-Scoped Canonical Safety:</strong> Every file read/write is validated against explicit project roots and safe path boundaries. Destructive or mutating operations require explicit dry-run previews and human confirmation.</li>
        <li><strong>Verified Real-Hardware Efficiency (Apple M5 Pro · 1M-Row Soak):</strong> Benchmarked directly on Apple M5 Pro at <strong>77,641 rows/s</strong> 1M-row WAL ingest (<strong>187.3 MB Peak RSS</strong>), <strong>0.45 ms</strong> keyset pagination @ 1M rows, <strong>1,659 MB/s</strong> WebDataset streaming, <strong>0.94 ms</strong> VisionVCS semantic IoU diff, and <strong>393.45 MB Peak RSS</strong> across the full standard suite.</li>
      </ul>

      <div class="docs-callout safe">
        <strong>Deterministic Safety Guarantee:</strong> OcuCycle’s Safe RSI (Recursive Self-Improvement) loop never modifies Python source code or model weights. It strictly tunes prompts, confidence thresholds, NMS parameters, and versioned preset snapshots with instant rollback.
      </div>
    `,
  },

  {
    id: 'quickstart',
    group: 'Getting Started',
    title: 'Quickstart & First Project',
    keywords: 'install launch quickstart venv pip visionops desktop download models',
    lead: 'Go from git clone to a running local OcuCycle Studio, downloaded foundation weights, and your first isolated vision project in under two minutes.',
    html: `
      <h2 id="prerequisites">Prerequisites</h2>
      <ul>
        <li><strong>Python 3.12+</strong> (recommended via Homebrew, pyenv, or uv)</li>
        <li><strong>FFmpeg &amp; FFprobe</strong> (bundled automatically via <code>static-ffmpeg</code>, or system PATH install)</li>
        <li><strong>Optional GPU:</strong> Apple Silicon (MPS), NVIDIA CUDA 12.4+, or CPU fallback</li>
      </ul>

      <h2 id="install-local">1. Clone &amp; Install Extras</h2>
      <p>Choose the dependency tier that fits your workstation:</p>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead>
            <tr><th>Install Extra</th><th>Included Packages</th><th>Best For</th></tr>
          </thead>
          <tbody>
            <tr><td><code>pip install -e .</code></td><td>FastAPI, SQLAlchemy, Pillow, static-ffmpeg, PyWebView</td><td>Lightweight Video/Image Studio, Dataset QC, Pipelines, VCS</td></tr>
            <tr><td><code>pip install -e ".[ai]"</code></td><td>PyTorch, TorchVision, Transformers, ONNX, ONNX Runtime, OpenCV (Pure Apache-2.0/MIT/BSD)</td><td>Auto Segment/Depth/Detect, Live Inference, Conversion Studio (CPU/MPS)</td></tr>
            <tr><td><code>pip install -e ".[gpu]"</code></td><td>Same as <code>[ai]</code> plus <code>onnxruntime-gpu</code></td><td>NVIDIA CUDA workstations &amp; Linux servers</td></tr>
            <tr><td><code>pip install -e ".[scale]"</code></td><td>Polars, DuckDB, aiohttp, BLAKE3, FAISS, OpenCLIP, Ray Data</td><td>Million-scale curation, ANN dedup, SFT/RLHF &amp; Frontier Scale</td></tr>
          </tbody>
        </table>
      </div>

      <div class="code-card">
        <div class="code-card-head"><span>Terminal · Full Workstation Setup</span><button type="button" class="copy-btn" data-copy-code>Copy</button></div>
        <pre><code>git clone https://github.com/nikhilgiji/OcuCycle.git
cd OcuCycle

python3 -m venv .venv &amp;&amp; source .venv/bin/activate
pip install -e ".[ai,scale]"</code></pre>
      </div>

      <h2 id="launch-studio">2. Launch OcuCycle Studio</h2>
      <p>Start the FastAPI backend, SQLite WAL durable worker, React UI, and built-in Documentation Portal on <code>http://127.0.0.1:8080</code>:</p>
      <div class="code-card">
        <div class="code-card-head"><span>Launch in Browser</span><button type="button" class="copy-btn" data-copy-code>Copy</button></div>
        <pre><code>OCUCYCLE_OPEN_IN_BROWSER=1 python -m visionops.desktop</code></pre>
      </div>
      <p>If port 8080 is occupied, pass <code>OCUCYCLE_PORT=8090</code>. You can also access this exact Documentation Portal from inside the running app via the <strong>Docs</strong> button in the header (served at <code>/docs-portal/docs.html</code>).</p>

      <h2 id="download-models">3. Download Foundation Weights (Optional)</h2>
      <p>Foundation model weights live locally in <code>./models/</code> so Auto Segment, Auto Depth, and Auto Detect work offline:</p>
      <div class="code-card">
        <div class="code-card-head"><span>Model Downloader CLI</span><button type="button" class="copy-btn" data-copy-code>Copy</button></div>
        <pre><code># Download all default open weights (SAM 2, Depth V2, Grounding DINO, RT-DETR)
ocucycle-download-models --only all

# Or download specific models individually:
ocucycle-download-models --only sam2
ocucycle-download-models --only depth-metric
ocucycle-download-models --only grounding-dino</code></pre>
      </div>

      <h2 id="first-project">4. Create Your First Isolated Project</h2>
      <ol>
        <li>On the <strong>Overview</strong> page, click <strong>+ New Project</strong>.</li>
        <li>Enter a project name (e.g., <code>Warehouse Safety V1</code>) and click <strong>Browse</strong> to select or create a dedicated local root folder on your drive.</li>
        <li>Click <strong>Open Project →</strong> to enter that project’s Quick-Launch Studios. Every video upload, extracted frame folder, dataset split, and inference run now defaults neatly inside that folder.</li>
      </ol>
    `,
  },

  {
    id: 'docker-install',
    group: 'Getting Started',
    title: 'Docker, Team Server & Build from Source',
    keywords: 'docker nvidia cuda gpu team server postgres rbac auth accounts sso proxy source linux macos wsl2',
    lead: 'OcuCycle V4.1 ships via hardened Chainguard Wolfi Docker (Solo CPU, NVIDIA CUDA 12.4 GPU, or Multi-Engineer Team Server with PostgreSQL & RBAC) and Build from Source (Python 3.12 + React/Vite).',
    html: `
      <h2 id="two-official-paths">Which Installation Option Should I Pick?</h2>
      <p>Packaging PyTorch, CUDA drivers, SAM 2/3, Depth Anything V2, ONNX Runtime, FFmpeg, Polars, and FAISS inside a single monolithic <code>.exe</code> or <code>.dmg</code> creates fragile driver mismatches across machines. Choose the path that matches how you work:</p>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead><tr><th>Use Case</th><th>Recommended Option</th><th>Folder Browsing &amp; GPU</th></tr></thead>
          <tbody>
            <tr><td><strong>Solo Laptop / Apple Silicon Mac</strong></td><td><strong>Build from Source (<code>pip install -e ".[ai,scale]"</code>)</strong></td><td>Opens real native <strong>macOS Finder / Windows Explorer</strong> on any local folder + unlocks <strong>Apple Metal/MPS</strong> or local CUDA GPU</td></tr>
            <tr><td><strong>Solo Zero-Setup Docker</strong></td><td><strong><code>docker/compose.solo.yml</code></strong> (no login, no Postgres, no <code>.env</code>)</td><td>Strictly <code>127.0.0.1:8080</code> — auto-mounts <strong>Downloads, Documents &amp; Desktop</strong> zero-copy across macOS, Windows &amp; Linux (never <code>~/.ssh</code>/<code>~/.aws</code>) + optional <code>OCUCYCLE_EXTRA_HOST</code> + browser <strong>Upload Folder</strong></td></tr>
            <tr><td><strong>Company / Lab Team Server</strong></td><td><strong><code>docker/docker-compose.yml</code></strong> (<code>--profile team-cpu</code> / <code>team-gpu</code>)</td><td>Shared PostgreSQL 16 + RBAC/SSO + 1-click Private/Shared projects; teammates open the server URL in Chrome/Safari over shared <strong>NAS / NFS / S3</strong> mounts</td></tr>
          </tbody>
        </table>
      </div>

      <h2 id="solo-docker">1. Solo Docker (<code>docker/compose.solo.yml</code> — Zero .env / Zero Postgres)</h2>
      <p>Both <code>docker/Dockerfile.cpu</code> and <code>docker/Dockerfile.gpu</code> are 3-stage builds on digest-pinned <strong>Chainguard Wolfi</strong> (native <code>glibc</code>, <code>0</code> HIGH/CRITICAL OS &amp; Python CVEs under Trivy <code>--ignore-unfixed=false</code>) with an isolated runtime venv, React UI, built-in Docs Portal at <code>/docs-portal/docs.html</code>, FFmpeg, PostgreSQL drivers, Polars, FAISS, and BLAKE3. <code>compose.solo.yml</code> automatically exposes your local <strong>Downloads</strong>, <strong>Documents</strong>, and <strong>Desktop</strong> folders inside the Browse modal across macOS, Windows (PowerShell/CMD/WSL2), and Linux (never mounting <code>~/.ssh</code>, <code>~/.aws</code>, or <code>Keychains</code>), plus an optional <code>OCUCYCLE_EXTRA_HOST</code> drive and a native browser <strong>Upload Folder</strong> fallback:</p>
      <div class="code-card">
        <div class="code-card-head"><span>docker/compose.solo.yml · Zero-Config Solo Profiles</span><button type="button" class="copy-btn" data-copy-code>Copy</button></div>
        <pre><code># Solo CPU (macOS, Linux, Windows PowerShell/CMD/WSL2 — auto-mounts Downloads/Documents/Desktop)
docker compose -f docker/compose.solo.yml up --build

# Optional: add an external SSD ("Local") and/or an NFS/SMB network share ("Network")
OCUCYCLE_EXTRA_HOST=/Volumes/MySSD OCUCYCLE_NFS_HOST=/Volumes/LabNAS \\
docker compose -f docker/compose.solo.yml up --build

# Or mount unlimited local / SSD / NFS / SMB drives via drop-in override (zero extra privileges)
cp docker/compose.drives.example.yml docker/compose.drives.yml
docker compose -f docker/compose.solo.yml -f docker/compose.drives.yml up -d

# Solo NVIDIA CUDA GPU (Linux / WSL2 with NVIDIA Container Toolkit) + live GPU verification
docker compose -f docker/compose.solo.yml --profile gpu up --build
docker exec ocucycle-solo-gpu ocucycle doctor --verify-gpu</code></pre>
      </div>

      <h2 id="team-server-docker">2. Shared Team Server (PostgreSQL 16 + Accounts + RBAC)</h2>
      <p>Deploy a single shared OcuCycle server on your lab GPU box or internal VPC so multiple CV engineers collaborate from their browsers with zero local GPU setup:</p>
      <div class="code-card">
        <div class="code-card-head"><span>Multi-Engineer Team Server Profiles</span><button type="button" class="copy-btn" data-copy-code>Copy</button></div>
        <pre><code>cp .env.example .env
# Set strong POSTGRES_PASSWORD and OCUCYCLE_JWT_SECRET in .env

# Team Server with NVIDIA CUDA 12.4 GPU + PostgreSQL 16 + Built-In Accounts &amp; RBAC
docker compose -f docker/docker-compose.yml --profile team-gpu up --build

# Or CPU-only Team Server (mount shared NAS volumes with OCUCYCLE_*_HOST)
OCUCYCLE_INPUT_HOST=/mnt/nas/videos \\
OCUCYCLE_OUTPUT_HOST=/mnt/nas/ocucycle_out \\
docker compose -f docker/docker-compose.yml --profile team-cpu up --build</code></pre>
      </div>
      <ul>
        <li><strong>Docker-Safe Server Folder Browser &amp; Auto-Paths:</strong> Inside Docker and Team modes (<code>OCUCYCLE_SERVER_MODE=docker|team</code>), the Create Project modal automatically suggests clean server paths (<code>/app/data/output/projects/&lt;slug&gt;</code>) and every <strong>Browse</strong> button opens a secure in-browser Server Directory Picker scoped strictly to approved workspace mounts.</li>
        <li><strong>1-Click Project Visibility (Private vs. Team Shared):</strong> Choose <strong>Private</strong> (creator &amp; invited members only), <strong>Shared (Editor)</strong>, or <strong>Shared (Viewer)</strong> right when creating a project, and manage granular roles anytime in the <strong>Team</strong> modal.</li>
        <li><strong>Enterprise Proxy SSO Option:</strong> Already running Cloudflare Access, Authelia, Authentik, or Nginx OAuth2-Proxy? Set <code>OCUCYCLE_AUTH_MODE=proxy</code> with <code>OCUCYCLE_TRUSTED_PROXY_CIDRS</code> and <code>OCUCYCLE_PROXY_SHARED_SECRET</code> to trust verified identity headers strictly behind your reverse proxy.</li>
      </ul>

      <h2 id="build-from-source">3. Build &amp; Run from Source</h2>
      <div class="code-card">
        <div class="code-card-head"><span>macOS (Apple Silicon MPS) / Linux / WSL2</span><button type="button" class="copy-btn" data-copy-code>Copy</button></div>
        <pre><code>git clone https://github.com/nikhilgiji/OcuCycle.git
cd OcuCycle

python3 -m venv .venv &amp;&amp; source .venv/bin/activate
pip install -e ".[ai,scale]"          # Use ".[gpu,scale]" on NVIDIA Linux
npm --prefix frontend ci &amp;&amp; npm --prefix frontend run build

OCUCYCLE_OPEN_IN_BROWSER=1 python -m visionops.desktop</code></pre>
      </div>

      <h2 id="env-vars">Environment Variables</h2>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead>
            <tr><th>Variable</th><th>Default</th><th>Description</th></tr>
          </thead>
          <tbody>
            <tr><td><code>OCUCYCLE_HOST</code> / <code>PORT</code></td><td><code>127.0.0.1</code> / <code>8080</code></td><td>Bind interface (<code>0.0.0.0</code> inside Docker) and HTTP port.</td></tr>
            <tr><td><code>OCUCYCLE_SERVER_MODE</code></td><td><code>local</code></td><td><code>local</code>, <code>docker</code>, or <code>team</code> (controls Docker-safe Browse modal).</td></tr>
            <tr><td><code>OCUCYCLE_AUTH_MODE</code></td><td><code>off</code></td><td><code>off</code> (single-user), <code>local</code> (built-in accounts + JWT/API keys + RBAC), or <code>proxy</code> (SSO header).</td></tr>
            <tr><td><code>OCUCYCLE_JWT_SECRET</code></td><td><em>auto-generated</em></td><td>Explicit HS256 secret recommended for multi-engineer Team deployments.</td></tr>
            <tr><td><code>OCUCYCLE_DATABASE_URL</code></td><td><em>SQLite WAL</em></td><td>PostgreSQL URL (<code>postgresql+psycopg://...</code>) used by <code>team-*</code> profiles.</td></tr>
            <tr><td><code>OCUCYCLE_MODELS_DIR</code></td><td><code>./models</code></td><td>Directory where foundation weights &amp; uploaded checkpoints are stored.</td></tr>
            <tr><td><code>HF_TOKEN</code></td><td><em>unset</em></td><td>Optional Hugging Face token for gated models such as SAM 3 or DINOv3.</td></tr>
          </tbody>
        </table>
      </div>
    `,
  },

  {
    id: 'gpu-storage-mounts',
    group: 'Getting Started',
    title: 'GPU Verification & Drive Mounting (Local / NFS / NAS)',
    keywords: 'gpu cuda mps nvidia doctor verify drives nfs smb nas raid mounts docker solo team windows linux macos',
    lead: 'Configure and verify NVIDIA CUDA or Apple Silicon MPS GPUs across all 4 deployment modes, and mount local SSDs or unlimited company NFS/SMB/NAS drives while keeping hardened container isolation intact.',
    html: `
      <h2 id="gpu-matrix">1. GPU Configuration &amp; Verification (All 4 Modes)</h2>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead><tr><th>Mode</th><th>GPU Acceleration</th><th>Enable Command</th><th>Verify Command</th></tr></thead>
          <tbody>
            <tr><td><strong>Solo Docker</strong></td><td>NVIDIA CUDA (Linux &amp; Windows WSL2)</td><td><code>docker compose -f docker/compose.solo.yml --profile gpu up -d</code></td><td><code>docker exec ocucycle-solo-gpu ocucycle doctor --verify-gpu</code></td></tr>
            <tr><td><strong>Team Docker</strong></td><td>NVIDIA CUDA (Linux GPU Server)</td><td><code>docker compose -f docker/docker-compose.yml --profile team-gpu up -d</code></td><td><code>docker exec ocucycle-team-gpu ocucycle doctor --verify-gpu</code></td></tr>
            <tr><td><strong>Solo Native</strong></td><td>Apple Silicon MPS (macOS), NVIDIA CUDA (Linux/Windows)</td><td>macOS: <code>pip install -e ".[ai,scale]"</code> · Linux: <code>pip install -e ".[gpu,scale]"</code> · Windows: install CUDA <code>torch</code> wheel first</td><td><code>ocucycle doctor --verify-gpu</code></td></tr>
            <tr><td><strong>Team Native</strong></td><td>NVIDIA CUDA (Linux GPU Server)</td><td><code>pip install -e ".[gpu,scale,team]"</code> + PostgreSQL 16 + <code>OCUCYCLE_SERVER_MODE=team</code></td><td><code>ocucycle doctor --verify-gpu --require-gpu</code></td></tr>
          </tbody>
        </table>
      </div>
      <div class="callout callout-tip"><strong>macOS Apple Silicon + Docker Note:</strong> Docker on macOS runs inside a Linux VM and cannot pass Apple Metal/MPS GPUs to containers. Use the native Python install on Apple Silicon Macs for MPS acceleration, or verify any running instance via <code>GET /api/v1/devices?verify=true</code>.</div>
      <div class="code-card">
        <div class="code-card-head"><span>Pin Specific GPUs &amp; Verify Live Tensor Compute</span><button type="button" class="copy-btn" data-copy-code>Copy</button></div>
        <pre><code># Pin GPU 0 &amp; 1 with 4 GB shared memory on a multi-GPU server
OCUCYCLE_GPU_DEVICES=0,1 OCUCYCLE_SHM_SIZE=4g \\
  docker compose -f docker/docker-compose.yml --profile team-gpu up -d

# Live hardware + GPU tensor matmul probe + mounted drive audit
curl -s "http://127.0.0.1:8080/api/v1/devices?verify=true"</code></pre>
      </div>

      <h2 id="drive-mounting">2. Mounting Local SSDs &amp; Network Drives (NFS / SMB / NAS / RAID)</h2>
      <p>OcuCycle containers keep strict security isolation (<code>cap_drop: [ALL]</code>, non-root <code>UID 10001</code>, <code>read_only: true</code>, zero <code>CAP_SYS_ADMIN</code>). Attach drives cleanly in two safe layers:</p>
      <ul>
        <li><strong>Zero-Restart Live Cloud/NAS Mounts (Browser UI):</strong> Open <strong>Dataset Catalog → Cloud &amp; NAS Mounts</strong> to connect AWS S3, MinIO, Cloudflare R2, GCS, or S3-enabled NAS live with zero container restart.</li>
        <li><strong>Solo Docker Quick Slots (<code>docker/compose.solo.yml</code>):</strong> Pass <code>OCUCYCLE_EXTRA_HOST=/Volumes/MySSD</code> (<strong>Local</strong> tab) and/or <code>OCUCYCLE_NFS_HOST=/Volumes/LabNAS</code> (<strong>Network</strong> tab) — on Windows PowerShell use <code>$env:OCUCYCLE_EXTRA_HOST="D:\\Datasets"</code> and <code>$env:OCUCYCLE_NFS_HOST="Z:\\LabNAS"</code>.</li>
        <li><strong>Unlimited Local, NFS, SMB &amp; RAID Drives (Team &amp; Solo Override):</strong> Copy <code>docker/compose.drives.example.yml</code> to <code>docker/compose.drives.yml</code> (gitignored), add host paths or direct Docker native NFS/CIFS volumes plus <code>OCUCYCLE_BROWSE_ROOTS</code> labels, and apply in 3 seconds:</li>
      </ul>
      <div class="code-card">
        <div class="code-card-head"><span>Mount Unlimited Drives Without Breaking Container Isolation</span><button type="button" class="copy-btn" data-copy-code>Copy</button></div>
        <pre><code>cp docker/compose.drives.example.yml docker/compose.drives.yml
# Team GPU Server (host NFS/RAID mounts OR native Docker NFS v4 / SMB volumes)
docker compose -f docker/docker-compose.yml -f docker/compose.drives.yml --profile team-gpu up -d
# Solo Workstation
docker compose -f docker/compose.solo.yml -f docker/compose.drives.yml up -d</code></pre>
      </div>
    `,
  },

  {
    id: 'workspaces-projects',
    group: 'Getting Started',
    title: 'Workspaces & Isolated Projects',
    keywords: 'projects isolation local folder root directory browse switcher default',
    lead: 'Understand how OcuCycle isolates every computer vision project on disk so datasets, videos, labels, version history, and inference runs never collide.',
    html: `
      <h2 id="what-is-a-project">What Is an Isolated Project?</h2>
      <p>In real vision workflows, you rarely work on only one dataset. You might maintain a <em>Factory Defect Detection</em> project alongside a <em>Traffic Multi-Cam Tracking</em> project. Mixing their videos, frames, SQLite catalogs, and runs in one flat folder causes accidental data leakage and messy exports.</p>
      <p>An OcuCycle <strong>Project</strong> is a self-contained workspace anchored to an explicit <strong>Local Root Folder</strong> on your machine:</p>
      <div class="code-card">
        <div class="code-card-head"><span>On-Disk Project Layout</span><button type="button" class="copy-btn" data-copy-code>Copy</button></div>
        <pre><code>/path/to/your_project_root/
├── input/               # Uploaded source videos &amp; raw media
├── output/              # Extracted frames, transforms, splits, auto-labels, overlays
│   ├── dataset_run_01/
│   ├── sam2_polygons/
│   └── webdataset_shards_v1/
└── var/                 # Project-scoped catalog indexes, thumbnails &amp; manifests</code></pre>
      </div>

      <h2 id="creating-switching">Creating &amp; Switching Projects</h2>
      <ol>
        <li><strong>Mandatory Local Folder:</strong> When clicking <strong>+ New Project</strong> (from Overview or the top header), you must specify or <strong>Browse</strong> a local root directory before creation succeeds. OcuCycle never silently dumps files into an unexpected working directory.</li>
        <li><strong>Default-Inside-Project Routing:</strong> Once a project is active, every studio (Video Studio, Image Studio, Dataset &amp; QC, Pipelines, Auto Segment/Depth/Detect, Live Inference) automatically creates relative output subfolders inside that project’s root folder.</li>
        <li><strong>Custom Browse Override:</strong> Every input and output path field still provides a native <strong>Browse</strong> button. If you want to read from an external SSD or export directly to a shared NAS folder, simply browse to that path — OcuCycle respects your override while keeping the project’s default untouched.</li>
        <li><strong>Strict Project Isolation:</strong> Switching projects in the top command bar (or clicking <strong>Open Project →</strong> on the Overview grid) sends the <code>X-OcuCycle-Project</code> header on all API requests, immediately isolating video lists, image grids, durable jobs, inference runs, VisionVCS branches, and catalog assets.</li>
      </ol>

      <h2 id="team-collaboration-rbac">Multi-Engineer Team Collaboration &amp; Project RBAC</h2>
      <p>When running OcuCycle with <code>OCUCYCLE_AUTH_MODE=local</code> (enabled automatically by <code>--profile team-gpu</code> and <code>--profile team-cpu</code>) or <code>OCUCYCLE_AUTH_MODE=proxy</code>, teams collaborate securely on the same projects without stepping on each other:</p>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead><tr><th>Project Role</th><th>Permissions</th></tr></thead>
          <tbody>
            <tr><td><strong>Admin</strong></td><td>Full read/write access, create/delete projects, invite teammates, assign project roles, approve releases</td></tr>
            <tr><td><strong>Editor</strong></td><td>Upload videos/images, run pipelines &amp; auto-labeling, commit/merge VisionVCS branches, run Live Inference, vote in RLHF Arena</td></tr>
            <tr><td><strong>Viewer</strong></td><td>Read-only browsing of Dataset Catalog, Plotly dashboards, TIDE/Parity audits, and downloading exports (mutating API calls return HTTP 403)</td></tr>
          </tbody>
        </table>
      </div>
      <ul>
        <li><strong>Automatic Attribution:</strong> VisionVCS commits automatically record the signed-in engineer as <code>author</code>, and Blind Elo RLHF-V Arena votes automatically record the engineer as <code>rater_id</code> (unlocking real multi-annotator Cohen’s κ).</li>
        <li><strong>Personal API Keys:</strong> Click <strong>Team → Personal API Keys</strong> in the top header to generate <code>ocu_live_...</code> bearer tokens for headless <code>vision</code> CLI scripts and the Python SDK.</li>
        <li><strong>Branch-Based Teamwork:</strong> Engineers work on isolated VisionVCS branches (<code>data/night-batch</code>, <code>labels/sam3-v2</code>), inspect Semantic IoU Diffs, resolve 3-way annotation conflicts in the UI, and merge cleanly to <code>main</code>.</li>
      </ul>

      <h2 id="header-controls">Global Command Header Controls</h2>
      <ul>
        <li><strong>Sidebar Toggle:</strong> Collapses the left navigation rail to maximize horizontal viewport space (especially useful during Side-by-Side Video Compare or large Image Grids).</li>
        <li><strong>Project Switcher &amp; <code>+</code> Button:</strong> Instantly swap between isolated workspaces or spawn a new one.</li>
        <li><strong>Ask Agent:</strong> Opens the slide-over MCP Copilot drawer scoped to the active project.</li>
        <li><strong>Team:</strong> Opens the Team Collaboration modal to manage project RBAC roles, team accounts, Personal API Keys, and Sign Out.</li>
        <li><strong>Docs:</strong> Deep-links straight to the documentation guide for whichever studio tab you currently have open.</li>
        <li><strong>Theme (System / Dark / Light):</strong> Adapts the entire app and the 4-dot OcuCycle mark to high-contrast light or low-glare dark surfaces.</li>
        <li><strong>Export Logs &amp; Sync:</strong> Downloads the live backend diagnostic log file (<code>visionops_diagnostics.log</code>) for debugging, or forces a full refresh of project counts, jobs, and models.</li>
      </ul>
    `,
  },

  /* ========================================================================
     GROUP 2 — DATA ENGINE
     ======================================================================== */
  {
    id: 'video-studio',
    group: 'Data Engine',
    title: 'Video Studio (Extract & Compare)',
    keywords: 'video extract frames nth fps webp single folder compare side by side hard frame failure reason',
    lead: 'Batch-extract high-speed training frames from one or multiple videos, and perform synchronized side-by-side prediction reviews to mine hard failure frames.',
    html: `
      <h2 id="extract-subtab">Sub-Tab 1: Extract Frames</h2>
      <p>Video Studio’s <strong>Extract Frames</strong> workspace turns raw <code>.mp4</code>, <code>.mov</code>, <code>.avi</code>, and <code>.mkv</code> footage into cleanly named, provenance-tracked image datasets.</p>
      <h3>Key Capabilities &amp; Controls</h3>
      <ul>
        <li><strong>Multi-File Upload &amp; Subfolder Targeting:</strong> Upload multiple videos at once into <code>input/</code> or browse any custom local input folder. Inspect metadata (codec, resolution, FPS, duration, frame count) via FFprobe and scrub videos directly using <strong>Prev / Next</strong> preview buttons.</li>
        <li><strong>Every Nth Frame vs. Target FPS:</strong>
          <ul>
            <li><code>Every Nth Frame</code> — extracts exactly 1 out of every <em>N</em> decoded frames (e.g., <code>N=10</code> on a 30 FPS clip gives 3 frames/sec deterministically, independent of variable framerate jitter).</li>
            <li><code>Target FPS</code> — resamples video at an exact temporal cadence (e.g., <code>2.0 fps</code>), ideal when combining 24 FPS, 30 FPS, and 60 FPS cameras into one uniform dataset.</li>
          </ul>
        </li>
        <li><strong>Multi-Video Batch &amp; Single-Folder Merge:</strong> Select multiple videos in the list to batch-extract them in one job. By default each video writes into its own subfolder to keep sources organized; check <strong>Save all extracted frames into a single folder</strong> to flatten all videos into one unified output folder (with unique source stems preserved so filenames never collide).</li>
        <li><strong>Fast Output Formats (JPG / PNG / WebP):</strong> Supports high-speed JPEG, lossless PNG, and compact WebP. If the host FFmpeg binary lacks <code>libwebp</code>, OcuCycle automatically switches to a parallel multi-threaded Pillow WebP encoder so WebP extraction never fails.</li>
        <li><strong>Inline Progress Tracking:</strong> Clicking <strong>Extract Frames</strong> keeps you right inside Video Studio with a live inline progress bar and direct link to artifacts — no forced page jump to the Jobs tab.</li>
      </ul>

      <h2 id="compare-subtab">Sub-Tab 2: Side-by-Side Sync Compare &amp; Hard-Frame Reviewer</h2>
      <p>Watching a model’s prediction overlay video side-by-side with the raw original video is the fastest way to catch edge-case failures (missed pedestrians, false positives in rain, mask bleed). OcuCycle synchronizes both players down to the frame.</p>
      <h3>How to Use It</h3>
      <ol>
        <li>Click <strong>Browse</strong> on both the <strong>Raw Video Folder</strong> and <strong>Predicted/Overlay Video Folder</strong> (or pick individual videos). Matching filenames pair automatically.</li>
        <li>Collapse the main sidebar using the header toggle for full-width dual playback.</li>
        <li>Define your project’s custom <strong>Failure Reason Classes</strong> (e.g., <code>missed_object</code>, <code>false_positive</code>, <code>motion_blur</code>, <code>occlusion</code>, <code>mask_bleed</code>) — add or remove tags anytime; they persist in browser storage.</li>
        <li>Scrub using keyboard shortcuts and press <code>E</code> whenever you spot a failure. OcuCycle extracts the exact paired raw + predicted frames at that timestamp into your chosen output folders with a JSON audit manifest ready for re-labeling.</li>
      </ol>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead><tr><th>Shortcut</th><th>Action</th></tr></thead>
          <tbody>
            <tr><td><code>Space</code></td><td>Play / Pause both Raw and Predicted videos in lock-step</td></tr>
            <tr><td><code>←</code> / <code>→</code></td><td>Step backward / forward frame-by-frame</td></tr>
            <tr><td><code>E</code></td><td>Extract current synchronized Hard Frame pair with selected Failure Reason</td></tr>
          </tbody>
        </table>
      </div>
    `,
  },

  {
    id: 'image-studio',
    group: 'Data Engine',
    title: 'Image Studio (Grid & Transforms)',
    keywords: 'image studio resize letterbox crop rotate flip webp provenance tile augment lightbox',
    lead: 'Browse your full project image collection with an unbounded scrollable grid, step through images with Prev/Next inspection, and execute deterministic batch transforms with exact inverse-coordinate provenance.',
    html: `
      <h2 id="what-image-studio-does">What Image Studio Does</h2>
      <p>Image Studio is your visual workbench for inspecting and standardizing image folders before training or inference. Unlike legacy tools capped at 200 images, Image Studio displays <strong>all images in your selected folder</strong> in a virtualized, smoothly scrollable grid — while still keeping individual selection, multi-select, and lightbox preview instantaneous.</p>

      <h2 id="browsing-inspecting">Browsing &amp; Stepping Through Images</h2>
      <ul>
        <li><strong>Browse Input Folder or Single Image:</strong> Point Image Studio to your project’s <code>output/</code> directory, <code>input/</code> directory, or any external folder via the native <strong>Browse</strong> picker.</li>
        <li><strong>Unbounded Scrollable Grid:</strong> Scroll seamlessly through hundreds or thousands of images (for 50k–1M+ multi-folder collections, jump to <a href="#dataset-catalog" data-doc-jump="dataset-catalog">Dataset Catalog</a>).</li>
        <li><strong>Prev / Next Image Inspector:</strong> Click any thumbnail to open the detail preview, then use the <strong>Prev</strong> / <strong>Next</strong> buttons (or keyboard arrows) to inspect frames sequentially without closing the preview.</li>
        <li><strong>Inline Execution Status:</strong> Transform jobs display live progress directly inside Image Studio so you can immediately verify results without losing your place.</li>
      </ul>

      <h2 id="transform-matrix">Complete Transform Matrix &amp; Provenance</h2>
      <p>Every transformation writes an atomic <strong>Inverse-Coordinate Provenance Manifest</strong> (<code>provenance.json</code>) recording exact scale factors, letterbox padding offsets, and crop rectangles. This guarantees that bounding boxes or polygons labeled on resized <code>640×640</code> images can be mathematically projected back onto original 4K coordinates without sub-pixel drift.</p>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead><tr><th>Transform Group</th><th>Supported Options</th><th>Use Case</th></tr></thead>
          <tbody>
            <tr><td><strong>Resize Mode</strong></td><td><code>none</code>, <code>letterbox</code> (aspect-preserving pad), <code>stretch</code>, <code>center_crop</code>, <code>fit_longest</code></td><td>Match YOLO/RT-DETR/ViT input dimensions cleanly</td></tr>
            <tr><td><strong>Orientation</strong></td><td>Rotate <code>0° / 90° / 180° / 270°</code>, Horizontal Flip, Vertical Flip</td><td>Fix rotated phone/dashcam captures</td></tr>
            <tr><td><strong>Color Space</strong></td><td><code>keep</code>, <code>rgb</code>, <code>grayscale</code></td><td>Standardize 4-channel RGBA PNGs or IR monochrome cameras</td></tr>
            <tr><td><strong>Output Format</strong></td><td><code>jpg</code>, <code>png</code>, <code>webp</code> (with configurable quality)</td><td>Balance training disk I/O speed vs. lossless archival</td></tr>
            <tr><td><strong>Tiling &amp; Augmentation</strong></td><td>Grid Tiling with overlap (SAHI-style small objects) + Seeded deterministic augmentations</td><td>Boost small-object recall on 4K drone/satellite imagery</td></tr>
          </tbody>
        </table>
      </div>
    `,
  },

  {
    id: 'dataset-qc',
    group: 'Data Engine',
    title: 'Dataset Builder & Quality Control',
    keywords: 'dataset split qc blur laplacian sharpness threshold doctor duplicate similarity search sql export',
    lead: 'Clean, audit, deduplicate, split, and export vision datasets across five dedicated sub-tabs — with transparent algorithms and full CSV/JSON/XML/SQL exports.',
    html: `
      <p>Dataset &amp; QC is organized into five top-level workspace tabs (just like Video Studio) so every audit tool has room to breathe. Every tab supports native <strong>Browse</strong> buttons for both Source Folder and Output Folder.</p>

      <h2 id="split-tab">1. Dataset Split (Anti-Leakage Train / Val / Test)</h2>
      <p>Splits an image folder into reproducible <code>train/</code>, <code>val/</code>, and <code>test/</code> directories using a fixed random seed.</p>
      <ul>
        <li><strong>Source-Grouped Anti-Leakage:</strong> When enabled (recommended for video frames), OcuCycle detects the source video stem in each filename and places <em>all frames from the same video</em> into the same split. This prevents near-identical adjacent video frames from leaking across Train and Val and inflating validation mAP artificially.</li>
        <li><strong>Ratio Validation:</strong> Enforces <code>train + val + test = 1.0</code> and writes a full JSON split manifest with SHA-256 hashes.</li>
      </ul>

      <h2 id="blur-qc-tab">2. Quality Control &amp; Blur Sharpness Threshold</h2>
      <p>Scans every image for motion blur, out-of-focus captures, extreme exposure (over/under-exposed), and perceptual near-duplicates.</p>
      <h3>What Does the Blur Sharpness Threshold Actually Measure?</h3>
      <p>Under the hood, OcuCycle computes the <strong>Variance of the Laplacian</strong> (<code>Var(∇²I)</code>) across the grayscale luminance channel. Sharp edges produce strong second-derivative responses (high variance); motion-blurred or defocussed frames smooth out edges (low variance). Any image scoring <strong>below your threshold</strong> is flagged as <em>Blurry</em>.</p>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead><tr><th>Threshold Range</th><th>Visual Sharpness</th><th>Recommended Use</th></tr></thead>
          <tbody>
            <tr><td><code>&lt; 15</code></td><td>Severely blurry / heavy motion smear</td><td>Strict garbage filter — removes unusable frames only (default: <code>15</code>)</td></tr>
            <tr><td><code>15 – 50</code></td><td>Mildly soft / slight camera shake</td><td>Good for dashcam, handheld, or low-light datasets</td></tr>
            <tr><td><code>50 – 150</code></td><td>Crisp &amp; well-focused</td><td>Recommended for industrial inspection, OCR, or small-object detection</td></tr>
            <tr><td><code>&gt; 150</code></td><td>Razor-sharp / high texture</td><td>Only use on high-contrast macro/document imagery (may flag plain sky/walls)</td></tr>
          </tbody>
        </table>
      </div>
      <div class="docs-callout note">
        <strong>Impact of Raising vs. Lowering:</strong> Raising the threshold makes QC <em>stricter</em> (flags more soft images so your training set is sharper, at the cost of keeping fewer frames). Lowering it makes QC <em>more lenient</em> (keeps soft background frames and drops only severely smeared frames).
      </div>

      <h2 id="dataset-doctor-tab">3. Dataset Doctor (Integrity &amp; Hygiene Scanner)</h2>
      <p>Dataset Doctor inspects an entire folder tree in the background and flags silent dataset bugs that crash PyTorch DataLoaders mid-training:</p>
      <ul>
        <li><strong>Zero-Byte &amp; Corrupt Files:</strong> Attempts to decode headers and pixel data via Pillow; flags truncated JPEGs, unreadable files, and 0-byte placeholders.</li>
        <li><strong>Resolution &amp; Aspect Outliers:</strong> Flags unusually tiny images (e.g., broken thumbnails) or extreme aspect ratios.</li>
        <li><strong>Channel / Mode Mismatches:</strong> Detects unexpected CMYK, 16-bit, palette-indexed, or RGBA images mixed into RGB sets.</li>
        <li><strong>Exact Hash &amp; Filename Collisions:</strong> Finds byte-identical duplicates across nested subfolders.</li>
        <li><strong>Exports:</strong> Download the complete diagnostic report in <strong>CSV</strong>, <strong>JSON</strong>, or <strong>XML</strong> format for tracking or automated cleanup scripts.</li>
      </ul>

      <h2 id="visual-similarity-tab">4. Visual Similarity Search</h2>
      <p>Computes compact perceptual/color-histogram + structural visual signatures for every image in your folder and ranks the nearest visual neighbors to any selected query image using cosine distance.</p>
      <ul>
        <li><strong>What It’s Good For:</strong> Finding visually redundant frames, locating all images shot in a specific lighting condition or camera angle, or mining lookalike hard negatives.</li>
        <li><strong>Actionable Exports:</strong> Export matched neighbor lists directly as <strong>CSV</strong> or <strong>JSON</strong>, or click <strong>Copy Matches to Folder</strong> to isolate all retrieved images into a dedicated subfolder for instant curation or deletion.</li>
      </ul>

      <h2 id="sql-export-tab">5. SQL Metadata Export</h2>
      <p>Serializes dataset manifests, image dimensions, QC blur scores, split assignments, and provenance links into a portable <strong>SQLite database</strong> (or external PostgreSQL/SQLAlchemy connection URL) so analytics teams can query dataset health with standard SQL or BI dashboards.</p>
    `,
  },

  {
    id: 'pipelines-files',
    group: 'Data Engine',
    title: 'Pipelines & Safe File Manager',
    keywords: 'pipeline dag sequential batch rename dry run collision two phase atomic',
    lead: 'Chain Extract → Transform → QC → Split into a repeatable one-click pipeline for single videos or entire folders, and execute zero-risk collision-checked batch renames.',
    html: `
      <h2 id="sequential-pipeline">Configurable 4-Stage Sequential Pipeline</h2>
      <p>Instead of manually running Video Studio, then Image Studio, then QC, then Split on every new batch of footage, the <strong>Pipelines</strong> tab lets you execute all four stages in a single durable background job:</p>
      <ol>
        <li><strong>Stage 1 — Video Extraction:</strong> Choose <strong>Single Video</strong> (browse any file) or <strong>Entire Folder of Videos</strong> (browse any folder). Supports both <strong>Every Nth Frame</strong> and <strong>Target FPS</strong> sampling modes.</li>
        <li><strong>Stage 2 — Image Transform (Toggleable):</strong> Applies Letterbox, Resize, Crop, or Format conversion (JPG/PNG/WebP) with exact inverse-coordinate provenance.</li>
        <li><strong>Stage 3 — Dataset Quality Control (Toggleable):</strong> Scores every frame with Laplacian blur detection and flags/filters below your blur threshold.</li>
        <li><strong>Stage 4 — Train / Val / Test Split (Toggleable):</strong> Builds source-grouped, leakage-free Train/Val/Test splits automatically.</li>
      </ol>
      <p>Every stage output lands cleanly inside your chosen output folder (defaulting inside your active project root) as <code>stage_00_extract/</code>, <code>stage_01_transform/</code>, <code>stage_02_qc/</code>, and <code>stage_03_split/</code>.</p>

      <h2 id="safe-file-manager">Safe Batch File Manager (Two-Phase Dry-Run Rename)</h2>
      <p>Renaming thousands of training images with quick shell scripts is notoriously dangerous: a name collision (e.g., renaming <code>img_2.jpg → img_1.jpg</code> while <code>img_1.jpg</code> still exists) can silently overwrite and destroy irreplaceable training data.</p>
      <h3>How OcuCycle Makes Batch Renaming 100% Safe</h3>
      <ul>
        <li><strong>Mandatory Dry-Run Preview First:</strong> Enter your source folder (via Browse), prefix, suffix, find/replace, or zero-padded numbering rule and click <strong>Preview Dry-Run Plan</strong>. OcuCycle inspects every file, displays an exact <em>Old Name → New Name</em> table, and highlights any potential collision before touching disk.</li>
        <li><strong>Two-Phase Atomic Execution:</strong> When you approve and click <strong>Execute Rename Plan</strong>, OcuCycle first moves files to unique temporary staging UUIDs and only then commits final target names — making mid-batch filename swaps (<code>A ↔ B</code>) impossible to corrupt or overwrite.</li>
        <li><strong>Audit Trail:</strong> Writes a reversible rename manifest JSON so every renamed file can be traced back to its original source filename.</li>
      </ul>
    `,
  },

  /* ========================================================================
     GROUP 3 — SCALE, VERSIONING & CURATION (8 DEDICATED DEEP-DIVE MANUALS)
     ======================================================================== */
  {
    id: 'dataset-catalog',
    group: 'Scale, Versioning & Curation',
    title: 'Dataset Catalog (1M+ Assets)',
    keywords: 'scale explorer catalog million images keyset cursor sqlite wal proxy 720p s3 minio nas virtual mount batch transform extract',
    lead: 'Complete user manual for OcuCycle’s million-scale indexed media catalog — why it exists, when to use it instead of Image Studio, how Virtual Cloud Mounts work, and step-by-step instructions for every panel and drawer.',
    html: `
      <h2 id="catalog-why">1. What Is Dataset Catalog &amp; Why Does It Exist?</h2>
      <p>Normal file browsers and <strong>Image Studio</strong> read files directly off your operating system directory tree. That is fast and simple when you have 50 to 5,000 images in a single folder. However, once a real computer vision project grows to <strong>50,000 – 1,000,000+ images and thousands of videos</strong> spread across nested folders, NAS drives, or S3 buckets, direct filesystem scanning freezes the browser and traditional SQL <code>OFFSET</code> queries slow down linearly as you scroll deeper.</p>
      <p><strong>Dataset Catalog</strong> solves this by maintaining a high-speed, project-isolated database index (SQLite WAL locally, or PostgreSQL 16 in Team mode) of every image and video across your project and attached storage mounts.</p>

      <h2 id="catalog-when">2. When Should You Use Dataset Catalog vs. Image Studio?</h2>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead><tr><th>Use Case</th><th>Use Image Studio</th><th>Use Dataset Catalog</th></tr></thead>
          <tbody>
            <tr><td>Quickly inspecting 200–3,000 extracted frames from one clip</td><td><strong>Best choice</strong> (zero scanning step)</td><td>Optional</td></tr>
            <tr><td>Browsing 20,000 to 1,000,000+ images across nested subfolders</td><td>Slow OS directory scan</td><td><strong>Best choice</strong> (0.45 ms p50 keyset paging @ 1M rows)</td></tr>
            <tr><td>Searching by filename, extension, or folder across the whole project</td><td>Single folder only</td><td><strong>Best choice</strong> (instant indexed search)</td></tr>
            <tr><td>Inspecting 4K/HEVC videos smoothly in a browser via 720p proxies</td><td>Images only</td><td><strong>Best choice</strong> (lazy 720p proxy cache)</td></tr>
            <tr><td>Browsing S3 / MinIO / NAS buckets without downloading terabytes locally</td><td>Local disk only</td><td><strong>Best choice</strong> (Zero-Copy Virtual Mounts)</td></tr>
            <tr><td>Running chunked transforms over 100k filtered images without OOM</td><td>Best for smaller batches</td><td><strong>Best choice</strong> (Chunked Batch Jobs Drawer)</td></tr>
          </tbody>
        </table>
      </div>

      <h2 id="catalog-indexing">3. Streaming Indexer &amp; O(1) Keyset Pagination</h2>
      <ul>
        <li><strong>How Indexing Works:</strong> Clicking <strong>Scan Output</strong> or <strong>Scan Input</strong> walks your folder tree iteratively using <code>os.scandir()</code> in bounded chunks (default 2,500 rows per transaction). It records width, height, file size, extension, parent folder, media type, and file modified time without loading full pixel arrays into RAM.</li>
        <li><strong>Incremental Rescans:</strong> Re-scanning a folder only inserts new files, updates changed files, and optionally prunes deleted files — preserving cached FFprobe video metadata and thumbnails.</li>
        <li><strong>Why Keyset Pagination Never Slows Down:</strong> Instead of running <code>SELECT ... OFFSET 500000</code> (which forces the database to scan and discard 500,000 rows), Dataset Catalog queries <code>WHERE id &gt; :cursor ORDER BY id LIMIT 100</code> using a composite B-Tree index. Jumping to item #900,000 takes <strong>&lt; 1 ms</strong>.</li>
      </ul>

      <h2 id="catalog-filters">4. Navigating Indexed Folders, Filters &amp; Lightbox Proxies</h2>
      <ul>
        <li><strong>Left Sidebar — Indexed Folders Tree:</strong> Automatically groups all scanned files by subfolder path with live file counts. Click any folder to filter the grid strictly to that directory, or click <strong>All Indexed Assets</strong> to view the entire project.</li>
        <li><strong>Search &amp; Media Filter Bar:</strong> Filter in real time by <code>All</code> / <code>Images</code> / <code>Videos</code>, search substrings across filenames or folder paths (e.g., <code>cam_front</code> or <code>night</code>), and step pages smoothly with <strong>Next / Prev</strong> cursors.</li>
        <li><strong>Asset Detail Lightbox &amp; 720p Proxy Toggle:</strong> Click any thumbnail card to open the detail inspector showing full resolution, file size, format, relative path, and cached FFprobe metadata. For heavy 4K/high-bitrate videos that lag in browsers, click <strong>Generate / Switch to 720p Proxy</strong> — OcuCycle transcodes a lightweight browser-friendly MP4 proxy into a bounded LRU disk cache (<code>var/state/cache</code>) without ever altering your original raw video.</li>
      </ul>

      <h2 id="catalog-cloud-mounts">5. Zero-Copy Virtual Cloud &amp; NAS Mounts</h2>
      <p>Instead of copying a 5 TB S3 bucket onto your laptop just to browse what’s inside, open the <strong>Cloud Mounts</strong> drawer in Dataset Catalog:</p>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead><tr><th>Field</th><th>What to Enter</th><th>Example</th></tr></thead>
          <tbody>
            <tr><td><strong>Mount Alias</strong></td><td>Short unique name shown in your catalog folder tree</td><td><code>warehouse-s3</code></td></tr>
            <tr><td><strong>Provider</strong></td><td><code>s3</code> (AWS S3), <code>minio</code> (Self-Hosted MinIO), <code>r2</code> (Cloudflare R2), or <code>local_bucket</code> (NAS/External Drive)</td><td><code>minio</code> or <code>local_bucket</code></td></tr>
            <tr><td><strong>Bucket &amp; Prefix</strong></td><td>Bucket name and optional subfolder prefix to index</td><td><code>my-vision-dataset</code> · <code>cameras/line_01</code></td></tr>
            <tr><td><strong>Endpoint URL / Local Mirror</strong></td><td>Custom S3 endpoint (for MinIO/R2) or mounted local path (for <code>local_bucket</code>)</td><td><code>http://127.0.0.1:9000</code> or <code>/mnt/nas/vision</code></td></tr>
          </tbody>
        </table>
      </div>
      <p>After clicking <strong>Register Mount</strong>, click <strong>Scan Mount</strong> — OcuCycle indexes every object key into your catalog with zero file duplication, letting you search, version, and filter cloud assets right alongside local files.</p>

      <h2 id="catalog-batch">6. Chunked Background Batch Transform &amp; Extract</h2>
      <p>Once you narrow down a slice of your catalog (for example, all 42,000 images in <code>raw_cam_02/</code>), click <strong>Batch Jobs</strong> to submit a bounded-memory background job directly on the active filter slice:</p>
      <ul>
        <li><strong>Batch Transform:</strong> Resize (<code>letterbox</code>, <code>fit</code>, <code>exact</code>), rotate, flip, convert color mode, or re-encode to <code>webp</code>/<code>jpg</code>/<code>png</code> in chunks (e.g., 250 images per chunk) so peak RAM stays flat even on 500,000 images.</li>
        <li><strong>Batch Video Extract:</strong> Extract frames across hundreds of indexed videos using <code>Every Nth Frame</code> or <code>Target FPS</code> into one organized output root.</li>
      </ul>

      <h2 id="catalog-walkthrough">7. Step-by-Step Walkthrough</h2>
      <ol>
        <li>Switch to your target project in the top header and open <strong>Data Engine → Dataset Catalog</strong>.</li>
        <li>Click <strong>Scan Output</strong> (or run <code>vision scan --dir ./data/output/my_dataset</code> from terminal).</li>
        <li>Wait for the scan badge to turn green — notice total indexed images, videos, and folder tree counts populate immediately.</li>
        <li>Click a folder in <strong>Indexed Folders</strong> or type a keyword in the search bar to verify instant cursor-based filtering.</li>
        <li>Click any image/video card to open the Lightbox and inspect dimensions or toggle the 720p video proxy.</li>
        <li><em>(Prerequisite for Split Versioning &amp; Embeddings):</em> Now that your assets are indexed in the Catalog, both <strong>Split Versioning</strong> and <strong>Visual Embeddings</strong> can operate on them instantly!</li>
      </ol>
    `,
  },

  {
    id: 'dataset-versioning',
    group: 'Scale, Versioning & Curation',
    title: 'Split Versioning & Composite Snapshots',
    keywords: 'split versioning composite snapshot train val test auto partition evolve single split sql diff jsonl export freeze benchmark',
    lead: 'An in-depth guide to independent Train/Val/Test split versioning, SQL-native version diffs, and immutable SHA-256 Composite Snapshots — why they are critical for honest ML benchmarking and exactly how to use every control.',
    html: `
      <div class="docs-cards-grid">
        <button type="button" class="docs-quick-card" data-doc-jump="pipeline-versioning">
          <strong>Sub-Tab 2: Pipeline DAG Versioning →</strong>
          <span>Version preprocessing configs, diff stage parameters, and roll back in 1 click.</span>
        </button>
        <button type="button" class="docs-quick-card" data-doc-jump="git-vision-vcs">
          <strong>Sub-Tab 3 &amp; 4: Git VisionVCS &amp; Multi-Cam Episodes →</strong>
          <span>Git-style commits, branches, semantic IoU diffs, 3-way merges &amp; robotics episodes.</span>
        </button>
      </div>

      <h2 id="why-split-versioning">1. What Is Independent Split Versioning &amp; Why Does It Matter?</h2>
      <p>In real computer vision development, <strong>your training set changes every week, while your validation and test sets must stay strictly frozen</strong>. Imagine this classic ML failure:</p>
      <ul>
        <li>In Week 1, you train Model v1 on 10,000 images (<code>70% train / 20% val / 10% test</code>) and get <code>mAP = 0.74</code>.</li>
        <li>In Week 2, you collect 5,000 hard nighttime frames and re-run a naive 70/20/10 random split over all 15,000 images.</li>
        <li>Now your <code>val</code> and <code>test</code> sets contain completely different images than Week 1! When Model v2 scores <code>mAP = 0.79</code>, <strong>you have no idea whether your model actually improved or if the new validation split just happened to be easier</strong> — AND images that used to be in <code>test</code> may have leaked into <code>train</code>!</li>
      </ul>
      <p><strong>Independent Split Versioning</strong> solves this permanently by giving <code>train</code>, <code>val</code>, and <code>test</code> their own independent, immutable version pointers: <code>train@v1</code>, <code>train@v2</code>, <code>train@v3</code>, while keeping <code>val@v1</code> and <code>test@v1</code> locked forever.</p>

      <h2 id="when-to-use-splits">2. When Should You Use Split Versioning &amp; Composite Snapshots?</h2>
      <ul>
        <li><strong>Iterative Data Collection:</strong> Every sprint when you add newly labeled frames or hard-mined video frames to <code>train</code> while benchmarking fairly against a frozen golden <code>val@v1</code> and <code>test@v1</code>.</li>
        <li><strong>Hard-Negative / Edge-Case Audits:</strong> When you want to know <em>exactly</em> which 412 images were added or removed between <code>train@v2</code> and <code>train@v3</code> that caused a sudden recall jump.</li>
        <li><strong>Regulated / Team Reproducibility:</strong> When a teammate, auditor, or production CI job needs to reproduce the exact training dataset from 3 months ago down to the cryptographic SHA-256 hash — without storing 5 duplicate 100 GB folders on disk.</li>
        <li><strong>Split Versioning vs. Git VisionVCS:</strong> Use <strong>Split Versioning &amp; Composite Snapshots</strong> when managing split membership (which images belong to train/val/test) directly from your 1M+ Dataset Catalog; use <a href="#git-vision-vcs" data-doc-jump="git-vision-vcs">Git-Style VisionVCS</a> when branching/merging bounding-box &amp; polygon annotations across teammates.</li>
      </ul>

      <h2 id="auto-partition-panel">3. Auto-Partition Catalog (70 / 20 / 10)</h2>
      <p>Located in <strong>Dataset Versioning → Dataset Splits</strong> (top-left card on the right panel). Use this when starting a brand-new versioned dataset from scratch:</p>
      <ul>
        <li><strong>Catalog Subfolder:</strong> Leave blank to partition all indexed images in <code>output/</code>, or enter a specific catalog subfolder (e.g., <code>coco128</code> or <code>warehouse_batch_01</code>).</li>
        <li><strong>Snapshot Tag:</strong> Give your initial baseline a memorable tag (e.g., <code>release-v1</code> or <code>baseline-q1</code>).</li>
        <li><strong>What Clicking "Partition &amp; Snapshot" Does:</strong> Streams indexed catalog records deterministically into three independent initial split versions — <code>train@v1</code> (70%), <code>val@v1</code> (20%), and <code>test@v1</code> (10%) — computes a SHA-256 content hash for each split, and automatically pins them together into your first Composite Snapshot (<code>release-v1</code>).</li>
      </ul>

      <h2 id="evolve-single-split">4. Evolving a Single Split Independently (<code>train@vN</code>)</h2>
      <p>Located in the top-right card labeled <strong>Evolve Single Split Independently</strong>. This is the core power feature for iterative ML teams:</p>
      <ul>
        <li><strong>Split Dropdown (<code>train</code> / <code>val</code> / <code>test</code>):</strong> Select <em>only</em> the split you want to upgrade — typically <code>train</code>.</li>
        <li><strong>Folder in <code>output/</code>:</strong> Enter the indexed catalog folder containing your updated training pool (e.g., <code>train_pool_v2</code> containing both your original training data plus newly mined hard frames).</li>
        <li><strong>Change Notes:</strong> Record why this version was minted (e.g., <em>"Added 500 rain &amp; low-light hard frames from Side-by-Side Compare"</em>).</li>
        <li><strong>Click "Mint New train@vN Version":</strong> OcuCycle creates immutable <code>train@v2</code> with its own SHA-256 content hash while leaving <code>val@v1</code> and <code>test@v1</code> completely untouched!</li>
      </ul>

      <h2 id="sql-split-diff">5. SQL-Native Split Version Diff</h2>
      <p>Located directly below the split evolution cards under <strong>SQL-Native Split Version Diff</strong>:</p>
      <ul>
        <li>Select any older split version in <strong>From version...</strong> (e.g., <code>train@v1 (128 items)</code>) and any newer version in <strong>To version...</strong> (e.g., <code>train@v2 (210 items)</code>).</li>
        <li>Click <strong>Compute Diff</strong>. OcuCycle executes a fast SQL set-difference query across the indexed catalog rows — even across hundreds of thousands of items — and displays four exact counters:
          <ul>
            <li><strong style="color:#059669;">+ Added:</strong> Assets present in the newer version that were not in the older version.</li>
            <li><strong style="color:#e11d48;">- Removed:</strong> Assets pruned or dropped since the older version (e.g., blurry images removed by QC).</li>
            <li><strong style="color:#d97706;">~ Modified:</strong> Same path whose underlying file content/metadata hash changed.</li>
            <li><strong>Unchanged:</strong> Identical assets preserved across both versions.</li>
          </ul>
        </li>
      </ul>

      <h2 id="composite-snapshots">6. Reproducible Composite Snapshots &amp; JSONL Export</h2>
      <p>What is a <strong>Composite Snapshot</strong>? Think of it as a <strong>locked release recipe</strong> that pins together one exact version of <code>train</code>, one exact version of <code>val</code>, and one exact version of <code>test</code> into a single immutable, cryptographically signed artifact:</p>
      <div class="code-card">
        <div class="code-card-head"><span>Example Composite Snapshot Evolution</span><button type="button" class="copy-btn" data-copy-code>Copy</button></div>
        <pre><code>snap-v1 (sha256:9a4f1c2b...)  =  { train@v1 (10,000),  val@v1 (2,000),  test@v1 (1,000) }
snap-v2 (sha256:3e8d71a0...)  =  { train@v2 (14,500),  val@v1 (2,000),  test@v1 (1,000) }  # Frozen val/test!
snap-v3 (sha256:c10b44f9...)  =  { train@v3 (18,200),  val@v2 (2,400),  test@v1 (1,000) }  # Expanded val, frozen test!</code></pre>
      </div>
      <ul>
        <li><strong>+ Pin Latest Splits as Snapshot:</strong> Click this button after evolving any individual split (e.g., after minting <code>train@v2</code>). OcuCycle freezes the current latest pointers of <code>train</code>, <code>val</code>, and <code>test</code> into a new immutable snapshot (<code>snap-v2</code>) with a combined SHA-256 fingerprint (<code>snapshot_hash</code>) that you can log directly into MLflow, Weights &amp; Biases, or your model card.</li>
        <li><strong>Export JSONL:</strong> Click <strong>Export JSONL</strong> on any historical snapshot to write a clean, self-contained manifest directory (<code>output/snapshots/&lt;tag&gt;/</code>) containing exact file paths, split assignments, dimensions, and hashes ready for PyTorch, RF-DETR, Hugging Face, or WebDataset sharding — without duplicating gigabytes of images.</li>
      </ul>

      <h2 id="split-walkthrough">7. Complete Step-by-Step Walkthrough</h2>
      <ol>
        <li><strong>Prerequisite:</strong> First scan your image folders in <a href="#dataset-catalog" data-doc-jump="dataset-catalog">Dataset Catalog</a> so they exist in the project catalog index.</li>
        <li>Open <strong>Data Engine → Dataset Versioning</strong> (defaults to the <strong>Dataset Splits</strong> sub-tab).</li>
        <li>Under <strong>Create Versioned Dataset</strong> (left panel), enter a name like <code>Defect Inspection</code> and click <strong>Create Dataset</strong>, then click it in the list to open it.</li>
        <li>In <strong>Auto-Partition Catalog (70 / 20 / 10)</strong>, type your indexed subfolder (e.g., <code>coco128</code>), set tag <code>release-v1</code>, and click <strong>Partition &amp; Snapshot</strong>. You now have <code>train@v1</code>, <code>val@v1</code>, <code>test@v1</code>, and snapshot <code>release-v1</code>.</li>
        <li>Later, extract more frames into a folder (e.g., <code>coco128_v2</code>), scan it in Dataset Catalog, and return here.</li>
        <li>In <strong>Evolve Single Split Independently</strong>, keep split set to <code>train</code>, enter <code>coco128_v2</code>, write a change note, and click <strong>Mint New train@vN Version</strong> → creates <code>train@v2</code> while keeping <code>val@v1</code> &amp; <code>test@v1</code> frozen.</li>
        <li>In <strong>SQL-Native Split Version Diff</strong>, pick <code>train@v1 → train@v2</code> and click <strong>Compute Diff</strong> to inspect exact added/removed counts.</li>
        <li>Under <strong>Reproducible Composite Snapshots</strong>, click <strong>+ Pin Latest Splits as Snapshot</strong> to freeze <code>(train@v2, val@v1, test@v1)</code>, then click <strong>Export JSONL</strong> to hand off the exact reproducible manifest to your trainer.</li>
      </ol>
    `,
  },

  {
    id: 'pipeline-versioning',
    group: 'Scale, Versioning & Curation',
    title: 'Pipeline DAG Versioning & Rollback',
    keywords: 'pipeline dag versioning config diff rollback lineage tracked run history immutable revision',
    lead: 'Track every change to your preprocessing pipeline configurations (resize size, blur thresholds, tiling, augmentations) as immutable versions with side-by-side config diffs and 1-click rollback.',
    html: `
      <h2 id="why-pipeline-versioning">1. Why Version Your Data Pipelines?</h2>
      <p>Two models trained on the <em>exact same raw images</em> can produce wildly different accuracy if someone quietly changed the preprocessing pipeline from <code>letterbox 640×640, blur_threshold=15</code> to <code>center_crop 512×512, blur_threshold=45</code>. Without pipeline versioning, teams spend days debugging "mystery" accuracy drops that were actually caused by an untracked preprocessing parameter change.</p>
      <p>Located in <strong>Dataset Versioning → Pipeline DAGs</strong>, this engine treats your pipeline definitions as immutable, numbered revisions (<code>v1</code>, <code>v2</code>, <code>v3</code>).</p>

      <h2 id="when-to-use-pipeline-ver">2. When Should You Use It?</h2>
      <ul>
        <li>When tuning preprocessing recipes (e.g., testing <code>640×640</code> vs. <code>1024×1024</code> letterbox or raising Laplacian blur filtering) across multiple training runs.</li>
        <li>When a team shares a standard ingestion pipeline and wants an auditable trail of every parameter change plus instant rollback if a new setting hurts downstream mAP.</li>
      </ul>

      <h2 id="pipeline-controls">3. Controls &amp; Capabilities Explained</h2>
      <ul>
        <li><strong>Commit Immutable Pipeline Version:</strong> Enter a pipeline name (e.g., <code>traffic_prep_dag</code>), version notes (e.g., <em>"Switched resize to 1024 letterbox"</em>), and your JSON stage definition (list of stages, parameters, and dependencies). Clicking <strong>Commit Version</strong> hashes the config and creates the next immutable revision (<code>v1</code>, <code>v2</code>, ...).</li>
        <li><strong>Version Lineage &amp; Config Diff:</strong> Select any two historical revisions of a pipeline and click <strong>Diff Versions</strong> to highlight every added, removed, or modified stage parameter side by side.</li>
        <li><strong>1-Click Safe Rollback:</strong> Notice <code>v3</code> degraded recall? Click <strong>Rollback to v2</strong>. OcuCycle never deletes history — instead, it creates a new active revision (<code>v4</code>) whose exact configuration matches <code>v2</code>, preserving a clean, auditable linear history.</li>
        <li><strong>Tracked Run History:</strong> Click <strong>Execute Version</strong> to record each execution against the exact pipeline revision ID, timestamp, status, and output artifact path.</li>
      </ul>

      <h2 id="pipeline-walkthrough">4. Step-by-Step Walkthrough</h2>
      <ol>
        <li>Open <strong>Dataset Versioning → Pipeline DAGs</strong>.</li>
        <li>Under <strong>Commit Immutable Pipeline Version</strong>, name your pipeline <code>factory_prep</code>, keep or edit the JSON stages, add note <code>Initial 640px letterbox baseline</code>, and click <strong>Commit Pipeline Version</strong> (creates <code>v1</code>).</li>
        <li>Edit the JSON config (e.g., change <code>width</code>/<code>height</code> to <code>1024</code> or <code>blur_threshold</code> to <code>30</code>), update notes, and commit again (creates <code>v2</code>).</li>
        <li>Select the pipeline in <strong>Registered Pipelines</strong>, compare <code>v1 → v2</code> to verify the exact parameter diff, and test <strong>Rollback</strong> to restore <code>v1</code> cleanly as <code>v3</code>.</li>
      </ol>
    `,
  },

  {
    id: 'git-vision-vcs',
    group: 'Scale, Versioning & Curation',
    title: 'Git-Style VisionVCS & Multi-Cam Episodes',
    keywords: 'visionvcs git stage cas commit branch tag merge conflict semantic diff iou missing null background checkout revert reset multi camera episode robotics av skew',
    lead: 'Full Git semantics engineered specifically for computer vision datasets and annotations — plus temporally aligned Multi-Camera Synchronized Episodes for robotics and autonomous vehicles.',
    html: `
      <h2 id="what-is-visionvcs">1. What Is Git-Style VisionVCS &amp; How Does It Avoid Copying Gigabytes?</h2>
      <p>Standard Git collapses when you try to commit 50 GB of images and 100 MB COCO JSON files: binary diffs explode repository size, and text-line diffs cannot understand whether two annotators slightly shifted a bounding box or changed a class label.</p>
      <p><strong>VisionVCS</strong> (located in <strong>Dataset Versioning → Git Dataset VCS</strong>) combines a <strong>Content-Addressed Storage (CAS) blob store</strong> (hashing every image by BLAKE3/SHA-256 so each unique image is stored only <em>once</em> across 100 commits and branches) with a <strong>computer-vision-aware annotation tree</strong>.</p>

      <h2 id="vcs-stage-commit">2. Stage &amp; Atomic CAS Commit</h2>
      <ul>
        <li><strong>Stage Directory (<code>INDEX</code>):</strong> Enter a subfolder in <code>output/</code> (or leave blank to stage all of <code>output/</code>), choose an optional split tag (<code>train</code> / <code>val</code> / <code>test</code>), and click <strong>Stage Directory</strong>. OcuCycle hashes every media file into CAS and populates your staging area (<code>INDEX</code>).</li>
        <li><strong>Atomic Commit:</strong> Enter a commit message (e.g., <em>"Curated Q4 warehouse frames + SAM2 masks"</em>) and click <strong>Commit Staged Changes</strong>. In Team Server mode, your signed-in email is automatically stamped as the commit <code>author</code>! Commits are atomic (~3.44 ms) and immutable.</li>
      </ul>

      <h2 id="vcs-branches-tags">3. Branches, Immutable Release Tags &amp; Team Collaboration</h2>
      <ul>
        <li><strong>Branches (<code>main</code>, <code>exp/relabel</code>):</strong> Create isolated branches so Engineer A can clean night footage while Engineer B edits bounding boxes on a separate branch — neither overwrites the other’s workspace.</li>
        <li><strong>Immutable Tags (<code>v1.0.0</code>, <code>prod-2026-03</code>):</strong> Freeze production training milestones permanently. Tags cannot be silently moved, guaranteeing every published model traces back to an exact dataset snapshot.</li>
      </ul>

      <h2 id="vcs-ontology-coco">4. Canonical Ontology &amp; Lossless COCO Round-Trip</h2>
      <p>Import existing COCO JSON annotations straight onto your current branch (<code>POST /api/v1/v3/vcs/annotations/import-coco</code>) and export lossless COCO JSON from any historical commit or tag — preserving class IDs, bounding boxes, polygons, and verified empty-background flags.</p>

      <h2 id="vcs-semantic-diff">5. Semantic Vision Diff (Missing vs. Null + IoU Box Drift)</h2>
      <p>Enter any two refs in <strong>Semantic Diff</strong> (e.g., <code>HEAD~1</code> vs. <code>HEAD</code>, or <code>main</code> vs. <code>exp/relabel</code>, or <code>HEAD</code> vs. <code>INDEX</code>) and click <strong>Run Semantic Diff</strong>. Unlike raw text diffs, VisionVCS understands vision semantics:</p>
      <ul>
        <li><strong>Missing vs. Null Background Distinction:</strong> Explicitly distinguishes an image that has <em>never been labeled yet</em> (<code>missing</code>) from an image a human/VLM explicitly verified has <em>zero objects</em> (<code>null_background</code>) — critical for avoiding false-negative penalties during training!</li>
        <li><strong>Geometric IoU Drift:</strong> Computes exact Intersection-over-Union shifts for edited bounding boxes, flags class-label flips, and counts added vs. deleted boxes per image (benchmarked at <strong>0.94 ms</strong> on Apple M5 Pro).</li>
      </ul>

      <h2 id="vcs-merge-conflicts">6. 3-Way Merge &amp; Annotation Conflict Resolution</h2>
      <p>Switch to <code>main</code>, enter your feature branch name (e.g., <code>exp/relabel</code>), and click <strong>Merge into Current Branch</strong>:</p>
      <ul>
        <li>If only one branch modified an image, VisionVCS merges cleanly (fast-forward or automatic 3-way merge).</li>
        <li>If <em>both</em> branches modified annotations on the exact same image, VisionVCS creates an explicit conflict record and lets you resolve it safely with <strong>Keep Ours</strong>, <strong>Keep Theirs</strong>, or <strong>Union Annotations</strong>.</li>
      </ul>

      <h2 id="vcs-checkout-revert">7. Materializing Checkout, Safe Revert &amp; Audited Reset</h2>
      <ul>
        <li><strong>Materializing Checkout:</strong> Enter any ref (<code>HEAD</code>, <code>v1.0.0</code>, or commit SHA) and an <code>output/</code> subfolder, choose copy/hardlink mode, and click <strong>Checkout</strong> to materialize the exact historical dataset onto disk for training.</li>
        <li><strong>Safe Revert &amp; Audited Reset:</strong> Undo a bad commit safely with an inverse <strong>Revert</strong> commit (preserving history), or perform an audited branch <strong>Reset</strong> directly from the Commit Ancestry Log.</li>
      </ul>

      <h2 id="multicam-episodes">8. Multi-Camera Synchronized Episodes (Robotics &amp; Autonomous Vehicles)</h2>
      <p>Located in <strong>Dataset Versioning → Multi-Cam Episodes</strong>. In robotics and self-driving stacks, a single moment in time is captured simultaneously by multiple cameras (e.g., <code>cam_front</code>, <code>cam_left</code>, <code>cam_wrist</code>) at slightly jittered timestamps.</p>
      <ul>
        <li><strong>Why You Need It:</strong> Splitting individual camera frames randomly puts <code>cam_front</code> at <code>t=12.0s</code> in <code>train</code> and <code>cam_left</code> at <code>t=12.0s</code> in <code>val</code> — massive temporal &amp; multi-view leakage!</li>
        <li><strong>How to Use It:</strong> Paste or load your multi-camera timestamp spec JSON, set <strong>Max Skew (ms)</strong> (e.g., <code>50 ms</code>), and click <strong>Create Synchronized Episode</strong>. OcuCycle aligns cross-camera frames within your skew tolerance, lets you run <strong>Leakage-Free Episode Splits</strong> (keeping every camera and frame of an episode in the same split), and provides 1-click <strong>Stage Episode to VisionVCS</strong>.</li>
      </ul>
    `,
  },

  {
    id: 'embeddings-oneshot',
    group: 'Scale, Versioning & Curation',
    title: 'Visual Embeddings, PCA Map & Leakage Audit',
    keywords: 'embeddings fiftyone pca scatter cluster map cosine visual search duplicate near duplicate cross split data leakage matrix openclip',
    lead: 'Explore your dataset visually in 2D semantic space, find hidden near-duplicates, search by visual example, and catch silent train/val/test leakage before spending GPU hours training.',
    html: `
      <div class="docs-cards-grid">
        <button type="button" class="docs-quick-card" data-doc-jump="oneshot-vlm">
          <strong>Sub-Tab 2: One-Shot Visual Exemplar + VLM Judge →</strong>
          <span>Draw 1 box around a niche object, let SAM propose + VLM filter, and export clean RF-DETR/YOLO datasets.</span>
        </button>
        <button type="button" class="docs-quick-card" data-doc-jump="curation-post-training">
          <strong>Related: SemDeDup Coreset Curation →</strong>
          <span>Use these exact embeddings to automatically prune redundant easy clusters while keeping rare tail scenes.</span>
        </button>
      </div>

      <h2 id="emb-what-why">1. What Are Visual Embeddings &amp; Why Do You Need Them?</h2>
      <p>When you have 5,000 or 500,000 images, filenames tell you nothing about what’s inside. You might accidentally have 30% redundant static frames, a batch of corrupted night images, or near-identical frames sitting in both <code>train/</code> and <code>test/</code>.</p>
      <p>OcuCycle’s <strong>Embeddings &amp; One-Shot → Embeddings &amp; Leakage</strong> studio converts every image into a compact mathematical feature vector (an <strong>embedding</strong>) where visually and semantically similar images live close together in vector space — unlocking FiftyOne-class visual dataset intelligence 100% locally.</p>

      <h2 id="emb-indexing">2. Step 1: Indexing Embeddings (OpenCLIP vs. Offline Fast Backend)</h2>
      <p>Before running PCA maps, similarity searches, or leakage checks, click <strong>Index Embeddings</strong> at the top of the panel:</p>
      <ul>
        <li><strong>OpenCLIP Backend (<code>open-clip-torch</code> installed):</strong> Extracts rich semantic vision-language embeddings (understands objects, scenes, lighting, and semantics).</li>
        <li><strong>Deterministic Fast Offline Backend (Always Available):</strong> If OpenCLIP is not installed, OcuCycle automatically runs a fast, zero-download spatial color + texture + edge-gradient embedding extractor so similarity search, duplicate clustering, and leakage audits work instantaneously on CPU without downloading multi-GB weights.</li>
      </ul>
      <p>All vectors are stored cleanly inside your project’s catalog database so subsequent searches and charts load in milliseconds.</p>

      <h2 id="emb-pca-map">3. Reading the 2D Embedding Cluster Map (PCA)</h2>
      <p>The <strong>2D Embedding Cluster Map (PCA)</strong> projects your high-dimensional image vectors down onto a 2D scatter plot colored by folder/split:</p>
      <ul>
        <li><strong>Tight Islands / Clusters:</strong> Represent visually repetitive camera setups, lighting conditions, or object classes (e.g., indoor warehouse vs. outdoor parking lot).</li>
        <li><strong>Isolated Outlier Dots (Far from any cluster):</strong> Usually corrupt renders, accidental lens-cap dark frames, camera glitches, or rare edge-case scenes you should inspect immediately!</li>
        <li><strong>Overlapping Split Colors:</strong> If <code>val</code> dots sit directly on top of dense <code>train</code> dots, run the Cross-Split Leakage Audit below to verify whether near-identical frames crossed splits.</li>
      </ul>

      <h2 id="emb-cosine-search">4. Cosine Visual Search (Find Similar Images)</h2>
      <p>Enter any anchor image’s relative path in <code>output/</code> (or click a point/example from your catalog), set <strong>Top-K</strong> (e.g., <code>12</code>), and click <strong>Search Similar</strong>:</p>
      <ul>
        <li><strong>When to Use It:</strong> Suppose your detector just failed on one tricky glare/rain frame. Paste that frame into <strong>Cosine Visual Search</strong> to instantly retrieve the 50 most visually similar frames in your dataset so you can prioritize labeling them (visual active learning!).</li>
        <li><strong>Score Interpretation:</strong> Cosine similarity ranges from <code>0.0</code> to <code>1.0</code>. Scores of <code>0.99+</code> are exact/near-exact duplicates; <code>0.90–0.98</code> are same-scene/same-camera frames; <code>0.75–0.89</code> share lighting, angle, or object structure.</li>
      </ul>

      <h2 id="emb-duplicates">5. Exact &amp; Near-Duplicate Clusters</h2>
      <p>Set your similarity threshold (default <code>0.95</code>) and click <strong>Find Duplicates</strong>. OcuCycle groups redundant images into connected clusters so you see exact duplicate pairs and bursts of identical video frames:</p>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead><tr><th>Threshold</th><th>What It Catches</th><th>When to Use</th></tr></thead>
          <tbody>
            <tr><td><code>0.99 – 1.00</code></td><td>Exact copies &amp; re-compressed JPEG duplicates</td><td>Mandatory first pass on every dataset</td></tr>
            <tr><td><code>0.94 – 0.98</code></td><td>Consecutive video frames &amp; near-identical static camera shots</td><td>Recommended before training to cut dataset size &amp; prevent overfitting</td></tr>
            <tr><td><code>0.88 – 0.93</code></td><td>Broader scene-level similarity (same background / angle)</td><td>Use when building compact diverse coresets</td></tr>
          </tbody>
        </table>
      </div>

      <h2 id="emb-leakage">6. Cross-Split Data Leakage Audit Matrix</h2>
      <p>Data leakage happens when identical or near-identical images end up in both <code>train</code> and <code>val</code>/<code>test</code> — causing your model to memorize validation images and report artificially inflated <code>98% mAP</code> that collapses to <code>65%</code> in production.</p>
      <ol>
        <li>Set your leakage similarity threshold (e.g., <code>0.95</code>) and click <strong>Run Leakage Audit</strong>.</li>
        <li>OcuCycle cross-compares every pair across your splits/folders (<code>train ↔ val</code>, <code>train ↔ test</code>, <code>val ↔ test</code>) and prints an exact <strong>Leakage Matrix</strong> plus the list of offending image pairs with their similarity scores.</li>
        <li>Fix any detected leakage before training by removing the duplicated items or re-splitting with source-grouped anti-leakage in <a href="#dataset-qc" data-doc-jump="dataset-qc">Dataset &amp; QC</a>.</li>
      </ol>
    `,
  },

  {
    id: 'oneshot-vlm',
    group: 'Scale, Versioning & Curation',
    title: 'One-Shot Visual Exemplar + VLM Judge',
    keywords: 'one shot visual exemplar prompting sam 3.1 sam 2 vlm judge qwen 3.8 gpt-4o gemini ollama negative lookalike rf-detr yolo student distillation canvas',
    lead: 'Complete guide to auto-labeling niche, proprietary, or hard-to-describe objects from a single reference box using the 3-stage Proposer (SAM) → Judge (Multimodal VLM) → Student (RF-DETR / YOLO) pipeline.',
    html: `
      <h2 id="oneshot-why">1. Why Standard Text Prompts Fail on Niche Objects</h2>
      <p>Zero-shot text detectors (like Grounding DINO) work great for common words like <code>"person"</code> or <code>"car"</code>, but they fail miserably when you need to label a <strong>proprietary factory circuit defect</strong>, a <strong>specific brand of surgical valve</strong>, a <strong>custom gym weight plate</strong>, or an <strong>unusual agricultural pest</strong> that text cannot unambiguously describe.</p>
      <p><strong>One-Shot Visual Exemplar + VLM Judge</strong> (located in <strong>Embeddings &amp; One-Shot → One-Shot + VLM Judge</strong>) solves this by showing the AI <em>one visual picture of your exact target object</em> instead of guessing words.</p>

      <h2 id="oneshot-architecture">2. The 3-Stage Proposer → Judge → Student Architecture</h2>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead><tr><th>Stage</th><th>Engine</th><th>What It Does</th></tr></thead>
          <tbody>
            <tr><td><strong>Stage 1: The Proposer</strong></td><td>SAM 3.1 / SAM 2 (Visual Exemplar)</td><td>Conditions on your 1–3 cropped reference boxes and scans every target image in your unlabeled folder to propose candidate bounding boxes &amp; masks with high recall.</td></tr>
            <tr><td><strong>Stage 2: The Judge</strong></td><td>Multimodal VLM (BYOM: Qwen-VL, vLLM, Ollama, OpenAI, Gemini)</td><td>Receives each target image with numbered candidate boxes overlaid alongside your positive reference crop (and optional negative lookalike crops), returning a strict JSON list of verified box IDs while throwing away false positives.</td></tr>
            <tr><td><strong>Stage 3: The Student</strong></td><td>Clean RF-DETR / YOLO Export</td><td>Exports your human-reviewed, VLM-verified boxes into clean COCO JSON (for RF-DETR) or YOLO TXT datasets so you fine-tune a tiny, 100 FPS edge detector without running heavy SAM + VLM models in production!</td></tr>
          </tbody>
        </table>
      </div>

      <h2 id="oneshot-stage1">3. Stage 1: Drawing Positive &amp; Negative Exemplars on the Canvas</h2>
      <ol>
        <li>Open <strong>Embeddings &amp; One-Shot → One-Shot + VLM Judge</strong>.</li>
        <li>Pick a clear reference image from your project on the <strong>Interactive Reference Box Picker Canvas</strong>.</li>
        <li>Select <strong>Positive Box (Green)</strong> and click-drag a tight bounding box around your target object (e.g., your custom SKU or defect). If your object looks very different from the front vs. side, draw <strong>2 or 3 positive boxes</strong> (few-shot) — or enter an already cropped reference path in the <em>Positive Exemplar Path</em> field.</li>
        <li><em>Optional but High-Impact:</em> Switch to <strong>Negative Lookalike Box (Red)</strong> (or provide a <em>Negative Exemplar Path</em> like <code>exemplars/wall_clock.jpg</code>) to explicitly show the VLM Judge what lookalike object it must <strong>never</strong> label!</li>
        <li>Specify your <strong>Target Folder</strong> in <code>output/</code> containing the unlabeled images to scan (leave blank to scan all of <code>output/</code>), plus your target <strong>Class Name</strong> (e.g., <code>custom_weight_plate</code>).</li>
      </ol>

      <h2 id="oneshot-stage2">4. Stage 2: Configuring Your BYOM Multimodal VLM Judge</h2>
      <p>OcuCycle never locks you into one paid cloud API — connect whichever multimodal VLM you prefer:</p>
      <ul>
        <li><strong>Local vLLM / SGLang / OpenAI-Compatible (Recommended for Privacy &amp; Cost):</strong> Point Endpoint URL to e.g. <code>http://127.0.0.1:8000/v1</code> and Model to e.g. <code>Qwen/Qwen2.5-VL-7B-Instruct</code> or <code>Qwen/Qwen3.8-27B-VL</code>.</li>
        <li><strong>Local Ollama:</strong> Point to <code>http://127.0.0.1:11434/v1</code> with <code>qwen2.5vl</code> or <code>llama3.2-vision</code>.</li>
        <li><strong>Cloud APIs (OpenAI / Gemini):</strong> Supply your API key to use <code>gpt-4o</code> or <code>gemini-2.5-pro</code> as an ultra-strict judge.</li>
        <li><strong>Offline Heuristic Verification Mode:</strong> Works with zero external VLM server for fast local smoke-testing and visual similarity verification.</li>
      </ul>

      <h2 id="oneshot-stage3">5. Stage 3: Reviewing Proposals &amp; Exporting Clean Student Datasets</h2>
      <ol>
        <li>Click <strong>Run One-Shot Proposer + VLM Judge</strong>.</li>
        <li>Inspect the interactive <strong>Verified Detections Gallery</strong>: green boxes passed the VLM Judge; rejected false positives are shown with the Judge’s rejection reason so you can audit accuracy at a glance.</li>
        <li>Toggle any individual box manually if needed (human-in-the-loop override).</li>
        <li>Choose your target student format (<strong>COCO JSON for RF-DETR / RT-DETR</strong> or <strong>YOLO TXT format</strong>) and click <strong>Export Reviewed Student Dataset</strong>. Your clean training split is written directly into <code>output/</code> ready to train a fast local student detector!</li>
      </ol>

      <h2 id="oneshot-tips">6. Practical Field Tips for 95%+ Labeling Precision</h2>
      <ul>
        <li><strong>Pick a Canonical Shot:</strong> Use a sharp, well-lit, unoccluded reference object at a typical viewing angle.</li>
        <li><strong>Set Proposer Threshold Loose, Let the Judge Filter:</strong> Keep the Stage 1 Proposer confidence threshold slightly low (<code>0.20–0.30</code>) so SAM never misses valid instances — then let the Stage 2 VLM Judge eliminate junk proposals.</li>
        <li><strong>Always Supply Negative Lookalikes for Confusable Scenes:</strong> Showing one negative example (e.g., a round wall clock vs. a round weight plate) routinely cuts false positives by 70–90%.</li>
      </ul>
    `,
  },

  {
    id: 'curation-post-training',
    group: 'Scale, Versioning & Curation',
    title: 'Shards, Curation, PII & Distribution Charts',
    keywords: 'curation shards webdataset tar cas blob fsck gc motion gated keyframe semdedup coreset pii redaction face plate sha256 receipt weighted mixture slice histograms brightness resolution aspect ratio charts',
    lead: 'Deep-dive guide to every pre-training curation engine in Curation & Post-Training — Content-Addressed Blobs, WebDataset .tar Shards, Motion-Gated Keyframes, SemDeDup Coresets, PII Redaction, Weighted Mixtures, and how to read every Slice Histogram curation chart.',
    html: `
      <div class="docs-cards-grid">
        <button type="button" class="docs-quick-card" data-doc-jump="post-training-sft-rlhf">
          <strong>Next: Post-Training (SFT, Blind Elo RLHF-V &amp; GRPO) →</strong>
          <span>Compile Qwen-VL/ShareGPT SFT JSONL, run Blind Elo preference arenas, score GRPO rollouts &amp; scale accelerators.</span>
        </button>
        <button type="button" class="docs-quick-card" data-doc-jump="model-evaluation">
          <strong>Moved: Post-Training Audits &amp; Parity →</strong>
          <span>Label Noise, Slice Regression, Temporal Flicker &amp; INT8 Quantization Parity now live under Model Evaluation.</span>
        </button>
      </div>

      <h2 id="cas-blobs">1. Content-Addressed Blob Store (<code>Ingest</code>, <code>fsck</code>, <code>GC</code>)</h2>
      <p>Located in <strong>Curation &amp; Post-Training → WebDataset Shards &amp; Blobs</strong>.</p>
      <ul>
        <li><strong>Why It Exists:</strong> Large vision labs constantly duplicate images across experiments. A Content-Addressed Storage (CAS) store hashes every image with <strong>BLAKE3 / SHA-256</strong> and stores each unique file once under its cryptographic hash.</li>
        <li><strong>Ingest Blobs:</strong> Point to a folder in <code>output/</code> and click <strong>Ingest to CAS</strong> to deduplicate raw media into your project’s content-addressed object store.</li>
        <li><strong>Run <code>fsck</code> (Integrity Check):</strong> Re-hashes every stored blob on disk to guarantee zero silent disk corruption or truncated files before launching an expensive multi-day training run.</li>
        <li><strong>Run <code>GC</code> (Garbage Collection):</strong> Safely identifies unreferenced orphan blobs (dry-run by default so you inspect reclaimable MB before deleting anything).</li>
      </ul>

      <h2 id="webdataset-shards">2. WebDataset <code>.tar</code> Shards &amp; Columnar Indexes</h2>
      <p><strong>Why Loose JPEGs Starve GPUs:</strong> Reading 500,000 tiny individual JPEG files over Linux ext4, macOS APFS, or NFS triggers millions of random disk seeks and metadata syscalls — leaving $30,000 GPUs sitting idle at 20% utilization waiting for the DataLoader.</p>
      <p><strong>How WebDataset Sharding Fixes It:</strong> Packs your images + paired JSON metadata into sequential <code>.tar</code> archive shards (e.g., <code>train-000000.tar</code>, <code>train-000001.tar</code>) alongside <strong>Parquet</strong>, <strong>CSV</strong>, and <strong>SQLite</strong> shard manifests — delivering <strong>1,658.67 MB/s</strong> sequential disk streaming into PyTorch/WebDataset loaders.</p>
      <h3>How to Use It</h3>
      <ol>
        <li>Enter your <strong>Source Folder</strong> in <code>output/</code> (blank = all), <strong>Output Shard Folder</strong> (e.g., <code>webdataset_shards_v1</code>), <strong>Split Label</strong> (<code>train</code> / <code>val</code> / <code>test</code>), and <strong>Max Samples / Shard</strong> (e.g., <code>1000</code>).</li>
        <li>Click <strong>Pack WebDataset Shards</strong>. OcuCycle writes deterministic <code>.tar</code> archives plus a Parquet/CSV/SQLite catalog index ready for immediate distributed training.</li>
      </ol>

      <h2 id="motion-gated-sampler">3. Motion-Gated &amp; Sharpness Video Keyframe Sampler</h2>
      <p>Located in <strong>Curation &amp; Post-Training → Curation, PII &amp; Mixtures</strong>.</p>
      <ul>
        <li><strong>When to Use It:</strong> Security CCTV, dashcams at red lights, factory conveyors during idle pauses, or drone hover footage — anywhere 80% of frames are identical static scenes that waste labeling budget and bias detectors.</li>
        <li><strong>How It Works:</strong> Measures frame-to-frame pixel/optical motion delta AND Laplacian sharpness simultaneously. Static frames (below your <strong>Motion Threshold</strong>) and blurry motion-smeared frames (below your <strong>Sharpness Threshold</strong>) are skipped automatically, saving only crisp, high-information keyframes.</li>
      </ul>

      <h2 id="semdedup-coreset">4. Cluster-Balanced SemDeDup Coreset Sampler</h2>
      <ul>
        <li><strong>Why It Exists:</strong> Naive random subsampling keeps 90% easy common scenes (e.g., empty sunny highways) and throws away rare tail scenes (e.g., emergency vehicles in fog).</li>
        <li><strong>How It Works:</strong> Runs K-Means / embedding clustering over your project’s visual embeddings, aggressively deduplicates redundant easy items inside overcrowded clusters, and preserves uniform representation from rare tail clusters — letting you train on <strong>30–50% fewer images</strong> with equal or higher tail-class mAP.</li>
        <li><strong>How to Use It:</strong> First index embeddings in <a href="#embeddings-oneshot" data-doc-jump="embeddings-oneshot">Visual Embeddings</a>, then choose your target <strong>Coreset Keep Ratio</strong> (e.g., <code>0.50</code>) and <strong>Cluster Count (K)</strong> and click <strong>Sample SemDeDup Coreset</strong>.</li>
      </ul>

      <h2 id="pii-redaction">5. Deterministic PII Face &amp; License-Plate Redaction + SHA-256 Receipt</h2>
      <ul>
        <li><strong>When to Use It:</strong> Mandatory before sharing dashcam, retail, street, hospital, or warehouse datasets with external annotators, cloud GPU clusters, or public benchmarks under GDPR / corporate privacy policies.</li>
        <li><strong>How to Use It:</strong> Enter your source folder in <code>output/</code>, choose your redaction style (<strong>Gaussian Blur</strong>, <strong>Pixelation</strong>, or <strong>Solid Black Mask</strong>), and click <strong>Run PII Redaction</strong>.</li>
        <li><strong>Compliance Receipt:</strong> Every run writes a tamper-evident <strong>SHA-256 Audit Receipt JSON</strong> recording original file hashes, redacted file hashes, count of obscured regions, redaction style, and timestamp — giving legal/security teams verifiable proof of anonymization.</li>
      </ul>

      <h2 id="weighted-mixtures">6. Weighted Multi-Dataset Mixtures</h2>
      <p>When training production models, you rarely train on a single homogeneous folder — you blend multiple domains (e.g., <code>70% real_factory_frames</code> + <code>30% synthetic_rare_defects</code>, or <code>60% daytime_street</code> + <code>40% night_rain</code>):</p>
      <ol>
        <li>Give your mixture a <strong>Recipe Name</strong> (e.g., <code>prod_mix_v2</code>) and target <strong>Total Samples</strong> (e.g., <code>10000</code>).</li>
        <li>Point <strong>Source A</strong> and <strong>Source B</strong> to two folders in <code>output/</code> and set exact sampling weights (e.g., <code>0.70</code> and <code>0.30</code>).</li>
        <li>Click <strong>Compose Weighted Mixture</strong>. OcuCycle writes a deterministic, reproducible sampled mixture manifest (with exact seed and per-source counts) without duplicating raw image files.</li>
      </ol>

      <h2 id="slice-histograms">7. Curation Distribution Charts (Slice Histograms)</h2>
      <p>Before kicking off a 48-hour GPU run, click <strong>Compute Slice Histograms</strong> on any folder (or your newly composed mixture) to inspect four visual distribution charts that catch hidden dataset bias in seconds:</p>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead><tr><th>Curation Chart</th><th>What It Measures</th><th>Warning Sign to Watch For</th></tr></thead>
          <tbody>
            <tr><td><strong>Lighting / Brightness Histogram</strong></td><td>Mean image luminance buckets (<code>Dark / Night</code>, <code>Dim</code>, <code>Balanced</code>, <code>Bright / Overexposed</code>)</td><td>95% bright daytime images when your product must work at night</td></tr>
            <tr><td><strong>Resolution Distribution</strong></td><td>Image pixel area &amp; short-edge buckets (<code>&lt;480p</code>, <code>720p</code>, <code>1080p</code>, <code>4K</code>)</td><td>Unexpected tiny low-res thumbnails mixed into HD camera frames</td></tr>
            <tr><td><strong>Aspect Ratio Histogram</strong></td><td>Portrait (<code>&lt;0.9</code>) vs. Square (<code>~1.0</code>) vs. Landscape/Ultrawide (<code>&gt;1.5</code>)</td><td>Mixed phone-portrait and widescreen frames that break naive square stretching</td></tr>
            <tr><td><strong>Object / Box Size Buckets</strong></td><td>COCO-standard <code>Small (&lt;32²)</code>, <code>Medium</code>, <code>Large (&gt;96²)</code> area distribution</td><td>Zero small objects in training when edge deployment requires distant detection</td></tr>
          </tbody>
        </table>
      </div>
    `,
  },

  {
    id: 'post-training-sft-rlhf',
    group: 'Scale, Versioning & Curation',
    title: 'Post-Training: SFT, RLHF-V, GRPO & Scale',
    keywords: 'post training sft qwen-vl sharegpt llava hygiene gate contamination rlhf-v blind elo preference arena dpo kto reward model cohen kappa bias audit rlvr grpo best of n scale accelerators polars faiss ray vlm recaption ocr stream probe',
    lead: 'Complete guide to OcuCycle’s frontier post-training data engines — Blind Elo RLHF-V Preference Arena, Multimodal SFT Packager & Hygiene Gate, Verifiable RLVR / GRPO Builder, and Apache-2.0 Scale Accelerators.',
    html: `
      <h2 id="post-training-overview">1. Why Post-Training Data Engines Matter for Vision &amp; VLM Labs</h2>
      <p>Modern vision-language models (Qwen-VL, LLaVA, InternVL, PaliGemma) and agentic perception pipelines go through three post-training phases after pre-training: <strong>Supervised Fine-Tuning (SFT)</strong>, <strong>Preference Alignment (DPO / KTO / RLHF-V)</strong>, and <strong>Verifiable Reinforcement Learning (RLVR / GRPO)</strong>. A single missing <code>&lt;image&gt;</code> token, biased rater, or test-set leak can silently ruin an entire post-training run.</p>
      <p>Open <strong>Curation &amp; Post-Training → SFT &amp; RLHF / GRPO</strong> (and the adjacent <strong>Scale &amp; Accelerators</strong> tab) to run every stage locally with deterministic CI quality gates.</p>

      <h2 id="blind-elo-arena">2. Blind Elo RLHF-V Preference Arena (DPO / KTO / Reward Models)</h2>
      <p>Used when comparing two vision/VLM models side-by-side (e.g., <code>Qwen2.5-VL-7B</code> vs. <code>FineTuned-v2</code>) on visual grounding, OCR accuracy, caption faithfulness, or counting:</p>
      <h3>How to Use the Arena</h3>
      <ol>
        <li>Select an image from your project, enter the visual prompt (e.g., <em>"List all safety violations and box coordinates"</em>), and supply Model A and Model B outputs.</li>
        <li>Keep <strong>Blind Mode</strong> enabled: OcuCycle randomly swaps which model appears on the Left vs. Right card on every sample so human reviewers cannot unconsciously favor Model A!</li>
        <li>Tag structured failure/win reasons (<code>better_grounding</code>, <code>cleaner_boxes</code>, <code>hallucination</code>, <code>missed_small_object</code>, <code>wrong_class</code>, <code>better_ocr</code>) and vote <strong>Left Wins</strong>, <strong>Right Wins</strong>, <strong>Tie</strong>, or <strong>Both Bad</strong>.</li>
        <li>In Team Server mode, each engineer’s signed-in email is automatically logged as <code>rater_id</code> — updating the live <strong>Elo Rating Leaderboard</strong> immediately.</li>
      </ol>
      <h3>Statistical Preference Quality Audit (Click "Run Audit")</h3>
      <ul>
        <li><strong>Position Bias Check:</strong> Detects if raters disproportionately pick the Left card over the Right card.</li>
        <li><strong>Verbosity Bias Check:</strong> Detects if raters blindly reward longer responses even when shorter answers are more accurate.</li>
        <li><strong>Inter-Annotator Agreement (Cohen’s κ):</strong> Measures agreement across multiple team engineers rating the same items (target <code>κ ≥ 0.60</code>).</li>
        <li><strong>Transitivity Cycles:</strong> Flags logical preference contradictions (<code>A &gt; B &gt; C &gt; A</code>).</li>
      </ul>
      <h3>4 Trainer-Ready Exports</h3>
      <p>Export your verified preference dataset in one click as: <strong>OcuCycle DPO JSONL</strong>, <strong>HuggingFace TRL DPO</strong> (<code>prompt / chosen / rejected</code>), <strong>TRL KTO</strong> (unpaired binary desirable/undesirable), or <strong>Reward-Model Pairwise JSONL</strong>.</p>

      <h2 id="multimodal-sft">3. Multimodal SFT Packager &amp; Pre-Training Hygiene Gate</h2>
      <p>Located directly below the Arena under <strong>Multimodal SFT Packager &amp; Hygiene Gate</strong>:</p>
      <ul>
        <li><strong>Compile Directly from VisionVCS or JSON:</strong> Enter a VisionVCS ref (e.g., <code>HEAD</code> or release tag <code>v1.0.0</code>) or paste structured multimodal samples, pick your target trainer schema — <strong>Qwen-VL</strong>, <strong>ShareGPT</strong>, or <strong>LLaVA / OpenAI Chat</strong> — and click <strong>Export Multimodal SFT</strong> (runs at <strong>89.5k samples/s</strong>).</li>
        <li><strong>Run Pre-SFT Hygiene &amp; Contamination Gate:</strong> Before launching training, click <strong>Validate SFT Hygiene</strong> (or run <code>vision sft validate ./sft_out/train.jsonl --strict</code> in CI). It checks every single row for:
          <ul>
            <li>Missing or mismatched <code>&lt;image&gt;</code> placeholder tags vs. image array length.</li>
            <li>Broken or non-existent image paths on disk.</li>
            <li>Empty assistant turns or malformed conversation role alternation.</li>
            <li>Exact and perceptual <strong>test-set contamination</strong> against your frozen holdout split (exits with CI exit code <code>2</code> on failure!).</li>
          </ul>
        </li>
      </ul>

      <h2 id="rlvr-grpo">4. Verifiable RLVR / GRPO &amp; Best-of-N Builder</h2>
      <p>Instead of relying purely on subjective human ratings, <strong>RLVR (Reinforcement Learning with Verifiable Rewards)</strong> scores multiple candidate VLM rollouts (<em>G</em> generations per image) using <strong>100% deterministic programmatic visual verifiers</strong> (benchmarked at <strong>143.5k rollouts/s</strong>):</p>
      <ul>
        <li><strong>Bounding-Box IoU Reward:</strong> Scores predicted <code>[x1, y1, x2, y2]</code> boxes against ground truth using exact IoU matching.</li>
        <li><strong>Object Count Exact Match Reward:</strong> Verifies exact integer object counts.</li>
        <li><strong>OCR Normalized Edit-Distance Reward:</strong> Scores document/plate text extraction accuracy cleanly from <code>0.0</code> to <code>1.0</code>.</li>
        <li><strong>JSON Format Validity Reward:</strong> Penalizes broken schemas before downstream parsers fail.</li>
      </ul>
      <p>Click <strong>Build RLVR / GRPO Dataset</strong> to emit three ready-to-train outputs simultaneously: (1) <strong>GRPO Group-Normalized Advantages JSONL</strong>, (2) <strong>Best-of-N Rejection-Sampled SFT JSONL</strong> (keeping only top-scoring verified rollouts), and (3) <strong>Auto-DPO Pairs</strong> (automatically pairing the highest-reward rollout as <code>chosen</code> against the lowest-reward rollout as <code>rejected</code>).</p>

      <h2 id="scale-accelerators">5. Apache-2.0 Scale Accelerators Sub-Tab</h2>
      <p>Open <strong>Curation &amp; Post-Training → Scale &amp; Accelerators</strong> to inspect your live hardware/library inventory (10 Apache-2.0 accelerators: <code>Polars</code>, <code>DuckDB</code>, <code>BLAKE3</code>, <code>FAISS</code>, <code>OpenCLIP</code>, <code>aiohttp</code>, <code>Ray Data</code>, <code>ONNX Runtime</code>, <code>PyTorch</code>, <code>OpenCV</code>) and execute 6 high-throughput engines:</p>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead><tr><th>Accelerator Panel</th><th>What It Does &amp; When to Use It</th></tr></thead>
          <tbody>
            <tr><td><strong>Metadata-First Pre-Download Filter</strong></td><td>Uses Polars to filter 100k+ URL/Parquet archive rows by resolution, aspect ratio, caption length, or watermark score <em>before</em> downloading a single image (28.8k rows/s).</td></tr>
            <tr><td><strong>Dual-Pass Vision-Language Funnel</strong></td><td>Stage 1 fast aesthetic/similarity filter drops obvious low-quality candidates; Stage 2 precision prompt scorer retains only images matching your target curation prompt.</td></tr>
            <tr><td><strong>FAISS IVF-PQ / BLAS Dedup</strong></td><td>Sub-linear approximate nearest-neighbor deduplication for massive vector stores (198k vectors/s on M5 Pro).</td></tr>
            <tr><td><strong>Local VLM Recaption &amp; OCR</strong></td><td>Generates dense, clean image captions and flags embedded stock watermarks or overlaid text using your local vLLM/SGLang server or offline analyzer.</td></tr>
            <tr><td><strong>Crash-Resumable Shard Streamer</strong></td><td>Benchmarks WebDataset <code>.tar</code> streaming throughput and tests deterministic mid-shard resume checkpoints after simulated worker crashes.</td></tr>
            <tr><td><strong>Ray / Multi-Core Parallel Hash</strong></td><td>Profiles multi-core BLAKE3/BLAKE2b content hashing across massive media folders before CAS ingestion.</td></tr>
          </tbody>
        </table>
      </div>
    `,
  },


  /* ========================================================================
     GROUP 4 — AI STUDIOS & LIVE INFERENCE
     ======================================================================== */
  {
    id: 'auto-segment',
    group: 'AI Studios & Inference',
    title: 'Auto Segment (SAM 2 / SAM 3 / DINOv3)',
    keywords: 'auto segment sam2 sam3 dinov3 polygon label studio masks classes videos images weights',
    lead: 'Automatic instance segmentation on images or videos with SAM 2, SAM 3, and DINOv3 + SAM 2, interactive polygon simplification controls, and direct Label Studio JSON export.',
    html: `
      <h2 id="segment-models">Supported Segmentation Models &amp; Class Capabilities</h2>
      <p>The Auto Segment dropdown strictly lists segmentation-capable models so depth or detection weights never pollute your model selector:</p>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead>
            <tr><th>Model</th><th>Prompt / Class Support</th><th>Local Weights</th><th>Best Used For</th></tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>SAM 2 (Hiera Large)</strong></td>
              <td>Class-agnostic automatic mask generation + user-assigned class label(s) or point/box prompts</td>
              <td><code>models/sam2.1_hiera_large.pt</code> (or <code>sam2*.pt</code>)</td>
              <td>Dense foreground/object masks on arbitrary scenes without retraining</td>
            </tr>
            <tr>
              <td><strong>SAM 3 (Text &amp; Exemplar)</strong></td>
              <td>Open-vocabulary text class prompts (comma-separated classes, e.g. <code>car, person, helmet</code>) + visual exemplars</td>
              <td><code>models/sam3*</code> (gated HF checkpoint or local upload)</td>
              <td>Targeted semantic + instance masks for custom multi-class taxonomies</td>
            </tr>
            <tr>
              <td><strong>DINOv3 + SAM 2 (Few-Shot)</strong></td>
              <td>Visual feature matching against reference exemplar classes + SAM 2 mask refinement</td>
              <td><code>models/dinov3*</code> + SAM 2 checkpoint</td>
              <td>Niche industrial parts, SKUs, and custom classes hard to describe in text</td>
            </tr>
          </tbody>
        </table>
      </div>

      <h2 id="segment-classes">How Class Labels Work in Foundation Segmentation</h2>
      <p>Foundation segmentation models behave differently from closed-set detectors:</p>
      <ul>
        <li><strong>Multi-Class Prompt Input:</strong> Enter one or more comma-separated class labels (e.g., <code>person, forklift, pallet</code>). Text-conditioned models (SAM 3) prompt each class explicitly; class-agnostic mask generators (SAM 2) segment salient objects and map masks to your configured class ontology for downstream annotation review.</li>
        <li><strong>Polygon Controls:</strong> Tune <strong>Max Polygons / Image</strong> (e.g., <code>20</code>) and <strong>Max Points / Polygon</strong> (Douglas-Peucker simplification, e.g., <code>24</code>) so exported polygons stay clean, lightweight, and easy for human annotators to adjust in Label Studio without 500-vertex jagged outlines.</li>
      </ul>

      <h2 id="segment-modes">Videos Mode vs. Images Mode &amp; Output Controls</h2>
      <ul>
        <li><strong>Input Mode Toggle (<code>Videos</code> / <code>Images</code>):</strong>
          <ul>
            <li><em>Videos Mode:</em> Select or upload a video, pick <strong>Sample Every Nth Frame</strong>, and load frames cleanly (OcuCycle waits for extraction completion and strips temporary staging paths automatically). Check <strong>Save Individual Frames</strong> if you want per-frame PNG/JPG overlays saved alongside the rendered overlay video; leave it unchecked to save <strong>only the overlay video</strong> into your selected output folder.</li>
            <li><em>Images Mode:</em> Browse or upload an image folder (or select images directly) to segment static image datasets and write per-image mask overlays + polygon labels directly.</li>
          </ul>
        </li>
        <li><strong>Upload Model Weights:</strong> Click <strong>Upload Weight (models/)</strong> to add custom <code>.pt</code>, <code>.safetensors</code>, or <code>.onnx</code> segmentation checkpoints straight into your local <code>./models/</code> registry.</li>
        <li><strong>Export Polygon Labels:</strong> Click <strong>Export Polygon Labels (.json)</strong> to generate a Label Studio-compatible polygon prediction payload ready for 1-click import or direct push via <a href="#integrations-jobs" data-doc-jump="integrations-jobs">Integrations Hub</a>.</li>
      </ul>

      <h2 id="segment-roadmap">Future Extensibility</h2>
      <p>OcuCycle’s segmentation registry uses a modular adapter interface (<code>visionops/core/segmentation/</code>), allowing future integration of <strong>SAM 3.1 Object Multiplex Video Trackers</strong>, <strong>MobileSAM / FastSAM</strong> for ultra-low-latency CPU inference, and <strong>Mask2Former / SegFormer</strong> panoptic models without altering the UI or Label Studio exporter.</p>
    `,
  },

  {
    id: 'auto-depth',
    group: 'AI Studios & Inference',
    title: 'Auto Depth (Depth Anything V2)',
    keywords: 'auto depth anything v2 relative metric 16-bit png colormap plasma viridis inferno turbo magma onnx',
    lead: 'Generate true model-predicted 16-bit lossless depth maps and perceptual colorized previews on images or videos using Depth Anything V2 (Relative & Metric) or custom ONNX depth models.',
    html: `
      <h2 id="depth-models">Supported Depth Estimation Models</h2>
      <p>The Auto Depth dropdown strictly filters to depth-estimation architectures:</p>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead>
            <tr><th>Model</th><th>Depth Scale</th><th>Output Units</th><th>Best Used For</th></tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>Depth Anything V2 (Relative — Small / Base / Large)</strong></td>
              <td>Affine-invariant relative disparity</td>
              <td>Normalized 16-bit PNG (<code>0–65535</code>) + color preview</td>
              <td>General scenes, bokeh/compositing, monocular geometry priors, VLM depth conditioning</td>
            </tr>
            <tr>
              <td><strong>Depth Anything V2 (Metric — Indoor / Outdoor)</strong></td>
              <td>Calibrated metric distance</td>
              <td>True meters encoded in 16-bit PNG + metric metadata</td>
              <td>Robotics manipulation, warehouse distance estimation, autonomous navigation</td>
            </tr>
            <tr>
              <td><strong>Custom ONNX Depth Model</strong></td>
              <td>User-defined (Relative or Metric)</td>
              <td>16-bit PNG + colorized preview</td>
              <td>Fine-tuned edge depth models exported via Conversion Studio (<code>*depth*.onnx</code> in <code>./models/</code>)</td>
            </tr>
          </tbody>
        </table>
      </div>

      <h2 id="depth-workflow">Inputs, Colormaps &amp; Output Options</h2>
      <ul>
        <li><strong>Videos or Images Mode:</strong> Switch seamlessly between loading sampled frames from a video or uploading/browsing an image folder.</li>
        <li><strong>5 Perceptual Colormaps:</strong> Choose <code>Plasma</code>, <code>Viridis</code>, <code>Inferno</code>, <code>Magma</code>, or <code>Turbo</code> for colorized visualization previews, while simultaneously preserving raw <strong>16-bit lossless grayscale depth PNGs</strong> for downstream training and 3D projection.</li>
        <li><strong>Save Frames Checkbox:</strong> For video inputs, toggle <strong>Save Individual Frames</strong> on to keep both per-frame 16-bit depth PNGs + colorized frames and the rendered depth overlay video, or leave it off to write only the depth overlay video. For image inputs, depth maps save directly as per-image files in your chosen output folder.</li>
        <li><strong>Output Folder Browse:</strong> Defaults inside your active project root, or click <strong>Browse</strong> to target any folder on disk.</li>
      </ul>

      <h2 id="depth-roadmap">Future Extensibility</h2>
      <p>The depth adapter pipeline is designed to accommodate <strong>Depth Pro (Apple)</strong>, <strong>Metric3D v2</strong>, <strong>Marigold Diffusion Depth</strong>, and <strong>UniDepth</strong> alongside camera-intrinsics EXIF calibration in upcoming releases.</p>
    `,
  },

  {
    id: 'auto-detect',
    group: 'AI Studios & Inference',
    title: 'Auto Detect (Grounding DINO & RT-DETR)',
    keywords: 'auto detect grounding dino rt-detr large bounding box coco yolo label studio open vocabulary',
    lead: 'Run open-vocabulary text-prompted object detection with Grounding DINO or high-precision closed-set detection with RT-DETR-Large on images or videos, exporting directly to COCO, YOLO, or Label Studio.',
    html: `
      <h2 id="detect-models">Supported Detection Models &amp; Vocabularies</h2>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead>
            <tr><th>Model</th><th>Class Vocabulary</th><th>How Prompts Work</th><th>Best Used For</th></tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>Grounding DINO (Tiny / Base)</strong></td>
              <td><strong>Open-Vocabulary</strong> (arbitrary natural-language classes)</td>
              <td>Enter dot- or comma-separated phrases like <code>hard hat. safety vest. forklift.</code></td>
              <td>Custom domain auto-labeling without training a detector first</td>
            </tr>
            <tr>
              <td><strong>RT-DETR-Large</strong></td>
              <td><strong>COCO 80 Standard Classes</strong> (<code>person</code>, <code>car</code>, <code>truck</code>, <code>bicycle</code>, <code>chair</code>, etc.)</td>
              <td>Optionally filter to a subset of COCO classes (e.g., <code>person, car, truck</code>)</td>
              <td>Fast, NMS-free transformer detection with strong small-object recall</td>
            </tr>
            <tr>
              <td><strong>Custom Uploaded Weights</strong></td>
              <td>Model’s trained class ontology</td>
              <td>Upload custom <code>.pt</code> / <code>.onnx</code> detector checkpoints into <code>./models/</code></td>
              <td>Domain-specific pseudo-labeling using your own pre-trained detector</td>
            </tr>
          </tbody>
        </table>
      </div>

      <h2 id="detect-controls">Workflow &amp; Multi-Format Label Exports</h2>
      <ul>
        <li><strong>Videos or Images Mode:</strong> Upload/browse images for per-image detection outputs, or select a video to render an annotated detection overlay video (with the <strong>Save Individual Frames</strong> checkbox controlling whether raw frame-by-frame images are also kept on disk).</li>
        <li><strong>Box &amp; Confidence Thresholds:</strong> Adjust Box Threshold (default <code>0.30</code>) and Text Threshold (for Grounding DINO) to tune precision vs. recall before exporting labels.</li>
        <li><strong>Three 1-Click Annotation Exports:</strong>
          <ul>
            <li><strong>COCO JSON (<code>instances.json</code>):</strong> Standard <code>[x, y, w, h]</code> pixel bounding boxes + category IDs for RF-DETR, MMDetection, and PyTorch.</li>
            <li><strong>YOLO TXT (<code>labels/*.txt</code> + <code>classes.txt</code>):</strong> Normalized <code>class cx cy w h</code> files compatible with any YOLO-format training pipeline.</li>
            <li><strong>Label Studio JSON:</strong> Percentage-scaled rectangle predictions for human-in-the-loop review.</li>
          </ul>
        </li>
      </ul>

      <h2 id="detect-roadmap">Future Extensibility</h2>
      <p>The detection registry cleanly supports plugging in <strong>RF-DETR</strong>, <strong>Florence-2</strong>, <strong>YOLO-World / YOLOE</strong>, and <strong>OWLv2</strong> as additional open- and closed-vocabulary backends.</p>
    `,
  },

  {
    id: 'live-inference',
    group: 'AI Studios & Inference',
    title: 'Live Inference & MLflow-Style Metrics',
    keywords: 'live inference custom model yaml yolo onnx pt depth segmentation pose obb ocr mlflow plotly telemetry runs',
    lead: 'Load your own trained checkpoints across 7 vision tasks, run real-time visual overlay inference on single videos or folders, and compare runs with MLflow-style Plotly telemetry dashboards.',
    html: `
      <h2 id="live-tasks">Supported Vision Tasks (All 7 Tasks)</h2>
      <p>Live Inference strictly filters the model selector to match your selected task so incompatible checkpoints are never accidentally paired:</p>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead>
            <tr><th>Task</th><th>Rendered Visual Overlay</th><th>Saved Per-Run Outputs</th></tr>
          </thead>
          <tbody>
            <tr><td><strong>Object Detection</strong></td><td>Color-coded bounding boxes + class names + confidence %</td><td>Overlay MP4, optional frames, JSONL detections + telemetry</td></tr>
            <tr><td><strong>Instance Segmentation</strong></td><td>Translucent instance masks + polygon contours + labels</td><td>Overlay MP4, mask overlays, polygon telemetry</td></tr>
            <tr><td><strong>Depth Estimation</strong></td><td>Perceptual depth colormap overlay + depth range HUD</td><td>Overlay MP4 + optional 16-bit depth maps &amp; colorized frames</td></tr>
            <tr><td><strong>Image Classification</strong></td><td>Top-K class probabilities &amp; confidence bar overlay</td><td>Overlay MP4 + per-frame Top-K JSON predictions</td></tr>
            <tr><td><strong>Pose / Keypoints</strong></td><td>17-point COCO skeleton links + confidence-gated joints</td><td>Overlay MP4 + keypoint coordinates JSON</td></tr>
            <tr><td><strong>Oriented BBox (OBB)</strong></td><td>Rotated bounding boxes (aerial / drone / document scenes)</td><td>Overlay MP4 + rotated box angle &amp; vertex telemetry</td></tr>
            <tr><td><strong>OCR / Text Detection</strong></td><td>Recognized text regions + transcription overlay</td><td>Overlay MP4 + extracted text transcript JSON</td></tr>
          </tbody>
        </table>
      </div>

      <h2 id="supported-weights">Supported Custom Checkpoint Formats &amp; Strict Validation</h2>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead><tr><th>Extension / Format</th><th>Runtime Backend</th><th>Notes</th></tr></thead>
          <tbody>
            <tr><td><code>.pt</code> / <code>.torchscript</code></td><td>PyTorch TorchScript / <code>nn.Module</code> (BSD-3)</td><td>Traced or scripted standalone PyTorch vision models (detection, classification, segmentation)</td></tr>
            <tr><td><code>.onnx</code></td><td>ONNX Runtime (CPU / CUDA / CoreML EP)</td><td>Cross-platform inference for exported detection, seg, or depth models</td></tr>
            <tr><td><code>.torchscript</code></td><td>PyTorch JIT</td><td>Traced or scripted standalone PyTorch deployments</td></tr>
            <tr><td><code>.tflite</code> / <code>.mlpackage</code></td><td>TFLite / CoreML (macOS)</td><td>Mobile &amp; Apple Neural Engine verification</td></tr>
            <tr><td>HuggingFace Depth Directory</td><td>Transformers AutoModel</td><td>Local Depth Anything V2 Relative/Metric directories in <code>./models/</code></td></tr>
          </tbody>
        </table>
      </div>
      <div class="docs-callout warn">
        <strong>Zero Silent Fallback Guarantee:</strong> If an uploaded weight file is corrupted, missing a required runtime package, or incompatible with the chosen task, OcuCycle raises an explicit, actionable error explaining exactly what is missing — it <strong>never</strong> silently falls back to dummy image brightness statistics.
      </div>

      <h2 id="custom-yaml">How to Run Live Inference with a Custom Model &amp; YAML Config</h2>
      <ol>
        <li>Select your <strong>Model Task</strong> (e.g., <code>Object Detection</code>, <code>Instance Segmentation</code>, or <code>Depth Estimation</code>).</li>
        <li>Click <strong>Upload Weight</strong> to load your trained checkpoint (e.g., <code>best.pt</code> or <code>model_int8.onnx</code>) into <code>./models/</code>, or choose an existing weight from the task-filtered dropdown.</li>
        <li><em>Optional YAML/JSON Config:</em> Upload your dataset <code>data.yaml</code> (standard <code>names:</code> class mapping) or custom class-label JSON so numeric class IDs render with human-readable labels.</li>
        <li>Choose <strong>Single Video</strong> or <strong>Entire Folder of Videos</strong> using the native <strong>Browse</strong> input picker, pick your <strong>Output Folder</strong>, set a descriptive <strong>Run Name</strong> (e.g., <code>yolo11s_epoch100_rain</code>), and adjust the <strong>Confidence Threshold</strong>.</li>
        <li>Click <strong>Run Live Inference</strong>. Every execution is saved as an independent historical run under your active project.</li>
      </ol>

      <h2 id="mlflow-telemetry">MLflow-Style Telemetry, Plotly Charts &amp; Run History</h2>
      <p>Every time you evaluate a new checkpoint or threshold inside a project, OcuCycle logs a permanent run entry in the <strong>Run History</strong> table. Switch between runs at any time or select two runs to inspect:</p>
      <ul>
        <li><strong>KPI Cards:</strong> Mean Inference Latency (ms), P95 Latency (ms), Throughput (FPS), Mean Confidence, Total Detections/Masks, and Frames Processed.</li>
        <li><strong>Interactive Plotly Charts:</strong> Per-frame latency timeline (ms), FPS stability curve, confidence score histogram, and detections-per-frame time series — zoomable, hoverable, and exportable.</li>
        <li><strong>Run Export &amp; MLflow Sync:</strong> Download full run metrics as <strong>JSON</strong> or <strong>CSV</strong> (<code>GET /api/v1/inference/runs/{run_id}/export</code>), or push the run directly to your team’s MLflow server via Integrations Hub.</li>
      </ul>
    `,
  },

  /* ========================================================================
     GROUP 5 — EVALUATION & DEPLOYMENT
     ======================================================================== */
  {
    id: 'model-evaluation',
    group: 'Evaluation & Deployment',
    title: 'Model Evaluation, Safe RSI & Audits',
    keywords: 'model evaluation tide rsi recursive self improvement segmentation miou dice depth absrel rmse silog classification f1 confusion matrix label noise slice regression temporal flicker quantization parity',
    lead: 'Diagnose vision models across every task — Object Detection (TIDE + Safe Deterministic RSI), Segmentation, Depth, Classification, and Post-Training Audits & Quantization Parity — all unified inside Model Evaluation.',
    html: `
      <p>The <strong>Model Evaluation</strong> studio contains five dedicated evaluation workspaces covering the full spectrum of computer vision tasks and post-training CI gates:</p>

      <h2 id="eval-tide-rsi">1. Object Detection (TIDE) &amp; Safe Deterministic RSI</h2>
      <h3>What Is TIDE Error Analysis?</h3>
      <p>A single scalar like <code>mAP@50 = 0.72</code> hides <em>why</em> a detector is failing. <strong>TIDE (Toolkit for Identifying Detection and Segmentation Errors)</strong> decomposes every single lost mAP/F1 point into six mutually exclusive diagnostic buckets:</p>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead><tr><th>TIDE Bucket</th><th>Meaning</th><th>Recommended Remediation</th></tr></thead>
          <tbody>
            <tr><td><strong>Cls (Classification)</strong></td><td>Box localized correctly (IoU ≥ 0.50), wrong class label</td><td>Refine class prompts, fix label-noise confusions, add hard class negatives</td></tr>
            <tr><td><strong>Loc (Localization)</strong></td><td>Correct class, loose box alignment (0.10 ≤ IoU &lt; 0.50)</td><td>Tighten box regression loss, enable high-res tiling, audit sloppy GT boxes</td></tr>
            <tr><td><strong>Both</strong></td><td>Both class and localization are wrong simultaneously</td><td>Inspect severe occlusion or domain-shift frames</td></tr>
            <tr><td><strong>Dupe (Duplicate)</strong></td><td>Multiple high-confidence boxes fired on the same GT object</td><td>Lower NMS IoU threshold or use NMS-free RT-DETR/RF-DETR</td></tr>
            <tr><td><strong>Bkg (Background FP)</strong></td><td>False positive hallucinated on empty background</td><td>Raise confidence threshold or add negative lookalike samples</td></tr>
            <tr><td><strong>Miss (False Negative)</strong></td><td>Ground-truth object missed completely</td><td>Lower confidence threshold, sample more small/occluded frames</td></tr>
          </tbody>
        </table>
      </div>

      <h3>How Safe Deterministic RSI (Recursive Self-Improvement) Works</h3>
      <p>Once TIDE pinpoints your dominant error bucket (for example, <code>Bkg = 18%</code> false positives or <code>Miss = 22%</code> missed detections), OcuCycle’s <strong>Safe RSI Loop</strong> iteratively tests bounded hyperparameter recipes (confidence threshold, NMS IoU, prompt phrasing, tiling overlap) against your frozen validation set:</p>
      <ol>
        <li>Evaluates baseline TIDE metrics (Precision, Recall, F1, 6 error buckets).</li>
        <li>Selects a deterministic, rule-based adjustment targeting the largest error contributor.</li>
        <li>Re-scores on validation data and accepts the candidate <strong>only if F1 strictly improves</strong> without regressing safety constraints.</li>
        <li>Saves the winning configuration as a versioned <strong>Inference Preset</strong> with full audit diff and 1-click rollback.</li>
      </ol>
      <div class="docs-callout safe">
        <strong>Why It’s Safe:</strong> Unlike unconstrained agent loops that rewrite code unpredictably, Safe Deterministic RSI <strong>never edits Python code</strong>. Every iteration is deterministic, bounded, auditable, and reversible.
      </div>

      <h2 id="eval-segmentation">2. Segmentation Evaluation (mIoU, Dice &amp; Pixel Accuracy)</h2>
      <p>Evaluates semantic or instance mask predictions against ground-truth masks or polygons, computing:</p>
      <ul>
        <li><strong>mIoU (Mean Intersection over Union):</strong> Primary spatial overlap metric averaged across classes.</li>
        <li><strong>Dice / F1 Coefficient:</strong> <code>2 |P ∩ G| / (|P| + |G|)</code> — especially sensitive to small or thin structures (defects, lanes, wires).</li>
        <li><strong>Global Pixel Accuracy &amp; Per-Class IoU Table:</strong> Pinpoints which exact classes suffer from boundary bleed or under-segmentation.</li>
      </ul>

      <h2 id="eval-depth">3. Depth Estimation Evaluation (AbsRel, RMSE, SILog &amp; δ1–δ3)</h2>
      <p>Evaluates predicted depth arrays/maps against ground-truth LiDAR or metric depth, with an optional <strong>Median Scale Alignment</strong> toggle (essential when scoring affine-invariant relative models like Depth Anything V2 Relative against metric ground truth):</p>
      <ul>
        <li><strong>AbsRel:</strong> Mean relative error <code>(1/N) Σ |d̂ − d| / d</code> (lower is better).</li>
        <li><strong>SqRel, RMSE &amp; log-RMSE:</strong> Penalize large outlier depth errors (lower is better).</li>
        <li><strong>SILog (Scale-Invariant Logarithmic Error):</strong> Measures structural depth consistency independent of global scale.</li>
        <li><strong>Threshold Accuracies (<code>δ1 &lt; 1.25</code>, <code>δ2 &lt; 1.25²</code>, <code>δ3 &lt; 1.25³</code>):</strong> Percentage of pixels within 25% of true distance (higher is better).</li>
      </ul>

      <h2 id="eval-classification">4. Image Classification Evaluation (Top-1 / Top-5, F1 &amp; Confusion Matrix)</h2>
      <p>Scores multi-class classifiers with <strong>Top-1 Accuracy</strong>, <strong>Top-5 Accuracy</strong>, <strong>Macro F1</strong> (treats rare tail classes equally), <strong>Weighted F1</strong>, per-class Precision/Recall breakdown, and an interactive <strong>Confusion Matrix</strong> highlighting exact misclassified class pairs.</p>

      <h2 id="eval-post-training-audits">5. Post-Training Audits &amp; Parity (F121 / F130 / F131 / F133)</h2>
      <p>Four production release-gate audits consolidated directly inside Model Evaluation (and available as headless CI exit-code gates via <code>vision eval ...</code>):</p>
      <ul>
        <li><strong>Label Noise Audit (F121):</strong> Cross-checks human ground-truth labels against a strong teacher model to flag likely <em>Missing GT</em>, <em>Wrong Class</em>, and <em>Loose Box</em> annotations before you waste training epochs on noisy labels.</li>
        <li><strong>Slice-by-Slice Model A vs. B Regression Matrix (F130):</strong> Compares your new candidate model against production baseline across metadata slices (e.g., <code>night</code>, <code>rain</code>, <code>small_objects</code>) so a +2% global mAP gain can’t hide a -15% regression on nighttime pedestrians.</li>
        <li><strong>Temporal Video Flicker Miner (F131):</strong> Scans frame-by-frame video predictions to mine <em>blink-outs</em> (object detected on frames 10 &amp; 12 but dropped on frame 11) and <em>class-flips</em> — exporting exact timestamps as hard training frames.</li>
        <li><strong>FP32 vs. FP16 / INT8 Quantization Parity Gate (F133):</strong> Verifies that your quantized edge model preserves IoU, confidence stability, and F1 parity within strict tolerances before shipping to Jetson, CoreML, or TensorRT.</li>
      </ul>
    `,
  },

  {
    id: 'conversion-studio',
    group: 'Evaluation & Deployment',
    title: 'Conversion Studio (Export & Parity)',
    keywords: 'conversion studio onnx torchscript coreml tflite tensorrt int8 fp16 fp32 compatibility matrix parity ort',
    lead: 'Export trained checkpoints into optimized edge deployment runtimes with an upfront Supported Compatibility Matrix and automatic ONNX Runtime numerical parity verification.',
    html: `
      <h2 id="conversion-matrix">Supported Conversion Compatibility Matrix</h2>
      <p>Not every model architecture or file format can convert cleanly to every runtime. Conversion Studio validates compatibility upfront and reports clear errors if an unsupported conversion path is requested:</p>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead>
            <tr><th>Source Format</th><th>Supported Target Formats</th><th>Supported Precisions</th><th>Unsupported / Guarded Paths</th></tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>PyTorch TorchScript / <code>nn.Module</code> (<code>.pt</code>, <code>.torchscript</code>)</strong></td>
              <td><code>ONNX</code>, <code>TorchScript</code>, <code>CoreML (.mlpackage)</code>, <code>TFLite</code>, <code>TensorRT Engine Plan</code></td>
              <td><code>FP32</code>, <code>FP16</code>, <code>INT8</code> (dynamic/calib)</td>
              <td>TensorRT build requires NVIDIA CUDA + <code>tensorrt</code> host SDK; CoreML requires macOS <code>coremltools</code></td>
            </tr>
            <tr>
              <td><strong>ONNX (<code>.onnx</code>)</strong></td>
              <td><code>ONNX (INT8 Quantized)</code>, <code>ONNX (FP16)</code>, <code>ORT Parity Benchmark</code></td>
              <td><code>FP32</code>, <code>FP16</code>, <code>INT8</code></td>
              <td>Cannot reverse-convert <code>.onnx → .pt</code>; TorchScript export requires original PyTorch checkpoint</td>
            </tr>
            <tr>
              <td><strong>HuggingFace Vision Directory</strong></td>
              <td><code>ONNX</code> (via optimum/torch.onnx export)</td>
              <td><code>FP32</code>, <code>FP16</code></td>
              <td>Requires valid <code>config.json</code> + weights in local <code>./models/</code> directory</td>
            </tr>
            <tr>
              <td><strong>Already-Compiled Edge (<code>.engine</code>, <code>.tflite</code>, <code>.mlpackage</code>)</strong></td>
              <td>Inference-only (use Live Inference)</td>
              <td>Fixed at compile time</td>
              <td>Cleanly rejected for re-conversion with guidance to convert from source <code>.pt</code> or <code>.onnx</code></td>
            </tr>
          </tbody>
        </table>
      </div>

      <h2 id="conversion-workflow">How to Convert &amp; Verify a Model</h2>
      <ol>
        <li>Select a checkpoint from the local <code>./models/</code> dropdown or click <strong>Upload Custom Model</strong> to add a new <code>.pt</code> or <code>.onnx</code> file.</li>
        <li>Choose your <strong>Target Format</strong> (e.g., <code>ONNX</code>), <strong>Precision</strong> (<code>FP32</code> / <code>FP16</code> / <code>INT8</code>), <strong>Input Shape</strong> (e.g., <code>640×640</code>), and <strong>ONNX Opset</strong> (default <code>17</code>).</li>
        <li>Click <strong>Convert &amp; Verify Model</strong>. OcuCycle executes the conversion and immediately runs an <strong>ONNX Runtime (ORT) Parity Check</strong> comparing raw output tensors against the source model — reporting <strong>Max Absolute Error</strong>, <strong>Cosine Similarity</strong>, and <strong>Mean Inference Latency (ms)</strong>.</li>
      </ol>
    `,
  },

  /* ========================================================================
     GROUP 6 — OPERATIONS & DEVELOPER REFERENCE
     ======================================================================== */
  {
    id: 'agent-mcp',
    group: 'Operations & Reference',
    title: 'Agent, MCP Copilot & Approval Gate',
    keywords: 'agent mcp model context protocol copilot ollama vllm openai gemini anthropic dry run approval gate',
    lead: 'Orchestrate OcuCycle through natural language or external AI coding agents (Claude Desktop, Cursor, Antigravity) using native Model Context Protocol (MCP) tools guarded by a mandatory human approval gate.',
    html: `
      <h2 id="mcp-architecture">How OcuCycle’s MCP Copilot Works</h2>
      <p>OcuCycle exposes its entire Data Engine, QC, Auto-Labeling, and Evaluation toolkit as strongly typed <strong>Model Context Protocol (MCP)</strong> tools via <code>GET /api/v1/mcp/manifest</code> and <code>POST /api/v1/mcp/call</code>.</p>
      <p>You can drive it in two ways:</p>
      <ul>
        <li><strong>Built-in Ask Agent Drawer / Agent &amp; MCP Studio:</strong> Connect any of <strong>5 LLM providers</strong> directly inside OcuCycle to plan multi-step workflows in plain English (e.g., <em>"Extract every 15th frame from dashcam.mp4, run blur QC with threshold 25, and create a 70/20/10 split"</em>).</li>
        <li><strong>External MCP Clients:</strong> Point Claude Desktop, Cursor, or your own agent framework at OcuCycle’s local MCP server so coding agents can inspect datasets, run TIDE evaluations, and verify quantization parity automatically.</li>
      </ul>

      <h2 id="llm-providers">Supported LLM Providers</h2>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead><tr><th>Provider</th><th>Execution Mode</th><th>Typical Model Examples</th></tr></thead>
          <tbody>
            <tr><td><strong>Ollama</strong></td><td>100% Local / Offline</td><td><code>qwen2.5:14b</code>, <code>llama3.1:8b</code>, <code>qwen2.5-vl</code></td></tr>
            <tr><td><strong>vLLM / OpenAI-Compatible Local</strong></td><td>Local GPU Server</td><td><code>Qwen/Qwen2.5-VL-7B-Instruct</code>, <code>Mistral-Small</code></td></tr>
            <tr><td><strong>OpenAI</strong></td><td>Cloud API</td><td><code>gpt-4o</code>, <code>gpt-4.1</code></td></tr>
            <tr><td><strong>Google Gemini</strong></td><td>Cloud API</td><td><code>gemini-2.5-pro</code>, <code>gemini-2.5-flash</code></td></tr>
            <tr><td><strong>Anthropic</strong></td><td>Cloud API</td><td><code>claude-sonnet-4-5</code></td></tr>
          </tbody>
        </table>
      </div>

      <h2 id="approval-gate">Mandatory Human Dry-Run Approval Gate</h2>
      <p>Every MCP tool is tagged with a safety class:</p>
      <ul>
        <li><strong>Read-Only Tools</strong> (e.g., listing sources, checking project stats, reading job status, running read-only TIDE evaluation) execute immediately.</li>
        <li><strong>Mutating Tools</strong> (e.g., batch file renames, creating datasets, launching extraction/labeling jobs, deleting/modifying files) generate a structured <strong>Execution Plan</strong> first and pause until a human explicitly clicks <strong>Approve &amp; Execute</strong>.</li>
      </ul>
    `,
  },

  {
    id: 'integrations-jobs',
    group: 'Operations & Reference',
    title: 'Integrations Hub & Jobs Gallery',
    keywords: 'integrations s3 minio label studio mlflow sql jobs gallery durable queue sqlite wal retry cancel artifacts',
    lead: 'Connect OcuCycle to S3/MinIO object storage, Label Studio annotation projects, MLflow tracking servers, and SQL databases — backed by a crash-resilient SQLite WAL job queue.',
    html: `
      <h2 id="integrations-hub">Integrations Hub</h2>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead><tr><th>Integration</th><th>Capabilities</th><th>Key API Endpoints</th></tr></thead>
          <tbody>
            <tr>
              <td><strong>Amazon S3 / MinIO</strong></td>
              <td>Browse remote buckets/prefixes, pull raw videos/datasets directly into your project <code>input/</code>, and upload curated shards or splits to cloud storage.</td>
              <td><code>POST /api/v1/integrations/s3/list</code>, <code>/download</code>, <code>/upload</code></td>
            </tr>
            <tr>
              <td><strong>Label Studio</strong></td>
              <td>Push SAM polygon JSON or Grounding DINO bounding-box predictions straight into a live Label Studio project for human review.</td>
              <td><code>POST /api/v1/integrations/label-studio/push</code></td>
            </tr>
            <tr>
              <td><strong>MLflow Tracking</strong></td>
              <td>Log Live Inference run telemetry (FPS, P95 latency, confidence, class counts, artifact paths) directly into an MLflow experiment.</td>
              <td><code>POST /api/v1/integrations/mlflow/push</code></td>
            </tr>
            <tr>
              <td><strong>SQL Databases</strong></td>
              <td>Export dataset manifests, QC scores, and split assignments into SQLite or any SQLAlchemy-compatible Postgres/MySQL database.</td>
              <td><code>POST /api/v1/sql/export-manifest</code></td>
            </tr>
            <tr>
              <td><strong>Hugging Face Hub &amp; Parquet</strong></td>
              <td>Export VisionVCS datasets to Hugging Face Parquet shards and push/pull directly with <code>HF_TOKEN</code>.</td>
              <td><code>POST /api/v1/v3/interop/hf/push</code>, <code>/pull</code></td>
            </tr>
            <tr>
              <td><strong>DuckDB <code>httpfs</code> Remote SQL</strong></td>
              <td>Run read-only SQL queries directly over remote <code>s3://</code>, <code>https://</code>, or local Parquet/CSV/JSONL URIs without downloading datasets.</td>
              <td><code>POST /api/v1/v3/interop/httpfs/query</code></td>
            </tr>
            <tr>
              <td><strong>External Training (8 Providers)</strong></td>
              <td>Dispatch frozen VisionVCS tags to Local CLI, Docker, Slurm, Modal, RunPod, SkyPilot, K8s, GitHub Actions, or SSRF-safe webhooks and auto-ingest predictions back.</td>
              <td><code>POST /api/v1/v3/training/dispatches</code></td>
            </tr>
            <tr>
              <td><strong>BYOM Agent &amp; MCP Server</strong></td>
              <td>Connect local Ollama, vLLM, OpenAI, or Gemini to OcuCycle’s 15+ MCP tools with mandatory human approval gates.</td>
              <td><code>GET /api/v1/mcp/manifest</code>, <code>POST /api/v1/agent/plan</code></td>
            </tr>
          </tbody>
        </table>
      </div>
      <div class="callout callout-tip"><strong>Runnable Copy-Paste Examples:</strong> Run <code>python examples/09_integrations_s3_labelstudio_mlflow_hf_sql_httpfs.py</code> and <code>python examples/10_agent_mcp_byom_and_sdk_parity.py</code> (plus <code>examples/01..08</code> for every Studio module and <code>notebooks/01..06</code> for all 12 Production Blueprint engines).</div>

      <h2 id="jobs-gallery">Durable Jobs &amp; Artifact Gallery</h2>
      <p>Long-running operations (multi-video extraction, large image transforms, 4-stage pipelines, batch catalog transforms) execute asynchronously through OcuCycle’s <strong>SQLite WAL Durable Job Queue</strong>:</p>
      <ul>
        <li><strong>Crash Recovery:</strong> If the app closes mid-job, interrupted runs are cleanly marked and can be retried with 1 click.</li>
        <li><strong>Live Cancel &amp; Retry:</strong> Cancel running jobs safely without leaving half-written staging files behind (temporary staging folders are excluded from artifact listings and cleaned automatically).</li>
        <li><strong>Visual Artifact Gallery:</strong> Click any completed job to inspect generated images, overlay videos, manifests, and download individual artifacts directly.</li>
      </ul>
    `,
  },

  {
    id: 'api-reference',
    group: 'Operations & Reference',
    title: 'Complete REST API Reference',
    keywords: 'rest api http endpoints fastapi swagger openapi curl header x-visionops-project idempotency',
    lead: 'Every OcuCycle UI action is backed by one of 248 documented FastAPI REST endpoints. Scope any request to an isolated project using X-OcuCycle-Project, or browse the complete endpoint & schema reference on Read the Docs.',
    html: `
      <h2 id="api-conventions">Conventions, Project Scoping &amp; OpenAPI</h2>
      <ul>
        <li><strong>Base URL:</strong> <code>http://127.0.0.1:8080</code> (interactive Swagger UI available live at <code>/docs</code> and OpenAPI schema at <code>/openapi.json</code>).</li>
        <li><strong>Project Scoping Header:</strong> Pass <code>X-OcuCycle-Project: &lt;project_id&gt;</code> on any request to target a specific isolated project (defaults to <code>default</code>).</li>
        <li><strong>Idempotency:</strong> Pass <code>Idempotency-Key: &lt;uuid&gt;</code> on <code>POST /api/v1/jobs</code> to prevent duplicate job submissions on client retries.</li>
      </ul>

      <h2 id="api-core">Core Workspaces, Media, QC &amp; Jobs (<code>/api/v1/...</code>)</h2>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead><tr><th>Method &amp; Route</th><th>Purpose</th></tr></thead>
          <tbody>
            <tr><td><code>GET /api/v1/health/ready</code> · <code>/api/v1/devices</code></td><td>Readiness probe, SQLite status, detected CPU/MPS/CUDA compute devices</td></tr>
            <tr><td><code>GET /api/v1/diagnostics/logs/export</code></td><td>Download live backend diagnostic log file</td></tr>
            <tr><td><code>GET /api/v1/auth/status</code> · <code>POST /bootstrap</code> · <code>/login</code> · <code>/logout</code></td><td>Team server auth status, first-admin bootstrap, cookie/JWT login &amp; logout</td></tr>
            <tr><td><code>GET/POST /api/v1/auth/users</code> · <code>GET/POST/DELETE /api/v1/auth/api-keys</code></td><td>Global Admin team account management &amp; Personal API Keys (<code>ocu_live_...</code>)</td></tr>
            <tr><td><code>GET/POST/DELETE /api/v1/v3/projects/{id}/members</code></td><td>Project-level RBAC member assignment (<code>admin</code> / <code>editor</code> / <code>viewer</code>)</td></tr>
            <tr><td><code>GET /api/v1/system/browse-fs</code> · <code>POST /api/v1/system/mkdir</code></td><td>Docker- and remote-team-safe server directory/file browser &amp; subfolder creation</td></tr>
            <tr><td><code>POST /api/v1/system/pick-folder</code> · <code>/pick-file</code></td><td>Optional native OS dialog when running locally from source</td></tr>
            <tr><td><code>GET /api/v1/sources</code> · <code>GET /api/v1/images</code></td><td>List project videos and images with optional root/subfolder scoping</td></tr>
            <tr><td><code>POST /api/v1/videos/uploads</code> · <code>/api/v1/images/uploads</code></td><td>Multipart upload of videos or images into project storage</td></tr>
            <tr><td><code>POST /api/v1/videos/probe</code> · <code>/extract-hard-frame</code></td><td>FFprobe metadata inspection &amp; synchronized failure frame extraction</td></tr>
            <tr><td><code>POST /api/v1/jobs</code> · <code>GET /api/v1/jobs/{id}</code></td><td>Submit, inspect, cancel (<code>/cancel</code>), retry (<code>/retry</code>), or browse artifacts (<code>/artifacts</code>)</td></tr>
            <tr><td><code>POST /api/v1/datasets/split</code> · <code>/qc</code> · <code>/doctor</code></td><td>Anti-leakage split, Laplacian blur QC, and Dataset Doctor integrity audit</td></tr>
            <tr><td><code>POST /api/v1/search/similar</code> · <code>/similar/export</code></td><td>Visual similarity neighbor search &amp; CSV/JSON/Folder export</td></tr>
            <tr><td><code>POST /api/v1/pipelines/run</code></td><td>Execute configurable 4-stage Extract → Transform → QC → Split pipeline</td></tr>
            <tr><td><code>POST /api/v1/files/rename/preview</code> · <code>/execute</code></td><td>Two-phase collision-checked batch rename dry-run &amp; execution</td></tr>
          </tbody>
        </table>
      </div>

      <h2 id="api-ai">AI Studios, Live Inference, Multi-Task Evaluation &amp; Conversion</h2>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead><tr><th>Method &amp; Route</th><th>Purpose</th></tr></thead>
          <tbody>
            <tr><td><code>GET /api/v1/models</code> · <code>POST /api/v1/segmentation/predict</code></td><td>List segmentation models &amp; run SAM 2/3/DINOv3 segmentation + polygon JSON</td></tr>
            <tr><td><code>GET /api/v1/depth/models</code> · <code>POST /api/v1/depth/predict</code></td><td>List depth models &amp; run Depth Anything V2 (Relative/Metric) or custom ONNX</td></tr>
            <tr><td><code>GET /api/v1/detection/models</code> · <code>POST /api/v1/detection/predict</code></td><td>List detectors &amp; run Grounding DINO / RT-DETR + <code>POST /api/v1/exports/boxes</code></td></tr>
            <tr><td><code>GET /api/v1/inference/models</code> · <code>POST /api/v1/inference/run</code></td><td>Task-filtered weights, upload weights/YAML, run live inference &amp; export run telemetry</td></tr>
            <tr><td><code>POST /api/v1/evaluation/tide</code> · <code>/auto-optimize</code></td><td>TIDE 6-bucket error diagnostics &amp; Safe Deterministic RSI optimizer</td></tr>
            <tr><td><code>POST /api/v1/evaluation/segmentation</code> · <code>/depth</code> · <code>/classification</code></td><td>Multi-task evaluation (mIoU/Dice, AbsRel/RMSE/δ1-3, Top-1/5 &amp; Confusion Matrix)</td></tr>
            <tr><td><code>GET /api/v1/conversion/capabilities</code> · <code>POST /api/v1/conversion/convert</code></td><td>Compatibility matrix &amp; PyTorch/ONNX conversion with ORT parity verification</td></tr>
            <tr><td><code>GET /api/v1/mcp/manifest</code> · <code>POST /api/v1/mcp/call</code></td><td>MCP tool discovery &amp; execution + <code>/api/v1/agent/plan</code> &amp; <code>/execute</code></td></tr>
          </tbody>
        </table>
      </div>

      <h2 id="api-v3">Scale Catalog, Versioning, VisionVCS, One-Shot &amp; Post-Training (<code>/api/v1/v3/...</code>)</h2>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead><tr><th>Route Group</th><th>Key Endpoints</th></tr></thead>
          <tbody>
            <tr><td><strong>Projects</strong></td><td><code>GET/POST /api/v1/v3/projects</code> · <code>GET/DELETE /api/v1/v3/projects/{id}</code></td></tr>
            <tr><td><strong>Dataset Catalog</strong></td><td><code>POST /api/v1/v3/catalog/scan</code> · <code>GET /assets</code> · <code>/folders</code> · <code>/stats</code> · <code>POST /jobs/batch-transform</code> · <code>GET/POST /cloud/mounts</code></td></tr>
            <tr><td><strong>Split &amp; Pipeline Versioning</strong></td><td><code>GET /api/v1/v3/splits/diff</code> · <code>POST /datasets/{id}/snapshots</code> · <code>POST /pipelines/{id}/rollback</code></td></tr>
            <tr><td><strong>Git VisionVCS</strong></td><td><code>GET /api/v1/v3/vcs/status</code> · <code>POST /stage-dir</code> · <code>/commit</code> · <code>/branches</code> · <code>/tags</code> · <code>/diff</code> · <code>/merge</code> · <code>/checkout</code> · <code>/revert</code> · <code>/reset</code> · <code>/annotations/import-coco</code></td></tr>
            <tr><td><strong>Multi-Cam Episodes</strong></td><td><code>GET/POST /api/v1/v3/episodes</code> · <code>POST /episodes/split</code> · <code>POST /episodes/{id}/stage-vcs</code></td></tr>
            <tr><td><strong>Embeddings &amp; One-Shot</strong></td><td><code>POST /api/v1/v3/similarity/index</code> · <code>/search</code> · <code>/duplicates</code> · <code>/leakage</code> · <code>GET /scatter</code> · <code>POST /autolabel/oneshot/run</code> · <code>/export-reviewed</code></td></tr>
            <tr><td><strong>Curation &amp; Shards</strong></td><td><code>POST /api/v1/v3/frontier/blobs/ingest</code> · <code>GET /blobs/fsck</code> · <code>POST /shards/export</code> · <code>/curation/motion-keyframes</code> · <code>/semdedup-coreset</code> · <code>/pii-redact</code> · <code>/mixtures/compose</code></td></tr>
            <tr><td><strong>Post-Training Audits</strong></td><td><code>POST /api/v1/v3/frontier/eval/label-noise</code> · <code>/slice-regression</code> · <code>/temporal-flicker</code> · <code>/quantization-parity</code></td></tr>
            <tr><td><strong>SFT, RLHF &amp; GRPO</strong></td><td><code>GET/POST /api/v1/v3/frontier/arena/preferences</code> · <code>GET /arena/audit</code> · <code>POST /arena/export-dpo</code> · <code>POST /sft/export</code> · <code>/sft/validate</code> · <code>/rlvr/grpo-build</code></td></tr>
            <tr><td><strong>Scale Accelerators</strong></td><td><code>GET /api/v1/v3/scale/accelerators</code> · <code>POST /metadata-filter</code> · <code>/async-ingest</code> · <code>/ann-dedup</code> · <code>/vl-funnel</code> · <code>/recaption-ocr</code> · <code>/stream-probe</code> · <code>/benchmark</code></td></tr>
          </tbody>
        </table>
      </div>

      <h2 id="api-curl">Quick cURL Example</h2>
      <div class="code-card">
        <div class="code-card-head"><span>Trigger Project-Scoped Split via REST</span><button type="button" class="copy-btn" data-copy-code>Copy</button></div>
        <pre><code>curl -X POST http://127.0.0.1:8080/api/v1/datasets/split \\
  -H "Content-Type: application/json" \\
  -H "X-OcuCycle-Project: default" \\
  -d '{
    "input_root_alias": "output",
    "output_root_alias": "output",
    "output_relative_dir": "dataset_split_v1",
    "relative_paths": ["dataset_run_01"],
    "train_ratio": 0.7, "val_ratio": 0.2, "test_ratio": 0.1,
    "seed": 42, "group_by_source": true
  }'</code></pre>
      </div>
    `,
  },

  {
    id: 'sdk-cli-reference',
    group: 'Operations & Reference',
    title: 'Python SDK & Unified vision CLI',
    keywords: 'python sdk visionops asyncvisionops cli vision command ci gate exit code 2 benchmark m5 pro',
    lead: 'Automate every workflow from Python notebooks, training scripts, or headless CI/CD pipelines using OcuCycle, AsyncOcuCycle, OcuCycleDataset, OcuCycleView, @ocucycle_operator, and 45+ ocucycle / vision CLI commands.',
    html: `
      <h2 id="python-sdk">Lightweight Python SDK (Sync &amp; Async)</h2>
      <p>The Python SDK requires only <code>httpx</code> (zero PyTorch or OpenCV overhead on client machines) and wraps Video, Images, Datasets, Durable Jobs, and Integrations cleanly:</p>
      <div class="code-card">
        <div class="code-card-head"><span>Synchronous Client · visionops.sdk.OcuCycle</span><button type="button" class="copy-btn" data-copy-code>Copy</button></div>
        <pre><code>from ocucycle import OcuCycle

with OcuCycle("http://127.0.0.1:8080") as client:
    print(client.health())

    # 1. List and extract frames from videos in input/
    videos = client.video.list_sources()
    job = client.video.extract_frames(
        source_paths=[videos[0]["relative_path"]],
        output_relative_dir="frames_batch_01",
        mode="fps",
        target_fps=2.0,
        image_format="webp",
    )
    result = job.wait(timeout=300.0)

    # 2. Batch letterbox transform with exact inverse provenance
    tjob = client.images.transform(
        source_paths=["frames_batch_01"],
        output_relative_dir="frames_640",
        resize_mode="letterbox",
        width=640,
        height=640,
    )
    tjob.wait()

    # 3. Quality Control &amp; Anti-Leakage Split
    qc = client.datasets.qc(["frames_640"], blur_threshold=20.0)
    split = client.datasets.split(["frames_640"], "split_v1", train_ratio=0.7, val_ratio=0.2, test_ratio=0.1)

    # 4. Push to Label Studio / MLflow / S3 / SQL
    client.integrations.export_sql(run_name="batch_01", output_relative_dir="sql_out")</code></pre>
      </div>

      <div class="code-card">
        <div class="code-card-head"><span>Asynchronous Client · ocucycle.AsyncOcuCycle</span><button type="button" class="copy-btn" data-copy-code>Copy</button></div>
        <pre><code>import asyncio
from ocucycle import AsyncOcuCycle

async def main():
    client = AsyncOcuCycle.from_env()  # reads OCUCYCLE_BASE_URL &amp; OCUCYCLE_API_KEY
    videos = await client.video.list_sources()
    handle = await client.video.extract_frames([videos[0]["relative_path"]], "async_frames", every_nth=15)
    done = await handle.wait()
    print("Completed job:", done["id"], done["status"])

asyncio.run(main())</code></pre>
      </div>

      <h2 id="vision-cli">Unified <code>vision</code> CLI (35+ Subcommands)</h2>
      <p>Installed automatically as <code>vision</code> inside your virtual environment, supporting headless dataset automation, VisionVCS, SFT/RLHF packaging, and CI/CD quality gates:</p>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead><tr><th>Command</th><th>Description</th></tr></thead>
          <tbody>
            <tr><td><code>vision status</code> · <code>vision accelerators</code></td><td>Project counts, catalog/blob health &amp; installed Apache-2.0 accelerators</td></tr>
            <tr><td><code>vision projects list</code> · <code>create</code></td><td>Manage isolated local projects from terminal</td></tr>
            <tr><td><code>vision scan --dir &lt;path&gt;</code></td><td>Stream-scan media into SQLite WAL catalog</td></tr>
            <tr><td><code>vision blobs ingest</code> · <code>fsck</code> · <code>gc</code></td><td>CAS blob deduplication, integrity verification &amp; garbage collection</td></tr>
            <tr><td><code>vision sample-video</code> · <code>redact</code> · <code>dedup</code> · <code>histograms</code></td><td>Motion-gated keyframes, PII face/plate redaction, SemDeDup coreset &amp; slice stats</td></tr>
            <tr><td><code>vision export shards</code></td><td>Pack WebDataset <code>.tar</code> shards + Parquet/CSV/SQLite indexes</td></tr>
            <tr><td><code>vision add</code> · <code>commit</code> · <code>log</code> · <code>tag</code> · <code>diff</code> · <code>checkout</code></td><td>Git-style VisionVCS staging, atomic commits, semantic IoU diff &amp; checkout</td></tr>
            <tr><td><code>vision branch</code> · <code>switch</code> · <code>merge</code> · <code>revert</code> · <code>reset</code></td><td>Branch lifecycle, 3-way annotation merge, inverse revert &amp; audited reset</td></tr>
            <tr><td><code>vision episodes list</code> · <code>create</code> · <code>split</code></td><td>Multi-camera synchronized robotics/AV episodes &amp; leakage-free splits</td></tr>
            <tr><td><code>vision audit label-noise</code></td><td>Audit GT annotations vs. teacher predictions (F121)</td></tr>
            <tr><td><code>vision eval regression</code> · <code>flicker</code> · <code>parity</code></td><td>Slice regression matrix (F130), temporal flicker (F131) &amp; quantization parity (F133)</td></tr>
            <tr><td><code>vision arena export</code> · <code>audit</code></td><td>Export Blind Elo preferences to TRL DPO/KTO/RM &amp; audit bias/Cohen’s κ</td></tr>
            <tr><td><code>vision sft export</code> · <code>validate</code></td><td>Compile Qwen-VL/ShareGPT/LLaVA SFT JSONL &amp; run contamination hygiene CI gate</td></tr>
            <tr><td><code>vision rlvr build</code></td><td>Score visual rollouts → Best-of-N SFT + GRPO + Auto-DPO (F135)</td></tr>
            <tr><td><code>vision filter-meta</code> · <code>vl-funnel</code> · <code>recaption</code> · <code>stream-probe</code> · <code>dist-hash</code></td><td>Polars metadata filter, V-L funnel, VLM recaption/OCR, streaming &amp; Ray hash</td></tr>
            <tr><td><code>vision benchmark --profile standard</code></td><td>Run Section 9 real-hardware speed, latency &amp; peak RSS benchmark suite</td></tr>
          </tbody>
        </table>
      </div>

      <h2 id="ci-gates">Headless CI Quality Gates (Exit Code 0 vs. 2)</h2>
      <p>Use OcuCycle directly inside GitHub Actions or Jenkins to block broken datasets or degraded quantized checkpoints automatically. All gate commands exit with code <strong><code>0</code> on PASS</strong> and code <strong><code>2</code> on deterministic gate FAILURE</strong>:</p>
      <div class="code-card">
        <div class="code-card-head"><span>CI / GitHub Actions Quality Gates</span><button type="button" class="copy-btn" data-copy-code>Copy</button></div>
        <pre><code># Block SFT training if any sample has missing &lt;image&gt; tags or test-set leakage
vision sft validate ./sft_out/train.jsonl --strict

# Block edge deployment if INT8 drops more than 2% F1 vs FP32 baseline
vision eval parity --fp32 fp32_preds.json --quant int8_preds.json --gt gt.json --max-f1-drop 0.02

# Block release if any critical metadata slice regresses beyond tolerance
vision eval regression --model-a baseline.json --model-b candidate.json --gt gt.json

# Run standardized hardware performance benchmark (&lt; 1 GB Peak RSS gate)
vision benchmark --profile standard --markdown var/state/benchmarks/ci_bench.md</code></pre>
      </div>

      <h2 id="verified-benchmarks">Verified Apple M5 Pro Benchmarks (V4.1 · 2026-12-28)</h2>
      <p>Measured live on Apple M5 Pro (<code>Darwin 25.5.0 arm64</code> · 15 CPU cores · Python <code>3.12.13</code>) via <code>ocucycle benchmark --profile standard</code> and <code>scripts/soak_1m_benchmark.py</code>:</p>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead><tr><th>Workload</th><th>Scale</th><th>Measured Result (Apple M5 Pro)</th></tr></thead>
          <tbody>
            <tr><td>1M-Row Catalog Bulk Ingest (SQLite WAL)</td><td>1,000,000 rows (25k chunks)</td><td><strong>77,641.1 rows/s</strong> (12.88 s)</td></tr>
            <tr><td>O(1) Keyset Cursor Pagination @ 1M Rows</td><td>25 deep pages @ 1M rows</td><td><strong>p50 0.449 ms · p95 0.833 ms</strong></td></tr>
            <tr><td>Peak RSS Memory @ 1,000,000 Rows</td><td>Full 1M soak + SIGKILL recovery</td><td><strong>187.3 MB Peak RSS</strong> (&lt;1 GB PASS)</td></tr>
            <tr><td>WebDataset <code>.tar</code> Crash-Resumable Streaming (F051)</td><td>250 samples / 28 shards</td><td><strong>1,658.67 MB/s</strong> (15,546 samples/s)</td></tr>
            <tr><td>CAS Blob Ingestion (<code>sha256</code> / <code>blake2b</code>)</td><td>250 imgs (26.67 MB)</td><td><strong>415.48 MB/s</strong> / <strong>352.37 MB/s</strong></td></tr>
            <tr><td>VisionVCS Atomic CAS Commit / Semantic IoU Diff</td><td>250 samples</td><td><strong>3.62 ms</strong> / <strong>0.94 ms</strong></td></tr>
            <tr><td>Polars Metadata-First Pre-Download Filter (F010)</td><td>100,000 rows (71,083 kept)</td><td><strong>28,047.3 rows/s</strong> (35.7 MB py peak)</td></tr>
            <tr><td>ANN Cosine Deduplication (<code>numpy_chunked_blas</code>)</td><td>2,000 × 128-d vectors</td><td><strong>204,081.6 vecs/s</strong> (9.8 ms)</td></tr>
            <tr><td>Peak RSS (Full Standard Suite)</td><td>All 8 engines sequential</td><td><strong>393.45 MB Peak RSS</strong> (&lt;1 GB PASS)</td></tr>
          </tbody>
        </table>
      </div>
    `,
  },

  /* ========================================================================
     NEW V4.1 DEEP PRODUCT, ARCHITECTURE & WORKED-EXAMPLE GUIDES (27 – 32)
     ======================================================================== */
  {
    id: 'onboarding-sdk-jupyter',
    group: 'Getting Started',
    title: '60s Instant Demo, Migrators & Jupyter SDK',
    keywords: 'ocucycle demo quickstart sixty second starter migrator import-from fiftyone roboflow label studio cvat ocucycledataset pytorch dataloader huggingface jupyter colab widget',
    lead: 'Experience every flagship OcuCycle V4.1 studio in 60 seconds without hunting for datasets, migrate existing projects from FiftyOne/Roboflow/Label Studio/CVAT in one command, and stream curated snapshots directly into PyTorch, Hugging Face, WebDataset, or Jupyter notebooks.',
    html: `
      <h2 id="onb-what">1. What These Tools Are &amp; Why They Matter</h2>
      <p>Adopting a new computer vision platform normally fails in the first 15 minutes: engineers either stare at an empty UI with no test data, dread writing fragile migration scripts to move annotations out of Roboflow or FiftyOne, or struggle to load versioned snapshots back into a PyTorch training loop. OcuCycle V4.1 eliminates all three friction points:</p>
      <ul>
        <li><strong><code>ocucycle demo</code> (60-Second Instant Mode):</strong> Generates a completely offline, pure Apache-2.0 synthetic street-scene workspace (zero external downloads required) pre-populated with Catalog rows, DuckDB quality metrics, two diverged <strong>VisionVCS</strong> branches, and two evaluated model runs (<strong>Model A</strong> vs. <strong>Model B</strong>).</li>
        <li><strong><code>ocucycle import-from</code> (1-Command Migrators):</strong> Converts exports from <strong>FiftyOne</strong>, <strong>Roboflow</strong> (COCO/YOLO/VOC), <strong>Label Studio</strong> JSON, and <strong>CVAT XML</strong> directly into an isolated OcuCycle project with an initial atomic VisionVCS commit.</li>
        <li><strong><code>OcuCycleDataset</code> + Jupyter Widgets:</strong> Reads any local VisionVCS branch, tag, or commit directly into Python — zero running server required — and converts it in one line to a PyTorch <code>DataLoader</code>, Hugging Face <code>Dataset</code>, WebDataset <code>.tar</code> shards, or interactive inline HTML/SVG notebook grid.</li>
      </ul>

      <h2 id="onb-arch">2. Backend Architecture Under the Hood</h2>
      <ul>
        <li><strong>Deterministic Demo Generator (<code>core/onboarding/demo.py</code>):</strong> Synthesizes realistic daytime, dusk, and dark-night street images (vehicles, pedestrians, cyclists, traffic signs) via Pillow + NumPy, renders an optional MP4 clip via FFmpeg, streams assets into SQLite WAL, commits baseline labels to <code>main</code>, creates a second branch <code>fix/night-pedestrians</code> with tighter boxes and recovered night false negatives, computes Brain quality scores, and seeds two evaluation tables (<code>model_a_baseline</code> vs. <code>model_b_candidate</code>).</li>
        <li><strong>Archive-Hardened Migrators (<code>core/onboarding/migrators.py</code>):</strong> Before extracting any <code>.zip</code> or <code>.tar</code> archive, every member passes through <code>safe_extract_archive()</code> in <code>core/security/guards.py</code>, blocking Zip-Slip/Tar-Slip path traversal, symlinks, and decompression bombs. Every source format is normalized into OcuCycle’s single canonical Pydantic annotation schema before staging to VisionVCS.</li>
        <li><strong>Zero-Daemon Notebook SDK (<code>visionops/sdk/dataset.py</code>):</strong> <code>OcuCycleDataset.from_local()</code> opens the project’s <code>visionvcs</code> tree and <code>MediaCatalog</code> directly on disk. Its <code>_repr_html_()</code> and <code>.show_grid()</code> methods encode resized JPEG data URIs paired with crisp vector SVG <code>&lt;rect&gt;</code> overlays and inline vanilla-JS split-filter / toggle-boxes controls — working natively in JupyterLab, VS Code Notebooks, and Google Colab with zero custom extensions.</li>
      </ul>

      <h2 id="onb-how">3. Step-by-Step How to Use It</h2>
      <ol>
        <li><strong>Spin up the 60-second sandbox:</strong> Run <code>ocucycle demo</code> (or click <strong>Load 60s Starter Demo</strong> from the Overview workspace).</li>
        <li><strong>Explore live features immediately:</strong> Switch to project <code>ocucycle-demo</code> in the top bar → test DuckDB NL-to-SQL in <strong>Dataset Catalog</strong>, run a Semantic IoU Diff between <code>main</code> and <code>fix/night-pedestrians</code> in <strong>Dataset Versioning</strong>, or click Model A vs. Model B overlays.</li>
        <li><strong>Migrate your real team dataset:</strong> Point <code>ocucycle import-from</code> at any exported folder, JSON/XML file, or <code>.zip</code> archive from Roboflow, FiftyOne, Label Studio, or CVAT.</li>
        <li><strong>Train or inspect in Jupyter:</strong> Import <code>OcuCycleDataset</code> in your training script or notebook to iterate batches or visualize boxes inline.</li>
      </ol>

      <h2 id="onb-example">4. Complete Worked Real-World Example</h2>
      <p><strong>Scenario:</strong> You want to migrate a Roboflow PPE-helmet dataset export into OcuCycle, inspect the <code>train</code> split inside a Jupyter notebook, and hand it directly to a PyTorch training loop.</p>
      <div class="code-card">
        <div class="code-card-head"><span>Step 1 · Terminal: Bootstrap Demo or Migrate Existing Roboflow Archive</span><button type="button" class="copy-btn" data-copy-code>Copy</button></div>
        <pre><code># Try the instant 60-second demo first:
ocucycle demo --slug ocucycle-demo --num-images 24

# Or migrate a real Roboflow ZIP export cleanly into a new isolated project:
ocucycle import-from roboflow ./exports/ppe_helmets_v3.zip \\
  --project-name "PPE Helmets" \\
  --project-slug ppe-helmets \\
  --message "Initial Roboflow v3 import"</code></pre>
      </div>
      <div class="code-card">
        <div class="code-card-head"><span>Step 2 · Python / Jupyter Notebook: Inspect Inline &amp; Feed PyTorch / HF / WebDataset</span><button type="button" class="copy-btn" data-copy-code>Copy</button></div>
        <pre><code>from ocucycle import OcuCycleDataset

# Load directly from VisionVCS HEAD (or any branch/tag like "v1.0.0") — no server needed
ds = OcuCycleDataset.from_local(
    state_dir="./var/state",
    output_root="./data/output",
    project_id="ocucycle-demo",
    vcs_ref="fix/night-pedestrians",
)

print(ds.summary())
# -&gt; {'name': 'OcuCycle 60s Starter Demo', 'num_samples': 24, 'splits': {'train': 16, 'val': 5, 'test': 3}, ...}

# 1. Interactive HTML/SVG grid widget in Jupyter / Colab (with Split pills &amp; Toggle Boxes!)
ds.show_grid(limit=12, show_boxes=True)

# 2. Hand directly to PyTorch training DataLoader
train_loader = ds.select_split("train").to_pytorch_dataloader(batch_size=8, shuffle=True)
images, targets = next(iter(train_loader))
print("Batch:", len(images), "Sample 0 boxes shape:", targets[0]["boxes"].shape)

# 3. Export to Hugging Face Dataset or deterministic WebDataset .tar shards
hf_ds = ds.to_huggingface_dataset(include_images=False)
wds = ds.to_webdataset("./data/output/wds_night_fix", shard_max_mb=100.0)</code></pre>
      </div>
    `,
  },

  {
    id: 'duckdb-analytics-overlays',
    group: 'Scale, Versioning & Curation',
    title: 'DuckDB Cross-Filtering, NL-to-SQL & Overlays',
    keywords: 'duckdb arrow cross filtering histograms facets natural language nl-to-sql overlays gt model a model b tp fp fn drill down uniqueness representativeness hardness mistakenness ocucycleview',
    lead: 'Eliminate MongoDB lag forever: run sub-10 ms embedded DuckDB cross-filtering histograms, type plain-English slice queries, auto-score dataset hardness/uniqueness/mistakenness, and toggle Ground Truth vs. Model A vs. Model B boxes with clickable TP/FP/FN drill-down right inside Dataset Catalog.',
    html: `
      <h2 id="duck-what">1. What It Is &amp; Why It Matters</h2>
      <p>Legacy dataset tools store sample metadata in document databases like MongoDB that require heavy background daemons and slow down dramatically when recomputing sidebar histograms or comparing two model runs across 100,000+ images. Furthermore, finding a tricky failure slice (such as <em>"dark blurry images where Model A missed pedestrians"</em>) usually forces engineers to write custom Python scripts outside the UI.</p>
      <p>OcuCycle V4.1 embeds <strong>DuckDB + zero-copy PyArrow</strong> directly inside the Dataset Catalog and pairs it with versioned per-sample prediction tables, bringing four capabilities together in one viewport:</p>
      <ul>
        <li><strong>Live Cross-Filtering Sidebar Histograms:</strong> Instant bar charts for classes, splits, label states, resolution buckets, blur sharpness, brightness, box counts, and confidence — updating in milliseconds as you refine slices.</li>
        <li><strong>Natural-Language-to-SQL Slice Bar:</strong> Type plain English like <code>dark images with &gt;2 pedestrians and blur &lt; 25</code> or explicit read-only SQL predicates to slice millions of assets without writing a script.</li>
        <li><strong>GT + Model A + Model B Visual Overlays &amp; TP/FP/FN Drill-Down:</strong> Toggle Ground Truth, Baseline Model A, and Candidate Model B bounding boxes directly on Catalog thumbnails and Lightbox — and click any <code>FP</code>, <code>FN</code>, or regression bucket to inspect the exact failing frames.</li>
        <li><strong>Automated Quality ("Brain") Scoring:</strong> Auto-computes sortable per-sample <strong>Uniqueness</strong>, <strong>Representativeness</strong>, <strong>Hardness</strong>, <strong>Mistakenness (Label Noise)</strong>, <strong>Blur</strong>, and <strong>Brightness</strong> scores so you sort the highest-value samples to the top.</li>
      </ul>

      <h2 id="duck-arch">2. Backend Architecture Under the Hood</h2>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead><tr><th>Subsystem</th><th>Implementation Detail</th></tr></thead>
          <tbody>
            <tr><td><strong>Embedded OLAP Engine</strong></td><td><code>core/analytics/duckdb_engine.py</code> reads SQLite WAL / PostgreSQL catalog &amp; evaluation tables into an in-process <strong>read-only DuckDB</strong> analytical frame for vectorized columnar aggregations, quantile bucketing, and Arrow export.</td></tr>
            <tr><td><strong>Safe NL-to-SQL Compiler</strong></td><td><code>compile_nl_to_sql_where()</code> parses natural-language constraints (lighting, blur, resolution, class counts, split, TP/FP/FN error flags) into deterministic SQL predicates, then passes every expression through <code>validate_readonly_sql_where()</code> — an AST/keyword firewall blocking DDL/DML, semicolons, <code>ATTACH</code>, <code>COPY</code>, and shell/file functions.</td></tr>
            <tr><td><strong>Versioned Prediction Tables</strong></td><td>Model runs uploaded or ingested via <code>POST /api/v1/v3/analytics/eval-runs</code> store per-sample boxes + Hungarian IoU match tags (<code>TP</code> / <code>FP</code> / <code>FN</code>) keyed by <code>relative_path</code>, enabling instant SQL run-vs-run diffs (<code>POST .../eval-runs/diff</code>).</td></tr>
            <tr><td><strong>Quality Scoring Pipeline</strong></td><td>Computes Laplacian variance (blur), luminance histograms (brightness/exposure), embedding kNN distance (Uniqueness &amp; Representativeness), prediction entropy/margin (Hardness), and high-confidence model-vs-GT disagreement (Mistakenness) in bounded chunks.</td></tr>
          </tbody>
        </table>
      </div>

      <h2 id="duck-how">3. Step-by-Step How to Use It</h2>
      <ol>
        <li>Open <strong>Data Engine → Dataset Catalog</strong> on any indexed project (or run <code>ocucycle demo</code> for pre-seeded Model A &amp; Model B runs).</li>
        <li>Click <strong>Score Quality</strong> (or run <code>ocucycle score-quality</code>) to populate Uniqueness, Hardness, Mistakenness, Blur, and Brightness metrics.</li>
        <li>In the top <strong>DuckDB NL / SQL Slice Bar</strong>, type an English filter (e.g., <code>dark images with blur &lt; 25</code>) and press Enter — watch the left <strong>Live Facets</strong> histograms and thumbnail grid cross-filter immediately.</li>
        <li>In the <strong>Overlays &amp; Run Diff</strong> strip, toggle <strong>GT</strong>, select <strong>Model A</strong> and <strong>Model B</strong>, drag the confidence slider, or filter specifically to <code>FN</code> (missed detections) or <code>FP</code> (false alarms).</li>
        <li>Click any thumbnail to open the <strong>Lightbox</strong> and inspect pixel-accurate Ground Truth vs. Model A vs. Model B boxes side-by-side.</li>
      </ol>

      <h2 id="duck-example">4. Complete Worked Real-World Example</h2>
      <p><strong>Scenario:</strong> After training a new night-vision detector (<code>model_b_candidate</code>), your overall mAP rose by +1.8%, but you want to verify exactly which dark frames Model B fixed vs. regressed — and pull the hardest remaining false-negative object crops into a PyArrow table for active learning.</p>
      <div class="code-card">
        <div class="code-card-head"><span>Terminal · Score Quality &amp; Run Natural-Language DuckDB Query</span><button type="button" class="copy-btn" data-copy-code>Copy</button></div>
        <pre><code># 1. Compute Brain quality scores over the project catalog
ocucycle --project ocucycle-demo score-quality

# 2. Query dark blurry scenes straight from the CLI using DuckDB NL-to-SQL
ocucycle --project ocucycle-demo query "dark images with blur &lt; 45" --sort hardness_desc --limit 20</code></pre>
      </div>
      <div class="code-card">
        <div class="code-card-head"><span>Python SDK · Chain Lazy OcuCycleView &amp; Extract Hard Patch Crops as Arrow</span><button type="button" class="copy-btn" data-copy-code>Copy</button></div>
        <pre><code>from ocucycle import OcuCycleView, Settings
from ocucycle.core.analytics.duckdb_engine import CatalogAnalyticsEngine

analytics = CatalogAnalyticsEngine(Settings())

# Immutable lazy view compiled to read-only DuckDB SQL
hard_pedestrians = (
    OcuCycleView.from_catalog(analytics, project_id="ocucycle-demo")
    .match("dark images with blur &lt; 45")
    .filter_labels(class_name="pedestrian", min_boxes=1, error_type="FN")
    .sort_by("hardness", desc=True)
    .limit(50)
)

print("Compiled read-only SQL:", hard_pedestrians.to_sql())
patch_arrow = hard_pedestrians.to_patches().to_arrow()
print("Hard pedestrian crops ready for active learning:", patch_arrow.num_rows)</code></pre>
      </div>
    `,
  },

  {
    id: 'formats-lance-httpfs',
    group: 'Scale, Versioning & Curation',
    title: '8-Format Interop, Multimodal Lance & Cloud httpfs',
    keywords: 'pascal voc cvat xml cityscapes tfrecord obb rotated boxes keypoints pose semantic masks huggingface parquet lance multimodal columnar duckdb httpfs s3 r2 gcs cloud sql',
    lead: 'Import and export 8 computer vision annotation formats with verified round-trip precision, pack unified multimodal Lance bundles (images + vectors + boxes + quality in one columnar dataset), and run zero-copy DuckDB httpfs SQL directly against remote S3, Cloudflare R2, GCS, or HTTPS Parquet files.',
    html: `
      <h2 id="fmt-what">1. What It Is &amp; Why It Matters</h2>
      <p>Real vision pipelines rarely stay inside one annotation format: autonomous driving teams mix <strong>Cityscapes</strong> semantic masks with <strong>COCO</strong> boxes, aerial/satellite teams need <strong>OBB (Oriented Rotated Bounding Boxes)</strong>, robotics/sports teams need <strong>2D Keypoints / Pose</strong>, legacy tools export <strong>Pascal VOC / CVAT XML / TFRecords</strong>, and ML researchers publish on <strong>Hugging Face Datasets Hub</strong>. Meanwhile, modern multimodal labs increasingly want one unified columnar store (<strong>Lance</strong>) combining raw pixels, embeddings, and labels — plus zero-copy cloud querying (<strong>DuckDB <code>httpfs</code></strong>) without downloading terabytes from S3.</p>
      <p>OcuCycle V4.1 ships all of these in pure Apache-2.0 open source — zero paid commercial connectors required.</p>

      <h2 id="fmt-arch">2. Backend Architecture Under the Hood</h2>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead><tr><th>Engine</th><th>Architecture &amp; Precision Guarantees</th></tr></thead>
          <tbody>
            <tr><td><strong>8-Format Canonical Interop</strong><br><code>core/interop/formats.py</code></td><td>Every importer converts into OcuCycle’s single strict canonical schema (preserving rotated <code>angle_deg</code> / <code>obb_xywha</code>, <code>keypoints</code> <code>[x,y,v]</code> triplets, polygon rings, and class IDs) with automated round-trip unit tests covering: <code>pascal_voc</code>, <code>cvat</code>, <code>cityscapes</code>, <code>tfrecord</code>, <code>obb</code>, <code>keypoints</code>, <code>semantic_masks</code>, and <code>hf_parquet</code>.</td></tr>
            <tr><td><strong>Multimodal Lance Bundle</strong><br><code>core/interop/lance_httpfs.py</code></td><td>Joins project catalog rows, VisionVCS annotations, quality scores, 128-d/512-d embedding vectors, and optional raw image bytes into a PyArrow schema and writes native <code>.lance</code> tables (with lossless Arrow Parquet fallback when optional <code>pylance</code> is absent).</td></tr>
            <tr><td><strong>Zero-Copy DuckDB <code>httpfs</code></strong></td><td>Executes read-only DuckDB SQL with byte-range HTTP/S3 reads directly over remote <code>s3://</code>, <code>r2://</code>, <code>gcs://</code>, or <code>https://</code> Parquet/CSV/JSONL URIs — guarded by SSRF URL validation and our read-only SQL AST validator.</td></tr>
            <tr><td><strong>Hugging Face Datasets Hub</strong></td><td>Pushes or pulls Apache Parquet multimodal splits cleanly via <code>huggingface_hub</code> using your optional <code>HF_TOKEN</code>.</td></tr>
          </tbody>
        </table>
      </div>

      <h2 id="fmt-how">3. Step-by-Step How to Use It</h2>
      <ol>
        <li>Open <strong>Data Engine → Dataset Versioning → Interop, Lance &amp; Cloud</strong> (or use the CLI commands below).</li>
        <li><strong>Format Conversion:</strong> Choose any of the 8 supported formats to export your current VisionVCS HEAD (or import external labels straight into canonical JSON for staging).</li>
        <li><strong>Multimodal Lance Export:</strong> Select your folder and embedder, optionally check <strong>Embed Raw Image Bytes</strong> for completely self-contained training storage, and click <strong>Export Lance Bundle</strong>.</li>
        <li><strong>Zero-Copy Cloud SQL (<code>httpfs</code>):</strong> Paste any remote <code>https://</code> or <code>s3://</code> Parquet manifest URL, enter an optional <code>WHERE</code> clause (e.g., <code>width &gt;= 1024 AND blur_score &gt; 30</code>), and query rows instantaneously without downloading the archive.</li>
      </ol>

      <h2 id="fmt-example">4. Complete Worked Real-World Example</h2>
      <p><strong>Scenario:</strong> You annotated aerial drone vehicles with rotated OBB boxes, need to deliver both a CVAT XML archive to an external QA vendor and a unified Lance multimodal bundle to your PyTorch training cluster, and also want to inspect a remote Parquet dataset manifest on S3 before downloading it.</p>
      <div class="code-card">
        <div class="code-card-head"><span>Terminal · Round-Trip Format Export, Lance Bundle &amp; Cloud httpfs Query</span><button type="button" class="copy-btn" data-copy-code>Copy</button></div>
        <pre><code># 1. Export VisionVCS HEAD to CVAT XML and Rotated OBB formats
ocucycle export-format --format cvat --out ./data/output/vendor_cvat_xml --split train
ocucycle export-format --format obb  --out ./data/output/drone_obb_v4    --split train

# 2. Import vendor-corrected CVAT XML back into canonical JSON
ocucycle import-format --format cvat --source ./data/output/vendor_cvat_xml/annotations.xml

# 3. Export a unified multimodal Lance bundle (images + vectors + boxes + quality scores)
ocucycle lance-export --out ./data/output/lance_prod_v4 --include-bytes

# 4. Query a remote Parquet manifest over HTTPS/S3 with zero full-file download
ocucycle httpfs-query "s3://my-vision-lake/manifests/2026_q4.parquet" \\
  --where "width &gt;= 1280 AND split = 'val'" --limit 25</code></pre>
      </div>
    `,
  },

  {
    id: 'team-review-training-plugins',
    group: 'Operations & Reference',
    title: 'Team Review Queues, External Training & Plugins',
    keywords: 'maker checker review queue comments cohen kappa consensus undo redo external training dispatch slurm modal runpod skypilot kubernetes github actions plugin operator ocucycle_operator sandbox',
    lead: 'Coordinate human-in-the-loop QA with Maker-Checker review queues & Cohen’s κ consensus, close the active-learning loop by dispatching frozen VisionVCS tags to 8 external training backends, and extend OcuCycle with zero-React sandboxed Python plugins.',
    html: `
      <h2 id="trp-what">1. What These Three Collaboration Engines Do</h2>
      <ul>
        <li><strong>Native Maker-Checker Team Review Queues:</strong> Replaces fragile external spreadsheets with an in-app review state machine (<code>unlabeled → auto_labeled → needs_review → approved / changes_requested</code>), reviewer assignments, threaded sample/box comments, full undo/redo history, and multi-reviewer <strong>Cohen’s κ</strong> inter-annotator agreement.</li>
        <li><strong>Closed-Loop External Training Dispatch (Inference-Only Preserved):</strong> OcuCycle still <em>never trains inside the server process</em> — instead, you freeze a VisionVCS release tag, dispatch a job to your existing compute (Local CLI, Docker, Slurm, Modal, RunPod, SkyPilot, Kubernetes, or GitHub Actions), and auto-ingest the resulting checkpoint predictions back as a newly evaluated model run ready for Model A vs. Model B diffing.</li>
        <li><strong>Sandboxed Python-Only Plugin SDK (<code>@ocucycle_operator</code>):</strong> ML engineers drop a single <code>.py</code> file with a Pydantic parameter model into <code>plugins/</code> and immediately get an auto-generated React UI form, CLI command (<code>ocucycle plugin run</code>), and MCP Agent tool — without touching React, TypeScript, or Node.js.</li>
      </ul>

      <h2 id="trp-arch">2. Backend Architecture Under the Hood</h2>
      <ul>
        <li><strong>Review State &amp; Consensus Engine (<code>core/collaboration/review_queue.py</code>):</strong> Persists queue items, versioned state-transition stacks (powering instant <code>/undo</code> and <code>/redo</code>), threaded comments, and per-reviewer judgments in SQLite WAL / PostgreSQL 16. Automatically computes pairwise observed agreement vs. chance agreement (Cohen’s κ) across assigned reviewers.</li>
        <li><strong>External Training Orchestrator (<code>core/collaboration/training_dispatch.py</code>):</strong> Generates deterministic, auditable launch specs for 8 provider adapters (<code>local_cli</code>, <code>docker</code>, <code>slurm</code>, <code>modal</code>, <code>runpod</code>, <code>skypilot</code>, <code>kubernetes</code>, <code>github_actions</code>) pinned to an immutable VisionVCS commit SHA. Outbound webhook URLs pass through SSRF validation (<code>validate_outbound_url()</code>), and ingested prediction files register directly into DuckDB evaluation tables.</li>
        <li><strong>Subprocess-Isolated Plugin Sandbox (<code>core/plugins/registry.py</code>):</strong> Both plugin discovery and execution spawn a fresh child Python interpreter with a stripped environment (zero inherited JWT secrets, <code>HF_TOKEN</code>, AWS keys, or DB passwords), strict wall-clock timeout (5–300 s), and root-scoped <code>OperatorContext</code> passed over stdin JSON.</li>
      </ul>

      <h2 id="trp-how">3. Step-by-Step How to Use It</h2>
      <ol>
        <li><strong>Run Maker-Checker QA:</strong> Open <strong>Operations → Team Review &amp; Plugins → Review Queue</strong>, enqueue a folder or auto-labeled slice, assign reviewers, leave threaded comments on tricky boxes, and check the live <strong>Cohen’s κ Consensus</strong> card before approving.</li>
        <li><strong>Dispatch External Training:</strong> Tag your approved VisionVCS snapshot (e.g., <code>v4.1-approved</code>), open the <strong>External Training Loop</strong> tab, pick your provider (e.g., <code>slurm</code> or <code>modal</code>), dispatch the run, and once finished click <strong>Ingest Predictions</strong> to compare the new model directly inside Dataset Catalog &amp; TIDE Evaluation.</li>
        <li><strong>Add a Custom Python Plugin:</strong> Drop a <code>.py</code> file into <code>plugins/</code>, reload the <strong>Plugins &amp; Operators</strong> panel (or run <code>ocucycle plugin list</code>), fill out the auto-generated Pydantic form, and run it safely in a sandboxed subprocess.</li>
      </ol>

      <h2 id="trp-example">4. Complete Worked Real-World Example</h2>
      <p><strong>Scenario:</strong> Write a 20-line custom plugin that flags extreme panoramic or corrupt-aspect images across your project, then run it from the CLI or UI without rebuilding the frontend.</p>
      <div class="code-card">
        <div class="code-card-head"><span>plugins/aspect_ratio_auditor.py · Zero-React Declarative Plugin</span><button type="button" class="copy-btn" data-copy-code>Copy</button></div>
        <pre><code>from pydantic import BaseModel, Field
from ocucycle import OperatorContext, ocucycle_operator

class AspectParams(BaseModel):
    max_ratio: float = Field(default=3.0, ge=1.0, le=20.0)
    limit: int = Field(default=500, ge=1, le=50000)

@ocucycle_operator(
    name="aspect_ratio_auditor",
    title="Extreme Aspect-Ratio Auditor",
    description="Flags images whose width/height ratio exceeds max_ratio.",
    category="quality",
    params_model=AspectParams,
)
def run(ctx: OperatorContext, params: AspectParams) -&gt; dict:
    from PIL import Image
    flagged = []
    for p in sorted(ctx.output_root.rglob("*.jpg"))[: params.limit]:
        with Image.open(p) as im:
            r = max(im.width / max(1, im.height), im.height / max(1, im.width))
            if r &gt; params.max_ratio:
                flagged.append({"path": str(p.relative_to(ctx.output_root)), "ratio": round(r, 2)})
    return {"flagged_count": len(flagged), "flagged": flagged[:25]}</code></pre>
      </div>
      <div class="code-card">
        <div class="code-card-head"><span>Terminal · Discover &amp; Execute Plugin in Isolated Subprocess</span><button type="button" class="copy-btn" data-copy-code>Copy</button></div>
        <pre><code>ocucycle plugin list
ocucycle plugin run aspect_ratio_auditor --params '{"max_ratio": 2.5, "limit": 1000}'</code></pre>
      </div>
    `,
  },

  {
    id: 'spatial-3d-ray',
    group: 'Experimental & Scale',
    title: 'WebGL2 3D LiDAR Viewer, MCAP & Ray Compute',
    keywords: 'experimental 3d spatial viewer webgl2 lidar point cloud pcd ply las 3d cuboids camera frustum bev bird eye view mcap ros2 nuscenes waymo ring buffer ray cluster distributed multi-node',
    lead: 'Inspect LiDAR point clouds (.pcd, .ply, .las), 3D oriented bounding cuboids, camera-to-LiDAR frustums, and Bird’s-Eye-View projections in an instanced WebGL2 viewer, stream MCAP/ROS2/nuScenes episodes via bounded frame-ring buffers, and scale curation jobs across multi-node Ray clusters.',
    html: `
      <h2 id="s3d-what">1. What It Is &amp; Why It Matters</h2>
      <p>Autonomous driving, robotics manipulation, and spatial AI teams cannot debug perception using 2D RGB thumbnails alone — they need synchronized 3D LiDAR clouds, 3D oriented cuboids (<code>x, y, z, dx, dy, dz, yaw</code>), camera projection frustums, and multi-sensor timeline playback without blowing up browser RAM. At the other end of the scale, pre-training teams processing 10M–100M+ frames need horizontal multi-node worker pools beyond a single workstation.</p>
      <p>OcuCycle V4.1 includes an experimental <strong>3D Spatial &amp; Distributed Lab</strong> uniting Rerun-style browser 3D visualization with Ray cluster job dispatching.</p>

      <h2 id="s3d-arch">2. Backend &amp; Frontend Architecture Under the Hood</h2>
      <ul>
        <li><strong>Zero-Dependency Binary Point Cloud &amp; BEV Engine (<code>core/spatial3d/pointcloud.py</code>):</strong> Parses ASCII/binary <code>.pcd</code>, <code>.ply</code>, and <code>.las</code> LiDAR files into compact Float32 vertex/intensity buffers, projects 3D oriented bounding cuboids and calibrated camera frustums, and computes live Bird’s-Eye-View (BEV) occupancy maps.</li>
        <li><strong>Bounded MCAP / ROS2 / nuScenes Ring Buffer (<code>core/spatial3d/mcap_stream.py</code>):</strong> Streams multimodal sensor episodes frame-by-frame through a bounded in-memory ring buffer rather than loading entire gigabyte MCAP logs into the browser heap, keeping browser memory flat while scrubbing long robotics sequences.</li>
        <li><strong>Instanced WebGL2 3D Canvas (<code>Spatial3DView.tsx</code>):</strong> Renders tens of thousands of LiDAR points with height/intensity colormaps, wireframe 3D oriented cuboids, camera frustum cones, orbit/zoom/pan camera controls, and live BEV mini-map overlay at smooth 60 FPS.</li>
        <li><strong>Multi-Node Distributed Compute (<code>core/distributed/ray_pool.py</code>):</strong> Connects to a live Ray cluster (<code>--ray-address auto</code> or <code>ray://head:10001</code>) to partition <code>hash_dedup</code>, <code>quality_score</code>, and <code>shard_plan</code> jobs across worker nodes — and gracefully degrades to a local multi-process worker pool when Ray is not running.</li>
      </ul>

      <h2 id="s3d-how">3. Step-by-Step How to Use It</h2>
      <ol>
        <li>Open <strong>Data Engine → 3D Spatial &amp; Ray Lab</strong> in the left sidebar.</li>
        <li>Click <strong>Load Built-In Demo Scene</strong> (or upload a <code>.pcd</code> / <code>.ply</code> / <code>.las</code> LiDAR file) to spin the interactive WebGL2 point cloud, toggle <strong>3D Cuboids</strong>, <strong>Camera Frustums</strong>, and the <strong>BEV Projection</strong> overlay.</li>
        <li>Switch to the <strong>MCAP / Episode Streamer</strong> tab to ingest a multi-sensor episode JSON/MCAP manifest and scrub through ring-buffered timestamps smoothly.</li>
        <li>Switch to <strong>Distributed Ray Pool</strong> (or use <code>ocucycle cluster</code> CLI) to inspect cluster cores/nodes and dispatch partitioned pre-training jobs.</li>
      </ol>

      <h2 id="s3d-example">4. Complete Worked Real-World Example</h2>
      <p><strong>Scenario:</strong> Inspect a synthetic autonomous-driving LiDAR + 3D cuboid scene in the browser, then dispatch a 16-partition distributed deduplication &amp; shard-planning job across your lab’s Ray cluster.</p>
      <div class="code-card">
        <div class="code-card-head"><span>Terminal · Inspect Cluster &amp; Dispatch Partitioned Pre-Training Job</span><button type="button" class="copy-btn" data-copy-code>Copy</button></div>
        <pre><code># 1. Check Ray cluster nodes &amp; CPU/GPU resources (falls back cleanly to local multi-core pool)
ocucycle cluster status --ray-address auto

# 2. Dispatch a 16-partition distributed hash deduplication &amp; shard plan across Ray workers
ocucycle cluster dispatch --op hash_dedup --root output --partitions 16 --ray-address auto
ocucycle cluster dispatch --op quality_score --root output --partitions 16 --ray-address auto</code></pre>
      </div>
      <div class="code-card">
        <div class="code-card-head"><span>REST API · Generate Interactive 3D LiDAR + Cuboids Demo Scene</span><button type="button" class="copy-btn" data-copy-code>Copy</button></div>
        <pre><code>curl -X POST http://127.0.0.1:8080/api/v1/v3/spatial3d/demo-scene \\
  -H "Content-Type: application/json" \\
  -d '{"num_points": 6000, "include_frustums": true, "include_bev": true}'</code></pre>
      </div>
    `,
  },

  {
    id: 'production-blueprint',
    group: 'AI & Evaluation',
    title: 'Production CV Blueprint Lab (12 SOTA Engines & Notebooks)',
    keywords: 'smart split golden slices long tail weighted random sampler temperature scaling ece calibration multilabel sla threshold per class nms sahi wbf weighted boxes fusion mosaic mixup copy paste obb rotate feather stitch morphology panoptic pq static int8 ptq ocr deskew vin iban luhn cer wer vlm json schema count audit ptq calibration 3d lidar kalman hungarian shadow mode canary notebooks',
    lead: 'The complete confusion-free playbook for every inference-only data-engine, splitting, calibration, evaluation, quantization, and production rollout feature in OcuCycle — including exactly when to use each tool, how to select it for your CV modality, and 6 executable end-to-end Jupyter notebooks.',
    html: `
      <h2 id="bp-map">1. Never Get Confused: Where Every Feature Fits in Your CV Workflow</h2>
      <p>OcuCycle is strictly <strong>inference-only</strong> and pure <strong>Apache-2.0</strong> — you train neural weights in your preferred external trainer (PyTorch, RF-DETR, SegFormer, Hugging Face, TRL, LLaMA-Factory), while OcuCycle handles <strong>everything before training and everything after training</strong>. Follow this 6-stage lifecycle to know exactly which tool to click at each step:</p>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead><tr><th>Lifecycle Stage</th><th>Problem You Are Solving</th><th>OcuCycle Blueprint Tool to Use</th></tr></thead>
          <tbody>
            <tr><td><strong>Stage 1 · Pre-Ingest Sanity</strong></td><td>Broken 3D camera-to-LiDAR calibration or tilted/blurry OCR scans silently ruin datasets before labeling starts.</td><td><strong>3D Calibration Integrity Gate</strong> (checks <code>det(R)=+1</code>, FoV &amp; reprojection IoU) · <strong>OCR Crop/Deskew + Synthetic Bootstrapping</strong></td></tr>
            <tr><td><strong>Stage 2 · Smart Splitting &amp; Balancing</strong></td><td>Random 70/20/10 splits leak consecutive video frames, cameras, PDF templates, or driving logs; 99% normal images drown out 1% rare defects.</td><td><strong>Smart Split v2</strong> (fixed <code>val_count</code>/<code>test_count</code> like <code>98/1/1</code>, entity/geo-fence/template grouping, iterative multi-label stratification) · <strong>Long-Tail Sampling Weights</strong> (<code>WeightedRandomSampler</code>) · <strong>Named Golden Slices</strong></td></tr>
            <tr><td><strong>Stage 3 · Offline Dataset Prep</strong></td><td>Crowded scenes, tiny defects, rotated aerial objects (OBB), or hallucinated VLM JSON counts before training.</td><td><strong>Box &amp; OBB Augmentations</strong> (4-Image Mosaic, MixUp, Copy-Paste, Angle-Safe OBB Rotate) · <strong>VLM JSON-Schema &amp; Count-Offload Auditor</strong></td></tr>
            <tr><td><strong>Stage 4 · External Model Training</strong></td><td>Updating weights (Focal Loss, LoRA, QAT, RF-DETR, SegFormer, SmolVLM2).</td><td>Dispatch via <strong>External Training Hub</strong> or run in one of our <strong>6 Jupyter Notebooks</strong> (<code>notebooks/01..06</code>).</td></tr>
            <tr><td><strong>Stage 5 · Post-Training Calibration &amp; Edge Serving</strong></td><td>Overconfident probabilities, wrong 0.50 cutoffs, missed tiny 4K objects, tile seams, mask speckles, INT8 box degradation, or noisy 3D tracks.</td><td><strong>Temperature Scaling (ECE)</strong> · <strong>Multi-Label SLA Thresholds</strong> · <strong>Per-Class Detection NMS</strong> · <strong>SAHI + WBF</strong> · <strong>Seamless Feather Stitch</strong> · <strong>Morphological Mask Cleanup</strong> · <strong>Panoptic PQ</strong> · <strong>Static INT8 Mixed-Precision PTQ</strong> · <strong>OCR Checksums + CER/WER</strong> · <strong>64–128 VLM PTQ Pack</strong> · <strong>3D Kalman + Hungarian Tracker</strong></td></tr>
            <tr><td><strong>Stage 6 · CI Gate &amp; Live Canary Rollout</strong></td><td>How do you prove Model B beats Model A on every edge case and catch drift in production without risking live users?</td><td><strong>Golden Slices CI Gate</strong> (<code>exit 0</code> vs <code>2</code>) · <strong>Shadow Mode Disagreement &amp; PSI Drift → Auto-Route Hard Frames to Maker-Checker Review Queue</strong></td></tr>
          </tbody>
        </table>
      </div>

      <h2 id="bp-decision">2. Quick Selector: Which Tools &amp; Jupyter Notebook Match Your Project?</h2>
      <p>Pick your modality below — each row tells you the exact tools to enable in <strong>AI &amp; Deployment → Production Blueprint Lab</strong> and which runnable Jupyter notebook walks through the entire Studio → Training → Post-Training cycle end-to-end:</p>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead><tr><th>Your CV Use Case</th><th>Exact Blueprint Tools to Select</th><th>End-to-End Jupyter Notebook</th></tr></thead>
          <tbody>
            <tr><td><strong>Classification (Single / Multi-Label / Defects)</strong></td><td>Smart Split v2 (<code>camera_id</code> + Iterative Multi-Label) → Long-Tail Effective-Number Weights → Temperature Scaling (ECE) → Multi-Label SLA Thresholds → Shadow Mode</td><td><code>notebooks/01_classification_long_tail_calibration_sla.ipynb</code></td></tr>
            <tr><td><strong>Object Detection (4K Tiny Objects, Crowds, OBB)</strong></td><td>Smart Split v2 (<code>source</code> clip) → Golden Slices → Mosaic / MixUp / Copy-Paste / Angle-Safe OBB Rotate → SAHI + WBF → Per-Class NMS/Conf Tuner → Static INT8 Mixed-Precision ONNX PTQ</td><td><code>notebooks/02_object_detection_sahi_obb_static_ptq.ipynb</code></td></tr>
            <tr><td><strong>Segmentation (100MP Tiles, Masks, Panoptic)</strong></td><td>Seamless Raised-Cosine Tile Stitcher → Morphological Mask Cleanup (speckles, holes, polygons) → Panoptic Quality (<code>PQ = SQ × RQ</code>)</td><td><code>notebooks/03_segmentation_feather_stitch_morphology_panoptic.ipynb</code></td></tr>
            <tr><td><strong>OCR (Plates, VINs, IBANs, Invoices, Serials)</strong></td><td>Synthetic OCR Crops → Smart Split v2 (<code>vendor_template</code>) → 4-Pt Perspective / Auto-Skew Deskew + CLAHE → VIN/IBAN/Luhn/Regex/Lexicon Validator → CER/WER Eval</td><td><code>notebooks/04_ocr_detect_deskew_validate_cer_wer.ipynb</code></td></tr>
            <tr><td><strong>Vision-Language Models (VLMs &amp; JSON Extraction)</strong></td><td>Strict JSON-Schema &amp; Deterministic Count-Offload Auditor → Farthest-Point 64–128 PTQ Calibration Pack (AWQ / AutoRound / imatrix)</td><td><code>notebooks/05_vlm_sft_schema_audit_ptq_calibration.ipynb</code></td></tr>
            <tr><td><strong>3D Vision (LiDAR, Robotics, Autonomous Driving)</strong></td><td>Smart Split v2 (<code>geo_fence</code> grid) → Camera-to-LiDAR Calibration Gate → 6-DOF Kalman + Hungarian Tracker → Shadow Mode Loop</td><td><code>notebooks/06_3d_lidar_calibration_kalman_shadow_rollout.ipynb</code></td></tr>
          </tbody>
        </table>
      </div>

      <h2 id="bp-details">3. Deep-Dive on All 12 Blueprint Engines (What, When &amp; How)</h2>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead><tr><th>Engine</th><th>When to Use It</th><th>How It Works Under the Hood</th></tr></thead>
          <tbody>
            <tr><td><strong>1. Smart Splitting v2</strong></td><td>Every dataset &gt; 500 frames, multi-camera video, multi-label defects, invoices, or driving logs.</td><td>Supports fixed <code>val_count</code>/<code>test_count</code> (e.g. <code>98/1/1</code>), strict entity/geo-fence/template grouping with cryptographic <code>0.00%</code> overlap verification, and inverted-index Group-Aware Iterative Multi-Label Stratification (<code>673k samples/s</code> on M5 Pro).</td></tr>
            <tr><td><strong>2. Long-Tail Sampling Weights</strong></td><td>Whenever majority classes outnumber rare defects by &gt; 5× (e.g. 95% normal vs 0.5% micro-cracks).</td><td>Computes Cui et al. Effective Number (<code>(1-β)/(1-β^n)</code>), Temperature Scaling (<code>n^(1/τ)</code>), Inverse, or Sqrt-Inverse weights and exports a ready-to-use <code>WeightedRandomSampler</code> JSON manifest.</td></tr>
            <tr><td><strong>3. Persistent Golden Slices</strong></td><td>Before every model release or CI pull request to prevent silent edge-case regressions.</td><td>Saves versioned named slices (<code>night_glare</code>, <code>tiny_objects</code>) per project with per-slice <code>min_f1</code> / <code>min_recall</code> / <code>min_precision</code> thresholds returning deterministic CI exit code <code>0</code> or <code>2</code>.</td></tr>
            <tr><td><strong>4. Temperature Scaling (ECE)</strong></td><td>Before putting any classifier into production or setting confidence-based automation rules.</td><td>Fits 1 scalar <code>T*</code> via safeguarded Golden-Section minimization of NLL on held-out logits — cuts Expected Calibration Error by 60–96% in ~200 ms for 100k logits with zero weight retraining.</td></tr>
            <tr><td><strong>5. Multi-Label SLA Thresholds</strong></td><td>Any multi-label classifier where business SLA matters (e.g. "maximize defect recall while precision ≥ 95%").</td><td>Exact <code>O(N log N)</code> vectorized sorted cumulative sweep testing every distinct cutoff per class (supports <code>max_f1</code>, <code>max_fbeta</code>, <code>max_recall_at_precision</code>, <code>max_precision_at_recall</code>, and <code>min_expected_cost</code>).</td></tr>
            <tr><td><strong>6. Per-Class Detection NMS Tuner</strong></td><td>When different object classes have very different sizes/crowding (tiny bolts vs. large pallets).</td><td>Sweeps per-class confidence &amp; IoU cutoffs across <code>class_aware</code>, <code>class_agnostic</code>, and <code>nms_free</code> (end-to-end DETR) modes using vectorized NumPy NMS.</td></tr>
            <tr><td><strong>7. SAHI Tiled Detection + WBF</strong></td><td>4K/8K aerial, factory, or security frames where resizing to 640×640 erases tiny objects.</td><td>Slices overlapping tiles, runs any detector callback, projects coordinates to global frame, and merges border duplicates with confidence-weighted <strong>Weighted Boxes Fusion (WBF)</strong>.</td></tr>
            <tr><td><strong>8. Box &amp; OBB Augmentations</strong></td><td>Generating hard crowded training sets or rotated aerial/warehouse OBB datasets before external training.</td><td>4-Image Mosaic, MixUp, Copy-Paste (with IoU occlusion guard), and affine Angle-Safe OBB Rotation (<code>expand=True</code> guarantees <code>0%</code> clipped corners).</td></tr>
            <tr><td><strong>9. Seamless Feather Stitch + Morphology + Panoptic PQ</strong></td><td>100MP pathology/satellite segmentation, cleaning noisy binary masks, or evaluating unified <code>things + stuff</code> models.</td><td>2D raised-cosine Hann weighted overlap blending (zero seams), OpenCV speckle removal + flood-fill holes + Douglas-Peucker polygons (<code>5.4 ms</code> @ 1080p), and Kirillov <code>PQ = SQ × RQ</code>.</td></tr>
            <tr><td><strong>10. Static INT8 Mixed-Precision ONNX PTQ</strong></td><td>Deploying detectors to edge CPUs/NPUs without INT8 rounding destroying bounding-box coordinates.</td><td>Automatically walks backward from ONNX graph outputs to keep terminal regression/head layers in FP32/FP16 while quantizing the backbone to Static INT8 QDQ with calibration data + parity check.</td></tr>
            <tr><td><strong>11. OCR Engine &amp; VLM Schema/PTQ Auditor</strong></td><td>Reading VINs, IBANs, serial plates, or auditing VLM structured JSON outputs before 4-bit/6-bit PTQ.</td><td>4-pt perspective/auto-skew deskew + CLAHE, ISO 3779 VIN / ISO 7064 IBAN / Luhn / Regex / Lexicon repair (<code>0↔O, 1↔I, 5↔S</code>), CER/WER metrics, VLM count-vs-GT-box hallucination checks, and 64–128 diverse PTQ pack export.</td></tr>
            <tr><td><strong>12. 3D Calib Gate, 3D Kalman-Hungarian &amp; Shadow Mode</strong></td><td>Autonomous vehicles, robotics LiDAR logs, and zero-risk Production A vs. Candidate B canary rollouts.</td><td>Checks <code>||R^T R - I||</code>, <code>det(R)=+1</code>, FoV &amp; reprojection IoU; pure-NumPy 6-DOF Kalman + Hungarian tracker cuts jitter ~69% &amp; flags 180° yaw flips; Shadow Mode logs PSI drift and auto-routes hard disagreements straight to <strong>Maker-Checker Review Queue</strong>.</td></tr>
          </tbody>
        </table>
      </div>

      <h2 id="bp-how">4. Step-by-Step: Using the Production Blueprint Lab &amp; Notebooks</h2>
      <ol>
        <li><strong>Try Everything Interactively in 30 Seconds:</strong> Launch Studio (<code>OCUCYCLE_OPEN_IN_BROWSER=1 python -m visionops.desktop</code>), open <strong>AI &amp; Deployment → Production Blueprint Lab (SOTA)</strong>, and click through the 6 sub-tabs (<em>Smart Split &amp; Golden Slices</em>, <em>Calibration &amp; SLA Thresholds</em>, <em>SAHI, Mask &amp; Panoptic PQ</em>, <em>OCR &amp; VLM Audit</em>, <em>3D Calib &amp; Kalman</em>, and <em>Shadow Mode Loop</em>).</li>
        <li><strong>Run an End-to-End Jupyter Cookbook on Your Own Data:</strong> Open any of the 6 self-contained cookbooks in <code>notebooks/</code> — each notebook loads/generates a dataset, runs OcuCycle's pre-training prep, runs a real external training/inference step, applies OcuCycle's post-training calibration/tuning/PTQ, and checks the Golden Slice &amp; Shadow Canary gate.</li>
        <li><strong>Automate in CI/CD:</strong> Call <code>POST /api/v1/v3/blueprint/golden-slices/evaluate</code>, <code>/spatial3d/verify-calibration</code>, or <code>/shadow/evaluate</code> in GitHub Actions and fail the release automatically whenever <code>exit_code == 2</code>.</li>
      </ol>

      <div class="code-card">
        <div class="code-card-head"><span>Terminal · Launch Jupyter Cookbooks or Reproduce M5 Pro Benchmarks</span><button type="button" class="copy-btn" data-copy-code>Copy</button></div>
        <pre><code># 1. Open all 6 end-to-end Production Blueprint Jupyter notebooks
pip install jupyterlab
jupyter lab notebooks/

# 2. Reproduce all 12 verified CPU benchmarks on your own machine
python scripts/benchmark_production_blueprint.py</code></pre>
      </div>
    `,
  },

  {
    id: 'security-supply-chain',
    group: 'Operations & Reference',
    title: 'Security Guards, Audit Log & Signed Docker',
    keywords: 'security audit log sha256 hash chain cosign sbom slsa provenance trivy ssrf pickle weights_only zip slip decompression bomb rbac proxy sso apache 2.0 license gate',
    lead: 'Understand every security boundary protecting OcuCycle in corporate networks: cryptographic SHA-256 hash-chained audit logs, safe PyTorch checkpoint loading, SSRF & Zip-Slip guards, read-only DuckDB SQL firewalls, non-root hardened Docker images, and Sigstore Cosign verification.',
    html: `
      <h2 id="sec-what">1. Why Security Is Built Into the Data Plane</h2>
      <p>Computer vision engineering studios ingest untrusted user media, third-party archives, external model weights, and SQL queries while storing sensitive enterprise footage (factory lines, medical scans, robotics telemetry). OcuCycle V4.1 enforces defense-in-depth at every boundary so security teams can approve deployment immediately.</p>

      <h2 id="sec-arch">2. Security Architecture Under the Hood</h2>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead><tr><th>Layer</th><th>Concrete Protection Enforced in V4.1</th></tr></thead>
          <tbody>
            <tr><td><strong>Object-Level Auth &amp; Bootstrap</strong></td><td>Every object-ID route authorizes strictly against stored owner <code>project_id</code> (<code>404</code> on foreign access). First-admin bootstrap requires host possession proof (<code>OCUCYCLE_BOOTSTRAP_TOKEN</code> / <code>0600</code> file or <code>ocucycle auth bootstrap</code> CLI) with 12+ char passwords and DB-backed rate limiting.</td></tr>
            <tr><td><strong>ASGI Streaming &amp; Atomic Quotas</strong></td><td>Outermost ASGI middleware enforces streaming byte limits (<code>16 KiB</code> auth, <code>5 MiB</code> JSON) &amp; receive deadlines before buffering; uploads enforce interruptible per-chunk deadlines, atomic <code>os.link</code> overwrite checks, and cross-process SQLite WAL storage quotas across <code>input/</code> + <code>output/</code>.</td></tr>
            <tr><td><strong>Model Deserialization</strong></td><td><code>safe_torch_load()</code> enforces <code>torch.load(..., weights_only=True)</code> everywhere by default, blocking malicious pickle RCE. Open weights default to <code>safetensors</code> and <code>ONNX</code>.</td></tr>
            <tr><td><strong>Archive, XML &amp; Image Parsing</strong></td><td><code>safe_extract_archive()</code> blocks Zip-Slip / Tar-Slip path traversal, symlinks, and archive bombs; Pascal VOC &amp; CVAT XML importers reject <code>DOCTYPE</code>/<code>ENTITY</code> (XXE guard); <code>PIL.Image.MAX_IMAGE_PIXELS</code> blocks decompression bombs.</td></tr>
            <tr><td><strong>Outbound Network (SSRF)</strong></td><td><code>validate_outbound_url()</code> blocks non-HTTP(S) schemes, cloud metadata IP <code>169.254.169.254</code>, private/loopback targets unless allowlisted, and disables blind redirects.</td></tr>
            <tr><td><strong>SQL &amp; Plugin Sandboxing</strong></td><td>DuckDB queries run in read-only connections behind an AST/keyword firewall; <code>@ocucycle_operator</code> plugins run in secret-stripped child subprocesses with wall-clock timeouts.</td></tr>
            <tr><td><strong>Tamper-Evident Audit Log</strong></td><td><code>storage/audit_log.py</code> chains RBAC changes, API key events, PII redaction SHA-256 receipts, VisionVCS merges/resets, and exports via SHA-256 hashes (<code>event_hash = sha256(prev_hash || payload)</code>).</td></tr>
            <tr><td><strong>Hardened Chainguard Wolfi Docker</strong></td><td>3-stage isolated-venv builds on digest-pinned <code>cgr.dev/chainguard/wolfi-base</code> (<code>0</code> HIGH/CRITICAL OS &amp; Python CVEs; residual MEDIUM Pillow <code>CVE-2026-137940</code> in unused <code>PIL.ImageMath</code> tracked with owner &amp; expiry in <code>.trivyignore.yaml</code>), non-root <code>UID 10001</code>, SUID stripped, <code>read_only: true</code>, <code>cap_drop: [ALL]</code>, <code>no-new-privileges:true</code>, internal DB network, build-once per-digest Trivy gates (commit-SHA pinned), 90-day JSON scan artifacts, Cosign OIDC signatures, SBOM/SLSA provenance, and automated pure Apache-2.0 license gate.</td></tr>
          </tbody>
        </table>
      </div>

      <h2 id="sec-how">3. Step-by-Step Verification Before Deploying</h2>
      <ol>
        <li><strong>Verify the Container Signature:</strong> Run <code>cosign verify</code> against the GHCR or Docker Hub image digest before starting the container in production.</li>
        <li><strong>Configure Production Auth:</strong> Copy <code>.env.example</code> to <code>.env</code>, set strong <code>POSTGRES_PASSWORD</code> and <code>OCUCYCLE_JWT_SECRET</code>, and front the server with one of the included <code>docker/deploy/</code> reverse-proxy configs (Caddy auto-HTTPS, Nginx, or Cloudflare Access / Authentik SSO).</li>
        <li><strong>Audit Live Runtime Posture:</strong> Query <code>GET /api/v1/security/status</code> and schedule periodic <code>ocucycle security verify-audit</code> checks in CI or cron.</li>
      </ol>

      <h2 id="sec-example">4. Complete Worked Real-World Example</h2>
      <p><strong>Scenario:</strong> A security engineer wants to verify the published OcuCycle container’s cryptographic signature, confirm Apache-2.0 license compliance across dependencies, and validate the tamper-evident audit chain after a PII redaction run.</p>
      <div class="code-card">
        <div class="code-card-head"><span>Terminal · End-to-End Supply-Chain &amp; Audit Chain Verification</span><button type="button" class="copy-btn" data-copy-code>Copy</button></div>
        <pre><code># 1. Verify Sigstore Cosign keyless OIDC signature on GHCR
cosign verify ghcr.io/nikhilgiji/ocucycle:v4.1.0-cpu \\
  --certificate-identity-regexp="^https://github.com/nikhilgiji/OcuCycle/.github/workflows/docker-release.yml@" \\
  --certificate-oidc-issuer="https://token.actions.githubusercontent.com"

# 2. Inspect live runtime security posture on a running server
curl -s http://127.0.0.1:8080/api/v1/security/status | jq .

# 3. Verify SHA-256 hash-chained Security Audit Log (exits 0 if intact, 2 if tampered)
ocucycle security audit-log --limit 20
ocucycle security verify-audit</code></pre>
      </div>
    `,
  },
];
