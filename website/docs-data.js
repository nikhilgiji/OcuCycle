/* ==========================================================================
   OcuCycle V3.5 — Unified Product, Architecture, API, SDK & CLI Documentation
   Single source of truth for both Product Guides and Developer Reference.
   100% literal REST routes, Python SDK methods, vision CLI commands & specs.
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
    lead: 'OcuCycle is an Apache-2.0, self-hosted, inference-only End-to-End VisionOps Studio that closes the entire computer vision data loop — from raw video ingestion, million-scale cataloging, Git-style dataset versioning, and foundation auto-labeling to live model telemetry, multi-task evaluation, edge conversion, and multimodal SFT / RLHF / GRPO post-training.',
    html: `
      <div class="docs-cards-grid">
        <button type="button" class="docs-quick-card" data-doc-jump="quickstart">
          <strong>Quickstart &amp; First Project →</strong>
          <span>Install locally, launch the Studio UI, create an isolated project, and verify the CLI in 2 minutes.</span>
        </button>
        <button type="button" class="docs-quick-card" data-doc-jump="dataset-catalog">
          <strong>Dataset Catalog (1M+) →</strong>
          <span>How to index, search, filter, proxy, and batch-transform millions of images &amp; videos without OOM.</span>
        </button>
        <button type="button" class="docs-quick-card" data-doc-jump="dataset-versioning">
          <strong>Dataset &amp; Pipeline Versioning (VCS) →</strong>
          <span>Git-style atomic commits, branches, semantic IoU diffs, 3-way merges, and DAG rollbacks.</span>
        </button>
        <button type="button" class="docs-quick-card" data-doc-jump="embeddings-oneshot">
          <strong>Embeddings &amp; One-Shot Labeling →</strong>
          <span>2D cluster maps, cross-split leakage audits, and SAM Proposer → VLM Judge → RF-DETR distillation.</span>
        </button>
        <button type="button" class="docs-quick-card" data-doc-jump="model-evaluation">
          <strong>Multi-Task Eval, Safe RSI &amp; Audits →</strong>
          <span>TIDE error buckets, Segmentation mIoU, Depth RMSE/δ, Classification F1, and Post-Training Parity Gates.</span>
        </button>
        <button type="button" class="docs-quick-card" data-doc-jump="api-reference">
          <strong>REST API, Python SDK &amp; CLI →</strong>
          <span>Complete endpoint reference, sync/async Python clients, and 35+ headless <code>vision</code> CLI commands.</span>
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
        <li><strong>Pure Apache-2.0 License:</strong> Zero AGPL or restrictive copyleft dependencies, making OcuCycle safe for corporate AI teams, robotics companies, and frontier vision labs.</li>
        <li><strong>Root-Scoped Canonical Safety:</strong> Every file read/write is validated against explicit project roots and safe path boundaries. Destructive or mutating operations require explicit dry-run previews and human confirmation.</li>
        <li><strong>Verified Real-Hardware Efficiency:</strong> Benchmarked on Apple M5 Pro at <strong>391.55 MB Peak RSS</strong> across 100k Polars metadata rows, 1,745 MB/s WebDataset streaming, 0.34 ms 1M-row keyset queries, and 0.80 ms semantic VisionVCS diffs.</li>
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
        <pre><code>git clone https://github.com/nikhilgiji/VisionOps-Studio.git
cd VisionOps-Studio

python3 -m venv .venv &amp;&amp; source .venv/bin/activate
pip install -e ".[ai,scale]"</code></pre>
      </div>

      <h2 id="launch-studio">2. Launch OcuCycle Studio</h2>
      <p>Start the FastAPI backend, SQLite WAL durable worker, React UI, and built-in Documentation Portal on <code>http://127.0.0.1:8080</code>:</p>
      <div class="code-card">
        <div class="code-card-head"><span>Launch in Browser</span><button type="button" class="copy-btn" data-copy-code>Copy</button></div>
        <pre><code>VISIONOPS_OPEN_IN_BROWSER=1 python -m visionops.desktop</code></pre>
      </div>
      <p>If port 8080 is occupied, pass <code>VISIONOPS_PORT=8090</code>. You can also access this exact Documentation Portal from inside the running app via the <strong>Docs</strong> button in the header (served at <code>/docs-portal/docs.html</code>).</p>

      <h2 id="download-models">3. Download Foundation Weights (Optional)</h2>
      <p>Foundation model weights live locally in <code>./models/</code> so Auto Segment, Auto Depth, and Auto Detect work offline:</p>
      <div class="code-card">
        <div class="code-card-head"><span>Model Downloader CLI</span><button type="button" class="copy-btn" data-copy-code>Copy</button></div>
        <pre><code># Download all default open weights (SAM 2, Depth V2, Grounding DINO, RT-DETR)
visionops-download-models --only all

# Or download specific models individually:
visionops-download-models --only sam2
visionops-download-models --only depth-metric
visionops-download-models --only grounding-dino</code></pre>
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
    lead: 'OcuCycle V3.5 ships strictly via two clean deployment options — Docker (Solo CPU, NVIDIA CUDA 12.4 GPU, or Multi-Engineer Team Server with PostgreSQL & RBAC) and Build from Source.',
    html: `
      <h2 id="two-official-paths">Two Official Distribution Paths (No .exe / .dmg)</h2>
      <p>Packaging PyTorch, CUDA drivers, SAM 2/3, Depth Anything V2, ONNX Runtime, FFmpeg, Polars, and FAISS inside a single monolithic <code>.exe</code> or <code>.dmg</code> creates fragile driver mismatches across machines. OcuCycle V3.5 focuses exclusively on two rock-solid paths:</p>
      <ul>
        <li><strong>Option 1 — Docker &amp; Docker Compose:</strong> Ideal for NVIDIA CUDA 12.4 Linux/WSL2 servers, reproducible CI environments, and shared multi-engineer Team Servers.</li>
        <li><strong>Option 2 — Build &amp; Run from Source:</strong> Ideal for Apple Silicon Macs (native Metal/MPS acceleration), Python developers, and custom workstation setups.</li>
      </ul>

      <h2 id="solo-docker">1. Solo Docker (CPU &amp; NVIDIA CUDA 12.4 GPU)</h2>
      <p>Both <code>docker/Dockerfile.cpu</code> and <code>docker/Dockerfile.gpu</code> compile the React UI, bundle this built-in Docs Portal at <code>/docs-portal/docs.html</code>, and pre-wire FFmpeg, PostgreSQL drivers, Polars, FAISS, and BLAKE3:</p>
      <div class="code-card">
        <div class="code-card-head"><span>docker/docker-compose.yml · Solo Profiles</span><button type="button" class="copy-btn" data-copy-code>Copy</button></div>
        <pre><code># Launch with NVIDIA Container Toolkit (CUDA 12.4 GPU + AI + Scale Accelerators)
docker compose -f docker/docker-compose.yml --profile gpu up --build

# Or run the CPU-only profile on macOS, Linux, or Windows Docker Desktop
docker compose -f docker/docker-compose.yml --profile cpu up --build

# Verify GPU visibility inside the container
docker compose -f docker/docker-compose.yml exec ocucycle-gpu python -c "import torch; print(torch.cuda.is_available())"</code></pre>
      </div>

      <h2 id="team-server-docker">2. Shared Team Server (PostgreSQL 16 + Accounts + RBAC)</h2>
      <p>Deploy a single shared OcuCycle server on your lab GPU box or internal VPC so multiple CV engineers collaborate from their browsers with zero local GPU setup:</p>
      <div class="code-card">
        <div class="code-card-head"><span>Multi-Engineer Team Server Profiles</span><button type="button" class="copy-btn" data-copy-code>Copy</button></div>
        <pre><code>cp .env.example .env
# Set strong POSTGRES_PASSWORD and VISIONOPS_JWT_SECRET in .env

# Team Server with NVIDIA CUDA 12.4 GPU + PostgreSQL 16 + Built-In Accounts &amp; RBAC
docker compose -f docker/docker-compose.yml --profile team-gpu up --build

# Or CPU-only Team Server (mount shared NAS volumes with VISIONOPS_*_HOST)
VISIONOPS_INPUT_HOST=/mnt/nas/videos \\
VISIONOPS_OUTPUT_HOST=/mnt/nas/ocucycle_out \\
docker compose -f docker/docker-compose.yml --profile team-cpu up --build</code></pre>
      </div>
      <ul>
        <li><strong>Docker-Safe Server Folder Browser:</strong> Inside Docker and Team modes (<code>VISIONOPS_SERVER_MODE=docker|team</code>), every <strong>Browse</strong> button automatically opens a secure in-browser Server Directory Picker scoped strictly to approved workspace roots (<code>output/</code>, <code>input/</code>, <code>project/</code>, <code>models/</code>) — so remote teammates never hit broken OS dialogs.</li>
        <li><strong>Enterprise Proxy SSO Option:</strong> Already running Cloudflare Access, Authelia, Authentik, or Nginx OAuth2-Proxy? Set <code>VISIONOPS_AUTH_MODE=proxy</code> to trust <code>X-Forwarded-User</code> / <code>X-Forwarded-Email</code> headers automatically.</li>
      </ul>

      <h2 id="build-from-source">3. Build &amp; Run from Source</h2>
      <div class="code-card">
        <div class="code-card-head"><span>macOS (Apple Silicon MPS) / Linux / WSL2</span><button type="button" class="copy-btn" data-copy-code>Copy</button></div>
        <pre><code>git clone https://github.com/nikhilgiji/VisionOps-Studio.git
cd VisionOps-Studio

python3 -m venv .venv &amp;&amp; source .venv/bin/activate
pip install -e ".[ai,scale]"          # Use ".[gpu,scale]" on NVIDIA Linux
npm --prefix frontend ci &amp;&amp; npm --prefix frontend run build

VISIONOPS_OPEN_IN_BROWSER=1 python -m visionops.desktop</code></pre>
      </div>

      <h2 id="env-vars">Environment Variables</h2>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead>
            <tr><th>Variable</th><th>Default</th><th>Description</th></tr>
          </thead>
          <tbody>
            <tr><td><code>VISIONOPS_HOST</code> / <code>PORT</code></td><td><code>127.0.0.1</code> / <code>8080</code></td><td>Bind interface (<code>0.0.0.0</code> inside Docker) and HTTP port.</td></tr>
            <tr><td><code>VISIONOPS_SERVER_MODE</code></td><td><code>local</code></td><td><code>local</code>, <code>docker</code>, or <code>team</code> (controls Docker-safe Browse modal).</td></tr>
            <tr><td><code>VISIONOPS_AUTH_MODE</code></td><td><code>off</code></td><td><code>off</code> (single-user), <code>local</code> (built-in accounts + JWT/API keys + RBAC), or <code>proxy</code> (SSO header).</td></tr>
            <tr><td><code>VISIONOPS_JWT_SECRET</code></td><td><em>auto-generated</em></td><td>Explicit HS256 secret recommended for multi-engineer Team deployments.</td></tr>
            <tr><td><code>VISIONOPS_DATABASE_URL</code></td><td><em>SQLite WAL</em></td><td>PostgreSQL URL (<code>postgresql+psycopg://...</code>) used by <code>team-*</code> profiles.</td></tr>
            <tr><td><code>VISIONOPS_MODELS_DIR</code></td><td><code>./models</code></td><td>Directory where foundation weights &amp; uploaded checkpoints are stored.</td></tr>
            <tr><td><code>HF_TOKEN</code></td><td><em>unset</em></td><td>Optional Hugging Face token for gated models such as SAM 3 or DINOv3.</td></tr>
          </tbody>
        </table>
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
        <li><strong>Strict Project Isolation:</strong> Switching projects in the top command bar (or clicking <strong>Open Project →</strong> on the Overview grid) sends the <code>X-VisionOps-Project</code> header on all API requests, immediately isolating video lists, image grids, durable jobs, inference runs, VisionVCS branches, and catalog assets.</li>
      </ol>

      <h2 id="team-collaboration-rbac">Multi-Engineer Team Collaboration &amp; Project RBAC</h2>
      <p>When running OcuCycle with <code>VISIONOPS_AUTH_MODE=local</code> (enabled automatically by <code>--profile team-gpu</code> and <code>--profile team-cpu</code>) or <code>VISIONOPS_AUTH_MODE=proxy</code>, teams collaborate securely on the same projects without stepping on each other:</p>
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
            <tr><td>Browsing 20,000 to 1,000,000+ images across nested subfolders</td><td>Slow OS directory scan</td><td><strong>Best choice</strong> (0.34 ms keyset paging)</td></tr>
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
        <li><strong>Geometric IoU Drift:</strong> Computes exact Intersection-over-Union shifts for edited bounding boxes, flags class-label flips, and counts added vs. deleted boxes per image (benchmarked at <strong>0.80 ms</strong>).</li>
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
      <p><strong>How WebDataset Sharding Fixes It:</strong> Packs your images + paired JSON metadata into sequential <code>.tar</code> archive shards (e.g., <code>train-000000.tar</code>, <code>train-000001.tar</code>) alongside <strong>Parquet</strong>, <strong>CSV</strong>, and <strong>SQLite</strong> shard manifests — delivering <strong>1,745 MB/s</strong> sequential disk streaming into PyTorch/WebDataset loaders.</p>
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
      <p>Export your verified preference dataset in one click as: <strong>VisionOps DPO JSONL</strong>, <strong>HuggingFace TRL DPO</strong> (<code>prompt / chosen / rejected</code>), <strong>TRL KTO</strong> (unpaired binary desirable/undesirable), or <strong>Reward-Model Pairwise JSONL</strong>.</p>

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
          </tbody>
        </table>
      </div>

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
    lead: 'Every OcuCycle UI action is backed by a documented FastAPI REST endpoint. Scope any request to a specific isolated project using the X-VisionOps-Project header.',
    html: `
      <h2 id="api-conventions">Conventions, Project Scoping &amp; OpenAPI</h2>
      <ul>
        <li><strong>Base URL:</strong> <code>http://127.0.0.1:8080</code> (interactive Swagger UI available live at <code>/docs</code> and OpenAPI schema at <code>/openapi.json</code>).</li>
        <li><strong>Project Scoping Header:</strong> Pass <code>X-VisionOps-Project: &lt;project_id&gt;</code> on any request to target a specific isolated project (defaults to <code>default</code>).</li>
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
  -H "X-VisionOps-Project: default" \\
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
    lead: 'Automate every workflow from Python notebooks, training scripts, or headless CI/CD pipelines using the lightweight VisionOps Python SDK and 35+ vision CLI commands.',
    html: `
      <h2 id="python-sdk">Lightweight Python SDK (Sync &amp; Async)</h2>
      <p>The Python SDK requires only <code>httpx</code> (zero PyTorch or OpenCV overhead on client machines) and wraps Video, Images, Datasets, Durable Jobs, and Integrations cleanly:</p>
      <div class="code-card">
        <div class="code-card-head"><span>Synchronous Client · visionops.sdk.VisionOps</span><button type="button" class="copy-btn" data-copy-code>Copy</button></div>
        <pre><code>from visionops.sdk import VisionOps

with VisionOps("http://127.0.0.1:8080") as client:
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
        <div class="code-card-head"><span>Asynchronous Client · visionops.sdk.AsyncVisionOps</span><button type="button" class="copy-btn" data-copy-code>Copy</button></div>
        <pre><code>import asyncio
from visionops.sdk import AsyncVisionOps

async def main():
    client = AsyncVisionOps.from_env()  # reads VISIONOPS_BASE_URL &amp; VISIONOPS_API_KEY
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

      <h2 id="verified-benchmarks">Verified Apple M5 Pro Benchmarks (V3.5)</h2>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead><tr><th>Workload</th><th>Measured Result (Apple M5 Pro)</th></tr></thead>
          <tbody>
            <tr><td>WebDataset <code>.tar</code> Crash-Resumable Streaming (F051)</td><td><strong>1,745 MB/s</strong></td></tr>
            <tr><td>SQLite WAL Keyset Query @ 1M Catalog Scale</td><td><strong>0.34 ms</strong></td></tr>
            <tr><td>VisionVCS Atomic CAS Commit / Semantic IoU Diff</td><td><strong>3.44 ms</strong> / <strong>0.80 ms</strong></td></tr>
            <tr><td>Polars Metadata-First Pre-Download Filter (100k rows)</td><td><strong>28.8k rows/s</strong></td></tr>
            <tr><td>Multimodal SFT Compiler (Qwen-VL / ShareGPT)</td><td><strong>89.5k samples/s</strong></td></tr>
            <tr><td>Verifiable RLVR / GRPO Visual Reward Scorer</td><td><strong>143.5k rollouts/s</strong></td></tr>
            <tr><td>Peak Memory Footprint (Standard Profile, &lt;1 GB Gate)</td><td><strong>391.55 MB Peak RSS</strong></td></tr>
          </tbody>
        </table>
      </div>
    `,
  },
];
