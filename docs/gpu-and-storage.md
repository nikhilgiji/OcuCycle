# GPU Acceleration & Local / Network Drive Mounting (`v4.1.0`)

This guide explains how to configure and verify **GPU acceleration (NVIDIA CUDA & Apple Silicon MPS)** and how to mount **local SSDs, external drives, and network drives (NFS / SMB / NAS / RAID / S3)** across all four OcuCycle deployment modes — **without weakening container security isolation**.

---

## 1. GPU Configuration & Verification Matrix

| Deployment Mode | Supported GPUs | How to Enable | How to Verify |
|---|---|---|---|
| **Solo Docker** (`docker/compose.solo.yml`) | **NVIDIA CUDA** (Linux & Windows WSL2) | `docker compose -f docker/compose.solo.yml --profile gpu up --build -d` | `docker exec ocucycle-solo-gpu ocucycle doctor --verify-gpu` |
| **Team Docker** (`docker/docker-compose.yml`) | **NVIDIA CUDA** (Linux GPU Server) | `docker compose -f docker/docker-compose.yml --profile team-gpu up --build -d` | `docker exec ocucycle-team-gpu ocucycle doctor --verify-gpu` |
| **Solo Native** (Source Install) | **Apple Silicon MPS** (M1–M5), **NVIDIA CUDA** (Linux & Windows) | **macOS:** `pip install -e ".[ai,scale]"`<br>**Linux:** `pip install -e ".[gpu,scale]"`<br>**Windows:** install CUDA PyTorch wheel first (below) | `ocucycle doctor --verify-gpu` |
| **Team Native** (Linux GPU Server, Non-Docker) | **NVIDIA CUDA** (Single or Multi-GPU) | `pip install -e ".[gpu,scale,team]"` + PostgreSQL 16 + `OCUCYCLE_SERVER_MODE=team` | `ocucycle doctor --verify-gpu --require-gpu` |

!!! warning "macOS Apple Silicon + Docker Note"
    Docker on macOS (Docker Desktop / Colima / OrbStack) runs inside a Linux ARM64 VM and **cannot pass Apple Metal/MPS GPUs into containers** (macOS virtualization limitation). For Apple Silicon GPU acceleration, install OcuCycle **natively from source** (`pip install -e ".[ai,scale]"`).

### A. Solo Docker with NVIDIA GPU (Linux & Windows WSL2)
1. **Linux prerequisites:** Install the NVIDIA host driver and [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), then restart Docker (`sudo systemctl restart docker`).
2. **Windows prerequisites:** Install the latest NVIDIA Windows driver and enable the **WSL2 backend** in Docker Desktop (no separate Linux driver needed inside WSL2).
3. **Launch Solo GPU container:**
   ```bash
   docker compose -f docker/compose.solo.yml --profile gpu up --build -d
   ```
4. **Optional GPU pinning & shared memory** (e.g., pin GPU 0 only on a multi-GPU workstation):
   ```bash
   OCUCYCLE_GPU_DEVICES=0 OCUCYCLE_SHM_SIZE=4g \
     docker compose -f docker/compose.solo.yml --profile gpu up -d
   ```

### B. Team Docker on a Shared NVIDIA GPU Server
1. Copy `.env.example` to `.env` and set strong `POSTGRES_PASSWORD`, `OCUCYCLE_JWT_SECRET`, and `OCUCYCLE_BOOTSTRAP_TOKEN`.
2. Optional: set `OCUCYCLE_GPU_DEVICES=0,1` (or `all`) and `OCUCYCLE_SHM_SIZE=4g` in `.env`.
3. Launch PostgreSQL 16 + OcuCycle Team GPU:
   ```bash
   docker compose -f docker/docker-compose.yml --profile team-gpu up --build -d
   ```

### C. Native (Non-Docker) GPU Setup — Solo & Team
First clone the repository (`git clone https://github.com/nikhilgiji/OcuCycle.git && cd OcuCycle`) and activate a Python 3.12 virtualenv:
- **macOS Apple Silicon (M1–M5 Metal/MPS):**
  ```bash
  pip install -e ".[ai,scale]"
  ocucycle doctor --verify-gpu
  ```
- **Linux NVIDIA CUDA:**
  ```bash
  pip install -e ".[gpu,scale]"          # add ,team for PostgreSQL team server
  ocucycle doctor --verify-gpu --require-gpu
  ```
- **Windows NVIDIA CUDA** *(important: default PyPI installs CPU-only `torch` on Windows!)*:
  ```powershell
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
  pip install -e ".[gpu,scale]"
  ocucycle doctor --verify-gpu --require-gpu
  ```

### D. Verifying GPU & ONNX Runtime Execution
Run either the CLI doctor or the live REST endpoint:
```bash
# CLI (runs a real 128x128 float32 tensor matmul on CUDA/MPS and reports GPU model, VRAM & ORT providers)
ocucycle doctor --verify-gpu

# Inside Solo or Team Docker container
docker exec ocucycle-solo-gpu ocucycle doctor --verify-gpu
docker exec ocucycle-team-gpu ocucycle doctor --verify-gpu

# Live HTTP API from any machine
curl -s "http://127.0.0.1:8080/api/v1/devices?verify=true"
```
Look for `"gpu_available": true`, `"mode": "cuda"` (or `"apple_mps"`), your exact GPU name & VRAM under `"pytorch.gpus"`, `"CUDAExecutionProvider"` under `"onnxruntime.available_providers"`, and `"gpu_smoke_test": {"passed": true}`.

---

## 2. Mounting Local Drives & Network Drives (NFS / SMB / NAS / RAID / S3)

!!! info "Hardened Container Isolation Preserved"
    OcuCycle containers run strictly unprivileged (`UID 10001`, `cap_drop: [ALL]`, `no-new-privileges: true`, `read_only: true`). We **never** grant `CAP_SYS_ADMIN` or `privileged: true` to run `mount(2)` inside the container. Instead, you attach storage cleanly in two safe layers:

### Layer 1 — Zero-Restart Live Mounts Inside the Browser UI
- **Cloud Object Storage & S3-Enabled NAS (AWS S3, MinIO, Cloudflare R2, GCS, Synology/TrueNAS MinIO):**
  Open **Dataset Catalog → Cloud & NAS Mounts**, pick your provider, enter bucket/endpoint, and click **Mount & Zero-Copy Scan Bucket** — works live with zero restart.
- **Native Install (Non-Docker):** Every local SSD and OS-mounted NFS/SMB share (`/Volumes/*`, `/mnt/nfs/*`, `D:\`, `Z:\`) is immediately browsable in the UI with zero restart.

### Layer 2 — Mounting Local SSDs & Network Drives (NFS / SMB / RAID / Lustre) in Docker

#### Option A: Quick 1-Line Mounts for Solo Docker (`docker/compose.solo.yml`)
Solo Docker automatically mounts your `Downloads`, `Documents`, and `Desktop` folders (strictly blocking `~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.kube`, and `Keychains`), plus **two ready-to-use drive slots**:
- `OCUCYCLE_EXTRA_HOST` → appears as the **Local** tab (e.g., an external USB/NVMe SSD)
- `OCUCYCLE_NFS_HOST` → appears as the **Network** tab (e.g., a mounted NFS/SMB NAS drive)

```bash
# macOS / Linux (CPU or add `--profile gpu` on Linux NVIDIA)
OCUCYCLE_EXTRA_HOST=/Volumes/MySSD OCUCYCLE_NFS_HOST=/Volumes/LabNAS \
  docker compose -f docker/compose.solo.yml up -d
```

```powershell
# Windows PowerShell (external drive D: + mapped network drive Z:)
$env:OCUCYCLE_EXTRA_HOST="D:\Datasets"
$env:OCUCYCLE_NFS_HOST="Z:\LabNAS"
docker compose -f docker/compose.solo.yml up -d
```

#### Option B: Unlimited Local, NFS, SMB & RAID Drives for Team GPU Servers or Solo (`docker/compose.drives.example.yml`)
Mount 2, 5, or 20 drives — including **direct Docker native NFS v4 / SMB CIFS volumes** managed safely by the Docker daemon (zero container privileges):

1. Copy the gitignored override template:
   ```bash
   cp docker/compose.drives.example.yml docker/compose.drives.yml
   ```
2. Edit `docker/compose.drives.yml` to declare your host paths or native Docker NFS/CIFS volumes under `/mnt/drives/<name>` and list them in `OCUCYCLE_BROWSE_ROOTS` (e.g. `NFS_Cameras=/mnt/drives/nfs_cameras,SMB_Factory=/mnt/drives/smb_factory,RAID_Datasets=/mnt/drives/raid_datasets`).
3. Apply in 3 seconds (preserves all projects, PostgreSQL/SQLite state, and VisionVCS commits):
   ```bash
   # Team GPU Server
   docker compose -f docker/docker-compose.yml -f docker/compose.drives.yml --profile team-gpu up -d

   # Team CPU Server
   docker compose -f docker/docker-compose.yml -f docker/compose.drives.yml --profile team-cpu up -d

   # Solo Docker Workstation
   docker compose -f docker/compose.solo.yml -f docker/compose.drives.yml up -d
   ```
4. Verify every mounted drive is readable/writable:
   ```bash
   docker exec ocucycle-team-gpu ocucycle doctor
   ```
   Every listed drive immediately appears as a named tab under **Mounted Storage** in OcuCycle's **Browse** modal and can be zero-copy indexed from **Dataset Catalog → Cloud & NAS Mounts**.
