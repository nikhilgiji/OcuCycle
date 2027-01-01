# GUI Walkthrough 07 — Experimental 3D Spatial LiDAR Viewer & Ray Distributed Compute

> **Covers Sidebar Section:** `3D Spatial & Ray Cluster`
>
> **Real-World Scenario:** Inspecting synchronized autonomous-driving / robotics LiDAR point clouds (`.pcd`, `.ply`, `.las`) and MCAP/ROS2 sensor streams with 3D oriented bounding cuboids, verifying camera-to-LiDAR calibration matrices, smoothing noisy 3D detections with a 6-DOF Kalman tracker, and fanning out 10M+ image preprocessing jobs across a Ray cluster.
>
> **Matching Code Examples:** [`examples/08_3d_spatial_mcap_and_ray_cluster.py`](../08_3d_spatial_mcap_and_ray_cluster.py) · [`notebooks/06_3d_lidar_calibration_tracking_and_shadow_mode.ipynb`](../../notebooks/06_3d_lidar_calibration_tracking_and_shadow_mode.ipynb)

---

## 1. Interactive WebGL2 3D Spatial Viewer (**Sidebar → `3D Spatial & Ray Cluster`**)

1. Click **`3D Spatial & Ray Cluster`** under **EXPERIMENTAL** in the left sidebar.
2. **Load a Point Cloud or Sensor Stream:**
   - Click **`Load Sample Scene`** (or pick a `.pcd`, `.ply`, or `.las` file in your project's `input/` / `output/` folder).
   - Or switch to **MCAP / ROS2 / nuScenes / Waymo Ingest** → select an `.mcap` recording (e.g. `autonomous_demo.mcap`) and click **`Stream Ingest`** — frames stream as Arrow IPC binary chunks through a memory-bounded ring buffer.
3. **Inspect in 3D (WebGL2 Hardware-Accelerated Canvas):**
   - **Left-drag:** Orbit 360° around the LiDAR scene.
   - **Scroll:** Zoom in/out on ego-vehicle surroundings.
   - **Right-drag:** Pan across the point cloud.
   - Toggle **3D Oriented Cuboids** (color-coded by class: `vehicle`, `pedestrian`, `cyclist`), **Camera Frustums**, and **Color Mode** (`Height Z`, `Intensity`, or `Distance`).
4. **Bird's-Eye-View (BEV) Projection:**
   - Switch to the **BEV Projection** panel to inspect the top-down rasterized occupancy grid + projected cuboid footprints side-by-side with synchronized multi-camera RGB feeds.

---

## 2. Camera-to-LiDAR Calibration Gate & 6-DOF 3D Kalman Tracker

1. **Calibration Verification Gate:**
   - Open the **Calibration Gate** panel and supply your intrinsic `K` (`3×3`) and extrinsic `R|t` (`3×4`) matrices + sample 3D cuboids & 2D image boxes.
   - Click **`Validate Calibration`** — OcuCycle mathematically checks rotation orthogonality (`det(R) = +1`, `RᵀR = I`), projects 3D cuboids onto the 2D image plane, and flags out-of-FoV or misaligned calibration drift (`3D→2D IoU`) before training.
2. **6-DOF Kalman + Hungarian Multi-Frame 3D Tracking:**
   - Open the **3D Tracking Audit** panel on a sequence of noisy per-frame 3D detections.
   - Click **`Run 3D Tracker`** to associate cuboids across frames via optimal Hungarian assignment and 6-DOF constant-velocity Kalman smoothing — inspect ID-switch counts, track continuity, and position jitter reduction (`-68%` jitter typical).

---

## 3. Multi-Node Ray Distributed Compute (**`3D Spatial & Ray Cluster` → `Ray Cluster` tab**)

1. Switch to the **Ray Cluster** sub-tab inside **`3D Spatial & Ray Cluster`**.
2. Click **`Check Cluster Status`** to inspect connected Ray nodes, CPU/GPU slots, and object store memory (gracefully falls back to local multi-process execution when no remote Ray head is attached).
3. Select a large-scale preprocessing workload (e.g. `metadata_filter`, `async_ingest`, `quality_score`, or `shard_export`), configure worker concurrency/batch size, and click **`Dispatch Distributed Job`**.
4. Track shard progress and completion telemetry live in the panel or under **`Jobs & Gallery`**.
