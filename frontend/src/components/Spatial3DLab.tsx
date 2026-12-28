/**
 * Stage 4 (Experimental) — 3D Spatial Viewer (WebGL2 + PCD/PLY/LAS + MCAP Ring Buffer + BEV)
 * & Multi-Node Ray Cluster Distributed Compute Panel.
 */

import { useCallback, useEffect, useState } from 'react';
import { Box, Cpu, Pause, Play, Radio, RefreshCw, Sparkles, Upload } from 'lucide-react';
import { api } from '../api';
import { Cuboid3DItem, WebGLPointCloudCanvas } from './WebGLPointCloudCanvas';

interface Spatial3DLabProps {
  projectId: string;
  projectName: string;
  onError?: (msg: string) => void;
}

function decodeFloat32Base64(b64: string): Float32Array {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

export function Spatial3DLab({ projectId, projectName, onError }: Spatial3DLabProps) {
  const [subTab, setSubTab] = useState<'spatial3d' | 'distributed'>('spatial3d');

  // 3D Spatial & Ring Buffer State
  const [streamInfo, setStreamInfo] = useState<any | null>(null);
  const [frameIdx, setFrameIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [xyziBuffer, setXyziBuffer] = useState<Float32Array | null>(null);
  const [cuboids, setCuboids] = useState<Cuboid3DItem[]>([]);
  const [frustum, setFrustum] = useState<number[][] | null>(null);
  const [logs, setLogs] = useState<string[]>([]);
  const [bevB64, setBevB64] = useState<string | null>(null);
  const [colorMode, setColorMode] = useState<'height' | 'intensity'>('height');
  const [pointSize, setPointSize] = useState(2.2);
  const [busy3d, setBusy3d] = useState(false);
  const [artifactsNote, setArtifactsNote] = useState<string | null>(null);

  // Distributed Ray Cluster State
  const [rayAddress, setRayAddress] = useState('');
  const [clusterStatus, setClusterStatus] = useState<any | null>(null);
  const [distOp, setDistOp] = useState<'hash_dedup' | 'quality_score' | 'shard_plan'>('hash_dedup');
  const [distPartitions, setDistPartitions] = useState(4);
  const [distBusy, setDistBusy] = useState(false);
  const [distReport, setDistReport] = useState<any | null>(null);

  const loadStreamFrame = useCallback(
    async (sid: string, idx: number, includeBev = false) => {
      try {
        const fr = await api.v3Spatial3dStreamFrame(sid, idx, includeBev);
        setFrameIdx(fr.frame_index);
        setXyziBuffer(decodeFloat32Base64(fr.xyzi_f32_b64));
        setCuboids(fr.cuboids || []);
        setFrustum(fr.camera?.frustum_world || null);
        setLogs(fr.logs || []);
        if (fr.bev_png_base64) setBevB64(fr.bev_png_base64);
      } catch (e) {
        onError?.(String(e));
      }
    },
    [onError]
  );

  // Synchronized 3D playback loop pulling frames from bounded SensorRingBuffer
  useEffect(() => {
    if (!playing || !streamInfo?.stream_id) return;
    const total = Number(streamInfo.frame_count || 1);
    const id = window.setInterval(() => {
      setFrameIdx((prev) => {
        const nxt = (prev + 1) % total;
        loadStreamFrame(streamInfo.stream_id, nxt, false);
        return nxt;
      });
    }, 180);
    return () => window.clearInterval(id);
  }, [playing, streamInfo, loadStreamFrame]);

  const loadCluster = useCallback(async () => {
    try {
      setClusterStatus(await api.v3DistributedStatus(rayAddress.trim() || undefined));
    } catch (e) {
      onError?.(String(e));
    }
  }, [rayAddress, onError]);

  useEffect(() => {
    if (subTab === 'distributed') loadCluster();
  }, [subTab, loadCluster]);

  const launchDemoScene = async () => {
    setBusy3d(true);
    try {
      const res = await api.v3Spatial3dDemoScene({
        project_id: projectId,
        num_frames: 12,
        points_per_frame: 16000,
      });
      setStreamInfo(res.stream);
      if (res.bev_png_base64) setBevB64(res.bev_png_base64);
      setArtifactsNote(
        `Exported PCD, PLY, LAS 1.2, MCAP (${res.artifacts.mcap.messages_written} msgs) + BEV · ${res.camera_projection_count.toLocaleString()} LiDAR pts projected into cam_front.`
      );
      await loadStreamFrame(res.stream.stream_id, 0, true);
    } catch (e) {
      onError?.(String(e));
    } finally {
      setBusy3d(false);
    }
  };

  const handleFileUpload = async (file: File) => {
    setBusy3d(true);
    try {
      const up = await api.v3Spatial3dUpload(file, projectId);
      if (up.format === 'mcap') {
        const ing = await api.v3Spatial3dMcapIngest({
          project_id: projectId,
          source_format: 'mcap',
          relative_path: up.relative_path,
          stream_name: file.name,
        });
        setStreamInfo(ing.stream);
        setArtifactsNote(`Ingested MCAP stream ${file.name} (${ing.stream.ring_buffered_frames} frames buffered · ${ing.stream.ring_mb} MB RAM).`);
        await loadStreamFrame(ing.stream.stream_id, 0, true);
      } else {
        const parsed = await api.v3Spatial3dParse({
          project_id: projectId,
          relative_path: up.relative_path,
          render_bev: true,
        });
        setStreamInfo(null);
        setXyziBuffer(decodeFloat32Base64(parsed.xyzi_f32_b64));
        setCuboids(parsed.cuboids || []);
        setFrustum(null);
        setBevB64(parsed.bev?.png_base64 || null);
        setLogs([`Loaded ${parsed.format.toUpperCase()} (${parsed.total_points.toLocaleString()} points)`]);
        setArtifactsNote(`Parsed ${file.name} (${parsed.format.toUpperCase()} · ${parsed.total_points.toLocaleString()} points).`);
      }
    } catch (e) {
      onError?.(String(e));
    } finally {
      setBusy3d(false);
    }
  };

  return (
    <div className="space-y-5">
      {/* Sub-Nav */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-200 bg-white p-3.5 shadow-2xs">
        <div className="inline-flex rounded-xl border border-slate-200 bg-slate-50 p-1 text-xs">
          <button
            type="button"
            onClick={() => setSubTab('spatial3d')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 font-semibold transition ${
              subTab === 'spatial3d' ? 'bg-indigo-600 text-white shadow-2xs' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <Box className="h-3.5 w-3.5" /> WebGL2 3D Spatial, MCAP &amp; BEV
          </button>
          <button
            type="button"
            onClick={() => setSubTab('distributed')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 font-semibold transition ${
              subTab === 'distributed' ? 'bg-indigo-600 text-white shadow-2xs' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <Cpu className="h-3.5 w-3.5" /> Multi-Node Ray Distributed Compute
          </button>
        </div>
        <div className="flex items-center gap-2 text-xs text-slate-500">
          <span className="rounded-full bg-amber-100 px-2.5 py-0.5 font-mono text-[10px] font-bold text-amber-800">
            EXPERIMENTAL · STAGE 4
          </span>
          <span className="font-mono">{projectName}</span>
        </div>
      </div>

      {/* =================================================================
          SUB-TAB 1: EXPERIMENTAL WEBGL2 3D VIEWER, MCAP RING BUFFER & BEV
         ================================================================= */}
      {subTab === 'spatial3d' && (
        <div className="space-y-4">
          <section className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-200 bg-white p-4 shadow-2xs">
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={busy3d}
                onClick={launchDemoScene}
                className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
              >
                <Sparkles className="h-3.5 w-3.5" />
                {busy3d ? 'Generating 3D Stream...' : 'Launch Demo Autonomous 3D Scene (PCD · PLY · LAS · MCAP)'}
              </button>

              <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50">
                <Upload className="h-3.5 w-3.5 text-indigo-600" />
                Load .pcd / .ply / .las / .mcap
                <input
                  type="file"
                  accept=".pcd,.ply,.las,.mcap"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) handleFileUpload(f);
                    e.currentTarget.value = '';
                  }}
                />
              </label>
            </div>

            <div className="flex flex-wrap items-center gap-2 text-xs">
              <select
                value={colorMode}
                onChange={(e) => setColorMode(e.target.value as 'height' | 'intensity')}
                className="rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700"
              >
                <option value="height">Color: Elevation (Z)</option>
                <option value="intensity">Color: LiDAR Intensity</option>
              </select>
              <label className="inline-flex items-center gap-1 font-mono text-[11px] text-slate-600">
                Pt
                <input
                  type="range"
                  min={1}
                  max={5}
                  step={0.3}
                  value={pointSize}
                  onChange={(e) => setPointSize(Number(e.target.value))}
                  className="w-16 accent-indigo-600"
                />
              </label>
            </div>
          </section>

          {artifactsNote && (
            <div className="rounded-xl border border-emerald-200 bg-emerald-50 px-3.5 py-2 font-mono text-[11px] text-emerald-900">
              {artifactsNote}
            </div>
          )}

          {/* Main Rerun-Style Synchronized Grid */}
          <div className="grid gap-4 lg:grid-cols-12">
            <div className="space-y-3 lg:col-span-8">
              <WebGLPointCloudCanvas
                xyziBuffer={xyziBuffer}
                cuboids={cuboids}
                frustumWorld={frustum}
                colorMode={colorMode}
                pointSize={pointSize}
              />

              {/* Bounded Ring-Buffer Timeline Scrubber */}
              {streamInfo && (
                <div className="flex flex-wrap items-center gap-3 rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 text-xs shadow-2xs">
                  <button
                    type="button"
                    onClick={() => setPlaying((p) => !p)}
                    className="inline-flex items-center gap-1 rounded-lg bg-slate-900 px-3 py-1 font-semibold text-white hover:bg-slate-800"
                  >
                    {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                    {playing ? 'Pause' : 'Play'}
                  </button>
                  <input
                    type="range"
                    min={0}
                    max={Math.max(0, (streamInfo.frame_count || 1) - 1)}
                    value={frameIdx}
                    onChange={(e) => {
                      setPlaying(false);
                      loadStreamFrame(streamInfo.stream_id, Number(e.target.value), true);
                    }}
                    className="min-w-[140px] flex-1 accent-indigo-600"
                  />
                  <span className="font-mono text-[11px] text-slate-700">
                    Sweep {frameIdx + 1} / {streamInfo.frame_count}
                  </span>
                  <span className="rounded-full bg-cyan-50 px-2.5 py-0.5 font-mono text-[10px] font-semibold text-cyan-800">
                    Ring Buffer: {streamInfo.ring_buffered_frames}/{streamInfo.ring_max_frames} frames · {streamInfo.ring_mb} MB / {streamInfo.ring_max_mb} MB
                  </span>
                </div>
              )}
            </div>

            {/* Right Synchronized Telemetry: BEV Projection + 3D Cuboids + Logs */}
            <div className="space-y-3 lg:col-span-4">
              <section className="rounded-2xl border border-slate-200 bg-white p-3.5 shadow-2xs">
                <div className="mb-2 flex items-center justify-between text-xs font-semibold text-slate-800">
                  <span>Bird&apos;s-Eye-View (BEV) Projection</span>
                  <span className="font-mono text-[10px] text-slate-400">Ego + 3D Cuboids</span>
                </div>
                {bevB64 ? (
                  <img
                    src={`data:image/png;base64,${bevB64}`}
                    alt="BEV projection"
                    className="max-h-52 w-full rounded-lg border border-slate-800 bg-slate-950 object-contain"
                  />
                ) : (
                  <div className="flex h-36 items-center justify-center rounded-lg bg-slate-950 text-[11px] text-slate-500">
                    Load a point cloud or Demo 3D Scene to render BEV.
                  </div>
                )}
              </section>

              <section className="rounded-2xl border border-slate-200 bg-white p-3.5 shadow-2xs">
                <div className="mb-2 text-xs font-semibold text-slate-800">3D Oriented Cuboids ({cuboids.length})</div>
                {cuboids.length === 0 ? (
                  <p className="text-[11px] text-slate-400">No 3D cuboids attached to this frame.</p>
                ) : (
                  <div className="max-h-36 space-y-1.5 overflow-y-auto font-mono text-[10px]">
                    {cuboids.map((c, idx) => (
                      <div key={c.track_id || idx} className="flex items-center justify-between rounded-lg bg-slate-50 px-2 py-1">
                        <span className="font-semibold text-slate-800">
                          {c.label} <span className="text-slate-400">{c.track_id}</span>
                        </span>
                        <span className="text-slate-600">
                          ({c.center_xyz[0].toFixed(1)}, {c.center_xyz[1].toFixed(1)}) · yaw {c.yaw_deg}°
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </section>

              <section className="rounded-2xl border border-slate-200 bg-slate-950 p-3 font-mono text-[10px] text-emerald-300">
                <div className="mb-1 flex items-center gap-1.5 text-slate-400">
                  <Radio className="h-3 w-3 text-emerald-400" /> Synchronized Sensor Stream Logs
                </div>
                {logs.length === 0 ? (
                  <div className="text-slate-500">Waiting for MCAP / LiDAR frames...</div>
                ) : (
                  logs.map((ln, idx) => <div key={idx}>{ln}</div>)
                )}
              </section>
            </div>
          </div>
        </div>
      )}

      {/* =================================================================
          SUB-TAB 2: MULTI-NODE RAY CLUSTER DISTRIBUTED COMPUTE
         ================================================================= */}
      {subTab === 'distributed' && (
        <div className="space-y-4">
          <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  Multi-Node Distributed Compute Pool (10M–100M+ Pre-Training Scale)
                </h3>
                <p className="mt-0.5 text-xs text-slate-500">
                  Connect to a Ray Cluster head (<code className="font-mono">ray://host:10001</code>) or run partitioned multi-worker jobs locally with automatic fault-tolerant fallback.
                </p>
              </div>
              <div className="flex items-center gap-2">
                <input
                  type="text"
                  value={rayAddress}
                  onChange={(e) => setRayAddress(e.target.value)}
                  placeholder="Optional ray://head:10001"
                  className="w-52 rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                />
                <button
                  type="button"
                  onClick={loadCluster}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                >
                  <RefreshCw className="h-3.5 w-3.5" /> Probe Cluster
                </button>
              </div>
            </div>

            {clusterStatus && (
              <div className="mt-4 grid gap-3 sm:grid-cols-4">
                <div className="rounded-xl bg-slate-50 p-3">
                  <div className="text-[11px] text-slate-500">Active Backend</div>
                  <div className="mt-0.5 font-mono text-sm font-bold text-indigo-700">{clusterStatus.backend}</div>
                </div>
                <div className="rounded-xl bg-slate-50 p-3">
                  <div className="text-[11px] text-slate-500">Alive Nodes</div>
                  <div className="mt-0.5 text-lg font-bold text-slate-900">{clusterStatus.nodes_alive}</div>
                </div>
                <div className="rounded-xl bg-slate-50 p-3">
                  <div className="text-[11px] text-slate-500">Cluster CPUs / GPUs</div>
                  <div className="mt-0.5 text-lg font-bold text-slate-900">
                    {clusterStatus.total_cpus} CPU · {clusterStatus.total_gpus} GPU
                  </div>
                </div>
                <div className="rounded-xl bg-slate-50 p-3">
                  <div className="text-[11px] text-slate-500">Object Store</div>
                  <div className="mt-0.5 text-lg font-bold text-slate-900">{clusterStatus.object_store_gb} GB</div>
                </div>
              </div>
            )}

            <div className="mt-4 flex flex-wrap items-center gap-2.5 border-t border-slate-100 pt-4 text-xs">
              <select
                value={distOp}
                onChange={(e) => setDistOp(e.target.value as typeof distOp)}
                className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium"
              >
                <option value="hash_dedup">Distributed BLAKE2b Hash &amp; Exact Dedup</option>
                <option value="quality_score">Distributed Visual Blur &amp; Exposure Scoring</option>
                <option value="shard_plan">Deterministic WebDataset Shard Partition Plan</option>
              </select>
              <label className="inline-flex items-center gap-1.5 font-mono text-xs text-slate-600">
                Partitions
                <input
                  type="number"
                  min={1}
                  max={64}
                  value={distPartitions}
                  onChange={(e) => setDistPartitions(Number(e.target.value) || 4)}
                  className="w-16 rounded-lg border border-slate-300 px-2 py-1 text-center font-mono text-xs"
                />
              </label>
              <button
                type="button"
                disabled={distBusy}
                onClick={async () => {
                  setDistBusy(true);
                  try {
                    const res = await api.v3DistributedDispatch({
                      project_id: projectId,
                      operation: distOp,
                      num_partitions: distPartitions,
                      ray_address: rayAddress.trim() || null,
                    });
                    setDistReport(res);
                    loadCluster();
                  } catch (e) {
                    onError?.(String(e));
                  } finally {
                    setDistBusy(false);
                  }
                }}
                className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
              >
                <Play className="h-3.5 w-3.5" /> {distBusy ? 'Running Partitions...' : 'Dispatch Partitioned Job'}
              </button>
            </div>

            {distReport && (
              <pre className="mt-3 max-h-56 overflow-auto rounded-xl bg-slate-950 p-3 font-mono text-[11px] text-emerald-300">
                {JSON.stringify(distReport, null, 2)}
              </pre>
            )}
          </section>
        </div>
      )}
    </div>
  );
}
