import { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  BarChart3,
  CheckCircle2,
  Database,
  Download,
  EyeOff,
  Film,
  HardDrive,
  Layers,
  Play,
  Scale,
  Sparkles,
  Trash2,
} from 'lucide-react';
import { api, MediaEntry } from '../api';
import { InfoTooltip } from './InfoTooltip';
import { ScaleAcceleratorsV3 } from './ScaleAcceleratorsV3';
import { SftAndRlvrPanelV3 } from './SftAndRlvrPanelV3';

interface FrontierLabV3Props {
  projectId: string;
  projectName: string;
  videos: MediaEntry[];
  images: MediaEntry[];
  onError?: (msg: string) => void;
}

const ARENA_REASON_TAGS = [
  'better_grounding',
  'cleaner_boxes',
  'hallucination',
  'missed_small_object',
  'wrong_class',
  'better_ocr',
];

export function FrontierLabV3({ projectId, projectName, videos, images, onError }: FrontierLabV3Props) {
  const [subTab, setSubTab] = useState<'shards' | 'curation' | 'arena' | 'scale'>('shards');

  // Stage 1 & 4: Shards + Content-Addressed Blobs
  const [shardSrcDir, setShardSrcDir] = useState('');
  const [shardOutDir, setShardOutDir] = useState('webdataset_shards_v1');
  const [shardSplit, setShardSplit] = useState('train');
  const [shardMaxMb, setShardMaxMb] = useState(100);
  const [hashAlgo, setHashAlgo] = useState<'auto' | 'blake3' | 'blake2b' | 'sha256'>('auto');
  const [shardDedup, setShardDedup] = useState(true);
  const [shardBusy, setShardBusy] = useState(false);
  const [shardResult, setShardResult] = useState<any | null>(null);
  const [blobRes, setBlobRes] = useState<any | null>(null);
  const [fsckRes, setFsckRes] = useState<any | null>(null);

  // Stage 3: Motion-Gated Keyframes + SemDeDup Coreset + PII Redaction + Mixtures & Histograms
  const [motionVid, setMotionVid] = useState('');
  const [motionOutDir, setMotionOutDir] = useState('motion_keyframes');
  const [motionThresh, setMotionThresh] = useState(0.04);
  const [motionBlur, setMotionBlur] = useState(15);
  const [motionBusy, setMotionBusy] = useState(false);
  const [motionRes, setMotionRes] = useState<any | null>(null);

  const [coreDedup, setCoreDedup] = useState(0.95);
  const [coreClusters, setCoreClusters] = useState(6);
  const [coreTarget, setCoreTarget] = useState(60);
  const [coreBusy, setCoreBusy] = useState(false);
  const [coreRes, setCoreRes] = useState<any | null>(null);

  // F116 PII Redaction
  const [piiSrcDir, setPiiSrcDir] = useState('');
  const [piiOutDir, setPiiOutDir] = useState('pii_redacted');
  const [piiStyle, setPiiStyle] = useState<'gaussian_blur' | 'pixelate' | 'solid_black'>('gaussian_blur');
  const [piiFaces, setPiiFaces] = useState(true);
  const [piiPlates, setPiiPlates] = useState(true);
  const [piiBusy, setPiiBusy] = useState(false);
  const [piiRes, setPiiRes] = useState<any | null>(null);

  // F122 Weighted Mixtures & Slice Histograms
  const [mixName, setMixName] = useState('pretrain_blend_v1');
  const [mixTarget, setMixTarget] = useState(100);
  const [mixSrcA, setMixSrcA] = useState({ label: 'real_footage', parent_dir: '', weight: 0.7 });
  const [mixSrcB, setMixSrcB] = useState({ label: 'hard_mined', parent_dir: '', weight: 0.3 });
  const [mixRes, setMixRes] = useState<any | null>(null);
  const [mixHistory, setMixHistory] = useState<any[]>([]);
  const [histDir, setHistDir] = useState('');
  const [histRes, setHistRes] = useState<any | null>(null);

  // F132: Pairwise DPO / RLHF-V Preference Arena
  const [arenaImg, setArenaImg] = useState('');
  const [arenaPrompt, setArenaPrompt] = useState('Locate and describe all safety-critical objects in this frame.');
  const [arenaModelA, setArenaModelA] = useState('qwen-vl-7b-v1');
  const [arenaModelB, setArenaModelB] = useState('qwen-vl-27b-v2');
  const [arenaOutA, setArenaOutA] = useState('Detected 2 workers and 1 forklift near bay door.');
  const [arenaOutB, setArenaOutB] = useState('Detected 2 workers wearing hardhats, 1 forklift at [110,85,340,290], and 1 occluded safety cone at [412,240,440,288].');
  const [arenaTags, setArenaTags] = useState<string[]>(['better_grounding']);
  const [arenaNotes, setArenaNotes] = useState('');
  const [arenaRaterId, setArenaRaterId] = useState('rater_1');
  const [arenaBlindMode, setArenaBlindMode] = useState(false);
  const [arenaSwapped, setArenaSwapped] = useState(false);
  const [arenaExportFormat, setArenaExportFormat] = useState<'visionops_dpo' | 'trl_dpo' | 'kto' | 'reward_model'>('trl_dpo');
  const [arenaSummary, setArenaSummary] = useState<any | null>(null);
  const [dpoExportRes, setDpoExportRes] = useState<any | null>(null);

  const loadWave1State = useCallback(async () => {
    try {
      const [mixes, arena] = await Promise.all([
        api.v3MixturesList(projectId).catch(() => ({ count: 0, items: [] })),
        api.v3ArenaList(projectId).catch(() => null),
      ]);
      setMixHistory(mixes.items || []);
      setArenaSummary(arena);
    } catch {
      // ignore empty project state
    }
  }, [projectId]);

  useEffect(() => {
    loadWave1State();
  }, [loadWave1State]);

  useEffect(() => {
    if (videos.length > 0 && !videos.some((v) => v.relative_path === motionVid)) {
      setMotionVid(videos[0].relative_path);
    } else if (videos.length === 0) {
      setMotionVid('');
    }
  }, [videos, motionVid]);

  useEffect(() => {
    if (images.length > 0 && !images.some((im) => im.relative_path === arenaImg)) {
      setArenaImg(images[0].relative_path);
    } else if (images.length === 0) {
      setArenaImg('');
    }
  }, [images, arenaImg]);

  const submitArenaVote = async (cardChoice: 'model_a' | 'model_b' | 'tie' | 'both_bad') => {
    try {
      // Translate left/right card vote back to true model_a/model_b when blind-swapped
      const resolvedWinner =
        arenaBlindMode && arenaSwapped && (cardChoice === 'model_a' || cardChoice === 'model_b')
          ? cardChoice === 'model_a'
            ? 'model_b'
            : 'model_a'
          : cardChoice;
      const leftModelName = arenaBlindMode && arenaSwapped ? arenaModelB.trim() || 'model_b' : arenaModelA.trim() || 'model_a';

      const res = await api.v3ArenaVote({
        project_id: projectId,
        image_root_alias: 'output',
        image_relative_path: arenaImg || 'sample_frame.jpg',
        prompt: arenaPrompt,
        model_a_name: arenaModelA.trim() || 'model_a',
        model_b_name: arenaModelB.trim() || 'model_b',
        model_a_output: arenaOutA,
        model_b_output: arenaOutB,
        winner: resolvedWinner,
        reason_tags: arenaTags,
        notes: arenaNotes,
        rater_id: arenaRaterId.trim() || 'default_rater',
        displayed_left_model: leftModelName,
        blind_mode: arenaBlindMode,
      });
      setArenaSummary(res.summary);
      setArenaNotes('');
      if (arenaBlindMode) {
        setArenaSwapped(Math.random() < 0.5);
      }
    } catch (e) {
      onError?.(String(e));
    }
  };

  return (
    <div className="space-y-5">
      {/* Sub-navigation */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-200 bg-white p-3.5 shadow-2xs">
        <div className="inline-flex flex-wrap rounded-xl border border-slate-200 bg-slate-50 p-1 text-xs">
          <button
            type="button"
            onClick={() => setSubTab('shards')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 font-semibold transition ${
              subTab === 'shards' ? 'bg-indigo-600 text-white shadow-2xs' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <HardDrive className="h-3.5 w-3.5" /> WebDataset Shards &amp; Blobs
          </button>
          <button
            type="button"
            onClick={() => setSubTab('curation')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 font-semibold transition ${
              subTab === 'curation' ? 'bg-indigo-600 text-white shadow-2xs' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <Sparkles className="h-3.5 w-3.5" /> Curation, PII &amp; Mixtures
          </button>
          <button
            type="button"
            onClick={() => setSubTab('arena')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 font-semibold transition ${
              subTab === 'arena' ? 'bg-indigo-600 text-white shadow-2xs' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <Scale className="h-3.5 w-3.5" /> SFT &amp; RLHF / GRPO
            {arenaSummary?.total_votes > 0 && (
              <span className="rounded-full bg-white/20 px-1.5 py-0.5 text-[10px]">{arenaSummary.total_votes}</span>
            )}
          </button>
          <button
            type="button"
            onClick={() => setSubTab('scale')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 font-semibold transition ${
              subTab === 'scale' ? 'bg-indigo-600 text-white shadow-2xs' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <Activity className="h-3.5 w-3.5" /> Scale &amp; Accelerators
          </button>
        </div>
        <div className="flex items-center gap-2 text-xs text-slate-500">
          <span className="font-mono">{projectName}</span>
          <InfoTooltip
            title={subTab === 'arena' || subTab === 'scale' ? 'Post-Training: SFT, RLHF-V, GRPO & Scale' : 'Shards, Curation, PII & Distribution Charts'}
            body={
              subTab === 'arena' || subTab === 'scale'
                ? 'Run Blind Elo RLHF-V preference arenas (TRL DPO/KTO/RM), compile Multimodal SFT JSONL with contamination hygiene gates, build verifiable RLVR/GRPO rewards, and run Polars/FAISS/Ray scale accelerators.'
                : 'Package sequential WebDataset .tar shards & CAS blobs, extract motion-gated keyframes, sample SemDeDup coresets, redact PII faces/plates with SHA-256 receipts, and inspect weighted mixture & slice distribution charts.'
            }
            docSection={subTab === 'arena' || subTab === 'scale' ? 'post-training-sft-rlhf' : 'curation-post-training'}
            align="right"
          />
        </div>
      </div>

      {/* ================================================================
          SUB-TAB 1: WEBDATASET SHARDS, PARQUET/SQLITE EXPORTS & BLOB STORE
         ================================================================ */}
      {subTab === 'shards' && (
        <div className="space-y-5">
          <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs space-y-4">
            <div>
              <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-900">
                <Database className="h-4 w-4 text-indigo-600" />
                Zero-Bottleneck WebDataset (.tar) Shard Packager &amp; Columnar Export
              </h3>
              <p className="mt-0.5 text-xs text-slate-500">
                Packs project images into sequential <code className="font-mono">.tar</code> shards with JSON sidecars, Polars Apache Parquet, formula-safe CSV, SQLite, an Executive ROI Report, and a PyTorch FSDP streaming snippet.
              </p>
            </div>

            <div className="grid gap-3 sm:grid-cols-5">
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">Source Subfolder (output/)</label>
                <input
                  type="text"
                  value={shardSrcDir}
                  onChange={(e) => setShardSrcDir(e.target.value)}
                  placeholder="(all output/)"
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">Export Folder (output/)</label>
                <input
                  type="text"
                  value={shardOutDir}
                  onChange={(e) => setShardOutDir(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">Split Prefix</label>
                <input
                  type="text"
                  value={shardSplit}
                  onChange={(e) => setShardSplit(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">Max Shard Size (MB)</label>
                <input
                  type="number"
                  min={1}
                  max={2048}
                  value={shardMaxMb}
                  onChange={(e) => setShardMaxMb(Number(e.target.value) || 100)}
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">Hash Algorithm</label>
                <select
                  value={hashAlgo}
                  onChange={(e) => setHashAlgo(e.target.value as typeof hashAlgo)}
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
                >
                  <option value="auto">Auto (BLAKE3 / BLAKE2b)</option>
                  <option value="blake2b">BLAKE2b (SIMD C)</option>
                  <option value="sha256">SHA-256 (Compliance)</option>
                </select>
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3">
              <label className="inline-flex items-center gap-2 text-xs text-slate-700">
                <input
                  type="checkbox"
                  checked={shardDedup}
                  onChange={(e) => setShardDedup(e.target.checked)}
                  className="rounded border-slate-300 text-indigo-600"
                />
                Remove exact duplicate blobs before sharding
              </label>
              <button
                type="button"
                disabled={shardBusy}
                onClick={async () => {
                  setShardBusy(true);
                  try {
                    const res = await api.v3ExportShards({
                      project_id: projectId,
                      root_alias: 'output',
                      parent_dir: shardSrcDir.trim(),
                      output_relative_dir: shardOutDir.trim() || 'webdataset_shards_v1',
                      split_name: shardSplit.trim() || 'train',
                      shard_max_mb: shardMaxMb,
                      hash_algorithm: hashAlgo,
                      deduplicate_exact: shardDedup,
                    });
                    setShardResult(res);
                  } catch (e) {
                    onError?.(String(e));
                  } finally {
                    setShardBusy(false);
                  }
                }}
                className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
              >
                <Play className="h-3.5 w-3.5" />
                {shardBusy ? 'Packing Shards...' : 'Pack WebDataset Shards + Parquet/CSV/SQLite'}
              </button>
            </div>

            {shardResult && (
              <div className="space-y-3 rounded-xl border border-emerald-200 bg-emerald-50/50 p-4">
                <div className="grid gap-3 sm:grid-cols-4 text-xs">
                  <div className="rounded-lg bg-white p-3 ring-1 ring-emerald-200/80">
                    <div className="text-[11px] text-slate-500">Curated / Raw</div>
                    <div className="text-lg font-bold text-slate-900 tabular-nums">
                      {shardResult.roi.curated_samples} / {shardResult.roi.raw_samples}
                    </div>
                  </div>
                  <div className="rounded-lg bg-white p-3 ring-1 ring-emerald-200/80">
                    <div className="text-[11px] text-slate-500">Redundancy Removed</div>
                    <div className="text-lg font-bold text-emerald-700 tabular-nums">
                      {shardResult.roi.redundancy_removed_pct}%
                    </div>
                  </div>
                  <div className="rounded-lg bg-white p-3 ring-1 ring-emerald-200/80">
                    <div className="text-[11px] text-slate-500">WebDataset Shards</div>
                    <div className="text-lg font-bold text-indigo-700 tabular-nums">
                      {shardResult.roi.shard_count} (.tar)
                    </div>
                  </div>
                  <div className="rounded-lg bg-white p-3 ring-1 ring-emerald-200/80">
                    <div className="text-[11px] text-slate-500">Throughput</div>
                    <div className="text-lg font-bold text-slate-900 tabular-nums">
                      {shardResult.roi.throughput_samples_per_sec} img/s
                    </div>
                  </div>
                </div>

                <div className="rounded-lg bg-slate-950 p-3 font-mono text-[11px] text-emerald-300 overflow-x-auto">
                  <pre>{shardResult.dataloader_snippet}</pre>
                </div>
              </div>
            )}
          </section>

          {/* Content-Addressed Blob Store + fsck + GC */}
          <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">Content-Addressed Blob Store &amp; Integrity (`fsck` / Safe GC)</h3>
                <p className="text-xs text-slate-500">
                  Deduplicates identical bytes into 1 immutable content-addressed blob with atomic <code className="font-mono">fsync</code> publish and checksum verification.
                </p>
              </div>
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={async () => {
                    try {
                      setBlobRes(await api.v3BlobsIngest({ project_id: projectId, root_alias: 'output', algorithm: hashAlgo }));
                    } catch (e) {
                      onError?.(String(e));
                    }
                  }}
                  className="rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800"
                >
                  Ingest Output to Blob Store
                </button>
                <button
                  type="button"
                  onClick={async () => {
                    try {
                      setFsckRes(await api.v3BlobsFsck(projectId));
                    } catch (e) {
                      onError?.(String(e));
                    }
                  }}
                  className="rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                >
                  Run fsck
                </button>
                <button
                  type="button"
                  onClick={async () => {
                    try {
                      setFsckRes(await api.v3BlobsGc(projectId, true));
                    } catch (e) {
                      onError?.(String(e));
                    }
                  }}
                  className="rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                >
                  GC Dry-Run
                </button>
              </div>
            </div>
            {(blobRes || fsckRes) && (
              <pre className="max-h-48 overflow-auto rounded-xl bg-slate-950 p-3 text-[11px] text-cyan-300">
                {JSON.stringify(blobRes || fsckRes, null, 2)}
              </pre>
            )}
          </section>
        </div>
      )}

      {/* ================================================================
          SUB-TAB 2: MOTION-GATED, SEMDEDUP, PII REDACTION & MIXTURES
         ================================================================ */}
      {subTab === 'curation' && (
        <div className="space-y-5">
          <div className="grid gap-5 lg:grid-cols-2">
            {/* Motion-Gated Keyframe Extraction (F114) */}
            <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs space-y-4">
              <div>
                <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-900">
                  <Film className="h-4 w-4 text-indigo-600" />
                  Motion-Gated &amp; Sharpness Video Keyframe Sampler
                </h3>
                <p className="mt-0.5 text-xs text-slate-500">
                  Skips static/redundant robotics &amp; dashcam frames using downsampled frame-delta + Laplacian sharpness gating before GPU inference.
                </p>
              </div>
              <div className="space-y-3">
                <div>
                  <label className="mb-1 block text-xs font-medium text-slate-700">Project Input Video</label>
                  <select
                    value={motionVid}
                    onChange={(e) => setMotionVid(e.target.value)}
                    className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs"
                  >
                    {videos.length === 0 ? (
                      <option value="">Upload a video in Video Studio first</option>
                    ) : (
                      videos.map((v) => (
                        <option key={v.relative_path} value={v.relative_path}>
                          {v.relative_path}
                        </option>
                      ))
                    )}
                  </select>
                </div>
                <div className="grid grid-cols-3 gap-2.5">
                  <div>
                    <label className="mb-1 block text-[11px] font-medium text-slate-600">Motion Delta ({motionThresh})</label>
                    <input
                      type="number"
                      step={0.01}
                      min={0.005}
                      max={0.4}
                      value={motionThresh}
                      onChange={(e) => setMotionThresh(Number(e.target.value) || 0.04)}
                      className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-[11px] font-medium text-slate-600">Min Sharpness</label>
                    <input
                      type="number"
                      min={0}
                      value={motionBlur}
                      onChange={(e) => setMotionBlur(Number(e.target.value) || 15)}
                      className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-[11px] font-medium text-slate-600">Output Dir</label>
                    <input
                      type="text"
                      value={motionOutDir}
                      onChange={(e) => setMotionOutDir(e.target.value)}
                      className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                    />
                  </div>
                </div>
                <button
                  type="button"
                  disabled={motionBusy || !motionVid}
                  onClick={async () => {
                    setMotionBusy(true);
                    try {
                      setMotionRes(
                        await api.v3MotionKeyframes({
                          project_id: projectId,
                          video_relative_path: motionVid,
                          output_relative_dir: motionOutDir.trim() || 'motion_keyframes',
                          motion_threshold: motionThresh,
                          blur_threshold: motionBlur,
                        })
                      );
                    } catch (e) {
                      onError?.(String(e));
                    } finally {
                      setMotionBusy(false);
                    }
                  }}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                >
                  <Play className="h-3.5 w-3.5" />
                  {motionBusy ? 'Sampling Keyframes...' : 'Extract Motion-Gated Keyframes'}
                </button>
                {motionRes && (
                  <div className="space-y-1 rounded-xl border border-emerald-200 bg-emerald-50/70 p-3 text-xs">
                    <div className="font-semibold text-emerald-900">
                      Kept {motionRes.keyframes_saved} / {motionRes.total_frames_scanned} frames ({motionRes.redundancy_reduction_pct}% static/blurry skipped)
                    </div>
                    <div className="font-mono text-[11px] text-emerald-800">
                      Static: {motionRes.static_frames_skipped} · Blurry: {motionRes.blurry_frames_skipped} · {motionRes.elapsed_seconds}s
                    </div>
                  </div>
                )}
              </div>
            </section>

            {/* SemDeDup Cluster-Balanced Coreset Sampler (F115) */}
            <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs space-y-4">
              <div>
                <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-900">
                  <Layers className="h-4 w-4 text-violet-600" />
                  Cluster-Balanced SemDeDup Coreset Sampler
                </h3>
                <p className="mt-0.5 text-xs text-slate-500">
                  Drops near-duplicates, partitions surviving embeddings into visual K-Means clusters, and stratifies sampling so rare scenes get equal representation.
                </p>
              </div>
              <div className="grid grid-cols-3 gap-2.5">
                <div>
                  <label className="mb-1 block text-[11px] font-medium text-slate-600">Dedup Cosine</label>
                  <input
                    type="number"
                    step={0.01}
                    min={0.7}
                    max={0.99}
                    value={coreDedup}
                    onChange={(e) => setCoreDedup(Number(e.target.value) || 0.95)}
                    className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-[11px] font-medium text-slate-600">K-Means Clusters</label>
                  <input
                    type="number"
                    min={1}
                    max={64}
                    value={coreClusters}
                    onChange={(e) => setCoreClusters(Number(e.target.value) || 6)}
                    className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-[11px] font-medium text-slate-600">Coreset Target Size</label>
                  <input
                    type="number"
                    min={1}
                    max={5000}
                    value={coreTarget}
                    onChange={(e) => setCoreTarget(Number(e.target.value) || 60)}
                    className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
                  />
                </div>
              </div>
              <button
                type="button"
                disabled={coreBusy}
                onClick={async () => {
                  setCoreBusy(true);
                  try {
                    setCoreRes(
                      await api.v3SemDeDupCoreset({
                        project_id: projectId,
                        dedup_threshold: coreDedup,
                        num_clusters: coreClusters,
                        target_size: coreTarget,
                        auto_index: true,
                      })
                    );
                  } catch (e) {
                    onError?.(String(e));
                  } finally {
                    setCoreBusy(false);
                  }
                }}
                className="inline-flex items-center gap-1.5 rounded-lg bg-violet-600 px-4 py-2 text-xs font-semibold text-white hover:bg-violet-700 disabled:opacity-50"
              >
                <Sparkles className="h-3.5 w-3.5" />
                {coreBusy ? 'Computing SemDeDup Coreset...' : 'Run SemDeDup Coreset Sampling'}
              </button>
              {coreRes && (
                <div className="space-y-2 rounded-xl border border-violet-200 bg-violet-50/60 p-3 text-xs">
                  <div className="font-semibold text-violet-950">
                    Selected {coreRes.coreset_count} balanced samples from {coreRes.raw_count} raw ({coreRes.duplicates_removed} dupes removed · {coreRes.redundancy_removed_pct}%)
                  </div>
                  <div className="grid grid-cols-2 gap-1.5 font-mono text-[10px]">
                    {coreRes.clusters.slice(0, 8).map((c: any) => (
                      <div key={c.cluster_id} className="rounded bg-white px-2 py-1 ring-1 ring-violet-200/70">
                        Cluster #{c.cluster_id}: {c.selected_in_coreset}/{c.unique_members} kept
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </section>
          </div>

          <div className="grid gap-5 lg:grid-cols-2">
            {/* F116: Deterministic PII Face & License-Plate Redaction */}
            <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs space-y-4">
              <div>
                <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-900">
                  <EyeOff className="h-4 w-4 text-rose-600" />
                  PII Face &amp; License-Plate Redaction + Compliance Filter
                </h3>
                <p className="mt-0.5 text-xs text-slate-500">
                  Local deterministic redaction (Gaussian blur, pixelate, or blackout) with watermark/aspect compliance flags and SHA-256 audit receipts.
                </p>
              </div>
              <div className="grid grid-cols-3 gap-2.5">
                <div>
                  <label className="mb-1 block text-[11px] font-medium text-slate-600">Source Folder (output/)</label>
                  <input
                    type="text"
                    value={piiSrcDir}
                    onChange={(e) => setPiiSrcDir(e.target.value)}
                    placeholder="(all output/)"
                    className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-[11px] font-medium text-slate-600">Redacted Output Dir</label>
                  <input
                    type="text"
                    value={piiOutDir}
                    onChange={(e) => setPiiOutDir(e.target.value)}
                    className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-[11px] font-medium text-slate-600">Mask Style</label>
                  <select
                    value={piiStyle}
                    onChange={(e) => setPiiStyle(e.target.value as typeof piiStyle)}
                    className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
                  >
                    <option value="gaussian_blur">Gaussian Blur</option>
                    <option value="pixelate">Pixelate</option>
                    <option value="solid_black">Solid Blackout</option>
                  </select>
                </div>
              </div>
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-4 text-xs text-slate-700">
                  <label className="inline-flex items-center gap-1.5">
                    <input type="checkbox" checked={piiFaces} onChange={(e) => setPiiFaces(e.target.checked)} />
                    Redact Faces
                  </label>
                  <label className="inline-flex items-center gap-1.5">
                    <input type="checkbox" checked={piiPlates} onChange={(e) => setPiiPlates(e.target.checked)} />
                    Redact License Plates
                  </label>
                </div>
                <button
                  type="button"
                  disabled={piiBusy}
                  onClick={async () => {
                    setPiiBusy(true);
                    try {
                      setPiiRes(
                        await api.v3PiiRedact({
                          project_id: projectId,
                          root_alias: 'output',
                          parent_dir: piiSrcDir.trim(),
                          output_relative_dir: piiOutDir.trim() || 'pii_redacted',
                          detect_faces: piiFaces,
                          detect_plates: piiPlates,
                          style: piiStyle,
                        })
                      );
                    } catch (e) {
                      onError?.(String(e));
                    } finally {
                      setPiiBusy(false);
                    }
                  }}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-rose-700 disabled:opacity-50"
                >
                  <EyeOff className="h-3.5 w-3.5" />
                  {piiBusy ? 'Redacting...' : 'Run PII Redaction + Receipt'}
                </button>
              </div>
              {piiRes && (
                <div className="space-y-1.5 rounded-xl border border-rose-200 bg-rose-50/60 p-3 text-xs">
                  <div className="font-semibold text-rose-950">
                    Processed {piiRes.images_processed} images · {piiRes.total_faces_redacted} faces · {piiRes.total_plates_redacted} plates redacted
                  </div>
                  <div className="truncate font-mono text-[10px] text-rose-800">
                    Receipt SHA-256: {piiRes.receipt_sha256}
                  </div>
                </div>
              )}
            </section>

            {/* F122: Weighted Multi-Dataset Mixtures & Slice Distribution Histograms */}
            <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs space-y-4">
              <div>
                <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-900">
                  <BarChart3 className="h-4 w-4 text-emerald-600" />
                  Weighted Multi-Dataset Mixture &amp; Slice Histograms
                </h3>
                <p className="mt-0.5 text-xs text-slate-500">
                  Mint deterministic SHA-256 weighted dataset blend recipes and audit lighting, aspect-ratio, resolution, and small-object distributions.
                </p>
              </div>
              <div className="grid grid-cols-3 gap-2">
                <input
                  type="text"
                  value={mixName}
                  onChange={(e) => setMixName(e.target.value)}
                  placeholder="Recipe name"
                  className="col-span-2 rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                />
                <input
                  type="number"
                  min={1}
                  value={mixTarget}
                  onChange={(e) => setMixTarget(Number(e.target.value) || 100)}
                  placeholder="Samples"
                  className="rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
                />
              </div>
              <div className="grid grid-cols-6 gap-1.5 text-xs">
                <input
                  value={mixSrcA.label}
                  onChange={(e) => setMixSrcA({ ...mixSrcA, label: e.target.value })}
                  placeholder="Source A label"
                  className="col-span-2 rounded-lg border border-slate-300 px-2 py-1 text-xs"
                />
                <input
                  value={mixSrcA.parent_dir}
                  onChange={(e) => setMixSrcA({ ...mixSrcA, parent_dir: e.target.value })}
                  placeholder="output/ folder A"
                  className="col-span-3 rounded-lg border border-slate-300 px-2 py-1 font-mono text-xs"
                />
                <input
                  type="number"
                  step={0.1}
                  value={mixSrcA.weight}
                  onChange={(e) => setMixSrcA({ ...mixSrcA, weight: Number(e.target.value) || 0.5 })}
                  className="rounded-lg border border-slate-300 px-2 py-1 text-xs"
                />
                <input
                  value={mixSrcB.label}
                  onChange={(e) => setMixSrcB({ ...mixSrcB, label: e.target.value })}
                  placeholder="Source B label"
                  className="col-span-2 rounded-lg border border-slate-300 px-2 py-1 text-xs"
                />
                <input
                  value={mixSrcB.parent_dir}
                  onChange={(e) => setMixSrcB({ ...mixSrcB, parent_dir: e.target.value })}
                  placeholder="output/ folder B"
                  className="col-span-3 rounded-lg border border-slate-300 px-2 py-1 font-mono text-xs"
                />
                <input
                  type="number"
                  step={0.1}
                  value={mixSrcB.weight}
                  onChange={(e) => setMixSrcB({ ...mixSrcB, weight: Number(e.target.value) || 0.5 })}
                  className="rounded-lg border border-slate-300 px-2 py-1 text-xs"
                />
              </div>

              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={async () => {
                    try {
                      const res = await api.v3MixturesCompose({
                        project_id: projectId,
                        recipe_name: mixName.trim() || 'mixture_v1',
                        target_total_samples: mixTarget,
                        sources: [
                          { label: mixSrcA.label, weight: mixSrcA.weight, root_alias: 'output', parent_dir: mixSrcA.parent_dir.trim() },
                          { label: mixSrcB.label, weight: mixSrcB.weight, root_alias: 'output', parent_dir: mixSrcB.parent_dir.trim() },
                        ],
                      });
                      setMixRes(res);
                      await loadWave1State();
                    } catch (e) {
                      onError?.(String(e));
                    }
                  }}
                  className="rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-700"
                >
                  Compose Weighted Recipe
                </button>
                <input
                  type="text"
                  value={histDir}
                  onChange={(e) => setHistDir(e.target.value)}
                  placeholder="Slice folder (blank=all)"
                  className="w-36 rounded-lg border border-slate-300 px-2 py-1 font-mono text-xs"
                />
                <button
                  type="button"
                  onClick={async () => {
                    try {
                      setHistRes(
                        await api.v3SliceHistograms({
                          project_id: projectId,
                          root_alias: 'output',
                          parent_dir: histDir.trim(),
                        })
                      );
                    } catch (e) {
                      onError?.(String(e));
                    }
                  }}
                  className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                >
                  Compute Slice Histograms
                </button>
              </div>

              {mixRes && (
                <div className="rounded-xl border border-emerald-200 bg-emerald-50/70 p-2.5 text-xs">
                  <div className="font-semibold text-emerald-950">
                    Recipe `{mixRes.recipe_name}` · {mixRes.total_samples} samples ({mixHistory.length} saved)
                  </div>
                  <div className="truncate font-mono text-[10px] text-emerald-800">SHA-256: {mixRes.recipe_hash}</div>
                </div>
              )}
              {histRes && (
                <div className="rounded-xl bg-slate-50 p-2.5 font-mono text-[10px] text-slate-700 space-y-1">
                  <div>
                    Images: {histRes.images_analyzed} · Mean Luma: {histRes.mean_brightness ?? 'N/A'}
                  </div>
                  <div>Lighting: {JSON.stringify(histRes.lighting_histogram)}</div>
                  <div>Aspect: {JSON.stringify(histRes.aspect_ratio_histogram)}</div>
                  {histRes.imbalance_warnings?.length > 0 && (
                    <div className="text-amber-700">⚠ {histRes.imbalance_warnings.join(' | ')}</div>
                  )}
                </div>
              )}
            </section>
          </div>
        </div>
      )}

      {/* ================================================================
          SUB-TAB 3: PAIRWISE DPO / RLHF-V PREFERENCE CAPTURE ARENA (F132)
         ================================================================ */}
      {subTab === 'arena' && (
        <div className="grid gap-5 lg:grid-cols-12">
          <section className="space-y-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs lg:col-span-8">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-900">
                  <Scale className="h-4 w-4 text-indigo-600" />
                  Pairwise Model-A vs. Model-B Preference Capture (DPO / RLHF-V · F132)
                </h3>
                <p className="mt-0.5 text-xs text-slate-500">
                  Compare two VLM or detector responses side-by-side on any project image, tag failure reasons, and export clean <code className="font-mono">chosen/rejected</code> JSONL pairs.
                </p>
              </div>
            </div>

            <div className="grid gap-3 sm:grid-cols-2">
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">Project Image</label>
                <select
                  value={arenaImg}
                  onChange={(e) => setArenaImg(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs"
                >
                  {images.length === 0 ? (
                    <option value="">sample_frame.jpg (no project images yet)</option>
                  ) : (
                    images.slice(0, 100).map((im) => (
                      <option key={im.relative_path} value={im.relative_path}>
                        {im.relative_path}
                      </option>
                    ))
                  )}
                </select>
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">Evaluation Prompt / Task</label>
                <input
                  type="text"
                  value={arenaPrompt}
                  onChange={(e) => setArenaPrompt(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
                />
              </div>
            </div>

            {arenaImg && (
              <div className="overflow-hidden rounded-xl border border-slate-200 bg-slate-950">
                <img
                  src={api.mediaPreviewUrl('output', arenaImg, projectId)}
                  alt={arenaImg}
                  className="mx-auto max-h-56 object-contain"
                />
              </div>
            )}

            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-xs">
              <label className="inline-flex cursor-pointer items-center gap-2 font-medium text-slate-700">
                <input
                  type="checkbox"
                  checked={arenaBlindMode}
                  onChange={(e) => {
                    const next = e.target.checked;
                    setArenaBlindMode(next);
                    setArenaSwapped(next ? Math.random() < 0.5 : false);
                  }}
                />
                Blind Randomized A/B Mode (anti-position bias)
              </label>
              <div className="flex items-center gap-1.5">
                <span className="text-[11px] text-slate-500">Rater ID:</span>
                <input
                  type="text"
                  value={arenaRaterId}
                  onChange={(e) => setArenaRaterId(e.target.value)}
                  className="w-24 rounded-md border border-slate-300 bg-white px-2 py-0.5 font-mono text-[11px]"
                />
              </div>
            </div>

            <div className="grid gap-3 sm:grid-cols-2">
              <div className="space-y-1.5 rounded-xl border border-indigo-200 bg-indigo-50/40 p-3">
                {arenaBlindMode ? (
                  <div className="rounded-md bg-indigo-100 px-2 py-1 font-mono text-xs font-semibold text-indigo-900">
                    Left Candidate (Blind Hidden)
                  </div>
                ) : (
                  <input
                    value={arenaModelA}
                    onChange={(e) => setArenaModelA(e.target.value)}
                    className="w-full rounded-md border border-indigo-200 bg-white px-2 py-1 font-mono text-xs font-semibold text-indigo-800"
                  />
                )}
                <textarea
                  rows={4}
                  value={arenaBlindMode && arenaSwapped ? arenaOutB : arenaOutA}
                  onChange={(e) => (arenaBlindMode && arenaSwapped ? setArenaOutB(e.target.value) : setArenaOutA(e.target.value))}
                  className="w-full rounded-lg border border-slate-200 bg-white p-2 text-xs"
                />
              </div>
              <div className="space-y-1.5 rounded-xl border border-emerald-200 bg-emerald-50/40 p-3">
                {arenaBlindMode ? (
                  <div className="rounded-md bg-emerald-100 px-2 py-1 font-mono text-xs font-semibold text-emerald-900">
                    Right Candidate (Blind Hidden)
                  </div>
                ) : (
                  <input
                    value={arenaModelB}
                    onChange={(e) => setArenaModelB(e.target.value)}
                    className="w-full rounded-md border border-emerald-200 bg-white px-2 py-1 font-mono text-xs font-semibold text-emerald-800"
                  />
                )}
                <textarea
                  rows={4}
                  value={arenaBlindMode && arenaSwapped ? arenaOutA : arenaOutB}
                  onChange={(e) => (arenaBlindMode && arenaSwapped ? setArenaOutA(e.target.value) : setArenaOutB(e.target.value))}
                  className="w-full rounded-lg border border-slate-200 bg-white p-2 text-xs"
                />
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-[11px] font-medium text-slate-500">Reason Tags:</span>
              {ARENA_REASON_TAGS.map((tag) => {
                const active = arenaTags.includes(tag);
                return (
                  <button
                    key={tag}
                    type="button"
                    onClick={() =>
                      setArenaTags((prev) => (prev.includes(tag) ? prev.filter((t) => t !== tag) : [...prev, tag]))
                    }
                    className={`rounded-full px-2.5 py-0.5 font-mono text-[10px] font-semibold transition ${
                      active ? 'bg-indigo-600 text-white' : 'bg-slate-100 text-slate-600 hover:bg-slate-200'
                    }`}
                  >
                    {tag}
                  </button>
                );
              })}
            </div>

            <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
              <button
                type="button"
                onClick={() => submitArenaVote('model_a')}
                className="rounded-lg bg-indigo-600 px-3 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
              >
                ← Model A Better
              </button>
              <button
                type="button"
                onClick={() => submitArenaVote('model_b')}
                className="rounded-lg bg-emerald-600 px-3 py-2 text-xs font-semibold text-white hover:bg-emerald-700"
              >
                Model B Better →
              </button>
              <button
                type="button"
                onClick={() => submitArenaVote('tie')}
                className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
              >
                Tie
              </button>
              <button
                type="button"
                onClick={() => submitArenaVote('both_bad')}
                className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs font-semibold text-rose-700 hover:bg-rose-100"
              >
                Both Bad
              </button>
            </div>
          </section>

          {/* Right 4 cols: Leaderboard + DPO JSONL Export */}
          <section className="space-y-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs lg:col-span-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-sm font-semibold text-slate-900">Elo Leaderboard &amp; RLHF Export</h3>
              <div className="flex items-center gap-1.5">
                <select
                  value={arenaExportFormat}
                  onChange={(e) => setArenaExportFormat(e.target.value as 'visionops_dpo' | 'trl_dpo' | 'kto' | 'reward_model')}
                  className="rounded-lg border border-slate-300 bg-white px-2 py-1 font-mono text-[10px]"
                >
                  <option value="trl_dpo">TRL Chat-DPO</option>
                  <option value="kto">TRL KTO</option>
                  <option value="reward_model">Reward Model</option>
                  <option value="visionops_dpo">VisionOps DPO</option>
                </select>
                <button
                  type="button"
                  onClick={async () => {
                    try {
                      setDpoExportRes(
                        await api.v3ArenaExportDpo({
                          project_id: projectId,
                          include_ties: false,
                          export_format: arenaExportFormat,
                        })
                      );
                    } catch (e) {
                      onError?.(String(e));
                    }
                  }}
                  className="inline-flex items-center gap-1 rounded-lg bg-slate-900 px-2.5 py-1.5 text-[11px] font-semibold text-white hover:bg-slate-800"
                >
                  <Download className="h-3 w-3" /> Export
                </button>
              </div>
            </div>

            {arenaSummary?.quality_audit && (
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-2.5 font-mono text-[10px] text-slate-700">
                <div className="flex items-center justify-between font-semibold">
                  <span>RLHF Bias &amp; IAA Audit</span>
                  <span className={arenaSummary.quality_audit.overall_health === 'HEALTHY' ? 'text-emerald-700' : 'text-amber-700'}>
                    {arenaSummary.quality_audit.overall_health}
                  </span>
                </div>
                <div className="mt-1">
                  Pos L-rate: {arenaSummary.quality_audit.position_bias?.left_win_rate_pct}% · Longer-win:{' '}
                  {arenaSummary.quality_audit.verbosity_bias?.longer_response_win_rate_pct}%
                  {arenaSummary.quality_audit.inter_annotator_agreement?.cohens_kappa != null &&
                    ` · κ=${arenaSummary.quality_audit.inter_annotator_agreement.cohens_kappa}`}
                </div>
              </div>
            )}

            {dpoExportRes && (
              <div className="rounded-lg border border-emerald-200 bg-emerald-50 p-2.5 text-[11px] text-emerald-900">
                <div className="font-semibold">
                  Exported {dpoExportRes.exported_pairs} rows ({dpoExportRes.export_format || 'dpo'})
                </div>
                <div className="truncate font-mono text-[10px]">{dpoExportRes.output_file}</div>
              </div>
            )}

            <div className="space-y-2">
              {(arenaSummary?.leaderboard || []).length === 0 ? (
                <div className="rounded-xl bg-slate-50 p-4 text-center text-xs text-slate-400">
                  Cast pairwise preference votes on the left to build Elo ratings &amp; RLHF datasets.
                </div>
              ) : (
                arenaSummary.leaderboard.map((row: any) => (
                  <div key={row.model} className="rounded-xl border border-slate-200 bg-slate-50/70 p-2.5 text-xs">
                    <div className="flex items-center justify-between font-semibold">
                      <span className="truncate font-mono text-slate-900">{row.model}</span>
                      <span className="text-indigo-700 tabular-nums">Elo {row.elo_rating ?? 1200}</span>
                    </div>
                    <div className="mt-1 font-mono text-[10px] text-slate-500">
                      {row.win_rate_pct}% win · {row.wins}W · {row.losses}L · {row.ties}T · {row.both_bad} Bad
                    </div>
                  </div>
                ))
              )}
            </div>

            {(arenaSummary?.items || []).length > 0 && (
              <div className="space-y-1.5 border-t border-slate-100 pt-3">
                <div className="text-[11px] font-semibold text-slate-600">Recent Votes ({arenaSummary.total_votes})</div>
                <div className="max-h-48 space-y-1.5 overflow-y-auto">
                  {arenaSummary.items.slice(0, 10).map((v: any) => (
                    <div key={v.id} className="flex items-center justify-between gap-2 rounded-lg border border-slate-200 px-2 py-1.5 text-[11px]">
                      <div className="min-w-0">
                        <div className="truncate font-mono text-slate-800">{v.winner} · {v.image_relative_path.split('/').pop()}</div>
                        <div className="truncate text-[10px] text-slate-500">{v.model_a_name} vs {v.model_b_name}</div>
                      </div>
                      <button
                        type="button"
                        onClick={async () => {
                          await api.v3ArenaDelete(v.id, projectId);
                          await loadWave1State();
                        }}
                        className="shrink-0 text-slate-400 hover:text-rose-600"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </section>
          <div className="lg:col-span-12">
            <SftAndRlvrPanelV3 projectId={projectId} onError={onError} />
          </div>
        </div>
      )}

      {subTab === 'scale' && <ScaleAcceleratorsV3 projectId={projectId} onError={onError} />}
    </div>
  );
}
