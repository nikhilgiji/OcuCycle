import { useCallback, useEffect, useState } from 'react';
import {
  CheckCircle2,
  Cpu,
  Filter,
  Layers,
  Play,
  ScanText,
  Sparkles,
  Zap,
} from 'lucide-react';
import { api } from '../api';

interface ScaleAcceleratorsV3Props {
  projectId: string;
  onError?: (msg: string) => void;
}

const SAMPLE_METADATA_ROWS = JSON.stringify(
  [
    { url: 'https://cdn.example.org/warehouse/frame_01.jpg', caption: 'Forklift carrying pallets in bright loading dock', width: 1280, height: 720, pwatermark: 0.05 },
    { url: 'https://www.shutterstock.com/stock_photo_99.jpg', caption: 'Stock photo watermarked warehouse', width: 1024, height: 768, pwatermark: 0.92 },
    { url: 'https://cdn.example.org/warehouse/frame_01.jpg', caption: 'Duplicate URL entry', width: 1280, height: 720, pwatermark: 0.05 },
    { url: 'https://cdn.example.org/tiny/icon.png', caption: 'ok', width: 48, height: 48, pwatermark: 0.01 },
    { url: 'https://cdn.example.org/robotics/arm_02.webp', caption: 'Robotic gripper picking steel bracket on conveyor belt', width: 1920, height: 1080, pwatermark: 0.02 },
  ],
  null,
  2
);

export function ScaleAcceleratorsV3({ projectId, onError }: ScaleAcceleratorsV3Props) {
  const [accStatus, setAccStatus] = useState<any | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  // F010 Metadata-First Filter
  const [metaJson, setMetaJson] = useState(SAMPLE_METADATA_ROWS);
  const [metaRes, setMetaRes] = useState<any | null>(null);

  // F111 Dual-Pass Vision-Language Funnel
  const [vlDir, setVlDir] = useState('');
  const [vlPrompt, setVlPrompt] = useState('clear sharp forklift or warehouse pallet scene');
  const [vlDropRatio, setVlDropRatio] = useState(0.7);
  const [vlRes, setVlRes] = useState<any | null>(null);

  // F112 ANN Dedup (FAISS IVF-PQ / Chunked BLAS)
  const [annThresh, setAnnThresh] = useState(0.94);
  const [annRes, setAnnRes] = useState<any | null>(null);

  // F113 Local VLM Recaption + OCR/Watermark
  const [rcDir, setRcDir] = useState('');
  const [rcVlmUrl, setRcVlmUrl] = useState('');
  const [rcRes, setRcRes] = useState<any | null>(null);

  // F051 Shard Stream Probe + F013 Ray Data / Parallel Hash
  const [streamDir, setStreamDir] = useState('webdataset_shards_v1');
  const [streamRes, setStreamRes] = useState<any | null>(null);
  const [distDir, setDistDir] = useState('');
  const [distRes, setDistRes] = useState<any | null>(null);

  const loadStatus = useCallback(async () => {
    try {
      const s = await api.v3ScaleAccelerators();
      setAccStatus(s);
    } catch (e) {
      onError?.(`Failed to load accelerator status: ${String(e)}`);
    }
  }, [onError]);

  useEffect(() => {
    loadStatus();
  }, [loadStatus]);

  return (
    <div className="space-y-5">
      {notice && (
        <div className="flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-xs font-medium text-emerald-800">
          <CheckCircle2 className="h-4 w-4 shrink-0" />
          <span>{notice}</span>
        </div>
      )}

      {/* Accelerator Inventory Strip */}
      <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Cpu className="h-4 w-4 text-indigo-600" />
            <h3 className="text-sm font-semibold text-slate-900">
              Apache-2.0 Scale Accelerators ({accStatus?.installed_count ?? 0}/{accStatus?.total_accelerators ?? 10} Active)
            </h3>
          </div>
          <code className="rounded bg-slate-100 px-2 py-0.5 font-mono text-[11px] text-slate-700">
            pip install &apos;visionops-studio[scale]&apos;
          </code>
        </div>
        <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-5">
          {(accStatus?.items || []).map((item: any) => (
            <div
              key={item.package}
              className={`rounded-xl border p-2.5 text-xs ${
                item.installed ? 'border-emerald-200 bg-emerald-50/50' : 'border-slate-200 bg-slate-50/60'
              }`}
            >
              <div className="flex items-center justify-between">
                <span className="font-mono font-semibold text-slate-900">{item.package}</span>
                <span
                  className={`rounded-full px-1.5 py-0.5 font-mono text-[10px] font-semibold ${
                    item.installed ? 'bg-emerald-100 text-emerald-800' : 'bg-slate-200 text-slate-600'
                  }`}
                >
                  {item.installed ? item.version || 'ready' : 'fallback'}
                </span>
              </div>
              <p className="mt-1 text-[10px] leading-snug text-slate-500">{item.purpose}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Row 1: F010 Metadata-First Filter & F111 Dual-Pass VL Funnel */}
      <div className="grid gap-5 lg:grid-cols-2">
        <section className="space-y-3 rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
          <div className="flex items-center gap-2">
            <Filter className="h-4 w-4 text-indigo-600" />
            <h3 className="text-sm font-semibold text-slate-900">Metadata-First Pre-Download Filter</h3>
          </div>
          <p className="text-xs text-slate-500">
            Drops stock/watermarked domains, duplicate URLs, short captions, and low-res entries via Polars BEFORE fetching a single image byte.
          </p>
          <textarea
            rows={8}
            value={metaJson}
            onChange={(e) => setMetaJson(e.target.value)}
            className="w-full rounded-lg border border-slate-300 bg-slate-50 p-2 font-mono text-[11px]"
          />
          <button
            type="button"
            onClick={async () => {
              try {
                const records = JSON.parse(metaJson);
                const r = await api.v3ScaleMetadataFilter({ project_id: projectId, records });
                setMetaRes(r);
                setNotice(`Filtered ${r.total_rows} rows -> kept ${r.kept_rows} (${r.bandwidth_saved_pct}% bandwidth saved via ${r.engine}).`);
              } catch (e) {
                onError?.(String(e));
              }
            }}
            className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-indigo-600 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
          >
            <Play className="h-3.5 w-3.5" /> Run Metadata-First Filter
          </button>
          {metaRes && (
            <div className="rounded-xl bg-slate-950 p-3 font-mono text-[11px] text-emerald-200">
              <div>
                Engine: {metaRes.engine} · Kept: {metaRes.kept_rows}/{metaRes.total_rows} · Saved: {metaRes.bandwidth_saved_pct}% · {metaRes.rows_per_second} rows/s
              </div>
              <pre className="mt-1.5 max-h-28 overflow-auto text-[10px] text-slate-300">
                {JSON.stringify(metaRes.dropped_by_reason, null, 2)}
              </pre>
            </div>
          )}
        </section>

        <section className="space-y-3 rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
          <div className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-violet-600" />
            <h3 className="text-sm font-semibold text-slate-900">Dual-Pass Vision-Language Funnel</h3>
          </div>
          <p className="text-xs text-slate-500">
            Pass 1 cheaply drops the bottom {Math.round(vlDropRatio * 100)}% on CPU; Pass 2 runs SigLIP 2 (lowercase + max_length=64) / CLIP / multiscale scorer on survivors only.
          </p>
          <div className="grid grid-cols-3 gap-2">
            <input
              type="text"
              value={vlDir}
              onChange={(e) => setVlDir(e.target.value)}
              placeholder="output/ subfolder (blank = all)"
              className="col-span-2 rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
            />
            <input
              type="number"
              min={0}
              max={0.95}
              step={0.05}
              value={vlDropRatio}
              onChange={(e) => setVlDropRatio(Number(e.target.value))}
              className="rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
            />
          </div>
          <input
            type="text"
            value={vlPrompt}
            onChange={(e) => setVlPrompt(e.target.value)}
            placeholder="Target curation prompt"
            className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
          />
          <button
            type="button"
            onClick={async () => {
              try {
                const r = await api.v3ScaleVlFunnel({
                  project_id: projectId,
                  parent_dir: vlDir.trim(),
                  target_prompt: vlPrompt.trim(),
                  pass1_drop_ratio: vlDropRatio,
                });
                setVlRes(r);
                setNotice(`Dual-Pass VL Funnel: ${r.total_images} -> ${r.pass1_survivors} Pass-1 -> ${r.pass2_kept} kept (${r.gpu_compute_saved_pct}% GPU compute saved).`);
              } catch (e) {
                onError?.(String(e));
              }
            }}
            className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-violet-600 py-2 text-xs font-semibold text-white hover:bg-violet-700"
          >
            <Zap className="h-3.5 w-3.5" /> Run Dual-Pass Curation Funnel
          </button>
          {vlRes && (
            <div className="rounded-xl bg-slate-950 p-3 font-mono text-[11px] text-violet-200">
              <div>
                Pass 1: {vlRes.pass1_survivors}/{vlRes.total_images} ({vlRes.pass1_elapsed_ms} ms) · Pass 2 ({vlRes.pass2_backend}): {vlRes.pass2_kept} kept ({vlRes.pass2_elapsed_ms} ms)
              </div>
              <div className="mt-1 text-emerald-300">
                GPU Compute Saved: {vlRes.gpu_compute_saved_pct}% · SigLIP 2 Spec: lowercased={String(vlRes.siglip2_text_spec?.lowercased)}, max_length={vlRes.siglip2_text_spec?.max_length}
              </div>
            </div>
          )}
        </section>
      </div>

      {/* Row 2: F112 FAISS IVF-PQ Dedup, F113 Local VLM Recaption/OCR, F051 Stream Probe & F013 Ray Data */}
      <div className="grid gap-5 lg:grid-cols-3">
        <section className="space-y-3 rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
          <div className="flex items-center gap-2">
            <Layers className="h-4 w-4 text-indigo-600" />
            <h3 className="text-xs font-semibold tracking-wider text-slate-700 uppercase">FAISS IVF-PQ / BLAS Dedup</h3>
          </div>
          <div className="flex items-center gap-2">
            <label className="text-xs text-slate-600">Threshold:</label>
            <input
              type="number"
              min={0.5}
              max={1.0}
              step={0.01}
              value={annThresh}
              onChange={(e) => setAnnThresh(Number(e.target.value))}
              className="w-24 rounded-lg border border-slate-300 px-2 py-1 font-mono text-xs"
            />
          </div>
          <button
            type="button"
            onClick={async () => {
              try {
                const r = await api.v3ScaleAnnDedup({ project_id: projectId, similarity_threshold: annThresh });
                setAnnRes(r);
              } catch (e) {
                onError?.(String(e));
              }
            }}
            className="w-full rounded-lg bg-slate-900 py-1.5 text-xs font-semibold text-white hover:bg-slate-800"
          >
            Run ANN Deduplication
          </button>
          {annRes && (
            <div className="rounded-lg bg-slate-50 p-2.5 font-mono text-[11px] text-slate-700">
              Backend: <strong>{annRes.backend}</strong> · {annRes.total_vectors} vecs · {annRes.duplicate_clusters_count} clusters · {annRes.redundancy_pct}% redundant ({annRes.elapsed_ms} ms)
            </div>
          )}
        </section>

        <section className="space-y-3 rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
          <div className="flex items-center gap-2">
            <ScanText className="h-4 w-4 text-emerald-600" />
            <h3 className="text-xs font-semibold tracking-wider text-slate-700 uppercase">Local VLM Recaption &amp; OCR</h3>
          </div>
          <input
            type="text"
            value={rcDir}
            onChange={(e) => setRcDir(e.target.value)}
            placeholder="output/ subfolder (blank = all)"
            className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
          />
          <input
            type="text"
            value={rcVlmUrl}
            onChange={(e) => setRcVlmUrl(e.target.value)}
            placeholder="Optional local vLLM/SGLang URL (blank = offline)"
            className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
          />
          <button
            type="button"
            onClick={async () => {
              try {
                const r = await api.v3ScaleRecaptionOcr({
                  project_id: projectId,
                  parent_dir: rcDir.trim(),
                  vlm_endpoint_url: rcVlmUrl.trim() || undefined,
                });
                setRcRes(r);
              } catch (e) {
                onError?.(String(e));
              }
            }}
            className="w-full rounded-lg bg-emerald-600 py-1.5 text-xs font-semibold text-white hover:bg-emerald-700"
          >
            Generate Captions &amp; Scan Overlays
          </button>
          {rcRes && (
            <div className="rounded-lg bg-slate-50 p-2.5 font-mono text-[11px] text-slate-700">
              Processed: {rcRes.processed_count} · Watermarks: {rcRes.watermarks_flagged} · Overlays: {rcRes.text_overlays_flagged} · {rcRes.images_per_second} img/s
            </div>
          )}
        </section>

        <section className="space-y-3 rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
          <div className="flex items-center gap-2">
            <Zap className="h-4 w-4 text-amber-600" />
            <h3 className="text-xs font-semibold tracking-wider text-slate-700 uppercase">Shard Streamer &amp; Parallel Hash</h3>
          </div>
          <div className="flex gap-2">
            <input
              type="text"
              value={streamDir}
              onChange={(e) => setStreamDir(e.target.value)}
              placeholder="Shard folder in output/"
              className="flex-1 rounded-lg border border-slate-300 px-2 py-1 font-mono text-xs"
            />
            <button
              type="button"
              onClick={async () => {
                try {
                  const r = await api.v3ScaleStreamProbe({ project_id: projectId, shards_relative_dir: streamDir.trim() });
                  setStreamRes(r);
                } catch (e) {
                  onError?.(String(e));
                }
              }}
              className="rounded-lg bg-amber-600 px-2.5 py-1 text-xs font-semibold text-white hover:bg-amber-700"
            >
              Probe
            </button>
          </div>
          {streamRes && (
            <div className="rounded-lg bg-amber-50 p-2 font-mono text-[10px] text-amber-900">
              {streamRes.samples_streamed} samples · {streamRes.samples_per_second} samp/s · {streamRes.mb_per_second} MB/s · checkpoint saved
            </div>
          )}
          <div className="flex gap-2">
            <input
              type="text"
              value={distDir}
              onChange={(e) => setDistDir(e.target.value)}
              placeholder="Folder for parallel hash"
              className="flex-1 rounded-lg border border-slate-300 px-2 py-1 font-mono text-xs"
            />
            <button
              type="button"
              onClick={async () => {
                try {
                  const r = await api.v3ScaleDistributedHash({ project_id: projectId, parent_dir: distDir.trim() });
                  setDistRes(r);
                } catch (e) {
                  onError?.(String(e));
                }
              }}
              className="rounded-lg bg-slate-900 px-2.5 py-1 text-xs font-semibold text-white hover:bg-slate-800"
            >
              Hash
            </button>
          </div>
          {distRes && (
            <div className="rounded-lg bg-slate-50 p-2 font-mono text-[10px] text-slate-700">
              {distRes.backend} · {distRes.files_processed} files · {distRes.unique_digests} unique · {distRes.throughput_mb_per_sec} MB/s
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
