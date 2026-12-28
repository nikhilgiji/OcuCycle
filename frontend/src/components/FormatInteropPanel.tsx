/**
 * Stage 2 Wave 2B — Full Format Interop (VOC, CVAT, Cityscapes, TFRecords, OBB, Keypoints, Semantic Masks, HF Parquet),
 * Unified Multimodal Lance / Arrow Columnar Export & Read-Only DuckDB httpfs Cloud Query Panel.
 */

import { useEffect, useState } from 'react';
import { Cloud, Database, Download, FileCode2, Play, Upload } from 'lucide-react';
import { api } from '../api';

interface FormatInteropPanelProps {
  projectId: string;
  onError?: (msg: string) => void;
}

const FORMAT_OPTIONS = [
  { id: 'pascal_voc', label: 'Pascal VOC XML', hint: 'Standard XML bounding boxes (Annotations/*.xml)' },
  { id: 'cvat', label: 'CVAT XML 1.1', hint: 'Boxes, rotated OBB, polygons, 2D keypoints & tags' },
  { id: 'cityscapes', label: 'Cityscapes JSON + PNG', hint: '*_gtFine_polygons.json + uint8 *_gtFine_labelIds.png' },
  { id: 'tfrecord', label: 'TensorFlow TFRecord', hint: 'Pure-Python CRC32C tf.train.Example (zero TF dep)' },
  { id: 'obb', label: 'OBB Rotated Boxes (DOTA/YOLO-OBB)', hint: '4-corner normalized oriented boxes + angle fidelity' },
  { id: 'keypoints', label: '2D Keypoints / Pose (COCO)', hint: 'Pose skeletons + [x, y, visibility] triples' },
  { id: 'semantic_masks', label: 'Semantic Segmentation PNG Masks', hint: 'Indexed class-ID PNG masks + class_palette.json' },
  { id: 'hf_parquet', label: 'Hugging Face Datasets Parquet', hint: 'Arrow Parquet + dataset_info.json + YAML dataset card' },
] as const;

export function FormatInteropPanel({ projectId, onError }: FormatInteropPanelProps) {
  const [caps, setCaps] = useState<any | null>(null);

  // Format export/import state
  const [selectedFmt, setSelectedFmt] = useState<(typeof FORMAT_OPTIONS)[number]['id']>('pascal_voc');
  const [exportDir, setExportDir] = useState('interop_export_voc');
  const [importPath, setImportPath] = useState('interop_export_voc');
  const [stageToVcs, setStageToVcs] = useState(false);
  const [interopResult, setInteropResult] = useState<any | null>(null);
  const [busyFmt, setBusyFmt] = useState(false);

  // Lance columnar export state
  const [lanceDir, setLanceDir] = useState('lance_multimodal_v1');
  const [lanceIncludeBytes, setLanceIncludeBytes] = useState(false);
  const [lanceResult, setLanceResult] = useState<any | null>(null);
  const [busyLance, setBusyLance] = useState(false);

  // DuckDB httpfs query state
  const [httpfsUri, setHttpfsUri] = useState('lance_multimodal_v1/dataset.parquet');
  const [httpfsWhere, setHttpfsWhere] = useState('');
  const [httpfsEndpoint, setHttpfsEndpoint] = useState('');
  const [httpfsRegion, setHttpfsRegion] = useState('');
  const [httpfsResult, setHttpfsResult] = useState<any | null>(null);
  const [busyQuery, setBusyQuery] = useState(false);

  useEffect(() => {
    api.v3InteropFormats().then(setCaps).catch(() => {});
  }, []);

  return (
    <div className="space-y-5">
      {/* Capabilities Strip */}
      {caps && (
        <div className="flex flex-wrap items-center gap-2 rounded-2xl border border-slate-200 bg-white px-4 py-3 text-[11px] shadow-2xs">
          <span className="font-semibold text-slate-800">Active Columnar &amp; Interop Runtimes:</span>
          <span className="rounded-full bg-emerald-50 px-2.5 py-0.5 font-mono font-semibold text-emerald-700">
            8 Round-Trip Formats Ready
          </span>
          <span
            className={`rounded-full px-2.5 py-0.5 font-mono font-semibold ${
              caps.lance_installed ? 'bg-emerald-50 text-emerald-700' : 'bg-indigo-50 text-indigo-700'
            }`}
          >
            Lance: {caps.lance_installed ? 'Native .lance' : 'Arrow Parquet + IPC Bundle'}
          </span>
          <span className="rounded-full bg-cyan-50 px-2.5 py-0.5 font-mono font-semibold text-cyan-700">
            DuckDB httpfs: {caps.duckdb_installed ? 'Ready (Read-Only)' : 'Unavailable'}
          </span>
          <span
            className={`rounded-full px-2.5 py-0.5 font-mono font-semibold ${
              caps.huggingface_hub_installed ? 'bg-emerald-50 text-emerald-700' : 'bg-slate-100 text-slate-600'
            }`}
          >
            HF Hub: {caps.huggingface_hub_installed ? 'Push/Pull Ready' : 'Local Parquet Ready'}
          </span>
        </div>
      )}

      {/* 1. Round-Trip Multi-Format Importer & Exporter */}
      <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="flex items-center gap-1.5 text-sm font-semibold text-slate-900">
              <FileCode2 className="h-4 w-4 text-indigo-600" />
              Canonical Multi-Format Dataset Interop (Strict Round-Trip Verified)
            </h3>
            <p className="mt-0.5 text-xs text-slate-500">
              Export VisionVCS HEAD commits or import existing label archives across Pascal VOC, CVAT XML, Cityscapes, TFRecords, OBB, 2D Keypoints, Semantic PNG Masks &amp; Hugging Face Arrow Parquet.
            </p>
          </div>
        </div>

        <div className="mt-4 grid gap-4 md:grid-cols-3">
          <div>
            <label className="mb-1 block text-xs font-medium text-slate-700">Dataset Format</label>
            <select
              value={selectedFmt}
              onChange={(e) => {
                const v = e.target.value as typeof selectedFmt;
                setSelectedFmt(v);
                setExportDir(`interop_export_${v}`);
                setImportPath(`interop_export_${v}`);
              }}
              className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-800"
            >
              {FORMAT_OPTIONS.map((f) => (
                <option key={f.id} value={f.id}>
                  {f.label}
                </option>
              ))}
            </select>
            <p className="mt-1 text-[11px] text-slate-400">
              {FORMAT_OPTIONS.find((f) => f.id === selectedFmt)?.hint}
            </p>
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium text-slate-700">Export Output Folder (output/)</label>
            <div className="flex gap-2">
              <input
                type="text"
                value={exportDir}
                onChange={(e) => setExportDir(e.target.value)}
                className="flex-1 rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
              />
              <button
                type="button"
                disabled={busyFmt}
                onClick={async () => {
                  setBusyFmt(true);
                  try {
                    const res = await api.v3InteropExport({
                      project_id: projectId,
                      format: selectedFmt,
                      output_relative_dir: exportDir.trim() || `interop_export_${selectedFmt}`,
                      source: 'vcs_head',
                    });
                    setInteropResult({ kind: 'export', data: res });
                  } catch (e) {
                    onError?.(String(e));
                  } finally {
                    setBusyFmt(false);
                  }
                }}
                className="inline-flex items-center gap-1 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
              >
                <Download className="h-3.5 w-3.5" /> Export HEAD
              </button>
            </div>
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium text-slate-700">Import Source Path (output/)</label>
            <div className="flex gap-2">
              <input
                type="text"
                value={importPath}
                onChange={(e) => setImportPath(e.target.value)}
                className="flex-1 rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
              />
              <button
                type="button"
                disabled={busyFmt}
                onClick={async () => {
                  setBusyFmt(true);
                  try {
                    const res = await api.v3InteropImport({
                      project_id: projectId,
                      format: selectedFmt,
                      input_root_alias: 'output',
                      input_relative_path: importPath.trim(),
                      stage_to_vcs: stageToVcs,
                    });
                    setInteropResult({ kind: 'import', data: res });
                  } catch (e) {
                    onError?.(String(e));
                  } finally {
                    setBusyFmt(false);
                  }
                }}
                className="inline-flex items-center gap-1 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-50"
              >
                <Upload className="h-3.5 w-3.5" /> Import
              </button>
            </div>
            <label className="mt-1.5 inline-flex items-center gap-1.5 text-[11px] text-slate-600">
              <input
                type="checkbox"
                checked={stageToVcs}
                onChange={(e) => setStageToVcs(e.target.checked)}
                className="accent-indigo-600"
              />
              Auto-stage imported samples into VisionVCS working tree
            </label>
          </div>
        </div>

        {interopResult && (
          <pre className="mt-3 max-h-48 overflow-auto rounded-xl bg-slate-950 p-3 font-mono text-[11px] text-emerald-300">
            {JSON.stringify(interopResult.data, null, 2)}
          </pre>
        )}
      </section>

      {/* 2. Unified Multimodal Lance / Arrow Columnar Export + DuckDB httpfs Cloud SQL */}
      <div className="grid gap-5 lg:grid-cols-2">
        <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
          <h3 className="flex items-center gap-1.5 text-sm font-semibold text-slate-900">
            <Database className="h-4 w-4 text-emerald-600" />
            Unified Multimodal Lance / Arrow Export
          </h3>
          <p className="mt-1 text-xs text-slate-500">
            Pack Catalog metadata, float32 embedding vectors, Brain quality scores, GT annotations, and optional image bytes into a single columnar `.lance` / Arrow Parquet + IPC bundle.
          </p>
          <div className="mt-3 space-y-2.5">
            <div className="flex gap-2">
              <input
                type="text"
                value={lanceDir}
                onChange={(e) => setLanceDir(e.target.value)}
                placeholder="lance_multimodal_v1"
                className="flex-1 rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
              />
              <button
                type="button"
                disabled={busyLance}
                onClick={async () => {
                  setBusyLance(true);
                  try {
                    const res = await api.v3InteropLanceExport({
                      project_id: projectId,
                      output_relative_dir: lanceDir.trim() || 'lance_multimodal_v1',
                      include_image_bytes: lanceIncludeBytes,
                    });
                    setLanceResult(res);
                    setHttpfsUri(`${(lanceDir.trim() || 'lance_multimodal_v1')}/dataset.parquet`);
                  } catch (e) {
                    onError?.(String(e));
                  } finally {
                    setBusyLance(false);
                  }
                }}
                className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-emerald-700 disabled:opacity-50"
              >
                <Download className="h-3.5 w-3.5" /> {busyLance ? 'Exporting...' : 'Export Bundle'}
              </button>
            </div>
            <label className="inline-flex items-center gap-1.5 text-xs text-slate-600">
              <input
                type="checkbox"
                checked={lanceIncludeBytes}
                onChange={(e) => setLanceIncludeBytes(e.target.checked)}
                className="accent-emerald-600"
              />
              Embed raw image binary column (`image_bytes`) for single-file portability
            </label>
          </div>
          {lanceResult && (
            <div className="mt-3 rounded-xl border border-emerald-200 bg-emerald-50/70 p-3 font-mono text-[11px] text-emerald-950">
              <div>
                <strong>{lanceResult.format_used}</strong> · {lanceResult.row_count} rows · {lanceResult.embedding_dim}-d vectors ({lanceResult.embeddings_populated} embedded) · {lanceResult.elapsed_ms} ms
              </div>
              <div className="mt-1 truncate text-emerald-800">{lanceResult.parquet_path}</div>
            </div>
          )}
        </section>

        <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
          <h3 className="flex items-center gap-1.5 text-sm font-semibold text-slate-900">
            <Cloud className="h-4 w-4 text-cyan-600" />
            DuckDB <code className="font-mono">httpfs</code> Remote / Parquet SQL Query
          </h3>
          <p className="mt-1 text-xs text-slate-500">
            Query project Parquet/CSV/JSONL bundles or remote <code className="font-mono">s3://</code>, <code className="font-mono">r2://</code>, <code className="font-mono">https://</code> manifests directly with zero-copy read-only DuckDB SQL.
          </p>
          <div className="mt-3 space-y-2">
            <input
              type="text"
              value={httpfsUri}
              onChange={(e) => setHttpfsUri(e.target.value)}
              placeholder="lance_multimodal_v1/dataset.parquet or s3://bucket/dataset.parquet"
              className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
            />
            <div className="flex gap-2">
              <input
                type="text"
                value={httpfsWhere}
                onChange={(e) => setHttpfsWhere(e.target.value)}
                placeholder="Optional WHERE filter (e.g. size_bytes > 1000)"
                className="flex-1 rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
              />
              <button
                type="button"
                disabled={busyQuery || !httpfsUri.trim()}
                onClick={async () => {
                  setBusyQuery(true);
                  try {
                    const res = await api.v3InteropHttpfsQuery({
                      project_id: projectId,
                      uri: httpfsUri.trim(),
                      where_clause: httpfsWhere.trim(),
                      s3_endpoint: httpfsEndpoint.trim(),
                      s3_region: httpfsRegion.trim(),
                      limit: 25,
                    });
                    setHttpfsResult(res);
                  } catch (e) {
                    onError?.(String(e));
                  } finally {
                    setBusyQuery(false);
                  }
                }}
                className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-cyan-700 disabled:opacity-50"
              >
                <Play className="h-3.5 w-3.5" /> Query
              </button>
            </div>
            {httpfsUri.includes('://') && (
              <div className="grid grid-cols-2 gap-2">
                <input
                  type="text"
                  value={httpfsEndpoint}
                  onChange={(e) => setHttpfsEndpoint(e.target.value)}
                  placeholder="Optional S3/R2 endpoint"
                  className="rounded-lg border border-slate-300 px-2 py-1 font-mono text-[11px]"
                />
                <input
                  type="text"
                  value={httpfsRegion}
                  onChange={(e) => setHttpfsRegion(e.target.value)}
                  placeholder="Optional S3 region (us-east-1)"
                  className="rounded-lg border border-slate-300 px-2 py-1 font-mono text-[11px]"
                />
              </div>
            )}
          </div>
          {httpfsResult && (
            <div className="mt-3 space-y-1.5">
              <div className="font-mono text-[11px] text-slate-600">
                Matched <strong>{httpfsResult.total_matching}</strong> rows ({httpfsResult.reader}) in{' '}
                <strong>{httpfsResult.elapsed_ms} ms</strong>
              </div>
              <div className="max-h-44 overflow-auto rounded-xl border border-slate-200">
                <table className="w-full text-left font-mono text-[10px]">
                  <thead className="sticky top-0 bg-slate-100 text-slate-700">
                    <tr>
                      {httpfsResult.columns.slice(0, 6).map((c: string) => (
                        <th key={c} className="px-2 py-1">
                          {c}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {httpfsResult.rows.slice(0, 10).map((row: Record<string, any>, i: number) => (
                      <tr key={i}>
                        {httpfsResult.columns.slice(0, 6).map((c: string) => (
                          <td key={c} className="max-w-[160px] truncate px-2 py-1 text-slate-700">
                            {String(row[c] ?? '')}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
