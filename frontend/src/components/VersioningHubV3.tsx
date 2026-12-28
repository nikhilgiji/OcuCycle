import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Camera,
  CheckCircle2,
  Database,
  Download,
  GitBranch,
  GitCommit,
  Layers,
  Play,
  Plus,
  RotateCcw,
} from 'lucide-react';
import { api } from '../api';
import { FormatInteropPanel } from './FormatInteropPanel';
import { InfoTooltip } from './InfoTooltip';
import { VisionVcsAndEpisodesV3 } from './VisionVcsAndEpisodesV3';

interface VersioningHubV3Props {
  projectId: string;
  projectName: string;
  onError?: (msg: string) => void;
}

export function VersioningHubV3({ projectId, projectName, onError }: VersioningHubV3Props) {
  const [subTab, setSubTab] = useState<'datasets' | 'pipelines' | 'vcs' | 'episodes' | 'interop'>('datasets');

  // Datasets State
  const [datasets, setDatasets] = useState<any[]>([]);
  const [selectedDsId, setSelectedDsId] = useState<string>('');
  const [dsDetail, setDsDetail] = useState<{ dataset: any; split_versions: any[]; snapshots: any[] } | null>(null);
  const [newDsName, setNewDsName] = useState('');
  const [newDsDesc, setNewDsDesc] = useState('');
  const [partDir, setPartDir] = useState('');
  const [partTag, setPartTag] = useState('release-v1');
  const [splitName, setSplitName] = useState<'train' | 'val' | 'test'>('train');
  const [splitDir, setSplitDir] = useState('');
  const [splitNotes, setSplitNotes] = useState('');
  const [diffFromId, setDiffFromId] = useState('');
  const [diffToId, setDiffToId] = useState('');
  const [splitDiff, setSplitDiff] = useState<any | null>(null);
  const [dsNotice, setDsNotice] = useState<string | null>(null);

  // Pipelines State
  const [pipelines, setPipelines] = useState<any[]>([]);
  const [selectedPipeId, setSelectedPipeId] = useState<string>('');
  const [pipeVersions, setPipeVersions] = useState<any[]>([]);
  const [pipeRuns, setPipeRuns] = useState<any[]>([]);
  const [pipeName, setPipeName] = useState('Standard Ingest DAG');
  const [pipeNotes, setPipeNotes] = useState('v1 baseline');
  const [pipeStagesJson, setPipeStagesJson] = useState(
    JSON.stringify(
      [
        { operation: 'video.extract', params: { mode: 'every_nth', every_nth: 15 } },
        { operation: 'image.transform', params: { resize_mode: 'letterbox', width: 640, height: 640 } },
        { operation: 'dataset.qc', params: { blur_threshold: 15.0 } },
      ],
      null,
      2
    )
  );
  const [pipeDiffFrom, setPipeDiffFrom] = useState('');
  const [pipeDiffTo, setPipeDiffTo] = useState('');
  const [pipeDiff, setPipeDiff] = useState<any | null>(null);
  const [pipeNotice, setPipeNotice] = useState<string | null>(null);

  const onErrorRef = useRef(onError);
  onErrorRef.current = onError;

  const loadDatasets = useCallback(async () => {
    try {
      const res = await api.v3Datasets(projectId);
      setDatasets(res.items);
      if (res.items.length > 0 && !selectedDsId) {
        setSelectedDsId(res.items[0].id);
      }
    } catch (e) {
      onErrorRef.current?.(`Failed to load datasets: ${String(e)}`);
    }
  }, [projectId, selectedDsId]);

  const loadDatasetDetail = useCallback(async (id: string) => {
    if (!id) {
      setDsDetail(null);
      return;
    }
    try {
      const d = await api.v3DatasetDetail(id);
      setDsDetail(d);
    } catch (e) {
      onErrorRef.current?.(`Failed to load dataset detail: ${String(e)}`);
    }
  }, []);

  const loadPipelines = useCallback(async () => {
    try {
      const res = await api.v3Pipelines(projectId);
      setPipelines(res.items);
      if (res.items.length > 0 && !selectedPipeId) {
        setSelectedPipeId(res.items[0].id);
      }
    } catch (e) {
      onErrorRef.current?.(`Failed to load pipelines: ${String(e)}`);
    }
  }, [projectId, selectedPipeId]);

  const loadPipelineDetail = useCallback(async (id: string) => {
    if (!id) {
      setPipeVersions([]);
      setPipeRuns([]);
      return;
    }
    try {
      const [v, r] = await Promise.all([api.v3PipelineVersions(id), api.v3PipelineRuns(id)]);
      setPipeVersions(v.items);
      setPipeRuns(r.items);
    } catch (e) {
      onErrorRef.current?.(`Failed to load pipeline history: ${String(e)}`);
    }
  }, []);

  useEffect(() => {
    setSelectedDsId('');
    setSelectedPipeId('');
    loadDatasets();
    loadPipelines();
  }, [projectId]);

  useEffect(() => {
    if (selectedDsId) loadDatasetDetail(selectedDsId);
  }, [selectedDsId, loadDatasetDetail]);

  useEffect(() => {
    if (selectedPipeId) loadPipelineDetail(selectedPipeId);
  }, [selectedPipeId, loadPipelineDetail]);

  return (
    <div className="space-y-5">
      {/* Sub-navigation */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-200 bg-white p-3.5 shadow-2xs">
        <div className="inline-flex rounded-xl border border-slate-200 bg-slate-50 p-1 text-xs">
          <button
            type="button"
            onClick={() => setSubTab('datasets')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 font-semibold transition ${
              subTab === 'datasets' ? 'bg-indigo-600 text-white shadow-2xs' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <Database className="h-3.5 w-3.5" /> Dataset Split Versioning
          </button>
          <button
            type="button"
            onClick={() => setSubTab('pipelines')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 font-semibold transition ${
              subTab === 'pipelines' ? 'bg-indigo-600 text-white shadow-2xs' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <GitBranch className="h-3.5 w-3.5" /> Pipeline DAG Versioning &amp; Rollback
          </button>
          <button
            type="button"
            onClick={() => setSubTab('vcs')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 font-semibold transition ${
              subTab === 'vcs' ? 'bg-indigo-600 text-white shadow-2xs' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <GitCommit className="h-3.5 w-3.5" /> Git Dataset VCS
          </button>
          <button
            type="button"
            onClick={() => setSubTab('episodes')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 font-semibold transition ${
              subTab === 'episodes' ? 'bg-indigo-600 text-white shadow-2xs' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <Camera className="h-3.5 w-3.5" /> Multi-Cam Episodes
          </button>
          <button
            type="button"
            onClick={() => setSubTab('interop')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 font-semibold transition ${
              subTab === 'interop' ? 'bg-indigo-600 text-white shadow-2xs' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <Download className="h-3.5 w-3.5" /> Formats, Lance &amp; Cloud SQL
          </button>
        </div>
        <div className="flex items-center gap-2 text-xs text-slate-500">
          <span className="font-mono">{projectName} · SHA-256 Lineage</span>
          <InfoTooltip
            title={
              subTab === 'datasets'
                ? 'Split Versioning & Composite Snapshots'
                : subTab === 'pipelines'
                  ? 'Pipeline DAG Versioning & Rollback'
                  : 'Git-Style VisionVCS & Multi-Cam Episodes'
            }
            body={
              subTab === 'datasets'
                ? 'Version train, val, and test splits independently, compute SQL diffs, and freeze immutable SHA-256 Composite Snapshots.'
                : subTab === 'pipelines'
                  ? 'Commit immutable preprocessing pipeline revisions, inspect parameter diffs, and roll back in 1 click.'
                  : 'Stage/commit with CAS, branch and 3-way merge annotations with semantic IoU diffs, or align multi-camera episodes.'
            }
            docSection={subTab === 'datasets' ? 'dataset-versioning' : subTab === 'pipelines' ? 'pipeline-versioning' : 'git-vision-vcs'}
            align="right"
          />
        </div>
      </div>

      {/* ================================================================
          SUB-TAB 1: INDEPENDENT DATASET SPLIT VERSIONING & SNAPSHOTS
         ================================================================ */}
      {subTab === 'datasets' && (
        <div className="grid gap-5 lg:grid-cols-12">
          {/* Left: Dataset Registry + Create */}
          <div className="space-y-4 lg:col-span-4">
            <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
              <h3 className="mb-3 text-sm font-semibold text-slate-900">Create Versioned Dataset</h3>
              <div className="space-y-2.5">
                <input
                  type="text"
                  value={newDsName}
                  onChange={(e) => setNewDsName(e.target.value)}
                  placeholder="Dataset name (e.g. Defect Inspection)"
                  className="w-full rounded-lg border border-slate-300 px-3 py-1.5 text-xs"
                />
                <input
                  type="text"
                  value={newDsDesc}
                  onChange={(e) => setNewDsDesc(e.target.value)}
                  placeholder="Optional description"
                  className="w-full rounded-lg border border-slate-300 px-3 py-1.5 text-xs"
                />
                <button
                  type="button"
                  disabled={!newDsName.trim()}
                  onClick={async () => {
                    try {
                      const res = await api.v3CreateDataset({ project_id: projectId, name: newDsName.trim(), description: newDsDesc.trim() });
                      setNewDsName('');
                      setNewDsDesc('');
                      await loadDatasets();
                      setSelectedDsId(res.dataset.id);
                      setDsNotice(`Created dataset "${res.dataset.name}".`);
                    } catch (e) {
                      onError?.(String(e));
                    }
                  }}
                  className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                >
                  <Plus className="h-3.5 w-3.5" /> Create Dataset
                </button>
              </div>
            </section>

            <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-2xs">
              <h3 className="mb-2.5 text-xs font-semibold tracking-wider text-slate-500 uppercase">Datasets ({datasets.length})</h3>
              <div className="space-y-1.5">
                {datasets.length === 0 ? (
                  <p className="py-4 text-center text-xs text-slate-400">No datasets created yet.</p>
                ) : (
                  datasets.map((ds) => (
                    <button
                      key={ds.id}
                      type="button"
                      onClick={() => setSelectedDsId(ds.id)}
                      className={`w-full rounded-xl border p-3 text-left transition ${
                        selectedDsId === ds.id ? 'border-indigo-500 bg-indigo-50/70' : 'border-slate-200 hover:bg-slate-50'
                      }`}
                    >
                      <div className="text-xs font-semibold text-slate-900">{ds.name}</div>
                      <div className="mt-1 flex flex-wrap gap-1.5 font-mono text-[10px]">
                        {(['train', 'val', 'test'] as const).map((s) => (
                          <span key={s} className="rounded bg-white px-1.5 py-0.5 text-slate-600 ring-1 ring-slate-200">
                            {ds.latest_splits?.[s] ? `${ds.latest_splits[s].ref} (${ds.latest_splits[s].item_count})` : `${s}: —`}
                          </span>
                        ))}
                      </div>
                    </button>
                  ))
                )}
              </div>
            </section>
          </div>

          {/* Right: Independent Split Evolution, Diff & Snapshots */}
          <div className="space-y-4 lg:col-span-8">
            {dsNotice && (
              <div className="rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-xs font-medium text-emerald-800">
                {dsNotice}
              </div>
            )}

            {!dsDetail ? (
              <div className="rounded-2xl border border-dashed border-slate-300 bg-white p-12 text-center text-sm text-slate-400">
                Select or create a dataset on the left to manage independent <code className="font-mono">train@vN</code> / <code className="font-mono">val@vM</code> / <code className="font-mono">test@vK</code> split versions.
              </div>
            ) : (
              <>
                {/* 1-Click Auto-Partition OR Independent Single-Split Version */}
                <div className="grid gap-4 md:grid-cols-2">
                  <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                    <h3 className="text-xs font-semibold tracking-wider text-indigo-600 uppercase">Auto-Partition Catalog (70 / 20 / 10)</h3>
                    <p className="mt-1 text-[11px] text-slate-500">Streams indexed catalog images into independent train, val, and test versions + snapshot.</p>
                    <div className="mt-3 space-y-2">
                      <input
                        type="text"
                        value={partDir}
                        onChange={(e) => setPartDir(e.target.value)}
                        placeholder="Catalog subfolder (blank = all output/)"
                        className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                      />
                      <input
                        type="text"
                        value={partTag}
                        onChange={(e) => setPartTag(e.target.value)}
                        placeholder="Snapshot tag (e.g. release-v1)"
                        className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                      />
                      <button
                        type="button"
                        onClick={async () => {
                          try {
                            const res = await api.v3PartitionDataset(dsDetail.dataset.id, {
                              root_alias: 'output',
                              parent_dir: partDir.trim(),
                              snapshot_tag: partTag.trim() || undefined,
                            });
                            setDsNotice(
                              `Partitioned catalog -> train (${res.splits.train.item_count}), val (${res.splits.val.item_count}), test (${res.splits.test.item_count}).`
                            );
                            await loadDatasetDetail(dsDetail.dataset.id);
                            await loadDatasets();
                          } catch (e) {
                            onError?.(String(e));
                          }
                        }}
                        className="w-full rounded-lg bg-indigo-600 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
                      >
                        Partition &amp; Snapshot
                      </button>
                    </div>
                  </section>

                  <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                    <h3 className="text-xs font-semibold tracking-wider text-violet-600 uppercase">Evolve Single Split Independently</h3>
                    <p className="mt-1 text-[11px] text-slate-500">Bump e.g. <code className="font-mono">train@v2</code> while keeping <code className="font-mono">val@v1</code> &amp; <code className="font-mono">test@v1</code> frozen.</p>
                    <div className="mt-3 space-y-2">
                      <div className="flex gap-2">
                        <select
                          value={splitName}
                          onChange={(e) => setSplitName(e.target.value as 'train' | 'val' | 'test')}
                          className="rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs font-semibold"
                        >
                          <option value="train">train</option>
                          <option value="val">val</option>
                          <option value="test">test</option>
                        </select>
                        <input
                          type="text"
                          value={splitDir}
                          onChange={(e) => setSplitDir(e.target.value)}
                          placeholder="Folder in output/"
                          className="flex-1 rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                        />
                      </div>
                      <input
                        type="text"
                        value={splitNotes}
                        onChange={(e) => setSplitNotes(e.target.value)}
                        placeholder="Change notes (e.g. added 500 hard frames)"
                        className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
                      />
                      <button
                        type="button"
                        onClick={async () => {
                          try {
                            const res = await api.v3CreateSplitVersion(dsDetail.dataset.id, {
                              split_name: splitName,
                              parent_dir: splitDir.trim(),
                              notes: splitNotes.trim(),
                            });
                            setDsNotice(`Minted ${res.split_version.ref} (${res.split_version.item_count} items, hash ${res.split_version.content_hash.slice(0, 10)}).`);
                            await loadDatasetDetail(dsDetail.dataset.id);
                            await loadDatasets();
                          } catch (e) {
                            onError?.(String(e));
                          }
                        }}
                        className="w-full rounded-lg bg-violet-600 py-2 text-xs font-semibold text-white hover:bg-violet-700"
                      >
                        Mint New {splitName}@vN Version
                      </button>
                    </div>
                  </section>
                </div>

                {/* SQL Split Diff Explorer */}
                <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                  <h3 className="mb-3 text-sm font-semibold text-slate-900">SQL-Native Split Version Diff</h3>
                  <div className="flex flex-wrap items-center gap-2">
                    <select
                      value={diffFromId}
                      onChange={(e) => setDiffFromId(e.target.value)}
                      className="rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                    >
                      <option value="">From version...</option>
                      {dsDetail.split_versions.map((sv) => (
                        <option key={sv.id} value={sv.id}>
                          {sv.ref} ({sv.item_count} items)
                        </option>
                      ))}
                    </select>
                    <span className="text-xs text-slate-400">→</span>
                    <select
                      value={diffToId}
                      onChange={(e) => setDiffToId(e.target.value)}
                      className="rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                    >
                      <option value="">To version...</option>
                      {dsDetail.split_versions.map((sv) => (
                        <option key={sv.id} value={sv.id}>
                          {sv.ref} ({sv.item_count} items)
                        </option>
                      ))}
                    </select>
                    <button
                      type="button"
                      disabled={!diffFromId || !diffToId}
                      onClick={async () => {
                        try {
                          setSplitDiff(await api.v3DiffSplits(diffFromId, diffToId));
                        } catch (e) {
                          onError?.(String(e));
                        }
                      }}
                      className="rounded-lg bg-slate-900 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-40"
                    >
                      Compute Diff
                    </button>
                  </div>
                  {splitDiff && (
                    <div className="mt-3 grid gap-2 sm:grid-cols-4">
                      <div className="rounded-lg bg-emerald-50 p-2.5 text-xs"><strong className="text-emerald-700">+{splitDiff.summary.added_count}</strong> Added</div>
                      <div className="rounded-lg bg-rose-50 p-2.5 text-xs"><strong className="text-rose-700">-{splitDiff.summary.removed_count}</strong> Removed</div>
                      <div className="rounded-lg bg-amber-50 p-2.5 text-xs"><strong className="text-amber-700">~{splitDiff.summary.modified_count}</strong> Modified</div>
                      <div className="rounded-lg bg-slate-50 p-2.5 text-xs"><strong className="text-slate-700">{splitDiff.summary.unchanged_count}</strong> Unchanged</div>
                    </div>
                  )}
                </section>

                {/* Immutable Snapshots List */}
                <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                  <div className="mb-3 flex items-center justify-between">
                    <h3 className="text-sm font-semibold text-slate-900">Reproducible Composite Snapshots ({dsDetail.snapshots.length})</h3>
                    <button
                      type="button"
                      onClick={async () => {
                        const tag = `snap-v${dsDetail.snapshots.length + 1}`;
                        try {
                          await api.v3CreateSnapshot(dsDetail.dataset.id, { tag });
                          setDsNotice(`Created composite snapshot "${tag}" from latest split pointers.`);
                          await loadDatasetDetail(dsDetail.dataset.id);
                        } catch (e) {
                          onError?.(String(e));
                        }
                      }}
                      className="rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-1 text-xs font-semibold text-indigo-700 hover:bg-indigo-100"
                    >
                      + Pin Latest Splits as Snapshot
                    </button>
                  </div>
                  <div className="space-y-2">
                    {dsDetail.snapshots.map((snap) => (
                      <div key={snap.id} className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 p-3">
                        <div>
                          <div className="flex items-center gap-2">
                            <span className="font-mono text-xs font-bold text-slate-900">{snap.tag}</span>
                            <span className="font-mono text-[10px] text-slate-400">sha256:{snap.snapshot_hash.slice(0, 12)}</span>
                          </div>
                          <div className="mt-1 flex flex-wrap gap-1.5 font-mono text-[11px] text-slate-600">
                            {(['train', 'val', 'test'] as const).map((s) =>
                              snap.splits?.[s] ? (
                                <span key={s} className="rounded bg-slate-100 px-1.5 py-0.5">
                                  {snap.splits[s].ref} ({snap.splits[s].item_count})
                                </span>
                              ) : null
                            )}
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={async () => {
                            try {
                              const exp = await api.v3ExportSnapshot(snap.id, `snapshots/${snap.tag}`);
                              setDsNotice(`Exported ${exp.total_items} items to ${exp.manifest_file}`);
                            } catch (e) {
                              onError?.(String(e));
                            }
                          }}
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                        >
                          <Download className="h-3.5 w-3.5 text-indigo-600" /> Export JSONL
                        </button>
                      </div>
                    ))}
                  </div>
                </section>
              </>
            )}
          </div>
        </div>
      )}

      {/* ================================================================
          SUB-TAB 2: PIPELINE DAG VERSIONING, DIFFING & 1-CLICK ROLLBACK
         ================================================================ */}
      {subTab === 'pipelines' && (
        <div className="grid gap-5 lg:grid-cols-12">
          <div className="space-y-4 lg:col-span-5">
            <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
              <h3 className="mb-3 text-sm font-semibold text-slate-900">Commit Immutable Pipeline Version</h3>
              <div className="space-y-2.5">
                <input
                  type="text"
                  value={pipeName}
                  onChange={(e) => setPipeName(e.target.value)}
                  placeholder="Pipeline name"
                  className="w-full rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-medium"
                />
                <input
                  type="text"
                  value={pipeNotes}
                  onChange={(e) => setPipeNotes(e.target.value)}
                  placeholder="Version notes"
                  className="w-full rounded-lg border border-slate-300 px-3 py-1.5 text-xs"
                />
                <textarea
                  rows={8}
                  value={pipeStagesJson}
                  onChange={(e) => setPipeStagesJson(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 bg-slate-950 p-2.5 font-mono text-[11px] text-slate-100"
                />
                <button
                  type="button"
                  onClick={async () => {
                    try {
                      const stages = JSON.parse(pipeStagesJson);
                      const res = await api.v3CreatePipelineVersion({
                        project_id: projectId,
                        name: pipeName.trim(),
                        stages,
                        notes: pipeNotes.trim(),
                      });
                      setPipeNotice(`Committed ${res.pipeline.slug} ${res.version.ref} (spec ${res.version.spec_hash.slice(0, 10)}).`);
                      await loadPipelines();
                      setSelectedPipeId(res.pipeline.id);
                      await loadPipelineDetail(res.pipeline.id);
                    } catch (e) {
                      onError?.(`Commit failed: ${String(e)}`);
                    }
                  }}
                  className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-indigo-600 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
                >
                  <Layers className="h-3.5 w-3.5" /> Commit New Immutable Version
                </button>
              </div>
            </section>

            <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-2xs">
              <h3 className="mb-2 text-xs font-semibold tracking-wider text-slate-500 uppercase">Registered Pipelines ({pipelines.length})</h3>
              <div className="space-y-1.5">
                {pipelines.map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => setSelectedPipeId(p.id)}
                    className={`w-full rounded-xl border p-3 text-left transition ${
                      selectedPipeId === p.id ? 'border-indigo-500 bg-indigo-50/70' : 'border-slate-200 hover:bg-slate-50'
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-semibold text-slate-900">{p.name}</span>
                      <span className="rounded bg-emerald-100 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-emerald-800">
                        Active: {p.active_version?.ref || '—'}
                      </span>
                    </div>
                    <div className="mt-1 text-[11px] text-slate-500">
                      {p.version_count} version(s) · {p.run_count} tracked run(s)
                    </div>
                  </button>
                ))}
              </div>
            </section>
          </div>

          <div className="space-y-4 lg:col-span-7">
            {pipeNotice && (
              <div className="rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-xs font-medium text-emerald-800">
                {pipeNotice}
              </div>
            )}

            <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
              <h3 className="mb-3 text-sm font-semibold text-slate-900">Version Lineage &amp; 1-Click Rollback</h3>
              {pipeVersions.length === 0 ? (
                <p className="text-xs text-slate-400">Commit or select a pipeline to inspect immutable versions.</p>
              ) : (
                <div className="space-y-2.5">
                  {pipeVersions.map((v) => {
                    const activeId = pipelines.find((p) => p.id === selectedPipeId)?.active_version_id;
                    const isActive = activeId === v.id;
                    return (
                      <div key={v.id} className={`rounded-xl border p-3.5 ${isActive ? 'border-indigo-400 bg-indigo-50/40' : 'border-slate-200'}`}>
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex items-center gap-2">
                            <span className="font-mono text-xs font-bold text-slate-900">{v.ref}</span>
                            {isActive && (
                              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 px-2 py-0.5 text-[10px] font-semibold text-emerald-800">
                                <CheckCircle2 className="h-3 w-3" /> Active
                              </span>
                            )}
                            <span className="font-mono text-[10px] text-slate-400">spec:{v.spec_hash.slice(0, 12)}</span>
                          </div>
                          {!isActive && (
                            <button
                              type="button"
                              onClick={async () => {
                                try {
                                  await api.v3RollbackPipeline(selectedPipeId, v.version_number);
                                  setPipeNotice(`Rolled back active pointer safely to ${v.ref}.`);
                                  await loadPipelines();
                                } catch (e) {
                                  onError?.(String(e));
                                }
                              }}
                              className="inline-flex items-center gap-1 rounded-lg border border-amber-300 bg-amber-50 px-2.5 py-1 text-xs font-semibold text-amber-800 hover:bg-amber-100"
                            >
                              <RotateCcw className="h-3 w-3" /> Rollback to {v.ref}
                            </button>
                          )}
                        </div>
                        {v.notes && <div className="mt-1 text-xs text-slate-600">{v.notes}</div>}
                        <div className="mt-2 flex flex-wrap gap-1.5 font-mono text-[10px] text-slate-500">
                          <span>stages: {v.stages.map((s: any) => s.operation).join(' → ')}</span>
                          <span>· py {v.dependencies?.python}</span>
                          {v.dependencies?.torch && <span>· torch {v.dependencies.torch}</span>}
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}

              {pipeVersions.length >= 2 && (
                <div className="mt-4 border-t border-slate-100 pt-4">
                  <div className="flex flex-wrap items-center gap-2">
                    <select value={pipeDiffFrom} onChange={(e) => setPipeDiffFrom(e.target.value)} className="rounded-lg border border-slate-300 px-2 py-1 font-mono text-xs">
                      <option value="">Diff from...</option>
                      {pipeVersions.map((v) => <option key={v.id} value={v.id}>{v.ref}</option>)}
                    </select>
                    <select value={pipeDiffTo} onChange={(e) => setPipeDiffTo(e.target.value)} className="rounded-lg border border-slate-300 px-2 py-1 font-mono text-xs">
                      <option value="">to...</option>
                      {pipeVersions.map((v) => <option key={v.id} value={v.id}>{v.ref}</option>)}
                    </select>
                    <button
                      type="button"
                      disabled={!pipeDiffFrom || !pipeDiffTo}
                      onClick={async () => {
                        try {
                          setPipeDiff(await api.v3DiffPipelineVersions(pipeDiffFrom, pipeDiffTo));
                        } catch (e) {
                          onError?.(String(e));
                        }
                      }}
                      className="rounded-lg bg-slate-900 px-3 py-1 text-xs font-semibold text-white disabled:opacity-40"
                    >
                      Diff DAG Versions
                    </button>
                  </div>
                  {pipeDiff && (
                    <pre className="mt-2 max-h-40 overflow-auto rounded-lg bg-slate-950 p-3 font-mono text-[11px] text-indigo-200">
                      {JSON.stringify({ spec_changed: pipeDiff.spec_changed, stage_changes: pipeDiff.stage_changes }, null, 2)}
                    </pre>
                  )}
                </div>
              )}
            </section>

            {/* Execution History */}
            <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
              <div className="mb-3 flex items-center justify-between">
                <h3 className="text-sm font-semibold text-slate-900">Tracked Run History ({pipeRuns.length})</h3>
                {dsDetail?.snapshots?.[0] && selectedPipeId && (
                  <button
                    type="button"
                    onClick={async () => {
                      try {
                        const snap = dsDetail.snapshots[0];
                        const r = await api.v3ExecutePipeline(selectedPipeId, {
                          dataset_snapshot_id: snap.id,
                          output_relative_dir: `pipeline_runs/${snap.tag}`,
                        });
                        setPipeNotice(`Executed tracked run ${r.run.id.slice(0, 8)} linked to snapshot "${snap.tag}".`);
                        await loadPipelineDetail(selectedPipeId);
                      } catch (e) {
                        onError?.(String(e));
                      }
                    }}
                    className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-700"
                  >
                    <Play className="h-3 w-3" /> Run on Latest Snapshot
                  </button>
                )}
              </div>
              {pipeRuns.length === 0 ? (
                <p className="text-xs text-slate-400">No tracked pipeline runs recorded yet.</p>
              ) : (
                <div className="space-y-2">
                  {pipeRuns.map((run) => (
                    <div key={run.id} className="rounded-xl border border-slate-200 p-3 text-xs">
                      <div className="flex items-center justify-between">
                        <span className="font-mono font-semibold text-slate-900">Run {run.id.slice(0, 8)}</span>
                        <span className="rounded-full bg-emerald-50 px-2 py-0.5 font-mono text-[10px] font-semibold text-emerald-700">{run.status}</span>
                      </div>
                      <div className="mt-1 font-mono text-[11px] text-slate-500">
                        output: {run.output_relative_dir} · {run.elapsed_seconds}s · input:{run.input_hash.slice(0, 10)}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </section>
          </div>
        </div>
      )}

      {subTab === 'vcs' && <VisionVcsAndEpisodesV3 mode="vcs" projectId={projectId} onError={onError} />}
      {subTab === 'episodes' && <VisionVcsAndEpisodesV3 mode="episodes" projectId={projectId} onError={onError} />}
      {subTab === 'interop' && <FormatInteropPanel projectId={projectId} onError={onError} />}
    </div>
  );
}
