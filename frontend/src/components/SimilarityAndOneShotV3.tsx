import { useCallback, useEffect, useState } from 'react';
import {
  CheckCircle2,
  Play,
  RefreshCw,
  Search,
  Sparkles,
  Zap,
} from 'lucide-react';
import { api, MediaEntry } from '../api';
import { CanvasEmbeddingMap, EmbeddingPoint } from './CanvasEmbeddingMap';
import { InfoTooltip } from './InfoTooltip';
import { DrawnExemplar, ExemplarBoxPicker, VisualLabelReviewer } from './InteractiveBoxStudio';
import { CatalogDrilldownSlice } from './PostTrainingAuditsPanel';

interface SimilarityAndOneShotV3Props {
  projectId: string;
  projectName: string;
  onInspectSlice?: (slice: CatalogDrilldownSlice) => void;
  onJobSubmitted?: () => void;
  onError?: (msg: string) => void;
}

export function SimilarityAndOneShotV3({
  projectId,
  projectName,
  onInspectSlice,
  onJobSubmitted,
  onError,
}: SimilarityAndOneShotV3Props) {
  const [subTab, setSubTab] = useState<'similarity' | 'oneshot'>('similarity');

  // Similarity, Canvas 1M Explorer & Persistent Disk Vector Index state
  const [embedders, setEmbedders] = useState<any[]>([]);
  const [embedderId, setEmbedderId] = useState('visionops-spatial-v1');
  const [indexing, setIndexing] = useState(false);
  const [indexNotice, setIndexNotice] = useState<string | null>(null);
  const [scatterMethod, setScatterMethod] = useState<'pca' | 'umap' | 'tsne'>('pca');
  const [scatterColorBy, setScatterColorBy] = useState<'folder' | 'split' | 'class' | 'uniqueness' | 'hardness'>('folder');
  const [scatterMeta, setScatterMeta] = useState<{ backend_used?: string; elapsed_ms?: number; unique_groups?: number }>({});
  const [scatterPts, setScatterPts] = useState<EmbeddingPoint[]>([]);
  const [vecIndexStatus, setVecIndexStatus] = useState<{ backend: string; vector_count: number; dim: number; disk_bytes: number; warm_hit: boolean } | null>(null);
  const [searchMode, setSearchMode] = useState<'image' | 'text'>('image');
  const [queryPath, setQueryPath] = useState('');
  const [textQuery, setTextQuery] = useState('');
  const [searchResults, setSearchResults] = useState<any | null>(null);
  const [nearThreshold, setNearThreshold] = useState(0.95);
  const [dupReport, setDupReport] = useState<any | null>(null);

  // Cross-split Leakage audit
  const [snapshots, setSnapshots] = useState<any[]>([]);
  const [selectedSnapshotId, setSelectedSnapshotId] = useState('');
  const [leakReport, setLeakReport] = useState<any | null>(null);

  // One-/Few-Shot + BYOM VLM Judge + RF-DETR Export state
  const [caps, setCaps] = useState<any | null>(null);
  const [projectImages, setProjectImages] = useState<MediaEntry[]>([]);
  const [drawnExemplars, setDrawnExemplars] = useState<DrawnExemplar[]>([]);
  const [posPath, setPosPath] = useState('');
  const [posLabel, setPosLabel] = useState('target_object');
  const [negPath, setNegPath] = useState('');
  const [targetDir, setTargetDir] = useState('');
  const [proposerThresh, setProposerThresh] = useState(0.35);
  const [judgeProvider, setJudgeProvider] = useState<'local_visual_judge' | 'ollama' | 'openai_compat' | 'gemini'>('local_visual_judge');
  const [judgeModel, setJudgeModel] = useState('qwen2.5vl:7b');
  const [judgeEndpoint, setJudgeEndpoint] = useState('http://127.0.0.1:11434');
  const [judgeApiKey, setJudgeApiKey] = useState('');
  const [outDir, setOutDir] = useState('oneshot_rfdetr_export');
  const [runningOneShot, setRunningOneShot] = useState(false);
  const [oneShotReport, setOneShotReport] = useState<any | null>(null);

  const loadMeta = useCallback(async () => {
    try {
      const [embRes, scatRes, idxStat, dsRes, capRes, imgRes] = await Promise.all([
        api.v3SimilarityBackends(),
        api.v3SimilarityScatter(projectId, embedderId, 20000, scatterMethod, scatterColorBy),
        api.v3SimilarityIndexStatus(projectId, embedderId).catch(() => null),
        api.v3Datasets(projectId),
        api.v3OneShotCapabilities(),
        api.images('output').catch(() => ({ count: 0, items: [] as MediaEntry[] })),
      ]);
      setEmbedders(embRes.embedders);
      setScatterPts(scatRes.points);
      setScatterMeta({
        backend_used: scatRes.backend_used,
        elapsed_ms: scatRes.elapsed_ms,
        unique_groups: scatRes.unique_groups,
      });
      if (idxStat) setVecIndexStatus(idxStat);
      setCaps(capRes);
      setProjectImages(imgRes.items);
      if (scatRes.points.length > 0 && !queryPath) {
        setQueryPath(scatRes.points[0].relative_path);
      }
      // Gather all snapshots across project datasets for leakage audit dropdown
      const allSnaps: any[] = [];
      for (const ds of dsRes.items) {
        const det = await api.v3DatasetDetail(ds.id);
        for (const s of det.snapshots) {
          allSnaps.push({ ...s, dataset_name: ds.name });
        }
      }
      setSnapshots(allSnaps);
      if (allSnaps.length > 0 && !selectedSnapshotId) {
        setSelectedSnapshotId(allSnaps[0].id);
      }
    } catch {
      // ignore initial empty catalog
    }
  }, [projectId, embedderId, scatterMethod, scatterColorBy, queryPath, selectedSnapshotId]);

  useEffect(() => {
    setDrawnExemplars([]);
    setOneShotReport(null);
    loadMeta();
  }, [projectId]);

  useEffect(() => {
    loadMeta();
  }, [loadMeta]);

  const runEmbeddingIndex = async (background: boolean) => {
    setIndexing(true);
    setIndexNotice(null);
    try {
      const res = await api.v3SimilarityIndex({
        project_id: projectId,
        root_alias: 'output',
        embedder_id: embedderId,
        background,
      });
      if (res.mode === 'background' && res.job) {
        setIndexNotice(`Queued background embedding indexer job ${res.job.id.slice(0, 8)} (scales to 1M+ vectors).`);
        onJobSubmitted?.();
      } else if (res.index) {
        setIndexNotice(
          `Indexed ${res.index.computed} new + ${res.index.skipped_cached} cached embeddings (${res.index.dim}-d) at ${res.index.rate_images_per_sec} img/sec.`
        );
        await loadMeta();
      }
    } catch (e) {
      onError?.(String(e));
    } finally {
      setIndexing(false);
    }
  };

  const runVisualSearch = async (pathOverride?: string) => {
    const q = (pathOverride ?? queryPath).trim();
    if (!q) return;
    setSearchMode('image');
    setQueryPath(q);
    try {
      const res = await api.v3SimilaritySearch({
        project_id: projectId,
        query_root_alias: 'output',
        query_relative_path: q,
        embedder_id: embedderId,
        top_k: 12,
      });
      setSearchResults(res);
    } catch (e) {
      onError?.(String(e));
    }
  };

  const runTextSearch = async () => {
    const q = textQuery.trim();
    if (!q) return;
    try {
      const res = await api.v3SimilarityTextSearch({
        project_id: projectId,
        query_text: q,
        embedder_id: embedderId,
        top_k: 12,
      });
      setSearchResults(res);
    } catch (e) {
      onError?.(String(e));
    }
  };

  return (
    <div className="space-y-5">
      {/* Sub-navigation */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-200 bg-white p-3.5 shadow-2xs">
        <div className="inline-flex rounded-xl border border-slate-200 bg-slate-50 p-1 text-xs">
          <button
            type="button"
            onClick={() => setSubTab('similarity')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 font-semibold transition ${
              subTab === 'similarity' ? 'bg-indigo-600 text-white shadow-2xs' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <Search className="h-3.5 w-3.5" /> Similarity, Duplicates &amp; Leakage
          </button>
          <button
            type="button"
            onClick={() => setSubTab('oneshot')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 font-semibold transition ${
              subTab === 'oneshot' ? 'bg-indigo-600 text-white shadow-2xs' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <Sparkles className="h-3.5 w-3.5" /> One-Shot Proposer + VLM Judge (RF-DETR)
          </button>
        </div>
        <div className="flex items-center gap-2 text-xs text-slate-500">
          <span className="font-mono">{projectName}</span>
          <InfoTooltip
            title={subTab === 'similarity' ? 'Visual Embeddings, PCA Map & Leakage Audit' : 'One-Shot Visual Exemplar + VLM Judge'}
            body={
              subTab === 'similarity'
                ? 'Index image embeddings, explore 2D PCA clusters, search visually similar frames, cluster near-duplicates, and catch cross-split data leakage.'
                : 'Draw 1–3 positive (and optional negative) reference boxes on the canvas so SAM proposes candidates, your VLM filters false positives, and OcuCycle exports clean RF-DETR/YOLO splits.'
            }
            docSection={subTab === 'similarity' ? 'embeddings-oneshot' : 'oneshot-vlm'}
            align="right"
          />
        </div>
      </div>

      {/* ================================================================
          SUB-TAB 1: FIFTYONE-GRADE EMBEDDING SIMILARITY & LEAKAGE AUDIT
         ================================================================ */}
      {subTab === 'similarity' && (
        <div className="space-y-5">
          {/* Indexer Controls */}
          <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2.5">
                <select
                  value={embedderId}
                  onChange={(e) => setEmbedderId(e.target.value)}
                  className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800"
                >
                  {embedders.map((e) => (
                    <option key={e.embedder_id} value={e.embedder_id} disabled={!e.available}>
                      {e.display_name} {!e.available ? '(Weights Missing)' : ''}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  disabled={indexing}
                  onClick={() => runEmbeddingIndex(false)}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                >
                  <RefreshCw className={`h-3.5 w-3.5 ${indexing ? 'animate-spin' : ''}`} /> Index Embeddings
                </button>
                <button
                  type="button"
                  disabled={indexing}
                  onClick={() => runEmbeddingIndex(true)}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-50 px-3 py-1.5 text-xs font-semibold text-indigo-700 hover:bg-indigo-100"
                >
                  <Zap className="h-3.5 w-3.5" /> Bg Worker Index (1M+)
                </button>
              </div>
              <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] text-slate-500">
                <span>{scatterPts.length.toLocaleString()} pts in 2D Canvas</span>
                {vecIndexStatus && vecIndexStatus.vector_count > 0 && (
                  <span className="rounded-full bg-emerald-50 px-2.5 py-0.5 text-[10px] font-semibold text-emerald-700">
                    Disk Index: {vecIndexStatus.backend} · {vecIndexStatus.vector_count.toLocaleString()}×{vecIndexStatus.dim}d ({(vecIndexStatus.disk_bytes / 1024).toFixed(1)} KB)
                  </span>
                )}
              </div>
            </div>
            {indexNotice && (
              <div className="mt-3 rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs text-emerald-800">
                {indexNotice}
              </div>
            )}
          </section>

          <div className="grid gap-5 lg:grid-cols-12">
            {/* GPU/Canvas 1M-Point Embeddings Explorer + UMAP/t-SNE + Freehand Lasso-to-Action */}
            <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs lg:col-span-7">
              <div className="mb-2.5 flex items-center justify-between">
                <h3 className="text-sm font-semibold text-slate-900">
                  Interactive Canvas Embeddings Explorer (PCA · UMAP · t-SNE · Freehand Lasso)
                </h3>
                <span className="text-[11px] text-slate-400">Hover for preview · Wheel to zoom · Lasso to act</span>
              </div>
              <CanvasEmbeddingMap
                projectId={projectId}
                points={scatterPts}
                selectedPath={queryPath}
                method={scatterMethod}
                colorBy={scatterColorBy}
                backendUsed={scatterMeta.backend_used}
                elapsedMs={scatterMeta.elapsed_ms}
                uniqueGroups={scatterMeta.unique_groups}
                onMethodChange={setScatterMethod}
                onColorByChange={setScatterColorBy}
                onPointClick={(pt) => runVisualSearch(pt.relative_path)}
                onInspectLassoInCatalog={
                  onInspectSlice
                    ? (paths, label) => onInspectSlice({ label, paths })
                    : undefined
                }
                onLassoActionComplete={(msg) => setIndexNotice(msg)}
                onError={onError}
              />
            </section>

            {/* Visual Image-to-Image & Zero-Shot CLIP/SigLIP Text-to-Image Search */}
            <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs lg:col-span-5">
              <div className="mb-2.5 flex items-center justify-between gap-2">
                <h3 className="text-sm font-semibold text-slate-900">Vector Similarity Search</h3>
                <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-[11px]">
                  <button
                    type="button"
                    onClick={() => setSearchMode('image')}
                    className={`rounded-md px-2 py-0.5 font-semibold ${
                      searchMode === 'image' ? 'bg-white text-indigo-700 shadow-2xs' : 'text-slate-600'
                    }`}
                  >
                    Image-to-Image
                  </button>
                  <button
                    type="button"
                    onClick={() => setSearchMode('text')}
                    className={`rounded-md px-2 py-0.5 font-semibold ${
                      searchMode === 'text' ? 'bg-indigo-600 text-white shadow-2xs' : 'text-slate-600'
                    }`}
                  >
                    Text-to-Image
                  </button>
                </div>
              </div>
              {searchMode === 'image' ? (
                <div className="mb-3 flex gap-2">
                  <input
                    type="text"
                    value={queryPath}
                    onChange={(e) => setQueryPath(e.target.value)}
                    placeholder="Query image relative path in output/"
                    className="flex-1 rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                  />
                  <button
                    type="button"
                    onClick={() => runVisualSearch()}
                    className="rounded-lg bg-slate-900 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-slate-800"
                  >
                    Search
                  </button>
                </div>
              ) : (
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    runTextSearch();
                  }}
                  className="mb-3 flex gap-2"
                >
                  <input
                    type="text"
                    value={textQuery}
                    onChange={(e) => setTextQuery(e.target.value)}
                    placeholder='e.g. "dark night road", "red car", "blurry pedestrian"'
                    className="flex-1 rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
                  />
                  <button
                    type="submit"
                    className="rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700"
                  >
                    Find
                  </button>
                </form>
              )}
              {searchResults ? (
                <div>
                  <div className="mb-2 flex flex-wrap items-center justify-between gap-1 font-mono text-[11px] text-slate-500">
                    <span>
                      Searched {searchResults.vectors_searched?.toLocaleString?.() ?? 0} vectors in {searchResults.search_ms} ms
                    </span>
                    {(searchResults.backend_used || searchResults.index_backend) && (
                      <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[10px] text-slate-600">
                        {searchResults.backend_used || searchResults.index_backend}
                      </span>
                    )}
                  </div>
                  <div className="grid max-h-[340px] grid-cols-3 gap-2 overflow-y-auto">
                    {searchResults.results.map((r: any) => (
                      <div key={`${r.id}-${r.relative_path}`} className="overflow-hidden rounded-lg border border-slate-200">
                        <img
                          src={api.v3ThumbnailUrl(r.root_alias, r.relative_path, projectId, 200)}
                          alt={r.relative_path}
                          loading="lazy"
                          className="h-20 w-full object-cover"
                        />
                        <div className="flex items-center justify-between px-1.5 py-1 font-mono text-[10px]">
                          <span className="truncate text-slate-700" title={r.relative_path}>{r.relative_path.split('/').pop()}</span>
                          <span className="font-semibold text-emerald-600">{(r.cosine_similarity * 100).toFixed(1)}%</span>
                        </div>
                        {r.match_reason && (
                          <div className="truncate border-t border-slate-100 bg-slate-50 px-1.5 py-0.5 font-mono text-[9px] text-slate-500">
                            {r.match_reason}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              ) : (
                <div className="flex h-64 items-center justify-center rounded-xl bg-slate-50 text-center text-xs text-slate-400">
                  Click any point in the Canvas Explorer, enter an image path, or switch to Text-to-Image zero-shot search.
                </div>
              )}
            </section>
          </div>

          {/* Duplicate Clusters + Cross-Split Leakage Audit Matrix */}
          <div className="grid gap-5 lg:grid-cols-2">
            <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-sm font-semibold text-slate-900">Exact &amp; Near-Duplicate Clusters</h3>
                <div className="flex items-center gap-2">
                  <span className="font-mono text-xs text-slate-600">Cosine ≥ {nearThreshold.toFixed(2)}</span>
                  <input
                    type="range"
                    min={85}
                    max={99}
                    value={Math.round(nearThreshold * 100)}
                    onChange={(e) => setNearThreshold(Number(e.target.value) / 100)}
                    className="w-24"
                  />
                  <button
                    type="button"
                    onClick={async () => {
                      try {
                        setDupReport(
                          await api.v3SimilarityDuplicates({
                            project_id: projectId,
                            embedder_id: embedderId,
                            near_threshold: nearThreshold,
                          })
                        );
                      } catch (e) {
                        onError?.(String(e));
                      }
                    }}
                    className="rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white"
                  >
                    Scan Duplicates
                  </button>
                </div>
              </div>
              {dupReport && (
                <div className="space-y-2 text-xs">
                  <div className="flex gap-3 font-mono">
                    <span className="rounded bg-rose-50 px-2 py-1 text-rose-700">Exact groups: {dupReport.exact_duplicate_groups_count}</span>
                    <span className="rounded bg-amber-50 px-2 py-1 text-amber-700">Near groups: {dupReport.near_duplicate_groups_count}</span>
                    <span className="rounded bg-slate-100 px-2 py-1 text-slate-600">{dupReport.elapsed_ms} ms</span>
                  </div>
                  {dupReport.near_duplicate_clusters.slice(0, 4).map((cl: any) => (
                    <div key={cl.cluster_id} className="rounded-lg border border-slate-200 p-2.5">
                      <div className="font-mono text-[11px] font-semibold text-slate-800">
                        {cl.cluster_id} · {cl.size} images · mean sim {(cl.mean_similarity * 100).toFixed(1)}%
                      </div>
                      <div className="mt-1 truncate font-mono text-[10px] text-slate-500">
                        {cl.members.map((m: any) => m.relative_path).join(' , ')}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </section>

            <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-sm font-semibold text-slate-900">Cross-Split Data Leakage Audit</h3>
                <div className="flex items-center gap-2">
                  <select
                    value={selectedSnapshotId}
                    onChange={(e) => setSelectedSnapshotId(e.target.value)}
                    className="max-w-[180px] rounded-lg border border-slate-300 px-2 py-1 text-xs"
                  >
                    <option value="">Select Snapshot...</option>
                    {snapshots.map((s) => (
                      <option key={s.id} value={s.id}>
                        {s.dataset_name} · {s.tag}
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    disabled={!selectedSnapshotId}
                    onClick={async () => {
                      try {
                        setLeakReport(
                          await api.v3SimilarityLeakage({
                            snapshot_id: selectedSnapshotId,
                            embedder_id: embedderId,
                            near_threshold: nearThreshold,
                          })
                        );
                      } catch (e) {
                        onError?.(String(e));
                      }
                    }}
                    className="rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white disabled:opacity-40"
                  >
                    Audit Leakage
                  </button>
                </div>
              </div>
              {leakReport ? (
                <div className="space-y-2.5 text-xs">
                  <div className="grid grid-cols-3 gap-2">
                    {Object.entries(leakReport.matrix).map(([k, cell]: [string, any]) => (
                      <div
                        key={k}
                        className={`rounded-xl border p-2.5 ${
                          cell.severity === 'critical'
                            ? 'border-rose-300 bg-rose-50 text-rose-900'
                            : cell.severity === 'warning'
                            ? 'border-amber-300 bg-amber-50 text-amber-900'
                            : 'border-emerald-200 bg-emerald-50 text-emerald-900'
                        }`}
                      >
                        <div className="font-mono text-[10px] font-bold uppercase">{cell.split_a} ↔ {cell.split_b}</div>
                        <div className="mt-1 text-base font-bold tabular-nums">{cell.total_leak_pairs}</div>
                        <div className="text-[10px]">
                          {cell.exact_leak_count} exact · {cell.near_leak_count} near
                        </div>
                      </div>
                    ))}
                  </div>
                  {leakReport.top_leaking_pairs.slice(0, 3).map((lp: any, idx: number) => (
                    <div key={idx} className="flex items-center justify-between rounded-lg border border-rose-200 bg-rose-50/40 px-2.5 py-1.5 font-mono text-[10px]">
                      <span className="truncate">{lp.split_a}:{lp.path_a} ↔ {lp.split_b}:{lp.path_b}</span>
                      <span className="shrink-0 font-bold text-rose-700">{(lp.cosine_similarity * 100).toFixed(1)}%</span>
                    </div>
                  ))}
                </div>
              ) : (
                <p className="text-xs text-slate-400">
                  Select a Dataset Snapshot from Versioning Hub to verify zero exact or near-duplicate leakage across <code className="font-mono">train / val / test</code>.
                </p>
              )}
            </section>
          </div>
        </div>
      )}

      {/* ================================================================
          SUB-TAB 2: ONE-/FEW-SHOT PROPOSER + BYOM VLM JUDGE + RF-DETR EXPORT
         ================================================================ */}
      {subTab === 'oneshot' && (
        <div className="space-y-5">
          {/* Capabilities Strip */}
          {caps && (
            <div className="grid gap-3 md:grid-cols-3">
              {caps.proposers.map((p: any) => (
                <div key={p.id} className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-2xs">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-slate-900">{p.display_name}</span>
                    <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${p.available ? 'bg-emerald-50 text-emerald-700' : 'bg-amber-50 text-amber-700'}`}>
                      {p.available ? 'Ready' : 'Optional'}
                    </span>
                  </div>
                  {p.unavailable_reason && <p className="mt-1 text-[11px] text-slate-500">{p.unavailable_reason}</p>}
                </div>
              ))}
            </div>
          )}

          {/* Interactive Canvas Box Picker for 1-5 Positive Exemplars & Negative Lookalikes */}
          <ExemplarBoxPicker
            projectId={projectId}
            images={projectImages}
            defaultLabel={posLabel}
            exemplars={drawnExemplars}
            onChange={setDrawnExemplars}
          />

          {/* 3-Stage Configuration Form */}
          <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
            <h3 className="text-sm font-semibold text-slate-900">
              3-Stage Pipeline: Visual Exemplar Proposer → Multimodal VLM Judge → RF-DETR Dataset Export
            </h3>
            <p className="mt-1 text-xs text-slate-500">
              Strictly inference-only: draw 1–5 positive boxes (+ optional negative lookalikes) above or enter paths below, verify with a BYOM VLM Judge, review visually, and export clean RF-DETR COCO (<code className="font-mono">train/</code>, <code className="font-mono">valid/</code>, <code className="font-mono">test/</code>).
            </p>

            <div className="mt-4 grid gap-4 md:grid-cols-3">
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">1. Positive Exemplar Path (Optional if boxes drawn above)</label>
                <input
                  type="text"
                  value={posPath}
                  onChange={(e) => setPosPath(e.target.value)}
                  placeholder={drawnExemplars.some((e) => e.kind === 'positive') ? `Using ${drawnExemplars.filter((e) => e.kind === 'positive').length} drawn box(es)` : 'exemplars/target_plate.jpg'}
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">Target Class Label</label>
                <input
                  type="text"
                  value={posLabel}
                  onChange={(e) => setPosLabel(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">Negative Lookalike (Optional · "do not label")</label>
                <input
                  type="text"
                  value={negPath}
                  onChange={(e) => setNegPath(e.target.value)}
                  placeholder="exemplars/wall_clock.jpg"
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                />
              </div>

              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">Target Unlabeled Folder (output/)</label>
                <input
                  type="text"
                  value={targetDir}
                  onChange={(e) => setTargetDir(e.target.value)}
                  placeholder="targets (blank = all output/)"
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">Loose Proposer Threshold ({proposerThresh.toFixed(2)})</label>
                <input
                  type="range"
                  min={15}
                  max={85}
                  value={Math.round(proposerThresh * 100)}
                  onChange={(e) => setProposerThresh(Number(e.target.value) / 100)}
                  className="mt-2 w-full"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">RF-DETR Export Folder (output/)</label>
                <input
                  type="text"
                  value={outDir}
                  onChange={(e) => setOutDir(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                />
              </div>

              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">2. BYOM VLM Judge Provider</label>
                <select
                  value={judgeProvider}
                  onChange={(e) => setJudgeProvider(e.target.value as typeof judgeProvider)}
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
                >
                  <option value="local_visual_judge">Local Visual Margin Judge (Built-in)</option>
                  <option value="ollama">Ollama Local VLM (Qwen-VL / Llama-Vision)</option>
                  <option value="openai_compat">vLLM / OpenAI-Compatible (Qwen 3.8 27B / GPT-4o)</option>
                  <option value="gemini">Google Gemini Multimodal</option>
                </select>
              </div>

              {judgeProvider !== 'local_visual_judge' && (
                <>
                  <div>
                    <label className="mb-1 block text-xs font-medium text-slate-700">Judge Model ID</label>
                    <input
                      type="text"
                      value={judgeModel}
                      onChange={(e) => setJudgeModel(e.target.value)}
                      placeholder="Qwen/Qwen3.8-27B-VL"
                      className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-medium text-slate-700">Endpoint / API Key</label>
                    <div className="flex gap-1.5">
                      <input
                        type="text"
                        value={judgeEndpoint}
                        onChange={(e) => setJudgeEndpoint(e.target.value)}
                        placeholder="http://127.0.0.1:8000/v1"
                        className="w-1/2 rounded-lg border border-slate-300 px-2 py-1.5 font-mono text-xs"
                      />
                      <input
                        type="password"
                        value={judgeApiKey}
                        onChange={(e) => setJudgeApiKey(e.target.value)}
                        placeholder="API Key (optional)"
                        className="w-1/2 rounded-lg border border-slate-300 px-2 py-1.5 font-mono text-xs"
                      />
                    </div>
                  </div>
                </>
              )}
            </div>

            <div className="mt-4">
              <button
                type="button"
                disabled={runningOneShot || (!posPath.trim() && !drawnExemplars.some((e) => e.kind === 'positive'))}
                onClick={async () => {
                  setRunningOneShot(true);
                  try {
                    const drawnPos = drawnExemplars
                      .filter((e) => e.kind === 'positive')
                      .map((e) => ({
                        root_alias: e.root_alias,
                        relative_path: e.relative_path,
                        label: e.label || posLabel.trim() || 'target',
                        box_xyxy: e.box_xyxy,
                      }));
                    const drawnNeg = drawnExemplars
                      .filter((e) => e.kind === 'negative')
                      .map((e) => ({
                        root_alias: e.root_alias,
                        relative_path: e.relative_path,
                        label: e.label || 'negative_lookalike',
                        box_xyxy: e.box_xyxy,
                      }));
                    const positiveExemplars = [
                      ...drawnPos,
                      ...(posPath.trim()
                        ? [{ root_alias: 'output', relative_path: posPath.trim(), label: posLabel.trim() || 'target' }]
                        : []),
                    ].slice(0, 5);
                    const negativeExemplars = [
                      ...drawnNeg,
                      ...(negPath.trim()
                        ? [{ root_alias: 'output', relative_path: negPath.trim(), label: 'negative_lookalike' }]
                        : []),
                    ].slice(0, 10);

                    const res = await api.v3OneShotRun({
                      project_id: projectId,
                      target_root_alias: 'output',
                      target_parent_dir: targetDir.trim(),
                      positive_exemplars: positiveExemplars,
                      negative_exemplars: negativeExemplars,
                      output_relative_dir: outDir.trim() || 'oneshot_rfdetr_export',
                      proposer_threshold: proposerThresh,
                      judge_provider: judgeProvider,
                      judge_model: judgeModel,
                      judge_endpoint: judgeEndpoint,
                      judge_api_key: judgeApiKey,
                      export_rfdetr: true,
                    });
                    setOneShotReport(res);
                  } catch (e) {
                    onError?.(String(e));
                  } finally {
                    setRunningOneShot(false);
                  }
                }}
                className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
              >
                <Play className="h-3.5 w-3.5" />
                {runningOneShot ? 'Running Proposer + VLM Judge...' : 'Run 3-Stage One-Shot Auto-Labeling + RF-DETR Export'}
              </button>
            </div>
          </section>

          {/* Interactive Visual Label Reviewer + Audit Results */}
          {oneShotReport && (
            <>
              <VisualLabelReviewer
                projectId={projectId}
                items={oneShotReport.items || []}
                defaultOutputDir={outDir.trim() || 'oneshot_rfdetr_export'}
                onError={onError}
              />

              <section className="space-y-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
              <div className="grid gap-3 sm:grid-cols-4">
                <div className="rounded-xl bg-slate-50 p-3">
                  <div className="text-[11px] text-slate-500">Images Processed</div>
                  <div className="text-xl font-bold text-slate-900">{oneShotReport.images_processed}</div>
                </div>
                <div className="rounded-xl bg-indigo-50 p-3">
                  <div className="text-[11px] text-indigo-700">Proposed (Loose)</div>
                  <div className="text-xl font-bold text-indigo-900">{oneShotReport.total_proposed}</div>
                </div>
                <div className="rounded-xl bg-emerald-50 p-3">
                  <div className="text-[11px] text-emerald-700">Judge Accepted</div>
                  <div className="text-xl font-bold text-emerald-900">{oneShotReport.total_accepted}</div>
                </div>
                <div className="rounded-xl bg-rose-50 p-3">
                  <div className="text-[11px] text-rose-700">Judge Rejected</div>
                  <div className="text-xl font-bold text-rose-900">{oneShotReport.total_rejected}</div>
                </div>
              </div>

              {oneShotReport.rfdetr_export && (
                <div className="rounded-xl border border-emerald-200 bg-emerald-50/70 p-3.5 text-xs text-emerald-900">
                  <div className="flex items-center gap-1.5 font-semibold">
                    <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                    RF-DETR Native COCO + YOLO + Label Studio Bundle Exported
                  </div>
                  <div className="mt-1 font-mono text-[11px]">
                    {oneShotReport.rfdetr_export.output_dir} (train: {oneShotReport.rfdetr_export.splits.train.images}, valid: {oneShotReport.rfdetr_export.splits.valid.images}, test: {oneShotReport.rfdetr_export.splits.test.images})
                  </div>
                </div>
              )}

              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                {oneShotReport.items.slice(0, 9).map((it: any) => (
                  <div key={it.relative_path} className="overflow-hidden rounded-xl border border-slate-200">
                    <img
                      src={api.v3ThumbnailUrl('output', it.audit_overlay_relative_path, projectId, 400)}
                      alt={it.relative_path}
                      className="aspect-video w-full bg-slate-900 object-cover"
                    />
                    <div className="p-2.5 text-xs">
                      <div className="truncate font-mono text-[11px] font-semibold text-slate-800">{it.relative_path}</div>
                      <div className="mt-1 flex gap-2 font-mono text-[10px]">
                        <span className="text-emerald-700">✓ {it.accepted_count} kept</span>
                        <span className="text-rose-600">✕ {it.rejected_count} rejected</span>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </section>
            </>
          )}
        </div>
      )}
    </div>
  );
}
