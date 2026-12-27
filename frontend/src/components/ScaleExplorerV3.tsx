import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Cloud,
  Database,
  Film,
  FolderOpen,
  HardDrive,
  Image as ImageIcon,
  Layers,
  Play,
  RefreshCw,
  Search,
  Sparkles,
  Trash2,
  X,
  Zap,
} from 'lucide-react';
import { api, V3CatalogAsset, V3CatalogStats, VideoMetadata } from '../api';
import { InfoTooltip } from './InfoTooltip';

function fmtBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

interface ScaleExplorerV3Props {
  projectId: string;
  projectName: string;
  onJobSubmitted?: () => void;
  onError?: (msg: string) => void;
}

const ROW_HEIGHT = 216;
const OVERSCAN_ROWS = 2;

export function ScaleExplorerV3({ projectId, projectName, onJobSubmitted, onError }: ScaleExplorerV3Props) {
  const [rootAlias, setRootAlias] = useState<string>('output');
  const [cloudMounts, setCloudMounts] = useState<
    {
      id: string;
      alias: string;
      root_alias: string;
      provider: string;
      bucket: string;
      prefix: string;
      endpoint_url: string;
      region_name: string;
      local_mirror_dir: string | null;
      last_scanned_at: string | null;
    }[]
  >([]);
  const [cloudOpen, setCloudOpen] = useState<boolean>(false);
  const [cmAlias, setCmAlias] = useState<string>('dataset-s3');
  const [cmProvider, setCmProvider] = useState<'s3' | 'minio' | 'r2' | 'local_bucket'>('minio');
  const [cmBucket, setCmBucket] = useState<string>('visionops-lake');
  const [cmPrefix, setCmPrefix] = useState<string>('');
  const [cmEndpoint, setCmEndpoint] = useState<string>('http://127.0.0.1:9000');
  const [cmRegion, setCmRegion] = useState<string>('us-east-1');
  const [cmLocalDir, setCmLocalDir] = useState<string>('');
  const [cmAccessKey, setCmAccessKey] = useState<string>('');
  const [cmSecretKey, setCmSecretKey] = useState<string>('');
  const [cmSaving, setCmSaving] = useState<boolean>(false);
  const [mediaType, setMediaType] = useState<'image' | 'video' | 'all'>('image');
  const [sortBy, setSortBy] = useState<'id_asc' | 'mtime_desc' | 'size_desc' | 'name_asc'>('mtime_desc');
  const [parentDir, setParentDir] = useState<string>('');
  const [searchInput, setSearchInput] = useState<string>('');
  const [debouncedQuery, setDebouncedQuery] = useState<string>('');

  const [items, setItems] = useState<V3CatalogAsset[]>([]);
  const [nextCursor, setNextCursor] = useState<string | null>(null);
  const [hasMore, setHasMore] = useState<boolean>(false);
  const [totalMatching, setTotalMatching] = useState<number>(0);
  const [lastQueryMs, setLastQueryMs] = useState<number>(0);
  const [loading, setLoading] = useState<boolean>(false);
  const [loadingMore, setLoadingMore] = useState<boolean>(false);

  const [folders, setFolders] = useState<{ folder: string; relative_dir: string; count: number; total_bytes: number }[]>([]);
  const [stats, setStats] = useState<V3CatalogStats | null>(null);
  const [scanning, setScanning] = useState<boolean>(false);
  const [scanSummary, setScanSummary] = useState<string | null>(null);

  // Streaming catalog-wide batch action drawer
  const [batchOpen, setBatchOpen] = useState<boolean>(false);
  const [batchOutDir, setBatchOutDir] = useState<string>('v3_batch_resized');
  const [batchWidth, setBatchWidth] = useState<number>(640);
  const [batchHeight, setBatchHeight] = useState<number>(640);
  const [batchFormat, setBatchFormat] = useState<'jpg' | 'png' | 'webp'>('webp');
  const [batchSubmitting, setBatchSubmitting] = useState<boolean>(false);
  const [batchNotice, setBatchNotice] = useState<string | null>(null);

  // Asset Lightbox / Cached Video Probe Preview
  const [activeAsset, setActiveAsset] = useState<V3CatalogAsset | null>(null);
  const [videoMeta, setVideoMeta] = useState<{ cache_hit: boolean; metadata: VideoMetadata } | null>(null);
  const [useProxyStream, setUseProxyStream] = useState<boolean>(false);

  // Windowed Virtualizer state (mounts only visible rows even with 100k+ loaded items)
  const scrollerRef = useRef<HTMLDivElement | null>(null);
  const [scrollTop, setScrollTop] = useState<number>(0);
  const [viewportWidth, setViewportWidth] = useState<number>(960);
  const [viewportHeight, setViewportHeight] = useState<number>(560);

  useEffect(() => {
    const id = window.setTimeout(() => setDebouncedQuery(searchInput.trim()), 220);
    return () => window.clearTimeout(id);
  }, [searchInput]);

  useEffect(() => {
    const el = scrollerRef.current;
    if (!el) return;
    const updateSize = () => {
      setViewportWidth(el.clientWidth || 960);
      setViewportHeight(el.clientHeight || 560);
    };
    updateSize();
    const ro = new ResizeObserver(updateSize);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const refreshCloudMounts = useCallback(async () => {
    try {
      const res = await api.v3CloudMounts(projectId);
      setCloudMounts(res.items);
      setRootAlias((prev) => {
        if (prev === 'output' || prev === 'input') return prev;
        return res.items.some((m) => m.root_alias === prev) ? prev : 'output';
      });
    } catch {
      setCloudMounts([]);
    }
  }, [projectId]);

  useEffect(() => {
    refreshCloudMounts();
  }, [refreshCloudMounts]);

  const refreshStatsAndFolders = useCallback(async () => {
    try {
      const [st, fl] = await Promise.all([
        api.v3CatalogStats(projectId),
        api.v3CatalogFolders(projectId, rootAlias, mediaType),
      ]);
      setStats(st);
      setFolders(fl.items);
    } catch {
      // ignore background refresh error
    }
  }, [projectId, rootAlias, mediaType]);

  const loadFirstPage = useCallback(async () => {
    setLoading(true);
    try {
      const res = await api.v3CatalogAssets({
        project_id: projectId,
        root_alias: rootAlias,
        media_type: mediaType,
        parent_dir: parentDir,
        q: debouncedQuery,
        sort_by: sortBy,
        limit: 120,
        auto_scan_if_empty: !rootAlias.startsWith('s3:'),
      });
      setItems(res.items);
      setNextCursor(res.next_cursor);
      setHasMore(res.has_more);
      setTotalMatching(res.total_matching ?? res.count);
      setLastQueryMs(res.query_ms);
      if (scrollerRef.current) scrollerRef.current.scrollTop = 0;
      setScrollTop(0);
    } catch (err) {
      onError?.(`Catalog query failed: ${String(err)}`);
    } finally {
      setLoading(false);
    }
  }, [projectId, rootAlias, mediaType, parentDir, debouncedQuery, sortBy, onError]);

  const loadNextPage = useCallback(async () => {
    if (!hasMore || !nextCursor || loadingMore || loading) return;
    setLoadingMore(true);
    try {
      const res = await api.v3CatalogAssets({
        project_id: projectId,
        root_alias: rootAlias,
        media_type: mediaType,
        parent_dir: parentDir,
        q: debouncedQuery,
        sort_by: sortBy,
        cursor: nextCursor,
        limit: 120,
      });
      setItems((prev) => [...prev, ...res.items]);
      setNextCursor(res.next_cursor);
      setHasMore(res.has_more);
      setLastQueryMs(res.query_ms);
    } catch (err) {
      onError?.(`Failed loading next page: ${String(err)}`);
    } finally {
      setLoadingMore(false);
    }
  }, [hasMore, nextCursor, loadingMore, loading, projectId, rootAlias, mediaType, parentDir, debouncedQuery, sortBy, onError]);

  useEffect(() => {
    loadFirstPage();
    refreshStatsAndFolders();
  }, [loadFirstPage, refreshStatsAndFolders]);

  const runScan = async (background: boolean) => {
    setScanning(true);
    setScanSummary(null);
    try {
      if (rootAlias.startsWith('s3:')) {
        const activeMount = cloudMounts.find((m) => m.root_alias === rootAlias);
        if (!activeMount) throw new Error(`Cloud mount ${rootAlias} not found`);
        const res = await api.v3ScanCloudMount(activeMount.id, {
          media_type: 'all',
          prune_deleted: true,
          access_key: cmAccessKey.trim() || undefined,
          secret_key: cmSecretKey.trim() || undefined,
        });
        setScanSummary(
          `Zero-copy indexed ${Number(res.scan.files_scanned).toLocaleString()} cloud objects from ${activeMount.bucket} (+${res.scan.files_added} added, -${res.scan.files_removed} pruned) at ${Number(res.scan.rate_files_per_sec).toLocaleString()} keys/sec.`
        );
        await loadFirstPage();
        await refreshStatsAndFolders();
        await refreshCloudMounts();
        return;
      }
      const res = await api.v3CatalogScan({
        project_id: projectId,
        root_alias: rootAlias,
        media_type: 'all',
        background,
      });
      if (res.mode === 'background' && res.job) {
        setScanSummary(`Queued background streaming scan job ${res.job.id.slice(0, 8)} — safe for 1M+ files.`);
        onJobSubmitted?.();
      } else if (res.scan) {
        setScanSummary(
          `Indexed ${res.scan.files_scanned.toLocaleString()} files (+${res.scan.files_added} added, -${res.scan.files_removed} pruned) at ${res.scan.rate_files_per_sec.toLocaleString()} files/sec.`
        );
        await loadFirstPage();
        await refreshStatsAndFolders();
      }
    } catch (err) {
      onError?.(`Catalog scan failed: ${String(err)}`);
    } finally {
      setScanning(false);
    }
  };

  const submitCatalogBatch = async () => {
    setBatchSubmitting(true);
    setBatchNotice(null);
    try {
      if (mediaType === 'video') {
        const res = await api.v3CatalogBatchExtract({
          project_id: projectId,
          input_root_alias: rootAlias,
          output_root_alias: 'output',
          output_relative_dir: batchOutDir.trim() || 'v3_batch_frames',
          parent_dir: parentDir,
          q: debouncedQuery,
          mode: 'every_nth',
          every_nth: 15,
          image_format: batchFormat,
        });
        setBatchNotice(`Queued streaming video extraction across ${res.matched_total.toLocaleString()} videos (Job ${res.job.id.slice(0, 8)}).`);
      } else {
        const res = await api.v3CatalogBatchTransform({
          project_id: projectId,
          input_root_alias: rootAlias,
          output_root_alias: 'output',
          output_relative_dir: batchOutDir.trim() || 'v3_batch_resized',
          parent_dir: parentDir,
          q: debouncedQuery,
          resize_mode: 'letterbox',
          width: batchWidth,
          height: batchHeight,
          output_format: batchFormat,
          chunk_size: 250,
        });
        setBatchNotice(`Queued streaming transform across ${res.matched_total.toLocaleString()} images in O(1) RAM chunks (Job ${res.job.id.slice(0, 8)}).`);
      }
      onJobSubmitted?.();
    } catch (err) {
      onError?.(`Batch submit failed: ${String(err)}`);
    } finally {
      setBatchSubmitting(false);
    }
  };

  const openAsset = async (asset: V3CatalogAsset) => {
    setActiveAsset(asset);
    setVideoMeta(null);
    setUseProxyStream(false);
    if (asset.media_type === 'video') {
      try {
        const probed = await api.v3ProbeVideoCached({
          project_id: projectId,
          root_alias: asset.root_alias,
          relative_path: asset.relative_path,
        });
        setVideoMeta(probed);
      } catch {
        // ignore probe error
      }
    }
  };

  // Virtualization math
  const columns = useMemo(() => {
    if (viewportWidth < 460) return 2;
    if (viewportWidth < 740) return 3;
    if (viewportWidth < 1040) return 4;
    return 5;
  }, [viewportWidth]);

  const totalRows = Math.ceil(items.length / columns);
  const totalHeight = totalRows * ROW_HEIGHT;
  const startRow = Math.max(0, Math.floor(scrollTop / ROW_HEIGHT) - OVERSCAN_ROWS);
  const endRow = Math.min(totalRows, Math.ceil((scrollTop + viewportHeight) / ROW_HEIGHT) + OVERSCAN_ROWS);

  const visibleSlice = useMemo(() => {
    const startIdx = startRow * columns;
    const endIdx = Math.min(items.length, endRow * columns);
    return items.slice(startIdx, endIdx);
  }, [items, startRow, endRow, columns]);

  const handleScroll = (e: React.UIEvent<HTMLDivElement>) => {
    const el = e.currentTarget;
    setScrollTop(el.scrollTop);
    if (hasMore && !loadingMore && el.scrollTop + el.clientHeight >= el.scrollHeight - ROW_HEIGHT * 2.5) {
      loadNextPage();
    }
  };

  return (
    <div className="space-y-5">
      {/* Top V3 Scale Telemetry Bar */}
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-2xs">
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span className="inline-flex items-center gap-1">
              Indexed Catalog ({projectName})
              <InfoTooltip
                title="Dataset Catalog (1M+)"
                body="High-speed SQLite WAL keyset-paginated explorer for 10k–1M+ images & videos with sharded WebP thumbnails, 720p proxies, zero-copy S3/MinIO mounts, and streaming batch jobs."
                docSection="dataset-catalog"
              />
            </span>
            <Database className="h-4 w-4 text-indigo-500" />
          </div>
          <div className="mt-1.5 text-2xl font-bold tabular-nums text-slate-900">
            {(stats?.catalog.total_assets ?? totalMatching).toLocaleString()}
          </div>
          <div className="mt-0.5 text-[11px] text-slate-500">
            {(stats?.catalog.total_images ?? 0).toLocaleString()} images · {(stats?.catalog.total_videos ?? 0).toLocaleString()} videos
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-2xs">
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span>Keyset Query Latency</span>
            <Zap className="h-4 w-4 text-emerald-500" />
          </div>
          <div className="mt-1.5 text-2xl font-bold tabular-nums text-emerald-600">{lastQueryMs.toFixed(1)} ms</div>
          <div className="mt-0.5 text-[11px] text-slate-500">O(log N) SQLite WAL B-Tree cursor</div>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-2xs">
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span>Sharded WebP Cache</span>
            <HardDrive className="h-4 w-4 text-violet-500" />
          </div>
          <div className="mt-1.5 text-2xl font-bold tabular-nums text-slate-900">
            {fmtBytes(stats?.cache.total_cache_bytes ?? 0)}
          </div>
          <div className="mt-0.5 text-[11px] text-slate-500">
            {(stats?.cache.thumbnail_files ?? 0).toLocaleString()} thumbs · {(stats?.cache.poster_files ?? 0).toLocaleString()} posters
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-2xs">
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span>Mounted DOM Nodes</span>
            <Layers className="h-4 w-4 text-cyan-500" />
          </div>
          <div className="mt-1.5 text-2xl font-bold tabular-nums text-slate-900">
            {visibleSlice.length} <span className="text-xs font-normal text-slate-400">/ {items.length.toLocaleString()} loaded</span>
          </div>
          <div className="mt-0.5 text-[11px] text-slate-500">Virtualized viewport · 60 FPS cap</div>
        </div>
      </div>

      {/* Controls & Indexing Toolbar */}
      <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-2xs">
        <div className="flex flex-wrap items-center gap-2.5">
          {/* Root & Media Type Switchers (Local + Virtual Cloud Mounts) */}
          <div className="inline-flex flex-wrap items-center rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-xs">
            {(['output', 'input'] as const).map((r) => (
              <button
                key={r}
                type="button"
                onClick={() => {
                  setRootAlias(r);
                  setParentDir('');
                  if (r === 'input') setMediaType('video');
                  if (r === 'output') setMediaType('image');
                }}
                className={`rounded-md px-2.5 py-1 font-medium transition ${
                  rootAlias === r ? 'bg-white text-indigo-700 shadow-2xs' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {r}/
              </button>
            ))}
            {cloudMounts.map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => {
                  setRootAlias(m.root_alias);
                  setParentDir('');
                  setMediaType('image');
                }}
                title={`${m.provider.toUpperCase()} · ${m.bucket}${m.prefix ? '/' + m.prefix : ''} (Zero-Copy Virtual Catalog)`}
                className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 font-mono text-[11px] font-medium transition ${
                  rootAlias === m.root_alias ? 'bg-cyan-600 text-white shadow-2xs' : 'text-cyan-700 hover:bg-cyan-50'
                }`}
              >
                <Cloud className="h-3 w-3" />
                {m.root_alias}
              </button>
            ))}
          </div>

          <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-xs">
            {([
              ['image', 'Images'],
              ['video', 'Videos'],
              ['all', 'All'],
            ] as const).map(([val, label]) => (
              <button
                key={val}
                type="button"
                onClick={() => setMediaType(val)}
                className={`rounded-md px-2.5 py-1 font-medium transition ${
                  mediaType === val ? 'bg-white text-indigo-700 shadow-2xs' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          {/* Search Input */}
          <div className="relative min-w-[200px] flex-1">
            <Search className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
            <input
              type="text"
              value={searchInput}
              onChange={(e) => setSearchInput(e.target.value)}
              placeholder="Filter millions of indexed files by name or subfolder..."
              className="w-full rounded-lg border border-slate-200 bg-white py-1.5 pr-3 pl-8 text-xs text-slate-800 focus:border-indigo-400 focus:outline-none"
            />
          </div>

          {/* Sort */}
          <select
            value={sortBy}
            onChange={(e) => setSortBy(e.target.value as typeof sortBy)}
            className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700"
          >
            <option value="mtime_desc">Sort: Newest</option>
            <option value="id_asc">Sort: Indexed ID</option>
            <option value="size_desc">Sort: Largest</option>
            <option value="name_asc">Sort: Name A–Z</option>
          </select>

          {/* Sync vs Background Index */}
          <button
            type="button"
            disabled={scanning}
            onClick={() => runScan(false)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${scanning ? 'animate-spin' : ''}`} />
            Re-Index
          </button>

          <button
            type="button"
            disabled={scanning}
            onClick={() => runScan(true)}
            title="Queue a background streaming scan in the worker (recommended for 100k–1M+ files)"
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-50 px-3 py-1.5 text-xs font-semibold text-indigo-700 hover:bg-indigo-100 disabled:opacity-50"
          >
            <Zap className="h-3.5 w-3.5" />
            Bg Scan (1M+)
          </button>

          <button
            type="button"
            onClick={() => setCloudOpen((v) => !v)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-200 bg-cyan-50 px-3 py-1.5 text-xs font-semibold text-cyan-800 hover:bg-cyan-100"
          >
            <Cloud className="h-3.5 w-3.5" />
            Cloud S3 / MinIO ({cloudMounts.length})
          </button>

          <button
            type="button"
            onClick={() => setBatchOpen((v) => !v)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700"
          >
            <Sparkles className="h-3.5 w-3.5" />
            Batch Process Filter ({totalMatching.toLocaleString()})
          </button>
        </div>

        {/* Virtual S3 / MinIO / R2 Zero-Copy Cloud Mount Drawer */}
        {cloudOpen && (
          <div className="mt-3 space-y-3 rounded-xl border border-cyan-200 bg-cyan-50/50 p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <div className="text-xs font-semibold text-cyan-950">
                  Virtual S3 / MinIO Cloud Catalog — Zero-Copy Indexing &amp; Lazy WebP Thumbnails
                </div>
                <p className="text-[11px] text-cyan-800/80">
                  Mount S3, MinIO, Cloudflare R2, or a Local Bucket directory directly into <span className="font-semibold">{projectName}</span>. Object keys are indexed without downloading raw files; thumbnails are cached lazily on scroll.
                </p>
              </div>
              <button type="button" onClick={() => setCloudOpen(false)} className="text-xs font-medium text-cyan-800 underline">
                Close
              </button>
            </div>

            <div className="grid gap-2.5 sm:grid-cols-4">
              <div>
                <label className="mb-1 block text-[11px] font-medium text-slate-600">Mount Alias</label>
                <input
                  type="text"
                  value={cmAlias}
                  onChange={(e) => setCmAlias(e.target.value)}
                  placeholder="warehouse-s3"
                  className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] font-medium text-slate-600">Provider</label>
                <select
                  value={cmProvider}
                  onChange={(e) => setCmProvider(e.target.value as typeof cmProvider)}
                  className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                >
                  <option value="minio">MinIO / S3-Compatible</option>
                  <option value="s3">Amazon S3</option>
                  <option value="r2">Cloudflare R2</option>
                  <option value="local_bucket">Local Bucket Mirror (Offline / NAS)</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-[11px] font-medium text-slate-600">Bucket Name</label>
                <input
                  type="text"
                  value={cmBucket}
                  onChange={(e) => setCmBucket(e.target.value)}
                  placeholder="my-vision-dataset"
                  className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] font-medium text-slate-600">Optional Prefix</label>
                <input
                  type="text"
                  value={cmPrefix}
                  onChange={(e) => setCmPrefix(e.target.value)}
                  placeholder="cameras/line_01"
                  className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs"
                />
              </div>

              {cmProvider === 'local_bucket' ? (
                <div className="sm:col-span-3">
                  <label className="mb-1 block text-[11px] font-medium text-slate-600">Local / NAS Bucket Directory Path</label>
                  <input
                    type="text"
                    value={cmLocalDir}
                    onChange={(e) => setCmLocalDir(e.target.value)}
                    placeholder="/mnt/nas/vision-bucket"
                    className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs"
                  />
                </div>
              ) : (
                <>
                  <div>
                    <label className="mb-1 block text-[11px] font-medium text-slate-600">Endpoint URL</label>
                    <input
                      type="text"
                      value={cmEndpoint}
                      onChange={(e) => setCmEndpoint(e.target.value)}
                      placeholder="http://127.0.0.1:9000"
                      className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-[11px] font-medium text-slate-600">Region</label>
                    <input
                      type="text"
                      value={cmRegion}
                      onChange={(e) => setCmRegion(e.target.value)}
                      className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-[11px] font-medium text-slate-600">Access Key (Session Only)</label>
                    <input
                      type="password"
                      value={cmAccessKey}
                      onChange={(e) => setCmAccessKey(e.target.value)}
                      placeholder="Uses AWS_ACCESS_KEY_ID if blank"
                      className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-[11px] font-medium text-slate-600">Secret Key (Session Only)</label>
                    <input
                      type="password"
                      value={cmSecretKey}
                      onChange={(e) => setCmSecretKey(e.target.value)}
                      placeholder="Uses AWS_SECRET_ACCESS_KEY if blank"
                      className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs"
                    />
                  </div>
                </>
              )}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2">
              <button
                type="button"
                disabled={cmSaving || !cmAlias.trim() || !cmBucket.trim()}
                onClick={async () => {
                  setCmSaving(true);
                  try {
                    const created = await api.v3CreateCloudMount({
                      project_id: projectId,
                      alias: cmAlias.trim(),
                      provider: cmProvider,
                      bucket: cmBucket.trim(),
                      prefix: cmPrefix.trim(),
                      endpoint_url: cmProvider === 'local_bucket' ? '' : cmEndpoint.trim(),
                      region_name: cmRegion.trim() || 'us-east-1',
                      local_mirror_dir: cmProvider === 'local_bucket' ? cmLocalDir.trim() : null,
                    });
                    const mountId = String(created.mount.id);
                    const scan = await api.v3ScanCloudMount(mountId, {
                      media_type: 'all',
                      prune_deleted: true,
                      access_key: cmAccessKey.trim() || undefined,
                      secret_key: cmSecretKey.trim() || undefined,
                    });
                    await refreshCloudMounts();
                    setRootAlias(String(created.mount.root_alias));
                    setParentDir('');
                    setScanSummary(
                      `Mounted ${created.mount.root_alias} and zero-copy indexed ${Number(scan.scan.files_scanned).toLocaleString()} objects.`
                    );
                  } catch (err) {
                    onError?.(String(err));
                  } finally {
                    setCmSaving(false);
                  }
                }}
                className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-700 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-cyan-800 disabled:opacity-50"
              >
                <Cloud className="h-3.5 w-3.5" />
                {cmSaving ? 'Mounting & Indexing...' : 'Mount & Zero-Copy Scan Bucket'}
              </button>

              {cloudMounts.length > 0 && (
                <div className="flex flex-wrap items-center gap-1.5">
                  {cloudMounts.map((m) => (
                    <span
                      key={m.id}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-200 bg-white px-2 py-1 font-mono text-[11px] text-cyan-900"
                    >
                      {m.root_alias} ({m.bucket})
                      <button
                        type="button"
                        title={`Unmount ${m.root_alias}`}
                        onClick={async () => {
                          await api.v3DeleteCloudMount(m.id);
                          await refreshCloudMounts();
                          await refreshStatsAndFolders();
                        }}
                        className="text-slate-400 hover:text-rose-600"
                      >
                        <Trash2 className="h-3 w-3" />
                      </button>
                    </span>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}

        {scanSummary && (
          <div className="mt-3 rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs text-emerald-800">
            {scanSummary}
          </div>
        )}

        {/* Million-Scale Catalog-Backed Streaming Batch Drawer */}
        {batchOpen && (
          <div className="mt-3 rounded-xl border border-indigo-200 bg-indigo-50/60 p-4">
            <div className="mb-2 flex items-center justify-between">
              <div className="text-xs font-semibold text-indigo-950">
                Streaming Catalog Job — Processes all {totalMatching.toLocaleString()} matching {mediaType === 'video' ? 'videos' : 'images'} in O(1) RAM chunks (no JSON path limit)
              </div>
              <button type="button" onClick={() => setBatchOpen(false)} className="text-xs text-indigo-600 underline">
                Close
              </button>
            </div>
            <div className="grid gap-3 sm:grid-cols-4">
              <div>
                <label className="mb-1 block text-[11px] font-medium text-slate-600">Output Subfolder</label>
                <input
                  type="text"
                  value={batchOutDir}
                  onChange={(e) => setBatchOutDir(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-800"
                />
              </div>
              {mediaType !== 'video' && (
                <>
                  <div>
                    <label className="mb-1 block text-[11px] font-medium text-slate-600">Target Width</label>
                    <input
                      type="number"
                      value={batchWidth}
                      onChange={(e) => setBatchWidth(Number(e.target.value) || 640)}
                      className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-[11px] font-medium text-slate-600">Target Height</label>
                    <input
                      type="number"
                      value={batchHeight}
                      onChange={(e) => setBatchHeight(Number(e.target.value) || 640)}
                      className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800"
                    />
                  </div>
                </>
              )}
              <div>
                <label className="mb-1 block text-[11px] font-medium text-slate-600">Output Format</label>
                <select
                  value={batchFormat}
                  onChange={(e) => setBatchFormat(e.target.value as 'jpg' | 'png' | 'webp')}
                  className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800"
                >
                  <option value="webp">WebP (Compact)</option>
                  <option value="jpg">JPEG</option>
                  <option value="png">PNG</option>
                </select>
              </div>
            </div>
            <div className="mt-3 flex items-center gap-3">
              <button
                type="button"
                disabled={batchSubmitting || totalMatching === 0}
                onClick={submitCatalogBatch}
                className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
              >
                <Play className="h-3.5 w-3.5" />
                {batchSubmitting ? 'Queueing...' : `Queue Streaming Job (${totalMatching.toLocaleString()} items)`}
              </button>
              {batchNotice && <span className="text-xs font-medium text-emerald-700">{batchNotice}</span>}
            </div>
          </div>
        )}
      </section>

      {/* Main Layout: Folder Facets + Virtualized Infinite Grid */}
      <div className="grid gap-4 lg:grid-cols-12">
        {/* Folder Facets Sidebar */}
        <aside className="rounded-2xl border border-slate-200 bg-white p-4 shadow-2xs lg:col-span-3">
          <div className="mb-2.5 flex items-center justify-between">
            <h3 className="text-xs font-semibold tracking-wider text-slate-500 uppercase">Indexed Folders</h3>
            <span className="text-[11px] text-slate-400">{folders.length}</span>
          </div>
          <div className="max-h-[540px] space-y-1 overflow-y-auto pr-1">
            <button
              type="button"
              onClick={() => setParentDir('')}
              className={`flex w-full items-center justify-between rounded-lg px-2.5 py-1.5 text-left text-xs transition ${
                parentDir === '' ? 'bg-indigo-50 font-semibold text-indigo-700' : 'text-slate-600 hover:bg-slate-50'
              }`}
            >
              <span className="flex items-center gap-1.5 truncate">
                <FolderOpen className="h-3.5 w-3.5 shrink-0" />
                All ({rootAlias}/)
              </span>
              <span className="tabular-nums text-[11px]">{totalMatching.toLocaleString()}</span>
            </button>
            {folders.map((f) => (
              <button
                key={f.relative_dir}
                type="button"
                onClick={() => setParentDir(f.relative_dir)}
                className={`flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-left text-xs transition ${
                  parentDir === f.relative_dir
                    ? 'bg-indigo-50 font-semibold text-indigo-700'
                    : 'text-slate-600 hover:bg-slate-50'
                }`}
              >
                <span className="truncate font-mono text-[11px]" title={f.folder}>
                  {f.folder}
                </span>
                <span className="shrink-0 tabular-nums text-[11px] text-slate-400">{f.count.toLocaleString()}</span>
              </button>
            ))}
          </div>
        </aside>

        {/* Windowed Virtualized Grid */}
        <section className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-2xs lg:col-span-9">
          <div className="flex items-center justify-between border-b border-slate-100 px-4 py-3 text-xs text-slate-500">
            <span>
              Showing <strong className="text-slate-800">{items.length.toLocaleString()}</strong> of{' '}
              <strong className="text-slate-800">{totalMatching.toLocaleString()}</strong> matching assets
              {parentDir ? (
                <>
                  {' '}
                  in <code className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[11px]">{parentDir}</code>
                </>
              ) : null}
            </span>
            <span className="font-mono text-[11px] text-emerald-600">WebP Thumbnails · ETag 304</span>
          </div>

          {loading ? (
            <div className="flex h-[540px] items-center justify-center text-sm text-slate-400">
              Querying indexed catalog...
            </div>
          ) : items.length === 0 ? (
            <div className="flex h-[540px] flex-col items-center justify-center gap-3 p-8 text-center">
              <Database className="h-8 w-8 text-slate-300" />
              <div className="text-sm font-medium text-slate-700">No indexed {mediaType} assets found in {rootAlias}/</div>
              <p className="max-w-md text-xs text-slate-500">
                Click <strong>Re-Index</strong> (or <strong>Bg Scan (1M+)</strong> for huge folders) to stream-index media from disk into the SQLite WAL catalog.
              </p>
            </div>
          ) : (
            <div
              ref={scrollerRef}
              onScroll={handleScroll}
              className="relative h-[560px] overflow-y-auto p-4"
            >
              <div style={{ height: `${totalHeight}px`, position: 'relative' }}>
                <div
                  style={{
                    position: 'absolute',
                    top: `${startRow * ROW_HEIGHT}px`,
                    left: 0,
                    right: 0,
                    display: 'grid',
                    gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))`,
                    gap: '12px',
                  }}
                >
                  {visibleSlice.map((asset) => {
                    const thumbSrc =
                      asset.media_type === 'video'
                        ? api.v3PosterUrl(asset.root_alias, asset.relative_path, projectId, 360)
                        : api.v3ThumbnailUrl(asset.root_alias, asset.relative_path, projectId, 320);
                    return (
                      <button
                        key={asset.id}
                        type="button"
                        onClick={() => openAsset(asset)}
                        style={{ height: `${ROW_HEIGHT - 12}px` }}
                        className="group flex flex-col overflow-hidden rounded-xl border border-slate-200 bg-white text-left transition hover:border-indigo-400 hover:shadow-md"
                      >
                        <div className="relative h-[138px] w-full overflow-hidden bg-slate-900">
                          <img
                            src={thumbSrc}
                            alt={asset.name}
                            loading="lazy"
                            decoding="async"
                            className="h-full w-full object-cover transition duration-300 group-hover:scale-105"
                          />
                          <span className="absolute top-2 left-2 inline-flex items-center gap-1 rounded-md bg-slate-950/75 px-1.5 py-0.5 text-[10px] font-medium text-white backdrop-blur-xs">
                            {asset.media_type === 'video' ? <Film className="h-3 w-3 text-cyan-300" /> : <ImageIcon className="h-3 w-3 text-indigo-300" />}
                            {asset.extension.replace('.', '').toUpperCase()}
                          </span>
                          <span className="absolute right-2 bottom-2 rounded bg-slate-950/75 px-1.5 py-0.5 font-mono text-[10px] text-slate-200">
                            {fmtBytes(asset.size_bytes)}
                          </span>
                        </div>
                        <div className="flex flex-1 flex-col justify-center px-2.5 py-1.5">
                          <div className="truncate text-xs font-medium text-slate-800" title={asset.relative_path}>
                            {asset.name}
                          </div>
                          <div className="truncate font-mono text-[10px] text-slate-400">
                            {asset.parent_dir || '/'}
                          </div>
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>

              {hasMore && (
                <div className="py-4 text-center">
                  <button
                    type="button"
                    disabled={loadingMore}
                    onClick={loadNextPage}
                    className="rounded-lg border border-slate-200 bg-slate-50 px-4 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50"
                  >
                    {loadingMore ? 'Loading next keyset page...' : 'Load More Assets'}
                  </button>
                </div>
              )}
            </div>
          )}
        </section>
      </div>

      {/* Asset Preview & Cached FFprobe / 720p Web Proxy Modal */}
      {activeAsset && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-6 backdrop-blur-xs"
          onClick={() => setActiveAsset(null)}
        >
          <div
            className="w-full max-w-4xl overflow-hidden rounded-2xl border border-slate-700 bg-slate-900 text-slate-100 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-slate-800 px-5 py-3.5">
              <div className="min-w-0">
                <div className="truncate text-sm font-semibold">{activeAsset.name}</div>
                <div className="truncate font-mono text-[11px] text-slate-400">
                  {activeAsset.root_alias}/{activeAsset.relative_path} · {fmtBytes(activeAsset.size_bytes)}
                </div>
              </div>
              <button
                type="button"
                onClick={() => setActiveAsset(null)}
                className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="bg-black p-3">
              {activeAsset.media_type === 'video' ? (
                <video
                  key={`${activeAsset.id}-${useProxyStream}`}
                  controls
                  autoPlay
                  className="mx-auto max-h-[62vh] w-full rounded-lg"
                  src={
                    useProxyStream
                      ? api.v3ProxyUrl(activeAsset.root_alias, activeAsset.relative_path, projectId, 720)
                      : `/api/v1/media/preview?project_id=${encodeURIComponent(projectId)}&root_alias=${encodeURIComponent(activeAsset.root_alias)}&relative_path=${encodeURIComponent(activeAsset.relative_path)}`
                  }
                />
              ) : (
                <img
                  src={`/api/v1/media/preview?project_id=${encodeURIComponent(projectId)}&root_alias=${encodeURIComponent(activeAsset.root_alias)}&relative_path=${encodeURIComponent(activeAsset.relative_path)}`}
                  alt={activeAsset.name}
                  className="mx-auto max-h-[65vh] rounded-lg object-contain"
                />
              )}
            </div>

            {activeAsset.media_type === 'video' && (
              <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-800 px-5 py-3 text-xs">
                <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] text-slate-300">
                  {videoMeta ? (
                    <>
                      <span className={`rounded px-1.5 py-0.5 ${videoMeta.cache_hit ? 'bg-emerald-500/20 text-emerald-300' : 'bg-indigo-500/20 text-indigo-300'}`}>
                        {videoMeta.cache_hit ? 'FFPROBE CACHE HIT' : 'PROBED & CACHED'}
                      </span>
                      <span>
                        {videoMeta.metadata.width}×{videoMeta.metadata.height}
                      </span>
                      <span>{videoMeta.metadata.avg_fps?.toFixed(1) ?? '?'} fps</span>
                      <span>{videoMeta.metadata.duration_seconds?.toFixed(1) ?? '?'}s</span>
                      <span>{videoMeta.metadata.codec}</span>
                    </>
                  ) : (
                    <span className="text-slate-400">Loading cached ffprobe metadata...</span>
                  )}
                </div>
                <button
                  type="button"
                  onClick={() => setUseProxyStream((v) => !v)}
                  className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
                >
                  {useProxyStream ? 'Switch to Original Stream' : 'Play 720p Cached Web Proxy'}
                </button>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
