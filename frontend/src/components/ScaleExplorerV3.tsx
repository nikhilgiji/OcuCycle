import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowRight,
  BarChart3,
  Cloud,
  Copy,
  Database,
  Eye,
  Film,
  Filter,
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
import { CatalogOverlaySvg, SampleOverlayData } from './CatalogOverlaySvg';
import { InfoTooltip } from './InfoTooltip';
import { CatalogDrilldownSlice } from './PostTrainingAuditsPanel';
import { ServerBrowseModal } from './ServerBrowseModal';

function fmtBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

interface ScaleExplorerV3Props {
  projectId: string;
  projectName: string;
  drilldownFilter?: CatalogDrilldownSlice | null;
  onClearDrilldown?: () => void;
  onJobSubmitted?: () => void;
  onError?: (msg: string) => void;
}

const ROW_HEIGHT = 216;
const OVERSCAN_ROWS = 2;

export function ScaleExplorerV3({
  projectId,
  projectName,
  drilldownFilter = null,
  onClearDrilldown,
  onJobSubmitted,
  onError,
}: ScaleExplorerV3Props) {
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
  const [cmBucket, setCmBucket] = useState<string>('ocucycle-lake');
  const [cmPrefix, setCmPrefix] = useState<string>('');
  const [cmEndpoint, setCmEndpoint] = useState<string>('http://127.0.0.1:9000');
  const [cmRegion, setCmRegion] = useState<string>('us-east-1');
  const [cmLocalDir, setCmLocalDir] = useState<string>('');
  const [cmAccessKey, setCmAccessKey] = useState<string>('');
  const [cmSecretKey, setCmSecretKey] = useState<string>('');
  const [cmSaving, setCmSaving] = useState<boolean>(false);
  const [cmPickingDir, setCmPickingDir] = useState<boolean>(false);
  const [cmBrowseOpen, setCmBrowseOpen] = useState<boolean>(false);
  const [evictingCache, setEvictingCache] = useState<boolean>(false);
  const [mediaType, setMediaType] = useState<'image' | 'video' | 'all'>('image');
  const [sortBy, setSortBy] = useState<string>('mtime_desc');
  const [parentDir, setParentDir] = useState<string>('');
  const [searchInput, setSearchInput] = useState<string>('');
  const [debouncedQuery, setDebouncedQuery] = useState<string>('');

  // Stage 2: Embedded DuckDB Live Facets, NL-to-SQL Slice Bar, Overlays & Brain Quality State
  const [sidebarMode, setSidebarMode] = useState<'folders' | 'facets'>('folders');
  const [nlSqlInput, setNlSqlInput] = useState<string>('');
  const [activeNlSql, setActiveNlSql] = useState<string>('');
  const [compiledSql, setCompiledSql] = useState<string | null>(null);
  const [queryEngineLabel, setQueryEngineLabel] = useState<string>('SQLite WAL B-Tree cursor');
  const [facetSplit, setFacetSplit] = useState<string>('');
  const [facetLabelState, setFacetLabelState] = useState<string>('');
  const [facetClass, setFacetClass] = useState<string>('');
  const [facetBlur, setFacetBlur] = useState<string>('');
  const [facetBrightness, setFacetBrightness] = useState<string>('');
  const [facetResolution, setFacetResolution] = useState<string>('');
  const [facetBoxBucket, setFacetBoxBucket] = useState<string>('');
  const [facetErrorType, setFacetErrorType] = useState<string>('');
  const [facets, setFacets] = useState<{
    splits: { label: string; count: number }[];
    label_states: { label: string; count: number }[];
    blur_buckets: { label: string; count: number }[];
    brightness_buckets: { label: string; count: number }[];
    resolution_buckets: { label: string; count: number }[];
    box_buckets: { label: string; count: number }[];
    classes: { label: string; count: number }[];
    error_types: { label: string; count: number }[];
  } | null>(null);
  const [duckOffset, setDuckOffset] = useState<number>(0);

  // GT / Model A / Model B Overlay Controls & Auto-Quality Scoring
  const [overlayBarOpen, setOverlayBarOpen] = useState<boolean>(false);
  const [evalRuns, setEvalRuns] = useState<any[]>([]);
  const [showGtOverlay, setShowGtOverlay] = useState<boolean>(true);
  const [overlayRunAId, setOverlayRunAId] = useState<string>('');
  const [overlayRunBId, setOverlayRunBId] = useState<string>('');
  const [overlayMinConf, setOverlayMinConf] = useState<number>(0.25);
  const [overlayColorByMatch, setOverlayColorByMatch] = useState<boolean>(true);
  const [overlaysMap, setOverlaysMap] = useState<Record<string, SampleOverlayData>>({});
  const [scoringQuality, setScoringQuality] = useState<boolean>(false);
  const [autoScoreOnScan, setAutoScoreOnScan] = useState<boolean>(false);
  const [lightboxImgDims, setLightboxImgDims] = useState<{ w: number; h: number } | null>(null);

  // Stage 2 Wave 2B: Zero-Shot CLIP/SigLIP Text-to-Image Search & Click-Box Object/Patch Similarity Search
  const [textSearchInput, setTextSearchInput] = useState<string>('');
  const [textSearchBusy, setTextSearchBusy] = useState<boolean>(false);
  const [textSearchResult, setTextSearchResult] = useState<{
    query_text: string;
    backend_used: string;
    index_backend: string;
    search_ms: number;
    results: { id: number; root_alias: string; relative_path: string; cosine_similarity: number; match_reason?: string }[];
  } | null>(null);
  const [patchSearchBusy, setPatchSearchBusy] = useState<boolean>(false);
  const [patchSearchState, setPatchSearchState] = useState<{
    label: string;
    box_xyxy: [number, number, number, number];
    search_ms: number;
    patches_searched: number;
    images_searched: number;
    results: { match_type: string; root_alias: string; relative_path: string; label: string; box_xyxy: [number, number, number, number] | null; cosine_similarity: number }[];
  } | null>(null);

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
  const [batchJobState, setBatchJobState] = useState<{
    id: string;
    status: string;
    progressCurrent: number;
    progressTotal: number;
    outputDir: string;
    errorMessage?: string | null;
  } | null>(null);
  const [openingBatchOutput, setOpeningBatchOutput] = useState<boolean>(false);
  const mountedRef = useRef<boolean>(true);
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  // Asset Lightbox / Cached Video Probe Preview
  const [activeAsset, setActiveAsset] = useState<V3CatalogAsset | null>(null);
  const [videoMeta, setVideoMeta] = useState<{ cache_hit: boolean; metadata: VideoMetadata } | null>(null);
  const [useProxyStream, setUseProxyStream] = useState<boolean>(false);

  // Right-click Context Menu for single-asset actions (Reveal in Root Directory, Copy Path, Inspect)
  const [contextMenu, setContextMenu] = useState<{ x: number; y: number; asset: V3CatalogAsset } | null>(null);
  const [actionToast, setActionToast] = useState<string | null>(null);

  // Stabilize parent callbacks via refs so parent polling re-renders NEVER reset scroll or re-fetch page 1!
  const onErrorRef = useRef(onError);
  onErrorRef.current = onError;
  const onJobSubmittedRef = useRef(onJobSubmitted);
  onJobSubmittedRef.current = onJobSubmitted;

  const showToast = useCallback((msg: string) => {
    setActionToast(msg);
    window.setTimeout(() => {
      setActionToast((prev) => (prev === msg ? null : prev));
    }, 3600);
  }, []);

  useEffect(() => {
    if (!contextMenu) return;
    const close = () => setContextMenu(null);
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setContextMenu(null);
    };
    window.addEventListener('click', close);
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('click', close);
      window.removeEventListener('keydown', onKey);
    };
  }, [contextMenu]);

  // Windowed Virtualizer state (mounts only visible rows even with 100k+ loaded items)
  const scrollerRef = useRef<HTMLDivElement | null>(null);
  const [scrollTop, setScrollTop] = useState<number>(0);
  const [viewportWidth, setViewportWidth] = useState<number>(1200);
  const [viewportHeight, setViewportHeight] = useState<number>(640);

  useEffect(() => {
    const id = window.setTimeout(() => setDebouncedQuery(searchInput.trim()), 220);
    return () => window.clearTimeout(id);
  }, [searchInput]);

  useEffect(() => {
    const el = scrollerRef.current;
    if (!el) return;
    const updateSize = () => {
      setViewportWidth(el.clientWidth || 1200);
      setViewportHeight(el.clientHeight || 640);
    };
    updateSize();
    const ro = new ResizeObserver(updateSize);
    ro.observe(el);
    return () => ro.disconnect();
  }, [items.length, loading]);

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

  const refreshEvalRuns = useCallback(async () => {
    try {
      const res = await api.v3AnalyticsEvalRuns(projectId);
      setEvalRuns(res.items);
    } catch {
      setEvalRuns([]);
    }
  }, [projectId]);

  useEffect(() => {
    refreshEvalRuns();
  }, [refreshEvalRuns]);

  // Apply drilldown slice when arriving from Model Evaluation TP/FP/FN / TIDE / Slice Matrix
  useEffect(() => {
    if (!drilldownFilter) return;
    setRootAlias('output');
    setMediaType('image');
    setParentDir('');
    setOverlayBarOpen(true);
    setShowGtOverlay(true);
    setOverlayColorByMatch(true);
    if (drilldownFilter.runAId) setOverlayRunAId(drilldownFilter.runAId);
    if (drilldownFilter.runBId) setOverlayRunBId(drilldownFilter.runBId);
  }, [drilldownFilter]);

  const useDuckDbEngine = Boolean(
    activeNlSql ||
      facetSplit ||
      facetLabelState ||
      facetClass ||
      facetBlur ||
      facetBrightness ||
      facetResolution ||
      facetBoxBucket ||
      facetErrorType ||
      drilldownFilter ||
      sidebarMode === 'facets' ||
      !['mtime_desc', 'id_asc', 'size_desc', 'name_asc'].includes(sortBy)
  );

  const activeFacetCount = [
    facetSplit,
    facetLabelState,
    facetClass,
    facetBlur,
    facetBrightness,
    facetResolution,
    facetBoxBucket,
    facetErrorType,
    activeNlSql,
  ].filter(Boolean).length;

  const clearAllDuckFilters = () => {
    setFacetSplit('');
    setFacetLabelState('');
    setFacetClass('');
    setFacetBlur('');
    setFacetBrightness('');
    setFacetResolution('');
    setFacetBoxBucket('');
    setFacetErrorType('');
    setNlSqlInput('');
    setActiveNlSql('');
    setCompiledSql(null);
    onClearDrilldown?.();
  };

  const loadFirstPage = useCallback(async () => {
    setLoading(true);
    try {
      if (useDuckDbEngine && !rootAlias.startsWith('s3:')) {
        const res = await api.v3AnalyticsFacets({
          project_id: projectId,
          root_alias: rootAlias,
          media_type: mediaType,
          parent_dir: parentDir,
          q: debouncedQuery,
          nl_or_sql: activeNlSql,
          split: facetSplit,
          label_state: facetLabelState,
          class_name: facetClass,
          blur_bucket: facetBlur,
          brightness_bucket: facetBrightness,
          resolution_bucket: facetResolution,
          box_bucket: facetBoxBucket,
          run_id: overlayRunBId || overlayRunAId || null,
          error_type: facetErrorType,
          relative_paths: drilldownFilter ? drilldownFilter.paths : null,
          sort_by: sortBy,
          limit: 120,
          offset: 0,
        });
        setItems(res.items as V3CatalogAsset[]);
        setNextCursor(null);
        setDuckOffset(res.items.length);
        setHasMore(res.has_more);
        setTotalMatching(res.total_matching);
        setLastQueryMs(res.query_ms);
        setFacets(res.facets);
        setCompiledSql(res.compiled_sql);
        setQueryEngineLabel('DuckDB · Arrow · Read-Only OLAP');
      } else {
        const res = await api.v3CatalogAssets({
          project_id: projectId,
          root_alias: rootAlias,
          media_type: mediaType,
          parent_dir: parentDir,
          q: debouncedQuery,
          sort_by: sortBy as 'id_asc' | 'mtime_desc' | 'size_desc' | 'name_asc',
          limit: 120,
          auto_scan_if_empty: !rootAlias.startsWith('s3:'),
        });
        setItems(res.items);
        setNextCursor(res.next_cursor);
        setHasMore(res.has_more);
        setTotalMatching(res.total_matching ?? res.count);
        setLastQueryMs(res.query_ms);
        setCompiledSql(null);
        setQueryEngineLabel('O(log N) SQLite WAL B-Tree cursor');
      }
      if (scrollerRef.current) scrollerRef.current.scrollTop = 0;
      setScrollTop(0);
    } catch (err) {
      onErrorRef.current?.(`Catalog query failed: ${String(err)}`);
    } finally {
      setLoading(false);
    }
  }, [
    useDuckDbEngine,
    projectId,
    rootAlias,
    mediaType,
    parentDir,
    debouncedQuery,
    activeNlSql,
    facetSplit,
    facetLabelState,
    facetClass,
    facetBlur,
    facetBrightness,
    facetResolution,
    facetBoxBucket,
    facetErrorType,
    overlayRunAId,
    overlayRunBId,
    drilldownFilter,
    sortBy,
  ]);

  const loadNextPage = useCallback(async () => {
    if (!hasMore || loadingMore || loading) return;
    if (!useDuckDbEngine && !nextCursor) return;
    setLoadingMore(true);
    try {
      if (useDuckDbEngine && !rootAlias.startsWith('s3:')) {
        const res = await api.v3AnalyticsFacets({
          project_id: projectId,
          root_alias: rootAlias,
          media_type: mediaType,
          parent_dir: parentDir,
          q: debouncedQuery,
          nl_or_sql: activeNlSql,
          split: facetSplit,
          label_state: facetLabelState,
          class_name: facetClass,
          blur_bucket: facetBlur,
          brightness_bucket: facetBrightness,
          resolution_bucket: facetResolution,
          box_bucket: facetBoxBucket,
          run_id: overlayRunBId || overlayRunAId || null,
          error_type: facetErrorType,
          relative_paths: drilldownFilter ? drilldownFilter.paths : null,
          sort_by: sortBy,
          limit: 120,
          offset: duckOffset,
        });
        setItems((prev) => [...prev, ...(res.items as V3CatalogAsset[])]);
        setDuckOffset((prev) => prev + res.items.length);
        setHasMore(res.has_more);
        setLastQueryMs(res.query_ms);
      } else {
        const res = await api.v3CatalogAssets({
          project_id: projectId,
          root_alias: rootAlias,
          media_type: mediaType,
          parent_dir: parentDir,
          q: debouncedQuery,
          sort_by: sortBy as 'id_asc' | 'mtime_desc' | 'size_desc' | 'name_asc',
          cursor: nextCursor || undefined,
          limit: 120,
        });
        setItems((prev) => [...prev, ...res.items]);
        setNextCursor(res.next_cursor);
        setHasMore(res.has_more);
        setLastQueryMs(res.query_ms);
      }
    } catch (err) {
      onErrorRef.current?.(`Failed loading next page: ${String(err)}`);
    } finally {
      setLoadingMore(false);
    }
  }, [
    hasMore,
    nextCursor,
    duckOffset,
    loadingMore,
    loading,
    useDuckDbEngine,
    projectId,
    rootAlias,
    mediaType,
    parentDir,
    debouncedQuery,
    activeNlSql,
    facetSplit,
    facetLabelState,
    facetClass,
    facetBlur,
    facetBrightness,
    facetResolution,
    facetBoxBucket,
    facetErrorType,
    overlayRunAId,
    overlayRunBId,
    drilldownFilter,
    sortBy,
  ]);

  useEffect(() => {
    loadFirstPage();
    refreshStatsAndFolders();
  }, [loadFirstPage, refreshStatsAndFolders]);

  const revealAssetInRoot = async (asset: V3CatalogAsset) => {
    setContextMenu(null);
    try {
      const res = await api.revealPath({
        project_id: projectId,
        root_alias: asset.root_alias,
        relative_path: asset.relative_path,
      });
      if (res.opened) {
        showToast(`Revealed in root folder: ${res.absolute_path}`);
      } else {
        try {
          await navigator.clipboard.writeText(res.absolute_path);
          showToast(`Path copied (${res.mode} mode): ${res.absolute_path}`);
        } catch {
          showToast(`Location: ${res.absolute_path}`);
        }
      }
    } catch (err) {
      onErrorRef.current?.(`Could not reveal path: ${String(err)}`);
    }
  };

  const copyAssetPath = async (text: string, label: string) => {
    setContextMenu(null);
    try {
      await navigator.clipboard.writeText(text);
      showToast(`Copied ${label}: ${text}`);
    } catch {
      showToast(`${label}: ${text}`);
    }
  };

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
        onJobSubmittedRef.current?.();
        return;
      }
      const res = await api.v3CatalogScan({
        project_id: projectId,
        root_alias: rootAlias,
        media_type: 'all',
        background,
      });
      if (res.mode === 'background' && res.job) {
        const jobId = res.job.id;
        setScanSummary(`Background scan ${jobId.slice(0, 8)} running across ${rootAlias}/ — updating counts automatically...`);
        onJobSubmittedRef.current?.();
        // Poll the durable job so counts and pruned deletions refresh automatically on the very first click
        const startedAt = Date.now();
        let completedScan: Record<string, any> | null = null;
        let fellBackToSync = false;
        while (Date.now() - startedAt < 180_000) {
          await new Promise((r) => window.setTimeout(r, 400));
          const poll = await api.job(jobId);
          const j = poll.job;
          if (j.status === 'completed') {
            completedScan = (j.result as Record<string, any>) || {};
            break;
          }
          if (j.status === 'failed' || j.status === 'cancelled') {
            throw new Error(j.error_message || `Background scan ${j.status}`);
          }
          if (j.status === 'running' && (j.progress_current ?? 0) > 0) {
            setScanSummary(
              `Background scan ${jobId.slice(0, 8)} indexing... ${Number(j.progress_current).toLocaleString()} files scanned`
            );
          }
          // If no external worker process picked up the queued job within 3.5s, seamlessly fall back to streaming sync scan
          if (j.status === 'queued' && Date.now() - startedAt > 3500) {
            await api.cancelJob(jobId).catch(() => {});
            const syncRes = await api.v3CatalogScan({
              project_id: projectId,
              root_alias: rootAlias,
              media_type: 'all',
              background: false,
            });
            completedScan = (syncRes.scan as Record<string, any>) || {};
            fellBackToSync = true;
            break;
          }
        }
        if (completedScan) {
          const scanned = Number(completedScan.files_scanned ?? 0).toLocaleString();
          const added = Number(completedScan.files_added ?? 0).toLocaleString();
          const removed = Number(completedScan.files_removed ?? 0).toLocaleString();
          const rate = Number(completedScan.rate_files_per_sec ?? 0).toLocaleString();
          setScanSummary(
            `${fellBackToSync ? 'Streaming scan' : 'Background scan'} complete: ${scanned} files (+${added} added, -${removed} pruned) at ${rate} files/sec.`
          );
          await loadFirstPage();
          await refreshStatsAndFolders();
          onJobSubmittedRef.current?.();
        }
      } else if (res.scan) {
        setScanSummary(
          `Indexed ${res.scan.files_scanned.toLocaleString()} files (+${res.scan.files_added} added, -${res.scan.files_removed} pruned) at ${res.scan.rate_files_per_sec.toLocaleString()} files/sec.`
        );
        await loadFirstPage();
        await refreshStatsAndFolders();
        if (autoScoreOnScan && !rootAlias.startsWith('s3:')) {
          api.v3AnalyticsScoreQuality({ project_id: projectId, root_alias: rootAlias, background: true }).catch(() => {});
        }
        onJobSubmittedRef.current?.();
      }
    } catch (err) {
      onErrorRef.current?.(`Catalog scan failed: ${String(err)}`);
    } finally {
      setScanning(false);
    }
  };

  const submitCatalogBatch = async () => {
    setBatchSubmitting(true);
    setBatchNotice(null);
    setBatchJobState(null);
    const outDir = batchOutDir.trim() || (mediaType === 'video' ? 'v3_batch_frames' : 'v3_batch_resized');
    try {
      let jobId = '';
      let matchedTotal = totalMatching;
      if (mediaType === 'video') {
        const res = await api.v3CatalogBatchExtract({
          project_id: projectId,
          input_root_alias: rootAlias,
          output_root_alias: 'output',
          output_relative_dir: outDir,
          parent_dir: parentDir,
          q: debouncedQuery,
          mode: 'every_nth',
          every_nth: 15,
          image_format: batchFormat,
        });
        jobId = res.job.id;
        matchedTotal = res.matched_total;
        setBatchNotice(`Queued streaming video extraction across ${matchedTotal.toLocaleString()} videos (Job ${jobId.slice(0, 8)}).`);
      } else {
        const res = await api.v3CatalogBatchTransform({
          project_id: projectId,
          input_root_alias: rootAlias,
          output_root_alias: 'output',
          output_relative_dir: outDir,
          parent_dir: parentDir,
          q: debouncedQuery,
          resize_mode: 'letterbox',
          width: batchWidth,
          height: batchHeight,
          output_format: batchFormat,
          chunk_size: 250,
        });
        jobId = res.job.id;
        matchedTotal = res.matched_total;
        setBatchNotice(`Streaming transform running across ${matchedTotal.toLocaleString()} images in O(1) RAM chunks (Job ${jobId.slice(0, 8)}).`);
      }
      onJobSubmittedRef.current?.();
      setBatchJobState({
        id: jobId,
        status: 'queued',
        progressCurrent: 0,
        progressTotal: matchedTotal,
        outputDir: outDir,
      });

      // Live inline polling so the user watches progress right inside the drawer and can jump straight to outputs
      const startedAt = Date.now();
      while (mountedRef.current && Date.now() - startedAt < 600_000) {
        await new Promise((r) => window.setTimeout(r, 450));
        if (!mountedRef.current) break;
        const poll = await api.job(jobId);
        const j = poll.job;
        const pCur = Number(j.progress_current ?? 0);
        const pTot = Number(j.progress_total || matchedTotal || 0);
        setBatchJobState({
          id: jobId,
          status: j.status,
          progressCurrent: j.status === 'completed' && pTot > 0 ? pTot : pCur,
          progressTotal: pTot,
          outputDir: outDir,
          errorMessage: j.error_message,
        });
        if (j.status === 'completed') {
          setBatchNotice(`Completed streaming job ${jobId.slice(0, 8)} → output/${outDir}/`);
          onJobSubmittedRef.current?.();
          await refreshStatsAndFolders();
          break;
        }
        if (j.status === 'failed' || j.status === 'cancelled') {
          setBatchNotice(`Batch job ${jobId.slice(0, 8)} ${j.status}${j.error_message ? `: ${j.error_message}` : ''}.`);
          break;
        }
      }
    } catch (err) {
      onErrorRef.current?.(`Batch submit failed: ${String(err)}`);
    } finally {
      if (mountedRef.current) setBatchSubmitting(false);
    }
  };

  const openBatchOutputInCatalog = async (outputSubdir: string) => {
    const cleanDir = outputSubdir.replace(/^\/+|\/+$/g, '');
    setOpeningBatchOutput(true);
    try {
      await api.v3CatalogScan({
        project_id: projectId,
        root_alias: 'output',
        media_type: 'all',
        relative_dir: cleanDir,
        background: false,
      });
      setRootAlias('output');
      setMediaType('image');
      setSearchInput('');
      setDebouncedQuery('');
      setParentDir(cleanDir);
      setBatchOpen(false);
      await refreshStatsAndFolders();
      showToast(`Opened output/${cleanDir}/ in Dataset Catalog`);
    } catch (err) {
      onErrorRef.current?.(`Could not open output folder: ${String(err)}`);
    } finally {
      setOpeningBatchOutput(false);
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

  // Full count across the active rootAlias (never shrinks to a single selected subfolder!)
  const rootTotalCount = useMemo(() => {
    if (folders.length > 0) {
      return folders.reduce((sum, f) => sum + Number(f.count || 0), 0);
    }
    return totalMatching;
  }, [folders, totalMatching]);

  // Virtualization math — adapt dynamically across laptops, 1440p, and 4K/ultrawide screens
  const columns = useMemo(() => {
    return Math.max(2, Math.min(8, Math.floor((viewportWidth + 12) / 225)));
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

  // Batch-fetch GT + Model A + Model B overlays cleanly for the visible viewport slice (zero N+1 calls)
  const visibleOverlayKey = useMemo(
    () => visibleSlice.map((a) => a.relative_path).join('|'),
    [visibleSlice]
  );

  useEffect(() => {
    const wantsOverlays = showGtOverlay || Boolean(overlayRunAId) || Boolean(overlayRunBId);
    if (!wantsOverlays || visibleSlice.length === 0 || rootAlias.startsWith('s3:')) {
      if (!wantsOverlays) setOverlaysMap({});
      return;
    }
    let cancelled = false;
    api
      .v3AnalyticsBatchOverlays({
        project_id: projectId,
        relative_paths: visibleSlice.map((a) => a.relative_path),
        run_a_id: overlayRunAId || null,
        run_b_id: overlayRunBId || null,
        include_gt: showGtOverlay,
        min_confidence: overlayMinConf,
      })
      .then((res) => {
        if (!cancelled) {
          setOverlaysMap((prev) => ({ ...prev, ...res.overlays }));
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [projectId, rootAlias, visibleOverlayKey, showGtOverlay, overlayRunAId, overlayRunBId, overlayMinConf]);

  const runQualityScoring = async () => {
    setScoringQuality(true);
    try {
      const res = await api.v3AnalyticsScoreQuality({
        project_id: projectId,
        root_alias: rootAlias,
        run_id: overlayRunBId || overlayRunAId || null,
        background: false,
      });
      if (res.quality) {
        showToast(
          `Scored ${Number(res.quality.scored_count).toLocaleString()} images (Blur, Brightness, Uniqueness, Hardness, Mistakenness · ${res.quality.duplicate_clusters} dup clusters) in ${res.quality.elapsed_seconds}s`
        );
        setSidebarMode('facets');
        await loadFirstPage();
      }
    } catch (err) {
      onErrorRef.current?.(`Quality auto-scoring failed: ${String(err)}`);
    } finally {
      setScoringQuality(false);
    }
  };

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
          <div className="mt-0.5 text-[11px] text-slate-500">{queryEngineLabel}</div>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-2xs">
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span>Sharded WebP Cache</span>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                disabled={evictingCache}
                title="Enforce global OCUCYCLE_CACHE_MAX_GB LRU disk quota now"
                onClick={async () => {
                  setEvictingCache(true);
                  try {
                    const res = await api.v3CatalogCacheEvict();
                    await refreshStatsAndFolders();
                    showToast(
                      res.eviction.evicted_files > 0
                        ? `LRU evicted ${res.eviction.evicted_files} file(s), freed ${fmtBytes(res.eviction.freed_bytes)}`
                        : `Cache within quota (${fmtBytes(res.cache.total_cache_bytes)} / ${res.cache.cache_max_gb ?? 10} GB)`
                    );
                  } catch (err) {
                    onErrorRef.current?.(`Cache compaction failed: ${String(err)}`);
                  } finally {
                    setEvictingCache(false);
                  }
                }}
                className="rounded border border-slate-200 bg-slate-50 px-1.5 py-0.5 text-[10px] font-medium text-slate-600 transition hover:border-violet-300 hover:text-violet-700 disabled:opacity-50"
              >
                {evictingCache ? 'LRU...' : 'LRU Check'}
              </button>
              <HardDrive className="h-4 w-4 text-violet-500" />
            </div>
          </div>
          <div className="mt-1.5 flex items-baseline gap-1.5">
            <span className="text-2xl font-bold tabular-nums text-slate-900">
              {fmtBytes(stats?.cache.total_cache_bytes ?? 0)}
            </span>
            {stats?.cache.cache_max_gb ? (
              <span className="text-xs font-normal text-slate-400">
                / {stats.cache.cache_max_gb} GB
              </span>
            ) : null}
          </div>
          <div className="mt-0.5 text-[11px] text-slate-500">
            {(stats?.cache.thumbnail_files ?? 0).toLocaleString()} thumbs · {(stats?.cache.poster_files ?? 0).toLocaleString()} posters · {(stats?.cache.proxy_files ?? 0).toLocaleString()} proxies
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

          {/* Sort (Classic + Brain Quality + Error Counts) */}
          <select
            value={sortBy}
            onChange={(e) => setSortBy(e.target.value)}
            className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700"
          >
            <option value="mtime_desc">Sort: Newest</option>
            <option value="id_asc">Sort: Indexed ID</option>
            <option value="size_desc">Sort: Largest</option>
            <option value="name_asc">Sort: Name A–Z</option>
            <option value="uniqueness_desc">Brain: Most Unique</option>
            <option value="hardness_desc">Brain: Hardest</option>
            <option value="mistakenness_desc">Brain: Likely Mislabeled</option>
            <option value="blur_asc">Quality: Blurriest First</option>
            <option value="brightness_asc">Quality: Darkest First</option>
            <option value="fn_desc">Eval: Most False Negatives</option>
            <option value="fp_desc">Eval: Most False Positives</option>
          </select>

          <button
            type="button"
            onClick={() => setOverlayBarOpen((v) => !v)}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-semibold transition ${
              overlayBarOpen || overlayRunAId || overlayRunBId
                ? 'border-emerald-300 bg-emerald-50 text-emerald-800'
                : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
            }`}
          >
            <Layers className="h-3.5 w-3.5" />
            Overlays &amp; Quality
          </button>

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

        {/* Stage 2: Natural-Language & Read-Only DuckDB SQL Slice Bar + Zero-Shot Text-to-Image Search */}
        <div className="mt-2.5 grid gap-2 lg:grid-cols-12">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              setActiveNlSql(nlSqlInput.trim());
            }}
            className="flex flex-wrap items-center gap-2 rounded-xl border border-slate-200/80 bg-slate-50/70 px-3 py-2 lg:col-span-7"
          >
            <span className="inline-flex shrink-0 items-center gap-1 rounded-md bg-indigo-100 px-2 py-0.5 font-mono text-[10px] font-bold text-indigo-800">
              <Filter className="h-3 w-3" /> DuckDB NL / SQL
            </span>
            <input
              type="text"
              value={nlSqlInput}
              onChange={(e) => setNlSqlInput(e.target.value)}
              placeholder='Natural language or SQL: "dark images with blur < 25", "false negatives"'
              className="min-w-[180px] flex-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 font-mono text-xs text-slate-800 focus:border-indigo-400 focus:outline-none"
            />
            <button
              type="submit"
              className="rounded-lg bg-slate-900 px-3 py-1 text-xs font-semibold text-white hover:bg-slate-800"
            >
              Run Slice
            </button>
            {(activeFacetCount > 0 || drilldownFilter) && (
              <button
                type="button"
                onClick={clearAllDuckFilters}
                className="rounded-lg border border-rose-200 bg-rose-50 px-2.5 py-1 text-xs font-semibold text-rose-700 hover:bg-rose-100"
              >
                Clear
              </button>
            )}
            {compiledSql && (
              <span className="truncate rounded bg-slate-900 px-2 py-0.5 font-mono text-[10px] text-emerald-300" title={compiledSql}>
                WHERE {compiledSql}
              </span>
            )}
          </form>

          <form
            onSubmit={async (e) => {
              e.preventDefault();
              const q = textSearchInput.trim();
              if (!q) {
                setTextSearchResult(null);
                return;
              }
              setTextSearchBusy(true);
              try {
                const res = await api.v3SimilarityTextSearch({
                  project_id: projectId,
                  query_text: q,
                  top_k: 24,
                });
                setTextSearchResult(res);
              } catch (err) {
                onErrorRef.current?.(String(err));
              } finally {
                setTextSearchBusy(false);
              }
            }}
            className="flex flex-wrap items-center gap-2 rounded-xl border border-cyan-200/80 bg-cyan-50/50 px-3 py-2 lg:col-span-5"
          >
            <span className="inline-flex shrink-0 items-center gap-1 rounded-md bg-cyan-100 px-2 py-0.5 font-mono text-[10px] font-bold text-cyan-900">
              <Sparkles className="h-3 w-3" /> CLIP Text Search
            </span>
            <input
              type="text"
              value={textSearchInput}
              onChange={(e) => setTextSearchInput(e.target.value)}
              placeholder='Visual prompt: "red car", "dark night", "pedestrian"'
              className="min-w-[150px] flex-1 rounded-lg border border-cyan-200 bg-white px-2.5 py-1 text-xs text-slate-800 focus:border-cyan-500 focus:outline-none"
            />
            <button
              type="submit"
              disabled={textSearchBusy}
              className="rounded-lg bg-cyan-600 px-3 py-1 text-xs font-semibold text-white hover:bg-cyan-700 disabled:opacity-50"
            >
              {textSearchBusy ? '...' : 'Search'}
            </button>
            {textSearchResult && (
              <button
                type="button"
                onClick={() => {
                  setTextSearchResult(null);
                  setTextSearchInput('');
                }}
                className="rounded-lg border border-cyan-300 bg-white px-2 py-1 text-[11px] font-semibold text-cyan-800 hover:bg-cyan-50"
              >
                ×
              </button>
            )}
          </form>
        </div>

        {/* Zero-Shot Text-to-Image Visual Match Strip */}
        {textSearchResult && (
          <div className="mt-2.5 rounded-xl border border-cyan-200 bg-cyan-50/40 p-3">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-semibold text-cyan-950">
                  Visual Text Matches for &ldquo;{textSearchResult.query_text}&rdquo; ({textSearchResult.results.length})
                </span>
                <span className="rounded bg-white px-2 py-0.5 font-mono text-[10px] text-cyan-800 ring-1 ring-cyan-200">
                  {textSearchResult.backend_used} · {textSearchResult.index_backend} · {textSearchResult.search_ms} ms
                </span>
              </div>
              <button
                type="button"
                onClick={() => setTextSearchResult(null)}
                className="text-[11px] font-semibold text-cyan-800 hover:underline"
              >
                Close Matches
              </button>
            </div>
            {textSearchResult.results.length === 0 ? (
              <p className="text-xs text-slate-500">No visual or metadata matches above threshold.</p>
            ) : (
              <div className="flex gap-2.5 overflow-x-auto pb-1">
                {textSearchResult.results.slice(0, 16).map((hit) => (
                  <button
                    key={`${hit.id}-${hit.relative_path}`}
                    type="button"
                    onClick={() => {
                      const existing = items.find((it) => it.relative_path === hit.relative_path);
                      if (existing) {
                        openAsset(existing);
                      } else {
                        setActiveAsset({
                          id: hit.id,
                          project_id: projectId,
                          root_alias: hit.root_alias,
                          relative_path: hit.relative_path,
                          parent_dir: hit.relative_path.includes('/') ? hit.relative_path.slice(0, hit.relative_path.lastIndexOf('/')) : '',
                          name: hit.relative_path.split('/').pop() || hit.relative_path,
                          media_type: 'image',
                          extension: `.${hit.relative_path.split('.').pop() || 'jpg'}`,
                          size_bytes: 0,
                          mtime: 0,
                          mtime_ns: 0,
                          width: null,
                          height: null,
                          duration_seconds: null,
                          avg_fps: null,
                          codec: null,
                          nb_frames: null,
                          metadata_cached: false,
                        });
                      }
                    }}
                    className="w-32 shrink-0 overflow-hidden rounded-lg border border-cyan-200 bg-white text-left transition hover:border-cyan-500"
                  >
                    <img
                      src={api.v3ThumbnailUrl(hit.root_alias, hit.relative_path, projectId, 180)}
                      alt={hit.relative_path}
                      className="h-20 w-full object-cover"
                    />
                    <div className="px-1.5 py-1 font-mono text-[10px]">
                      <div className="flex items-center justify-between gap-1">
                        <span className="truncate text-slate-700">{hit.relative_path.split('/').pop()}</span>
                        <span className="font-bold text-emerald-600">{(hit.cosine_similarity * 100).toFixed(0)}%</span>
                      </div>
                      {hit.match_reason && <div className="truncate text-[9px] text-slate-400">{hit.match_reason}</div>}
                    </div>
                  </button>
                ))}
              </div>
            )}
          </div>
        )}

        {/* Active TP/FP/FN Drill-Down Banner (when clicked from Model Evaluation) */}
        {drilldownFilter && (
          <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-indigo-300 bg-indigo-50 px-3.5 py-2 text-xs text-indigo-900">
            <span>
              <strong>Eval Drill-Down Active:</strong> {drilldownFilter.label} ({drilldownFilter.paths.length} exact samples)
            </span>
            <button
              type="button"
              onClick={() => onClearDrilldown?.()}
              className="rounded-md bg-white px-2.5 py-0.5 text-[11px] font-semibold text-indigo-700 ring-1 ring-indigo-200 hover:bg-indigo-100"
            >
              Exit Drill-Down
            </button>
          </div>
        )}

        {/* Stage 2: GT / Model A / Model B Overlay Controls & Brain Auto-Scoring Drawer */}
        {overlayBarOpen && (
          <div className="mt-2.5 flex flex-wrap items-center gap-3 rounded-xl border border-emerald-200/80 bg-emerald-50/40 px-3.5 py-2.5 text-xs">
            <label className="inline-flex items-center gap-1.5 font-semibold text-slate-800">
              <input
                type="checkbox"
                checked={showGtOverlay}
                onChange={(e) => setShowGtOverlay(e.target.checked)}
                className="accent-emerald-600"
              />
              GT Boxes
            </label>
            <div className="flex items-center gap-1.5">
              <span className="text-[11px] font-semibold text-indigo-700">Model A:</span>
              <select
                value={overlayRunAId}
                onChange={(e) => setOverlayRunAId(e.target.value)}
                className="rounded-lg border border-slate-300 bg-white px-2 py-1 text-xs"
              >
                <option value="">Off</option>
                {evalRuns.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.run_name}
                  </option>
                ))}
              </select>
            </div>
            <div className="flex items-center gap-1.5">
              <span className="text-[11px] font-semibold text-cyan-700">Model B:</span>
              <select
                value={overlayRunBId}
                onChange={(e) => setOverlayRunBId(e.target.value)}
                className="rounded-lg border border-slate-300 bg-white px-2 py-1 text-xs"
              >
                <option value="">Off</option>
                {evalRuns.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.run_name}
                  </option>
                ))}
              </select>
            </div>
            <label className="inline-flex items-center gap-1.5 text-[11px] font-medium text-slate-700">
              Conf ≥ {overlayMinConf.toFixed(2)}
              <input
                type="range"
                min={0}
                max={95}
                step={5}
                value={Math.round(overlayMinConf * 100)}
                onChange={(e) => setOverlayMinConf(Number(e.target.value) / 100)}
                className="w-20 accent-indigo-600"
              />
            </label>
            <label className="inline-flex items-center gap-1.5 text-[11px] font-medium text-slate-700">
              <input
                type="checkbox"
                checked={overlayColorByMatch}
                onChange={(e) => setOverlayColorByMatch(e.target.checked)}
                className="accent-emerald-600"
              />
              TP/FP/FN Colors
            </label>
            <div className="ml-auto flex flex-wrap items-center gap-2">
              {evalRuns.length === 0 && (
                <button
                  type="button"
                  onClick={async () => {
                    try {
                      const res = await api.v3AnalyticsSeedDemoRuns({ project_id: projectId, max_images: 24 });
                      await refreshEvalRuns();
                      setOverlayRunAId(res.run_a.id);
                      setOverlayRunBId(res.run_b.id);
                      showToast('Seeded Demo Model A & Model B runs on project images — overlays active!');
                    } catch (err) {
                      onErrorRef.current?.(String(err));
                    }
                  }}
                  className="rounded-lg border border-indigo-200 bg-white px-2.5 py-1 text-[11px] font-semibold text-indigo-700 hover:bg-indigo-50"
                >
                  Seed Demo A/B Runs
                </button>
              )}
              <button
                type="button"
                disabled={scoringQuality}
                onClick={runQualityScoring}
                className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-3 py-1 text-[11px] font-semibold text-white hover:bg-emerald-700 disabled:opacity-50"
              >
                <Sparkles className="h-3 w-3" />
                {scoringQuality ? 'Scoring Brain Metrics...' : 'Auto-Score Quality'}
              </button>
              <label className="inline-flex items-center gap-1 text-[11px] text-slate-600" title="Automatically compute Blur, Brightness, Uniqueness, Hardness & Mistakenness after catalog scans">
                <input
                  type="checkbox"
                  checked={autoScoreOnScan}
                  onChange={(e) => setAutoScoreOnScan(e.target.checked)}
                  className="accent-indigo-600"
                />
                Auto on Scan
              </label>
            </div>
          </div>
        )}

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
                  <div className="flex gap-1.5">
                    <input
                      type="text"
                      value={cmLocalDir}
                      onChange={(e) => setCmLocalDir(e.target.value)}
                      placeholder="/mnt/nas/vision-bucket"
                      className="min-w-0 flex-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs"
                    />
                    <button
                      type="button"
                      disabled={cmPickingDir}
                      onClick={async () => {
                        setCmPickingDir(true);
                        try {
                          const res = await api.pickFolder('Select Local / NAS Bucket Directory');
                          if (res.native_unavailable) {
                            setCmBrowseOpen(true);
                          } else if (!res.cancelled && res.path) {
                            setCmLocalDir(res.path);
                          }
                        } catch {
                          setCmBrowseOpen(true);
                        } finally {
                          setCmPickingDir(false);
                        }
                      }}
                      className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-50 disabled:opacity-50"
                    >
                      <FolderOpen className="h-3.5 w-3.5 text-cyan-700" />
                      {cmPickingDir ? 'Opening...' : 'Browse'}
                    </button>
                  </div>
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

        {actionToast && (
          <div className="mt-3 rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-2 font-mono text-xs text-indigo-800">
            {actionToast}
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
            <div className="mt-3 flex flex-wrap items-center gap-3">
              <button
                type="button"
                disabled={batchSubmitting || totalMatching === 0}
                onClick={submitCatalogBatch}
                className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
              >
                <Play className="h-3.5 w-3.5" />
                {batchSubmitting ? 'Running Streaming Job...' : `Queue Streaming Job (${totalMatching.toLocaleString()} items)`}
              </button>
              {batchJobState?.status === 'completed' && (
                <button
                  type="button"
                  disabled={openingBatchOutput}
                  onClick={() => openBatchOutputInCatalog(batchJobState.outputDir)}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3.5 py-1.5 text-xs font-semibold text-white shadow-2xs transition hover:bg-emerald-700 disabled:opacity-50"
                >
                  {openingBatchOutput ? 'Opening Folder...' : `Open output/${batchJobState.outputDir}/ in Catalog`}
                  <ArrowRight className="h-3.5 w-3.5" />
                </button>
              )}
              {batchNotice && (
                <span className={`text-xs font-medium ${batchJobState?.status === 'failed' ? 'text-rose-700' : 'text-emerald-700'}`}>
                  {batchNotice}
                </span>
              )}
            </div>
            {batchJobState && (batchJobState.status === 'queued' || batchJobState.status === 'running' || batchJobState.status === 'completed') && (
              <div className="mt-2.5 space-y-1">
                <div className="flex items-center justify-between text-[11px] text-slate-600">
                  <span className="font-mono">
                    Job {batchJobState.id.slice(0, 8)} · <strong className="uppercase">{batchJobState.status}</strong>
                  </span>
                  <span className="tabular-nums font-mono">
                    {batchJobState.progressCurrent.toLocaleString()} / {batchJobState.progressTotal.toLocaleString()} items
                  </span>
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-indigo-100">
                  <div
                    className={`h-full transition-all duration-300 ${
                      batchJobState.status === 'completed' ? 'bg-emerald-500' : 'bg-indigo-600'
                    }`}
                    style={{
                      width: `${
                        batchJobState.progressTotal > 0
                          ? Math.min(100, Math.round((batchJobState.progressCurrent / batchJobState.progressTotal) * 100))
                          : batchJobState.status === 'completed'
                          ? 100
                          : 12
                      }%`,
                    }}
                  />
                </div>
              </div>
            )}
          </div>
        )}
      </section>

      {/* Main Layout: Tabbed Folders / DuckDB Live Facets Sidebar + Full-Viewport Virtualized Grid */}
      <div className="grid gap-4 lg:grid-cols-[270px_minmax(0,1fr)] xl:grid-cols-[300px_minmax(0,1fr)]">
        {/* Folders & Live DuckDB Cross-Filtering Facets Sidebar */}
        <aside className="flex flex-col rounded-2xl border border-slate-200 bg-white p-4 shadow-2xs">
          <div className="mb-3 grid grid-cols-2 rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-[11px] font-semibold">
            <button
              type="button"
              onClick={() => setSidebarMode('folders')}
              className={`inline-flex items-center justify-center gap-1 rounded-md py-1 transition ${
                sidebarMode === 'folders' ? 'bg-white text-indigo-700 shadow-2xs' : 'text-slate-500 hover:text-slate-800'
              }`}
            >
              <FolderOpen className="h-3 w-3" /> Folders ({folders.length})
            </button>
            <button
              type="button"
              onClick={() => setSidebarMode('facets')}
              className={`inline-flex items-center justify-center gap-1 rounded-md py-1 transition ${
                sidebarMode === 'facets' ? 'bg-white text-indigo-700 shadow-2xs' : 'text-slate-500 hover:text-slate-800'
              }`}
            >
              <BarChart3 className="h-3 w-3" /> DuckDB Facets
              {activeFacetCount > 0 && (
                <span className="rounded-full bg-indigo-600 px-1.5 text-[9px] text-white">{activeFacetCount}</span>
              )}
            </button>
          </div>

          {sidebarMode === 'folders' ? (
            <div className="h-[calc(100vh-340px)] min-h-[520px] space-y-1 overflow-y-auto pr-1">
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
                <span className="tabular-nums text-[11px]">{rootTotalCount.toLocaleString()}</span>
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
          ) : (
            <div className="h-[calc(100vh-340px)] min-h-[520px] space-y-4 overflow-y-auto pr-1 text-xs">
              <div className="flex items-center justify-between">
                <span className="font-mono text-[10px] font-semibold text-emerald-700">Live Cross-Filter · DuckDB</span>
                <button
                  type="button"
                  disabled={scoringQuality}
                  onClick={runQualityScoring}
                  className="text-[11px] font-semibold text-indigo-600 hover:underline disabled:opacity-50"
                >
                  {scoringQuality ? 'Scoring...' : 'Re-Score'}
                </button>
              </div>
              {(
                [
                  ['Classes', facets?.classes || [], facetClass, setFacetClass],
                  ['Splits', facets?.splits || [], facetSplit, setFacetSplit],
                  ['Label State', facets?.label_states || [], facetLabelState, setFacetLabelState],
                  ['Blur Sharpness', facets?.blur_buckets || [], facetBlur, setFacetBlur],
                  ['Brightness', facets?.brightness_buckets || [], facetBrightness, setFacetBrightness],
                  ['Resolution', facets?.resolution_buckets || [], facetResolution, setFacetResolution],
                  ['Box Count', facets?.box_buckets || [], facetBoxBucket, setFacetBoxBucket],
                  ['TIDE / Eval Errors', facets?.error_types || [], facetErrorType, setFacetErrorType],
                ] as [string, { label: string; count: number }[], string, (v: string) => void][]
              ).map(([title, buckets, activeVal, setter]) => {
                if (buckets.length === 0) return null;
                const maxCnt = Math.max(1, ...buckets.map((b) => b.count));
                return (
                  <div key={title} className="space-y-1.5">
                    <div className="flex items-center justify-between">
                      <span className="text-[10px] font-bold tracking-wider text-slate-500 uppercase">{title}</span>
                      {activeVal && (
                        <button
                          type="button"
                          onClick={() => setter('')}
                          className="text-[10px] font-semibold text-rose-600 hover:underline"
                        >
                          reset
                        </button>
                      )}
                    </div>
                    <div className="space-y-1">
                      {buckets.slice(0, 10).map((b) => {
                        const isSel = activeVal === b.label;
                        const pct = Math.max(6, Math.round((b.count / maxCnt) * 100));
                        return (
                          <button
                            key={b.label}
                            type="button"
                            onClick={() => setter(isSel ? '' : b.label)}
                            className={`relative flex w-full items-center justify-between overflow-hidden rounded-md border px-2 py-1 text-left text-[11px] transition ${
                              isSel
                                ? 'border-indigo-400 bg-indigo-50 font-semibold text-indigo-800'
                                : 'border-slate-100 bg-slate-50/70 text-slate-700 hover:border-indigo-200'
                            }`}
                          >
                            <span
                              className={`pointer-events-none absolute inset-y-0 left-0 ${
                                isSel ? 'bg-indigo-200/50' : 'bg-indigo-100/50'
                              }`}
                              style={{ width: `${pct}%` }}
                            />
                            <span className="relative truncate font-mono">{b.label}</span>
                            <span className="relative ml-2 shrink-0 tabular-nums text-[10px] text-slate-500">
                              {b.count.toLocaleString()}
                            </span>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </aside>

        {/* Windowed Virtualized Grid */}
        <section className="flex min-w-0 flex-col overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-2xs">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 px-4 py-2.5 text-xs text-slate-500">
            <span className="flex flex-wrap items-center gap-1.5">
              <strong className="text-slate-900 tabular-nums">{totalMatching.toLocaleString()}</strong> matching assets
              {parentDir ? (
                <>
                  {' '}
                  in <code className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[11px]">{parentDir}</code>
                </>
              ) : null}
              <span className="text-slate-400">·</span>
              <span className="text-[11px] text-slate-500">
                <strong className="text-slate-700 tabular-nums">{items.length.toLocaleString()}</strong> streamed
                {hasMore ? ' (scroll down to auto-load more)' : ' (all loaded)'}
              </span>
              {hasMore && (
                <button
                  type="button"
                  disabled={loadingMore}
                  onClick={loadNextPage}
                  className="ml-1 rounded-md border border-indigo-200 bg-indigo-50 px-2 py-0.5 text-[11px] font-semibold text-indigo-700 transition hover:bg-indigo-100 disabled:opacity-50"
                >
                  {loadingMore ? 'Loading...' : '+ Load 120 more'}
                </button>
              )}
            </span>
            <span className="font-mono text-[11px] text-emerald-600">Right-click any card to reveal · WebP · ETag 304</span>
          </div>

          {loading ? (
            <div className="flex h-[calc(100vh-300px)] min-h-[540px] items-center justify-center text-sm text-slate-400">
              Querying indexed catalog...
            </div>
          ) : items.length === 0 ? (
            <div className="flex h-[calc(100vh-300px)] min-h-[540px] flex-col items-center justify-center gap-3 p-8 text-center">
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
              className="relative h-[calc(100vh-300px)] min-h-[540px] overflow-y-auto p-4"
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
                        onContextMenu={(e) => {
                          e.preventDefault();
                          const menuW = 240;
                          const menuH = 185;
                          const x = Math.min(e.clientX, window.innerWidth - menuW - 12);
                          const y = Math.min(e.clientY, window.innerHeight - menuH - 12);
                          setContextMenu({ x: Math.max(8, x), y: Math.max(8, y), asset });
                        }}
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
                          {asset.media_type === 'image' && overlaysMap[asset.relative_path] && (
                            <CatalogOverlaySvg
                              overlay={overlaysMap[asset.relative_path]}
                              showGt={showGtOverlay}
                              showModelA={Boolean(overlayRunAId)}
                              showModelB={Boolean(overlayRunBId)}
                              minConfidence={overlayMinConf}
                              colorByMatch={overlayColorByMatch}
                              compact
                            />
                          )}
                          <span className="absolute top-2 left-2 inline-flex items-center gap-1 rounded-md bg-slate-950/75 px-1.5 py-0.5 text-[10px] font-medium text-white backdrop-blur-xs">
                            {asset.media_type === 'video' ? <Film className="h-3 w-3 text-cyan-300" /> : <ImageIcon className="h-3 w-3 text-indigo-300" />}
                            {asset.extension.replace('.', '').toUpperCase()}
                          </span>
                          {(overlaysMap[asset.relative_path]?.run_b_stats || overlaysMap[asset.relative_path]?.run_a_stats) && (
                            <span className="absolute top-2 right-2 rounded bg-slate-950/80 px-1.5 py-0.5 font-mono text-[9px] font-semibold text-emerald-300">
                              {(() => {
                                const st =
                                  overlaysMap[asset.relative_path]?.run_b_stats ||
                                  overlaysMap[asset.relative_path]?.run_a_stats;
                                return st ? `TP:${st.tp} FP:${st.fp} FN:${st.fn}` : '';
                              })()}
                            </span>
                          )}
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

      {/* Right-Click Context Menu */}
      {contextMenu && (
        <div
          style={{ left: `${contextMenu.x}px`, top: `${contextMenu.y}px` }}
          onClick={(e) => e.stopPropagation()}
          className="fixed z-50 w-60 overflow-hidden rounded-xl border border-slate-200 bg-white py-1.5 shadow-xl"
        >
          <div className="border-b border-slate-100 px-3 py-1.5">
            <div className="truncate text-[11px] font-semibold text-slate-900">{contextMenu.asset.name}</div>
            <div className="truncate font-mono text-[10px] text-slate-400">
              {contextMenu.asset.root_alias}/{contextMenu.asset.relative_path}
            </div>
          </div>
          <button
            type="button"
            onClick={() => revealAssetInRoot(contextMenu.asset)}
            className="flex w-full items-center gap-2 px-3 py-2 text-left text-xs font-medium text-slate-700 transition hover:bg-indigo-50 hover:text-indigo-700"
          >
            <FolderOpen className="h-3.5 w-3.5 text-indigo-500" />
            Reveal in Root Directory
          </button>
          <button
            type="button"
            onClick={() => {
              const a = contextMenu.asset;
              setContextMenu(null);
              openAsset(a);
            }}
            className="flex w-full items-center gap-2 px-3 py-2 text-left text-xs font-medium text-slate-700 transition hover:bg-slate-50"
          >
            <Eye className="h-3.5 w-3.5 text-slate-500" />
            Inspect Full Preview
          </button>
          <button
            type="button"
            onClick={() => copyAssetPath(contextMenu.asset.relative_path, 'relative path')}
            className="flex w-full items-center gap-2 px-3 py-2 text-left text-xs font-medium text-slate-700 transition hover:bg-slate-50"
          >
            <Copy className="h-3.5 w-3.5 text-slate-500" />
            Copy Relative Path
          </button>
          <button
            type="button"
            onClick={() =>
              copyAssetPath(`${contextMenu.asset.root_alias}/${contextMenu.asset.relative_path}`, 'root path')
            }
            className="flex w-full items-center gap-2 px-3 py-2 text-left text-xs font-medium text-slate-700 transition hover:bg-slate-50"
          >
            <HardDrive className="h-3.5 w-3.5 text-slate-500" />
            Copy Root-Scoped Path
          </button>
        </div>
      )}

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
            <div className="flex items-center justify-between gap-3 border-b border-slate-800 px-5 py-3.5">
              <div className="min-w-0">
                <div className="truncate text-sm font-semibold">{activeAsset.name}</div>
                <div className="truncate font-mono text-[11px] text-slate-400">
                  {activeAsset.root_alias}/{activeAsset.relative_path} · {fmtBytes(activeAsset.size_bytes)}
                </div>
              </div>
              <div className="flex shrink-0 items-center gap-2">
                <button
                  type="button"
                  onClick={() => revealAssetInRoot(activeAsset)}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-700"
                >
                  <FolderOpen className="h-3.5 w-3.5 text-indigo-400" />
                  Reveal in Root Directory
                </button>
                <button
                  type="button"
                  onClick={() => setActiveAsset(null)}
                  className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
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
                <div className="relative mx-auto inline-block w-full text-center">
                  <div className="relative mx-auto inline-block max-w-full">
                    <img
                      src={`/api/v1/media/preview?project_id=${encodeURIComponent(projectId)}&root_alias=${encodeURIComponent(activeAsset.root_alias)}&relative_path=${encodeURIComponent(activeAsset.relative_path)}`}
                      alt={activeAsset.name}
                      onLoad={(e) =>
                        setLightboxImgDims({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })
                      }
                      className="mx-auto block max-h-[65vh] rounded-lg object-contain"
                    />
                    {overlaysMap[activeAsset.relative_path] && (
                      <CatalogOverlaySvg
                        overlay={overlaysMap[activeAsset.relative_path]}
                        showGt={showGtOverlay}
                        showModelA={Boolean(overlayRunAId)}
                        showModelB={Boolean(overlayRunBId)}
                        minConfidence={overlayMinConf}
                        colorByMatch={overlayColorByMatch}
                        naturalWidth={lightboxImgDims?.w}
                        naturalHeight={lightboxImgDims?.h}
                        onBoxClick={async (box) => {
                          setPatchSearchBusy(true);
                          try {
                            const res = await api.v3SimilarityPatchSearch({
                              project_id: projectId,
                              root_alias: activeAsset.root_alias,
                              relative_path: activeAsset.relative_path,
                              box_xyxy: box.box_xyxy,
                              top_k: 8,
                            });
                            setPatchSearchState({
                              label: box.label,
                              box_xyxy: box.box_xyxy,
                              search_ms: res.search_ms,
                              patches_searched: res.patches_searched,
                              images_searched: res.images_searched,
                              results: res.results,
                            });
                          } catch (err) {
                            onErrorRef.current?.(String(err));
                          } finally {
                            setPatchSearchBusy(false);
                          }
                        }}
                      />
                    )}
                  </div>
                </div>
              )}
            </div>

            {activeAsset.media_type === 'image' && (
              <div className="space-y-2 border-t border-slate-800 px-5 py-2.5 text-xs text-slate-300">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex flex-wrap items-center gap-3">
                    <label className="inline-flex items-center gap-1.5">
                      <input
                        type="checkbox"
                        checked={showGtOverlay}
                        onChange={(e) => setShowGtOverlay(e.target.checked)}
                        className="accent-emerald-500"
                      />
                      GT
                    </label>
                    <label className="inline-flex items-center gap-1.5">
                      <input
                        type="checkbox"
                        checked={overlayColorByMatch}
                        onChange={(e) => setOverlayColorByMatch(e.target.checked)}
                        className="accent-emerald-500"
                      />
                      TP/FP/FN Colors
                    </label>
                    <span className="font-mono text-[11px] text-slate-400">
                      Conf ≥ {overlayMinConf.toFixed(2)} · Click any box for Object Patch Search
                    </span>
                  </div>
                  {overlaysMap[activeAsset.relative_path]?.quality && (
                    <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] text-slate-400">
                      <span>Blur: {overlaysMap[activeAsset.relative_path].quality?.blur_score ?? '—'}</span>
                      <span>· Luma: {overlaysMap[activeAsset.relative_path].quality?.brightness ?? '—'}</span>
                      <span>· Uniq: {overlaysMap[activeAsset.relative_path].quality?.uniqueness ?? '—'}</span>
                      <span>· Hard: {overlaysMap[activeAsset.relative_path].quality?.hardness ?? '—'}</span>
                    </div>
                  )}
                </div>

                {patchSearchBusy && (
                  <div className="font-mono text-[11px] text-cyan-300">Searching visually similar object crops...</div>
                )}

                {patchSearchState && (
                  <div className="rounded-xl border border-slate-700 bg-slate-950/90 p-2.5">
                    <div className="mb-2 flex items-center justify-between gap-2 font-mono text-[11px]">
                      <span className="text-cyan-300">
                        Similar Objects to [{patchSearchState.label}] · searched {patchSearchState.patches_searched} crops +{' '}
                        {patchSearchState.images_searched} images in {patchSearchState.search_ms} ms
                      </span>
                      <button
                        type="button"
                        onClick={() => setPatchSearchState(null)}
                        className="text-slate-400 hover:text-white"
                      >
                        Clear
                      </button>
                    </div>
                    <div className="flex gap-2 overflow-x-auto pb-1">
                      {patchSearchState.results.map((hit, idx) => (
                        <button
                          key={`${hit.relative_path}-${idx}`}
                          type="button"
                          onClick={() => {
                            const found = items.find((it) => it.relative_path === hit.relative_path);
                            if (found) openAsset(found);
                          }}
                          className="w-28 shrink-0 overflow-hidden rounded-lg border border-slate-700 bg-slate-900 text-left hover:border-cyan-400"
                        >
                          <img
                            src={api.v3ThumbnailUrl(hit.root_alias, hit.relative_path, projectId, 160)}
                            alt={hit.relative_path}
                            className="h-16 w-full object-cover"
                          />
                          <div className="px-1.5 py-1 font-mono text-[9px]">
                            <div className="flex items-center justify-between">
                              <span className="truncate text-slate-200">{hit.label}</span>
                              <span className="font-bold text-emerald-400">{(hit.cosine_similarity * 100).toFixed(0)}%</span>
                            </div>
                            <div className="truncate text-slate-500">{hit.match_type === 'object_patch' ? 'crop match' : 'image'}</div>
                          </div>
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}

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
      <ServerBrowseModal
        open={cmBrowseOpen}
        mode="folder"
        title="Select Local / NAS Bucket Directory"
        initialRoot="data"
        returnAbsolute
        onSelect={(selectedPath) => {
          setCmLocalDir(selectedPath);
          setCmBrowseOpen(false);
        }}
        onClose={() => setCmBrowseOpen(false)}
      />
    </div>
  );
}
