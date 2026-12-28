import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Check,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Crosshair,
  Download,
  RotateCcw,
  Trash2,
  X,
} from 'lucide-react';
import { api, MediaEntry } from '../api';

export interface DrawnExemplar {
  id: string;
  root_alias: string;
  relative_path: string;
  label: string;
  box_xyxy: [number, number, number, number];
  kind: 'positive' | 'negative';
}

interface ExemplarBoxPickerProps {
  projectId: string;
  images: MediaEntry[];
  defaultLabel: string;
  exemplars: DrawnExemplar[];
  onChange: (next: DrawnExemplar[]) => void;
}

export function ExemplarBoxPicker({
  projectId,
  images,
  defaultLabel,
  exemplars,
  onChange,
}: ExemplarBoxPickerProps) {
  const [selectedPath, setSelectedPath] = useState<string>('');
  const [drawKind, setDrawKind] = useState<'positive' | 'negative'>('positive');
  const [naturalSize, setNaturalSize] = useState<{ w: number; h: number } | null>(null);
  const [dragStart, setDragStart] = useState<{ x: number; y: number } | null>(null);
  const [dragCur, setDragCur] = useState<{ x: number; y: number } | null>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);

  useEffect(() => {
    if (images.length === 0) {
      setSelectedPath('');
      return;
    }
    if (!selectedPath || !images.some((im) => im.relative_path === selectedPath)) {
      setSelectedPath(images[0].relative_path);
    }
  }, [images, selectedPath]);

  const toNaturalCoords = (clientX: number, clientY: number): { x: number; y: number } | null => {
    const img = imgRef.current;
    if (!img || !naturalSize) return null;
    const rect = img.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const nx = Math.max(0, Math.min(naturalSize.w, ((clientX - rect.left) / rect.width) * naturalSize.w));
    const ny = Math.max(0, Math.min(naturalSize.h, ((clientY - rect.top) / rect.height) * naturalSize.h));
    return { x: Math.round(nx), y: Math.round(ny) };
  };

  const currentImageExemplars = useMemo(
    () => exemplars.filter((e) => e.relative_path === selectedPath),
    [exemplars, selectedPath]
  );

  const posCount = exemplars.filter((e) => e.kind === 'positive').length;
  const negCount = exemplars.filter((e) => e.kind === 'negative').length;

  const finalizeDrag = () => {
    if (!dragStart || !dragCur || !selectedPath) {
      setDragStart(null);
      setDragCur(null);
      return;
    }
    const x1 = Math.min(dragStart.x, dragCur.x);
    const y1 = Math.min(dragStart.y, dragCur.y);
    const x2 = Math.max(dragStart.x, dragCur.x);
    const y2 = Math.max(dragStart.y, dragCur.y);
    setDragStart(null);
    setDragCur(null);

    if (x2 - x1 < 8 || y2 - y1 < 8) return;
    if (drawKind === 'positive' && posCount >= 5) return;
    if (drawKind === 'negative' && negCount >= 10) return;

    const next: DrawnExemplar = {
      id: `${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
      root_alias: 'output',
      relative_path: selectedPath,
      label: drawKind === 'positive' ? defaultLabel.trim() || 'target_object' : 'negative_lookalike',
      box_xyxy: [x1, y1, x2, y2],
      kind: drawKind,
    };
    onChange([...exemplars, next]);
  };

  const draftRect =
    dragStart && dragCur
      ? {
          x: Math.min(dragStart.x, dragCur.x),
          y: Math.min(dragStart.y, dragCur.y),
          w: Math.abs(dragCur.x - dragStart.x),
          h: Math.abs(dragCur.y - dragStart.y),
        }
      : null;

  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-900">
            <Crosshair className="h-4 w-4 text-indigo-600" />
            Interactive Exemplar Box Picker
          </h3>
          <p className="mt-0.5 text-xs text-slate-500">
            Pick a reference image below and click-and-drag directly on the object to draw 1–5 positive exemplars and optional negative lookalikes.
          </p>
        </div>
        <div className="inline-flex rounded-xl border border-slate-200 bg-slate-50 p-1 text-xs">
          <button
            type="button"
            onClick={() => setDrawKind('positive')}
            className={`rounded-lg px-3 py-1 font-semibold transition ${
              drawKind === 'positive' ? 'bg-emerald-600 text-white shadow-2xs' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            + Positive ({posCount}/5)
          </button>
          <button
            type="button"
            onClick={() => setDrawKind('negative')}
            className={`rounded-lg px-3 py-1 font-semibold transition ${
              drawKind === 'negative' ? 'bg-rose-600 text-white shadow-2xs' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            - Negative Lookalike ({negCount}/10)
          </button>
        </div>
      </div>

      {images.length === 0 ? (
        <div className="rounded-xl border border-dashed border-slate-300 bg-slate-50 p-6 text-center text-xs text-slate-500">
          No images found in <code className="font-mono">output/</code> for this project yet. Extract frames in Video Studio or index images in Scale Explorer first.
        </div>
      ) : (
        <div className="grid gap-4 lg:grid-cols-12">
          {/* Interactive Canvas Surface */}
          <div className="space-y-2.5 lg:col-span-8">
            <div className="flex items-center gap-2">
              <select
                value={selectedPath}
                onChange={(e) => {
                  setSelectedPath(e.target.value);
                  setNaturalSize(null);
                }}
                className="min-w-0 flex-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-800"
              >
                {images.slice(0, 120).map((im) => (
                  <option key={im.relative_path} value={im.relative_path}>
                    {im.relative_path}
                  </option>
                ))}
              </select>
              {naturalSize && (
                <span className="shrink-0 font-mono text-[11px] text-slate-500">
                  {naturalSize.w}×{naturalSize.h}px
                </span>
              )}
            </div>

            <div
              className="relative select-none overflow-hidden rounded-xl border border-slate-300 bg-slate-950"
              style={{ cursor: 'crosshair' }}
              onMouseDown={(e) => {
                e.preventDefault();
                const pt = toNaturalCoords(e.clientX, e.clientY);
                if (pt) {
                  setDragStart(pt);
                  setDragCur(pt);
                }
              }}
              onMouseMove={(e) => {
                if (!dragStart) return;
                const pt = toNaturalCoords(e.clientX, e.clientY);
                if (pt) setDragCur(pt);
              }}
              onMouseUp={finalizeDrag}
              onMouseLeave={() => {
                if (dragStart) finalizeDrag();
              }}
            >
              {selectedPath && (
                <img
                  ref={imgRef}
                  src={api.mediaPreviewUrl('output', selectedPath, projectId)}
                  alt={selectedPath}
                  draggable={false}
                  onLoad={(e) => {
                    const el = e.currentTarget;
                    setNaturalSize({ w: el.naturalWidth, h: el.naturalHeight });
                  }}
                  className="block max-h-[380px] w-full object-contain"
                />
              )}

              {naturalSize && (
                <svg
                  viewBox={`0 0 ${naturalSize.w} ${naturalSize.h}`}
                  preserveAspectRatio="xMidYMid meet"
                  className="pointer-events-none absolute inset-0 h-full w-full"
                >
                  {currentImageExemplars.map((ex, i) => {
                    const [x1, y1, x2, y2] = ex.box_xyxy;
                    const stroke = ex.kind === 'positive' ? '#10b981' : '#f43f5e';
                    const fill = ex.kind === 'positive' ? 'rgba(16,185,129,0.18)' : 'rgba(244,63,94,0.18)';
                    const sw = Math.max(2, Math.round(naturalSize.w / 260));
                    const fs = Math.max(12, Math.round(naturalSize.w / 46));
                    return (
                      <g key={ex.id}>
                        <rect
                          x={x1}
                          y={y1}
                          width={Math.max(1, x2 - x1)}
                          height={Math.max(1, y2 - y1)}
                          fill={fill}
                          stroke={stroke}
                          strokeWidth={sw}
                          strokeDasharray={ex.kind === 'negative' ? `${sw * 3} ${sw * 2}` : undefined}
                        />
                        <rect
                          x={x1}
                          y={Math.max(0, y1 - fs - 6)}
                          width={Math.max(64, (ex.label.length + 5) * (fs * 0.6))}
                          height={fs + 6}
                          fill={stroke}
                          rx={3}
                        />
                        <text
                          x={x1 + 5}
                          y={Math.max(fs, y1 - 4)}
                          fill="#ffffff"
                          fontSize={fs}
                          fontWeight="700"
                          fontFamily="monospace"
                        >
                          {ex.kind === 'positive' ? `+${i + 1}` : `-${i + 1}`} {ex.label}
                        </text>
                      </g>
                    );
                  })}

                  {draftRect && (
                    <rect
                      x={draftRect.x}
                      y={draftRect.y}
                      width={draftRect.w}
                      height={draftRect.h}
                      fill={drawKind === 'positive' ? 'rgba(16,185,129,0.22)' : 'rgba(244,63,94,0.22)'}
                      stroke={drawKind === 'positive' ? '#34d399' : '#fb7185'}
                      strokeWidth={Math.max(2, Math.round(naturalSize.w / 260))}
                      strokeDasharray="6 4"
                    />
                  )}
                </svg>
              )}
            </div>

            {/* Filmstrip quick picker */}
            <div className="flex gap-1.5 overflow-x-auto pb-1">
              {images.slice(0, 18).map((im) => {
                const active = im.relative_path === selectedPath;
                return (
                  <button
                    key={im.relative_path}
                    type="button"
                    onClick={() => {
                      setSelectedPath(im.relative_path);
                      setNaturalSize(null);
                    }}
                    title={im.relative_path}
                    className={`h-12 w-16 shrink-0 overflow-hidden rounded-lg border-2 transition ${
                      active ? 'border-indigo-500 ring-2 ring-indigo-400/30' : 'border-slate-200 opacity-75 hover:opacity-100'
                    }`}
                  >
                    <img
                      src={api.v3ThumbnailUrl('output', im.relative_path, projectId, 128)}
                      alt={im.relative_path}
                      loading="lazy"
                      className="h-full w-full object-cover"
                    />
                  </button>
                );
              })}
            </div>
          </div>

          {/* Drawn Exemplars Bank */}
          <div className="flex flex-col justify-between rounded-xl border border-slate-200 bg-slate-50/70 p-3.5 lg:col-span-4">
            <div className="space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-800">Selected Exemplars ({exemplars.length})</span>
                {exemplars.length > 0 && (
                  <button
                    type="button"
                    onClick={() => onChange([])}
                    className="text-[11px] font-medium text-rose-600 hover:underline"
                  >
                    Clear All
                  </button>
                )}
              </div>

              {exemplars.length === 0 ? (
                <div className="rounded-lg border border-dashed border-slate-300 bg-white p-4 text-center text-[11px] text-slate-500">
                  Drag a box around your target object on the left. Multi-angle 2–3 shot positive crops + 1 negative lookalike give the best VLM precision.
                </div>
              ) : (
                <div className="max-h-72 space-y-2 overflow-y-auto pr-1">
                  {exemplars.map((ex, idx) => (
                    <div
                      key={ex.id}
                      className={`flex items-center justify-between gap-2 rounded-lg border px-2.5 py-2 text-xs ${
                        ex.kind === 'positive'
                          ? 'border-emerald-200 bg-emerald-50/70 text-emerald-900'
                          : 'border-rose-200 bg-rose-50/70 text-rose-900'
                      }`}
                    >
                      <div className="min-w-0">
                        <div className="flex items-center gap-1.5 font-semibold">
                          <span
                            className={`rounded px-1.5 py-0.5 font-mono text-[10px] text-white ${
                              ex.kind === 'positive' ? 'bg-emerald-600' : 'bg-rose-600'
                            }`}
                          >
                            {ex.kind === 'positive' ? `POS #${idx + 1}` : `NEG #${idx + 1}`}
                          </span>
                          <span className="truncate">{ex.label}</span>
                        </div>
                        <div className="mt-0.5 truncate font-mono text-[10px] opacity-75">
                          {ex.relative_path.split('/').pop()} · [{ex.box_xyxy.join(', ')}]
                        </div>
                      </div>
                      <button
                        type="button"
                        onClick={() => onChange(exemplars.filter((item) => item.id !== ex.id))}
                        className="shrink-0 rounded p-1 opacity-70 hover:bg-white/80 hover:opacity-100"
                        title="Remove exemplar"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div className="mt-3 rounded-lg bg-white p-2.5 text-[11px] text-slate-500 ring-1 ring-slate-200/80">
              Tip: Choose a canonical, well-lit view first. Add a second angle if the object looks different from the side.
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

/* ============================================================================
   Interactive Visual Label Reviewer (Human-in-the-Loop Approval before Export)
   ============================================================================ */

export interface ReviewableCandidate {
  candidate_id: number;
  label: string;
  box_xyxy: [number, number, number, number];
  proposer_score: number;
  exemplar_similarity?: number;
  verdict: 'accepted' | 'rejected' | string;
  judge_reason?: string;
}

export interface ReviewableImageItem {
  relative_path: string;
  target_root_alias?: string;
  width: number;
  height: number;
  candidates: ReviewableCandidate[];
}

interface VisualLabelReviewerProps {
  projectId: string;
  items: ReviewableImageItem[];
  defaultOutputDir: string;
  onExported?: (result: any) => void;
  onError?: (msg: string) => void;
}

export function VisualLabelReviewer({
  projectId,
  items,
  defaultOutputDir,
  onExported,
  onError,
}: VisualLabelReviewerProps) {
  const [curIdx, setCurIdx] = useState(0);
  // Map: `${relative_path}::${candidate_id}` -> boolean (true = approved)
  const [verdicts, setVerdicts] = useState<Record<string, boolean>>({});
  const [exportDir, setExportDir] = useState(`${defaultOutputDir}_human_verified`);
  const [exporting, setExporting] = useState(false);
  const [exportResult, setExportResult] = useState<any | null>(null);

  const resetToVlm = () => {
    const initial: Record<string, boolean> = {};
    for (const item of items) {
      for (const c of item.candidates || []) {
        initial[`${item.relative_path}::${c.candidate_id}`] = c.verdict === 'accepted';
      }
    }
    setVerdicts(initial);
  };

  useEffect(() => {
    setCurIdx(0);
    setExportResult(null);
    setExportDir(`${defaultOutputDir}_human_verified`);
    resetToVlm();
  }, [items, defaultOutputDir]);

  const currentItem = items[curIdx] || null;

  const totals = useMemo(() => {
    let approved = 0;
    let rejected = 0;
    for (const item of items) {
      for (const c of item.candidates || []) {
        const key = `${item.relative_path}::${c.candidate_id}`;
        if (verdicts[key]) approved += 1;
        else rejected += 1;
      }
    }
    return { approved, rejected };
  }, [items, verdicts]);

  if (!currentItem) return null;

  const toggleCandidate = (relPath: string, candId: number) => {
    const key = `${relPath}::${candId}`;
    setVerdicts((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const setCurrentAll = (approve: boolean) => {
    setVerdicts((prev) => {
      const next = { ...prev };
      for (const c of currentItem.candidates || []) {
        next[`${currentItem.relative_path}::${c.candidate_id}`] = approve;
      }
      return next;
    });
  };

  const handleExportReviewed = async () => {
    setExporting(true);
    try {
      const payloadItems = items.map((it) => ({
        root_alias: it.target_root_alias || 'output',
        relative_path: it.relative_path,
        width: it.width,
        height: it.height,
        detections: (it.candidates || [])
          .filter((c) => verdicts[`${it.relative_path}::${c.candidate_id}`])
          .map((c) => ({
            label: c.label,
            box_xyxy: c.box_xyxy,
            score: c.proposer_score,
          })),
      }));
      const res = await api.v3OneShotExportReviewed({
        project_id: projectId,
        output_relative_dir: exportDir.trim() || 'oneshot_human_verified',
        items: payloadItems,
      });
      setExportResult(res);
      onExported?.(res);
    } catch (e) {
      onError?.(String(e));
    } finally {
      setExporting(false);
    }
  };

  const rootAlias = currentItem.target_root_alias || 'output';

  return (
    <div className="space-y-4 rounded-2xl border border-indigo-200 bg-white p-5 shadow-2xs">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">
            Visual Label Reviewer ({curIdx + 1} / {items.length})
          </h3>
          <p className="text-xs text-slate-500">
            Click any box on the image or in the list to toggle <span className="font-semibold text-emerald-700">Approved</span> ↔{' '}
            <span className="font-semibold text-rose-600">Rejected</span> before exporting your final RF-DETR dataset.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="rounded-full bg-emerald-50 px-2.5 py-1 font-semibold text-emerald-700 tabular-nums">
            {totals.approved} Approved
          </span>
          <span className="rounded-full bg-rose-50 px-2.5 py-1 font-semibold text-rose-700 tabular-nums">
            {totals.rejected} Rejected
          </span>
          <button
            type="button"
            onClick={resetToVlm}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1 font-medium text-slate-600 hover:bg-slate-50"
          >
            <RotateCcw className="h-3 w-3" /> Reset VLM
          </button>
        </div>
      </div>

      <div className="grid gap-4 lg:grid-cols-12">
        {/* Interactive Box Overlay Image */}
        <div className="space-y-2.5 lg:col-span-8">
          <div className="flex items-center justify-between text-xs">
            <span className="truncate font-mono text-slate-700">{currentItem.relative_path}</span>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                disabled={curIdx <= 0}
                onClick={() => setCurIdx((i) => Math.max(0, i - 1))}
                className="inline-flex items-center gap-0.5 rounded-lg border border-slate-200 px-2 py-1 font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40"
              >
                <ChevronLeft className="h-3.5 w-3.5" /> Prev
              </button>
              <button
                type="button"
                disabled={curIdx >= items.length - 1}
                onClick={() => setCurIdx((i) => Math.min(items.length - 1, i + 1))}
                className="inline-flex items-center gap-0.5 rounded-lg border border-slate-200 px-2 py-1 font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40"
              >
                Next <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          <div className="relative overflow-hidden rounded-xl border border-slate-300 bg-slate-950">
            <img
              src={api.mediaPreviewUrl(rootAlias, currentItem.relative_path, projectId)}
              alt={currentItem.relative_path}
              className="block max-h-[420px] w-full object-contain"
            />
            <svg
              viewBox={`0 0 ${currentItem.width} ${currentItem.height}`}
              preserveAspectRatio="xMidYMid meet"
              className="absolute inset-0 h-full w-full"
            >
              {(currentItem.candidates || []).map((c) => {
                const isOk = Boolean(verdicts[`${currentItem.relative_path}::${c.candidate_id}`]);
                const [x1, y1, x2, y2] = c.box_xyxy;
                const stroke = isOk ? '#10b981' : '#f43f5e';
                const fill = isOk ? 'rgba(16,185,129,0.20)' : 'rgba(244,63,94,0.12)';
                const sw = Math.max(2, Math.round(currentItem.width / 240));
                const fs = Math.max(12, Math.round(currentItem.width / 44));
                return (
                  <g
                    key={c.candidate_id}
                    className="cursor-pointer"
                    onClick={() => toggleCandidate(currentItem.relative_path, c.candidate_id)}
                  >
                    <rect
                      x={x1}
                      y={y1}
                      width={Math.max(1, x2 - x1)}
                      height={Math.max(1, y2 - y1)}
                      fill={fill}
                      stroke={stroke}
                      strokeWidth={sw}
                      strokeDasharray={isOk ? undefined : `${sw * 3} ${sw * 2}`}
                    />
                    <rect
                      x={x1}
                      y={Math.max(0, y1 - fs - 6)}
                      width={Math.max(58, (c.label.length + 6) * (fs * 0.58))}
                      height={fs + 6}
                      fill={stroke}
                      rx={3}
                    />
                    <text
                      x={x1 + 5}
                      y={Math.max(fs, y1 - 4)}
                      fill="#ffffff"
                      fontSize={fs}
                      fontWeight="700"
                      fontFamily="monospace"
                    >
                      #{c.candidate_id} {isOk ? '✓' : '✕'} {c.label}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>
        </div>

        {/* Per-Detection Approval List & Re-Export */}
        <div className="flex flex-col justify-between space-y-3 rounded-xl border border-slate-200 bg-slate-50/70 p-3.5 lg:col-span-4">
          <div className="space-y-2.5">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-slate-800">
                Detections on Frame ({currentItem.candidates?.length || 0})
              </span>
              <div className="flex gap-1.5 text-[11px]">
                <button type="button" onClick={() => setCurrentAll(true)} className="font-semibold text-emerald-700 hover:underline">
                  All ✓
                </button>
                <span className="text-slate-300">|</span>
                <button type="button" onClick={() => setCurrentAll(false)} className="font-semibold text-rose-600 hover:underline">
                  All ✕
                </button>
              </div>
            </div>

            <div className="max-h-64 space-y-1.5 overflow-y-auto pr-1">
              {(currentItem.candidates || []).length === 0 ? (
                <div className="rounded-lg bg-white p-3 text-center text-xs text-slate-400">
                  No candidate proposals on this frame.
                </div>
              ) : (
                currentItem.candidates.map((c) => {
                  const isOk = Boolean(verdicts[`${currentItem.relative_path}::${c.candidate_id}`]);
                  return (
                    <button
                      key={c.candidate_id}
                      type="button"
                      onClick={() => toggleCandidate(currentItem.relative_path, c.candidate_id)}
                      className={`flex w-full items-start justify-between gap-2 rounded-lg border px-2.5 py-2 text-left text-xs transition ${
                        isOk
                          ? 'border-emerald-300 bg-emerald-50 text-emerald-900'
                          : 'border-rose-200 bg-white text-slate-600 opacity-80 hover:opacity-100'
                      }`}
                    >
                      <div className="min-w-0">
                        <div className="font-semibold">
                          #{c.candidate_id} {c.label}{' '}
                          <span className="font-mono text-[10px] opacity-75">
                            ({(c.proposer_score * 100).toFixed(0)}%)
                          </span>
                        </div>
                        {c.judge_reason && (
                          <div className="mt-0.5 line-clamp-2 text-[10px] opacity-75">{c.judge_reason}</div>
                        )}
                      </div>
                      <span
                        className={`mt-0.5 inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-full text-white ${
                          isOk ? 'bg-emerald-600' : 'bg-rose-500'
                        }`}
                      >
                        {isOk ? <Check className="h-3 w-3" /> : <X className="h-3 w-3" />}
                      </span>
                    </button>
                  );
                })
              )}
            </div>
          </div>

          <div className="space-y-2 border-t border-slate-200 pt-3">
            <label className="block text-[11px] font-medium text-slate-600">Final Export Folder (output/)</label>
            <input
              type="text"
              value={exportDir}
              onChange={(e) => setExportDir(e.target.value)}
              className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs"
            />
            <button
              type="button"
              disabled={exporting}
              onClick={handleExportReviewed}
              className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-2 text-xs font-semibold text-white hover:bg-emerald-700 disabled:opacity-50"
            >
              <Download className="h-3.5 w-3.5" />
              {exporting ? 'Exporting Verified Bundle...' : `Export ${totals.approved} Approved Boxes (RF-DETR + YOLO)`}
            </button>
            {exportResult?.rfdetr_export && (
              <div className="rounded-lg border border-emerald-200 bg-emerald-50 p-2 text-[11px] text-emerald-800">
                <div className="flex items-center gap-1 font-semibold">
                  <CheckCircle2 className="h-3.5 w-3.5" /> Saved {exportResult.total_approved_boxes} approved boxes
                </div>
                <div className="mt-0.5 truncate font-mono text-[10px]">{exportResult.rfdetr_export.output_dir}</div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
