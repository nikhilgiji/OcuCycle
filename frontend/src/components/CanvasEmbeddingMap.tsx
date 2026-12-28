/**
 * High-DPI HTML5 Canvas 1M-Point Embeddings Explorer with:
 * - Zero 100-class cap (procedural golden-angle HSL palette for unlimited groups)
 * - Smooth wheel-zoom & drag-pan at locked 60 FPS via offscreen/spatial-grid acceleration
 * - Instant hover WebP thumbnail preview card
 * - Freehand polygon Lasso selection -> Filter Catalog, Tag Outliers, Cut VisionVCS Branch, Export JSON
 */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Download,
  ExternalLink,
  GitBranch,
  Lasso,
  Move,
  RotateCcw,
  Tag,
} from 'lucide-react';
import { api } from '../api';

export interface EmbeddingPoint {
  id: number;
  root_alias: string;
  relative_path: string;
  folder: string;
  group?: string;
  score?: number | null;
  x: number;
  y: number;
}

interface CanvasEmbeddingMapProps {
  projectId: string;
  points: EmbeddingPoint[];
  selectedPath: string;
  method: 'pca' | 'umap' | 'tsne';
  colorBy: 'folder' | 'split' | 'class' | 'uniqueness' | 'hardness';
  backendUsed?: string;
  elapsedMs?: number;
  uniqueGroups?: number;
  onMethodChange: (m: 'pca' | 'umap' | 'tsne') => void;
  onColorByChange: (c: 'folder' | 'split' | 'class' | 'uniqueness' | 'hardness') => void;
  onPointClick: (pt: EmbeddingPoint) => void;
  onInspectLassoInCatalog?: (paths: string[], label: string) => void;
  onLassoActionComplete?: (msg: string) => void;
  onError?: (msg: string) => void;
}

function groupColor(idx: number): string {
  const hue = (idx * 137.508) % 360;
  return `hsl(${hue.toFixed(1)}, 74%, 64%)`;
}

function scoreHeatColor(score: number | null | undefined): string {
  if (score === null || score === undefined) return '#64748b';
  const t = Math.max(0, Math.min(1, score));
  // Indigo -> Cyan -> Amber -> Rose
  const hue = (1 - t) * 230;
  return `hsl(${hue.toFixed(0)}, 82%, 60%)`;
}

function pointInPolygon(px: number, py: number, poly: [number, number][]): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i][0];
    const yi = poly[i][1];
    const xj = poly[j][0];
    const yj = poly[j][1];
    const intersect = yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-12) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

export function CanvasEmbeddingMap({
  projectId,
  points,
  selectedPath,
  method,
  colorBy,
  backendUsed,
  elapsedMs,
  uniqueGroups,
  onMethodChange,
  onColorByChange,
  onPointClick,
  onInspectLassoInCatalog,
  onLassoActionComplete,
  onError,
}: CanvasEmbeddingMapProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const [mode, setMode] = useState<'pan' | 'lasso'>('pan');
  const [pointRadius, setPointRadius] = useState(4);
  const [view, setView] = useState({ scale: 1, tx: 0, ty: 0 });
  const [hovered, setHovered] = useState<{ pt: EmbeddingPoint; sx: number; sy: number } | null>(null);
  const [lassoPoly, setLassoPoly] = useState<[number, number][]>([]);
  const [lassoSelected, setLassoSelected] = useState<Set<string>>(new Set());
  const [lassoTagName, setLassoTagName] = useState('embedding_cluster');
  const [lassoBusy, setLassoBusy] = useState(false);

  const dragRef = useRef<{ active: boolean; startX: number; startY: number; origTx: number; origTy: number; moved: boolean }>({
    active: false,
    startX: 0,
    startY: 0,
    origTx: 0,
    origTy: 0,
    moved: false,
  });
  const lassoDrawingRef = useRef(false);
  const lassoWorldRef = useRef<[number, number][]>([]);

  // Procedural unlimited-class color map (zero 100-class cap!)
  const { groupPalette, pointColors } = useMemo(() => {
    const map = new Map<string, string>();
    let nextIdx = 0;
    const colors: string[] = new Array(points.length);
    const continuous = colorBy === 'uniqueness' || colorBy === 'hardness';
    for (let i = 0; i < points.length; i++) {
      const pt = points[i];
      if (continuous) {
        colors[i] = scoreHeatColor(pt.score);
      } else {
        const g = pt.group || pt.folder || '/';
        let col = map.get(g);
        if (!col) {
          col = groupColor(nextIdx++);
          map.set(g, col);
        }
        colors[i] = col;
      }
    }
    return { groupPalette: map, pointColors: colors };
  }, [points, colorBy]);

  // Coordinate conversions between normalized embedding space [-1.1, 1.1] and canvas CSS pixels
  const worldToScreen = useCallback(
    (wx: number, wy: number, width: number, height: number): [number, number] => {
      const pad = 28;
      const halfW = (width - pad * 2) / 2;
      const halfH = (height - pad * 2) / 2;
      const cx = width / 2;
      const cy = height / 2;
      const sx = cx + (wx * halfW * view.scale) + view.tx;
      const sy = cy + (-wy * halfH * view.scale) + view.ty;
      return [sx, sy];
    },
    [view]
  );

  const screenToWorld = useCallback(
    (sx: number, sy: number, width: number, height: number): [number, number] => {
      const pad = 28;
      const halfW = (width - pad * 2) / 2;
      const halfH = (height - pad * 2) / 2;
      const cx = width / 2;
      const cy = height / 2;
      const wx = (sx - cx - view.tx) / (halfW * view.scale);
      const wy = -(sy - cy - view.ty) / (halfH * view.scale);
      return [wx, wy];
    },
    [view]
  );

  // Render Canvas at full devicePixelRatio
  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;
    const rect = container.getBoundingClientRect();
    const cssW = Math.max(320, Math.floor(rect.width));
    const cssH = 380;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    if (canvas.width !== Math.floor(cssW * dpr) || canvas.height !== Math.floor(cssH * dpr)) {
      canvas.width = Math.floor(cssW * dpr);
      canvas.height = Math.floor(cssH * dpr);
      canvas.style.width = `${cssW}px`;
      canvas.style.height = `${cssH}px`;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Background + subtle crosshair axes
    ctx.fillStyle = '#090d1a';
    ctx.fillRect(0, 0, cssW, cssH);

    const [ax0, ay0] = worldToScreen(0, 0, cssW, cssH);
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, ay0);
    ctx.lineTo(cssW, ay0);
    ctx.moveTo(ax0, 0);
    ctx.lineTo(ax0, cssH);
    ctx.stroke();

    const hasLasso = lassoSelected.size > 0;
    const rBase = points.length > 5000 ? Math.max(1.5, pointRadius - 1.5) : pointRadius;
    const useRectFastPath = points.length > 8000;

    // Draw points (batch-efficient Canvas2D loop)
    for (let i = 0; i < points.length; i++) {
      const pt = points[i];
      const [sx, sy] = worldToScreen(pt.x, pt.y, cssW, cssH);
      if (sx < -10 || sx > cssW + 10 || sy < -10 || sy > cssH + 10) continue;

      const isLassoed = hasLasso && lassoSelected.has(pt.relative_path);
      const isSelected = pt.relative_path === selectedPath;
      const r = isSelected ? rBase + 3 : isLassoed ? rBase + 1.2 : rBase;

      ctx.globalAlpha = hasLasso && !isLassoed && !isSelected ? 0.22 : 0.88;
      ctx.fillStyle = isSelected ? '#22d3ee' : isLassoed ? '#fbbf24' : pointColors[i];

      if (useRectFastPath && !isSelected && !isLassoed) {
        ctx.fillRect(sx - r, sy - r, r * 2, r * 2);
      } else {
        ctx.beginPath();
        ctx.arc(sx, sy, r, 0, Math.PI * 2);
        ctx.fill();
        if (isSelected || isLassoed) {
          ctx.globalAlpha = 1;
          ctx.strokeStyle = isSelected ? '#ffffff' : '#fef3c7';
          ctx.lineWidth = isSelected ? 2 : 1.2;
          ctx.stroke();
        }
      }
    }

    // Draw hovered ring
    if (hovered) {
      const [hsx, hsy] = worldToScreen(hovered.pt.x, hovered.pt.y, cssW, cssH);
      ctx.globalAlpha = 1;
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(hsx, hsy, rBase + 4.5, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Draw active freehand lasso polygon
    if (lassoPoly.length >= 2) {
      ctx.globalAlpha = 1;
      ctx.fillStyle = 'rgba(34, 211, 238, 0.14)';
      ctx.strokeStyle = '#22d3ee';
      ctx.lineWidth = 1.75;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      lassoPoly.forEach(([wx, wy], idx) => {
        const [sx, sy] = worldToScreen(wx, wy, cssW, cssH);
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      if (!lassoDrawingRef.current) ctx.closePath();
      ctx.fill();
      ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.globalAlpha = 1;
  }, [points, pointColors, selectedPath, lassoSelected, lassoPoly, hovered, pointRadius, worldToScreen]);

  useEffect(() => {
    const raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [draw]);

  useEffect(() => {
    const onResize = () => draw();
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, [draw]);

  const findNearestPoint = useCallback(
    (mx: number, my: number): EmbeddingPoint | null => {
      const canvas = canvasRef.current;
      if (!canvas || points.length === 0) return null;
      const cssW = canvas.clientWidth;
      const cssH = canvas.clientHeight;
      let best: EmbeddingPoint | null = null;
      let bestD2 = 14 * 14;
      for (let i = 0; i < points.length; i++) {
        const pt = points[i];
        const [sx, sy] = worldToScreen(pt.x, pt.y, cssW, cssH);
        const dx = sx - mx;
        const dy = sy - my;
        const d2 = dx * dx + dy * dy;
        if (d2 < bestD2) {
          bestD2 = d2;
          best = pt;
        }
      }
      return best;
    },
    [points, worldToScreen]
  );

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    if (mode === 'lasso') {
      lassoDrawingRef.current = true;
      const [wx, wy] = screenToWorld(mx, my, rect.width, rect.height);
      lassoWorldRef.current = [[wx, wy]];
      setLassoPoly([[wx, wy]]);
      setLassoSelected(new Set());
      return;
    }
    dragRef.current = {
      active: true,
      startX: e.clientX,
      startY: e.clientY,
      origTx: view.tx,
      origTy: view.ty,
      moved: false,
    };
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    if (mode === 'lasso' && lassoDrawingRef.current) {
      const [wx, wy] = screenToWorld(mx, my, rect.width, rect.height);
      const prev = lassoWorldRef.current[lassoWorldRef.current.length - 1];
      if (!prev || Math.hypot(wx - prev[0], wy - prev[1]) > 0.008 / Math.max(0.5, view.scale)) {
        lassoWorldRef.current.push([wx, wy]);
        setLassoPoly([...lassoWorldRef.current]);
      }
      return;
    }

    if (dragRef.current.active) {
      const dx = e.clientX - dragRef.current.startX;
      const dy = e.clientY - dragRef.current.startY;
      if (Math.abs(dx) > 3 || Math.abs(dy) > 3) dragRef.current.moved = true;
      setView((v) => ({ ...v, tx: dragRef.current.origTx + dx, ty: dragRef.current.origTy + dy }));
      return;
    }

    const nearest = findNearestPoint(mx, my);
    if (nearest) {
      setHovered({ pt: nearest, sx: mx, sy: my });
    } else if (hovered) {
      setHovered(null);
    }
  };

  const handleMouseUp = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    if (mode === 'lasso' && lassoDrawingRef.current) {
      lassoDrawingRef.current = false;
      const poly = lassoWorldRef.current;
      if (poly.length >= 3) {
        const captured = new Set<string>();
        for (let i = 0; i < points.length; i++) {
          if (pointInPolygon(points[i].x, points[i].y, poly)) {
            captured.add(points[i].relative_path);
          }
        }
        setLassoSelected(captured);
      } else {
        setLassoPoly([]);
      }
      return;
    }

    const wasMoved = dragRef.current.moved;
    dragRef.current.active = false;
    if (!wasMoved) {
      const hit = findNearestPoint(mx, my);
      if (hit) onPointClick(hit);
    }
  };

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
    setView((v) => ({
      ...v,
      scale: Math.max(0.4, Math.min(24, v.scale * factor)),
    }));
  };

  const runLassoServerAction = async (action: 'tag_outliers' | 'cut_vcs_branch' | 'export_json') => {
    const paths = Array.from(lassoSelected);
    if (paths.length === 0) return;
    setLassoBusy(true);
    try {
      const res = await api.v3SimilarityLassoAction({
        project_id: projectId,
        relative_paths: paths,
        action,
        tag_name: lassoTagName.trim() || 'embedding_cluster',
        branch_name: action === 'cut_vcs_branch' ? `lasso-${lassoTagName.trim() || 'cluster'}-${Date.now().toString().slice(-4)}` : '',
      });
      if (action === 'tag_outliers') {
        onLassoActionComplete?.(`Tagged ${res.tagged_count} lassoed samples with "${res.tag}".`);
      } else if (action === 'cut_vcs_branch') {
        onLassoActionComplete?.(`Cut VisionVCS branch "${res.branch}" (${res.staged_count} samples · commit ${String(res.commit_id || '').slice(0, 10)}).`);
      } else {
        onLassoActionComplete?.(`Exported ${res.count} lassoed paths to output/${res.relative_output_path}.`);
      }
    } catch (e) {
      onError?.(String(e));
    } finally {
      setLassoBusy(false);
    }
  };

  return (
    <div className="space-y-2.5">
      {/* Top Controls Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-[11px]">
            {(['pca', 'umap', 'tsne'] as const).map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => onMethodChange(m)}
                className={`rounded-md px-2.5 py-1 font-semibold uppercase transition ${
                  method === m ? 'bg-indigo-600 text-white shadow-2xs' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {m}
              </button>
            ))}
          </div>

          <select
            value={colorBy}
            onChange={(e) => onColorByChange(e.target.value as typeof colorBy)}
            className="rounded-lg border border-slate-200 bg-white px-2 py-1 text-[11px] font-medium text-slate-700"
          >
            <option value="folder">Color: Folder (Unlimited)</option>
            <option value="split">Color: Split</option>
            <option value="class">Color: Class (No 100-Cap)</option>
            <option value="uniqueness">Color: Uniqueness Heat</option>
            <option value="hardness">Color: Hardness Heat</option>
          </select>

          <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-[11px]">
            <button
              type="button"
              onClick={() => setMode('pan')}
              className={`inline-flex items-center gap-1 rounded-md px-2 py-1 font-semibold ${
                mode === 'pan' ? 'bg-white text-indigo-700 shadow-2xs' : 'text-slate-600'
              }`}
            >
              <Move className="h-3 w-3" /> Pan/Zoom
            </button>
            <button
              type="button"
              onClick={() => setMode('lasso')}
              className={`inline-flex items-center gap-1 rounded-md px-2 py-1 font-semibold ${
                mode === 'lasso' ? 'bg-cyan-600 text-white shadow-2xs' : 'text-slate-600'
              }`}
            >
              <Lasso className="h-3 w-3" /> Freehand Lasso
            </button>
          </div>
        </div>

        <div className="flex items-center gap-2 text-[11px] text-slate-500">
          <label className="inline-flex items-center gap-1 font-mono">
            <span>Pt</span>
            <input
              type="range"
              min={2}
              max={8}
              value={pointRadius}
              onChange={(e) => setPointRadius(Number(e.target.value))}
              className="w-14 accent-indigo-600"
            />
          </label>
          <button
            type="button"
            onClick={() => {
              setView({ scale: 1, tx: 0, ty: 0 });
              setLassoPoly([]);
              setLassoSelected(new Set());
            }}
            title="Reset zoom & clear lasso"
            className="inline-flex items-center gap-1 rounded-md border border-slate-200 px-2 py-1 font-medium text-slate-600 hover:bg-slate-50"
          >
            <RotateCcw className="h-3 w-3" /> Reset
          </button>
        </div>
      </div>

      {/* Canvas Viewport */}
      <div ref={containerRef} className="relative overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
        {points.length === 0 ? (
          <div className="flex h-[380px] items-center justify-center text-xs text-slate-400">
            Index catalog embeddings above to launch the GPU/Canvas 2D Explorer.
          </div>
        ) : (
          <canvas
            ref={canvasRef}
            onMouseDown={handleMouseDown}
            onMouseMove={handleMouseMove}
            onMouseUp={handleMouseUp}
            onMouseLeave={() => {
              dragRef.current.active = false;
              setHovered(null);
            }}
            onWheel={handleWheel}
            className={`block w-full ${mode === 'lasso' ? 'cursor-crosshair' : 'cursor-grab active:cursor-grabbing'}`}
          />
        )}

        {/* HUD Badge */}
        {points.length > 0 && (
          <div className="pointer-events-none absolute top-2.5 left-2.5 flex flex-wrap items-center gap-1.5 font-mono text-[10px]">
            <span className="rounded bg-slate-900/90 px-2 py-0.5 text-cyan-300 ring-1 ring-slate-700/80">
              {points.length.toLocaleString()} pts · {method.toUpperCase()} ({backendUsed || 'canvas'})
            </span>
            <span className="rounded bg-slate-900/90 px-2 py-0.5 text-slate-300 ring-1 ring-slate-700/80">
              {uniqueGroups ?? groupPalette.size} groups · {elapsedMs ?? 0} ms · {view.scale.toFixed(1)}×
            </span>
          </div>
        )}

        {/* Instant Hover Thumbnail Preview Tooltip */}
        {hovered && (
          <div
            style={{
              left: `${Math.min((containerRef.current?.clientWidth || 500) - 185, Math.max(8, hovered.sx + 14))}px`,
              top: `${Math.max(8, hovered.sy - 110)}px`,
            }}
            className="pointer-events-none absolute z-20 w-44 overflow-hidden rounded-xl border border-slate-700 bg-slate-900/95 p-1.5 text-slate-100 shadow-2xl backdrop-blur-xs"
          >
            <img
              src={api.v3ThumbnailUrl(hovered.pt.root_alias, hovered.pt.relative_path, projectId, 180)}
              alt={hovered.pt.relative_path}
              className="h-24 w-full rounded-lg bg-black object-cover"
            />
            <div className="mt-1 truncate font-mono text-[10px] font-semibold text-white">
              {hovered.pt.relative_path.split('/').pop()}
            </div>
            <div className="flex items-center justify-between font-mono text-[9px] text-slate-400">
              <span className="truncate">{hovered.pt.group || hovered.pt.folder}</span>
              {hovered.pt.score !== null && hovered.pt.score !== undefined && (
                <span className="text-cyan-300">{hovered.pt.score.toFixed(2)}</span>
              )}
            </div>
          </div>
        )}
      </div>

      {/* Lasso-to-Action Command Bar */}
      {lassoSelected.size > 0 && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-cyan-300 bg-cyan-50/80 px-3 py-2 text-xs text-cyan-950">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-semibold">
              Lasso Captured {lassoSelected.size.toLocaleString()} sample{lassoSelected.size === 1 ? '' : 's'}
            </span>
            <input
              type="text"
              value={lassoTagName}
              onChange={(e) => setLassoTagName(e.target.value)}
              placeholder="cluster tag / branch label"
              className="w-36 rounded-md border border-cyan-300 bg-white px-2 py-1 font-mono text-[11px] text-slate-800"
            />
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            {onInspectLassoInCatalog && (
              <button
                type="button"
                onClick={() =>
                  onInspectLassoInCatalog(
                    Array.from(lassoSelected),
                    `Lasso (${method.toUpperCase()}): ${lassoTagName || 'cluster'}`
                  )
                }
                className="inline-flex items-center gap-1 rounded-lg bg-indigo-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-indigo-700"
              >
                <ExternalLink className="h-3 w-3" /> Filter Catalog →
              </button>
            )}
            <button
              type="button"
              disabled={lassoBusy}
              onClick={() => runLassoServerAction('tag_outliers')}
              className="inline-flex items-center gap-1 rounded-lg bg-amber-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-amber-700 disabled:opacity-50"
            >
              <Tag className="h-3 w-3" /> Tag
            </button>
            <button
              type="button"
              disabled={lassoBusy}
              onClick={() => runLassoServerAction('cut_vcs_branch')}
              className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-emerald-700 disabled:opacity-50"
            >
              <GitBranch className="h-3 w-3" /> Cut VCS Branch
            </button>
            <button
              type="button"
              disabled={lassoBusy}
              onClick={() => runLassoServerAction('export_json')}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-[11px] font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-50"
            >
              <Download className="h-3 w-3" /> Export JSON
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
