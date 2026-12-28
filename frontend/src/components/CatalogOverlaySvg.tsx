/** Crisp hardware-lightweight SVG bounding-box & polygon overlay renderer for Dataset Catalog cards & Lightbox. */

export interface OverlayBox {
  label: string;
  box_xyxy: [number, number, number, number];
  score?: number;
  match_status?: string;
  polygon?: [number, number][];
}

export interface SampleOverlayData {
  width?: number | null;
  height?: number | null;
  gt: OverlayBox[];
  model_a: OverlayBox[];
  model_b: OverlayBox[];
  run_a_stats?: { tp: number; fp: number; fn: number; error_types: string[] } | null;
  run_b_stats?: { tp: number; fp: number; fn: number; error_types: string[] } | null;
  quality?: {
    blur_score: number | null;
    brightness: number | null;
    uniqueness: number | null;
    hardness: number | null;
    mistakenness: number | null;
    split: string;
    label_state: string;
  } | null;
}

interface CatalogOverlaySvgProps {
  overlay: SampleOverlayData;
  showGt: boolean;
  showModelA: boolean;
  showModelB: boolean;
  minConfidence: number;
  colorByMatch: boolean;
  compact?: boolean;
  naturalWidth?: number | null;
  naturalHeight?: number | null;
  onBoxClick?: (box: OverlayBox, kind: 'gt' | 'a' | 'b') => void;
}

function inferCanvasSize(
  overlay: SampleOverlayData,
  nw?: number | null,
  nh?: number | null
): { w: number; h: number } {
  const w = Number(nw || overlay.width || 0);
  const h = Number(nh || overlay.height || 0);
  if (w > 0 && h > 0) return { w, h };
  let maxX = 640;
  let maxY = 480;
  for (const list of [overlay.gt, overlay.model_a, overlay.model_b]) {
    for (const b of list || []) {
      if (b.box_xyxy && b.box_xyxy.length === 4) {
        maxX = Math.max(maxX, b.box_xyxy[2]);
        maxY = Math.max(maxY, b.box_xyxy[3]);
      }
    }
  }
  return { w: maxX, h: maxY };
}

function resolveColor(kind: 'gt' | 'a' | 'b', matchStatus: string | undefined, colorByMatch: boolean): string {
  if (colorByMatch && matchStatus) {
    if (matchStatus === 'tp' || matchStatus === 'matched') return '#10b981'; // emerald TP
    if (matchStatus === 'fn_miss') return '#f43f5e'; // rose FN
    if (matchStatus === 'fp_loc') return '#f59e0b'; // amber localization FP
    if (matchStatus.startsWith('fp_')) return '#fb7185'; // coral/rose FP
  }
  if (kind === 'gt') return '#10b981'; // emerald
  if (kind === 'a') return '#6366f1'; // indigo
  return '#06b6d4'; // cyan
}

export function CatalogOverlaySvg({
  overlay,
  showGt,
  showModelA,
  showModelB,
  minConfidence,
  colorByMatch,
  compact = false,
  naturalWidth,
  naturalHeight,
  onBoxClick,
}: CatalogOverlaySvgProps) {
  const gtBoxes = showGt ? overlay.gt || [] : [];
  const aBoxes = showModelA
    ? (overlay.model_a || []).filter((b) => (b.score ?? 1) >= minConfidence)
    : [];
  const bBoxes = showModelB
    ? (overlay.model_b || []).filter((b) => (b.score ?? 1) >= minConfidence)
    : [];

  if (gtBoxes.length === 0 && aBoxes.length === 0 && bBoxes.length === 0) {
    return null;
  }

  const { w, h } = inferCanvasSize(overlay, naturalWidth, naturalHeight);
  const strokeW = compact ? Math.max(2.5, Math.round(w / 140)) : Math.max(2, Math.round(w / 280));
  const fontSize = compact ? Math.max(18, Math.round(w / 24)) : Math.max(12, Math.round(w / 48));

  const renderGroup = (boxes: OverlayBox[], kind: 'gt' | 'a' | 'b', prefix: string) =>
    boxes.map((box, idx) => {
      const [x1, y1, x2, y2] = box.box_xyxy || [0, 0, 0, 0];
      const bw = Math.max(1, x2 - x1);
      const bh = Math.max(1, y2 - y1);
      const stroke = resolveColor(kind, box.match_status, colorByMatch);
      const dashed = kind === 'gt' && box.match_status === 'fn_miss' ? '8 5' : kind === 'a' ? '6 4' : undefined;
      const tag = `${prefix}${box.label}${box.score !== undefined ? ` ${(box.score * 100).toFixed(0)}%` : ''}${
        colorByMatch && box.match_status && box.match_status !== 'matched' ? ` [${box.match_status.toUpperCase()}]` : ''
      }`;
      return (
        <g key={`${kind}-${idx}`}>
          {box.polygon && box.polygon.length >= 3 && (
            <polygon
              points={box.polygon.map((pt) => `${pt[0]},${pt[1]}`).join(' ')}
              fill={`${stroke}28`}
              stroke={stroke}
              strokeWidth={strokeW}
            />
          )}
          <rect
            x={x1}
            y={y1}
            width={bw}
            height={bh}
            fill={`${stroke}18`}
            stroke={stroke}
            strokeWidth={strokeW}
            strokeDasharray={dashed}
            rx={compact ? 4 : 3}
            className={!compact && onBoxClick ? 'pointer-events-auto cursor-pointer transition hover:fill-cyan-400/25' : undefined}
            onClick={
              !compact && onBoxClick
                ? (e) => {
                    e.stopPropagation();
                    onBoxClick(box, kind);
                  }
                : undefined
            }
          >
            {!compact && onBoxClick && <title>{tag} — Click to find visually similar object crops</title>}
          </rect>
          {!compact && (
            <>
              <rect
                x={x1}
                y={Math.max(0, y1 - fontSize - 6)}
                width={Math.min(w - x1, Math.max(54, tag.length * fontSize * 0.62 + 10))}
                height={fontSize + 6}
                fill={stroke}
                rx={3}
              />
              <text
                x={x1 + 5}
                y={Math.max(fontSize, y1 - 4)}
                fill="#ffffff"
                fontSize={fontSize}
                fontWeight="700"
                fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
              >
                {tag}
              </text>
            </>
          )}
        </g>
      );
    });

  return (
    <svg
      viewBox={`0 0 ${w} ${h}`}
      preserveAspectRatio={compact ? 'xMidYMid slice' : 'xMidYMid meet'}
      className="pointer-events-none absolute inset-0 h-full w-full"
    >
      {renderGroup(gtBoxes, 'gt', 'GT: ')}
      {renderGroup(aBoxes, 'a', 'A: ')}
      {renderGroup(bBoxes, 'b', 'B: ')}
    </svg>
  );
}
