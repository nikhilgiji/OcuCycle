import { useCallback, useEffect, useRef, useState } from 'react';
import { Activity, ArrowRight, CheckCircle2, Layers, Sparkles } from 'lucide-react';
import { api } from '../api';
import { InfoTooltip } from './InfoTooltip';

export interface CatalogDrilldownSlice {
  label: string;
  paths: string[];
  runAId?: string;
  runBId?: string;
}

const SAMPLE_NOISE_GT = JSON.stringify(
  [
    { image: 'frame_01.jpg', label: 'person', box_xyxy: [100, 80, 220, 300] },
    { image: 'frame_01.jpg', label: 'car', box_xyxy: [320, 140, 500, 250] },
    { image: 'frame_01.jpg', label: 'cup', box_xyxy: [10, 10, 45, 55] },
  ],
  null,
  2
);

const SAMPLE_NOISE_PREDS = JSON.stringify(
  [
    { image: 'frame_01.jpg', label: 'person', box_xyxy: [102, 82, 218, 298], score: 0.95 },
    { image: 'frame_01.jpg', label: 'truck', box_xyxy: [322, 142, 498, 249], score: 0.89 },
    { image: 'frame_01.jpg', label: 'bicycle', box_xyxy: [520, 180, 610, 290], score: 0.87 },
  ],
  null,
  2
);

const SAMPLE_REG_GT = JSON.stringify(
  [
    { label: 'person', box_xyxy: [10, 10, 35, 35], tags: ['night'] },
    { label: 'car', box_xyxy: [100, 100, 260, 220], tags: ['day'] },
    { label: 'cone', box_xyxy: [300, 200, 322, 226], tags: ['night'] },
  ],
  null,
  2
);

const SAMPLE_REG_A = JSON.stringify(
  [
    { label: 'person', box_xyxy: [10, 10, 34, 34], score: 0.88, tags: ['night'] },
    { label: 'car', box_xyxy: [102, 102, 258, 219], score: 0.94, tags: ['day'] },
    { label: 'cone', box_xyxy: [300, 200, 322, 226], score: 0.72, tags: ['night'] },
  ],
  null,
  2
);

const SAMPLE_REG_B = JSON.stringify(
  [
    { label: 'person', box_xyxy: [10, 10, 34, 34], score: 0.91, tags: ['night'] },
    { label: 'car', box_xyxy: [100, 100, 260, 220], score: 0.97, tags: ['day'] },
  ],
  null,
  2
);

const SAMPLE_FLICKER = JSON.stringify(
  [
    { frame_index: 0, filename: 'f_000.jpg', detections: [{ label: 'pallet', box_xyxy: [50, 60, 180, 200], score: 0.91 }] },
    { frame_index: 1, filename: 'f_001.jpg', detections: [] },
    { frame_index: 2, filename: 'f_002.jpg', detections: [{ label: 'pallet', box_xyxy: [54, 62, 184, 202], score: 0.89 }] },
    { frame_index: 3, filename: 'f_003.jpg', detections: [{ label: 'box', box_xyxy: [58, 63, 186, 203], score: 0.62 }] },
    { frame_index: 4, filename: 'f_004.jpg', detections: [{ label: 'pallet', box_xyxy: [60, 64, 189, 204], score: 0.93 }] },
  ],
  null,
  2
);

export function PostTrainingAuditsPanel({
  projectId = 'default',
  onInspectSlice,
  onError,
}: {
  projectId?: string;
  onInspectSlice?: (slice: CatalogDrilldownSlice) => void;
  onError?: (msg: string) => void;
}) {
  const onErrorRef = useRef(onError);
  onErrorRef.current = onError;

  const [evalRuns, setEvalRuns] = useState<any[]>([]);
  const [runAId, setRunAId] = useState<string>('');
  const [runBId, setRunBId] = useState<string>('');
  const [runDiff, setRunDiff] = useState<any | null>(null);
  const [seedingDemo, setSeedingDemo] = useState<boolean>(false);
  const [diffingRuns, setDiffingRuns] = useState<boolean>(false);

  const [noiseGt, setNoiseGt] = useState(SAMPLE_NOISE_GT);
  const [noisePred, setNoisePred] = useState(SAMPLE_NOISE_PREDS);
  const [noiseRes, setNoiseRes] = useState<any | null>(null);

  const [regGt, setRegGt] = useState(SAMPLE_REG_GT);
  const [regA, setRegA] = useState(SAMPLE_REG_A);
  const [regB, setRegB] = useState(SAMPLE_REG_B);
  const [regRes, setRegRes] = useState<any | null>(null);

  const [flickerJson, setFlickerJson] = useState(SAMPLE_FLICKER);
  const [flickerRes, setFlickerRes] = useState<any | null>(null);

  const [parityFp32, setParityFp32] = useState(SAMPLE_REG_A);
  const [parityQuant, setParityQuant] = useState(SAMPLE_REG_B);
  const [parityRes, setParityRes] = useState<any | null>(null);

  const loadRuns = useCallback(async () => {
    try {
      const res = await api.v3AnalyticsEvalRuns(projectId);
      setEvalRuns(res.items);
      if (res.items.length >= 2) {
        setRunBId((prev) => prev || res.items[0].id);
        setRunAId((prev) => prev || res.items[1].id);
      } else if (res.items.length === 1) {
        setRunAId((prev) => prev || res.items[0].id);
      }
    } catch {
      // ignore initial empty runs
    }
  }, [projectId]);

  useEffect(() => {
    setRunAId('');
    setRunBId('');
    setRunDiff(null);
    loadRuns();
  }, [projectId, loadRuns]);

  return (
    <div className="space-y-5">
      {/* 0. Versioned Run-vs-Run TP/FP/FN & TIDE Click-to-Inspect Drill-Down (DuckDB) */}
      <section className="rounded-2xl border border-indigo-200/80 bg-white p-5 shadow-2xs space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <Layers className="h-4 w-4 text-indigo-600" />
              <h3 className="text-sm font-semibold text-slate-900">
                Versioned Run-vs-Run SQL Diff &amp; Clickable TP/FP/FN Catalog Drill-Down
              </h3>
              <InfoTooltip
                title="Clickable TP/FP/FN & TIDE Drill-Down"
                body="Compare any two saved per-sample model evaluation runs and click any regression bucket, TIDE error type, or slice row to jump directly into Dataset Catalog with GT + Model A + Model B overlays turned on."
                docSection="model-evaluation"
              />
            </div>
            <p className="mt-0.5 text-xs text-slate-500">
              Click any improvement, regression, or TIDE error pill below to visually inspect those exact images with overlays in Dataset Catalog.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={seedingDemo}
              onClick={async () => {
                setSeedingDemo(true);
                try {
                  const res = await api.v3AnalyticsSeedDemoRuns({ project_id: projectId, max_images: 24 });
                  await loadRuns();
                  setRunAId(res.run_a.id);
                  setRunBId(res.run_b.id);
                  setRunDiff(res.diff);
                } catch (e) {
                  onErrorRef.current?.(String(e));
                } finally {
                  setSeedingDemo(false);
                }
              }}
              className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-1.5 text-xs font-semibold text-indigo-700 hover:bg-indigo-100 disabled:opacity-50"
            >
              <Sparkles className="h-3.5 w-3.5" />
              {seedingDemo ? 'Seeding A vs. B...' : 'Seed Demo Model A vs. B Runs'}
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-end gap-3">
          <div className="min-w-[200px] flex-1">
            <label className="mb-1 block text-[11px] font-medium text-slate-600">Baseline Run (Model A)</label>
            <select
              value={runAId}
              onChange={(e) => setRunAId(e.target.value)}
              className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800"
            >
              <option value="">Select Model A run...</option>
              {evalRuns.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.run_name} ({r.model_name} · F1 {(Number(r.summary?.f1 ?? 0) * 100).toFixed(1)}%)
                </option>
              ))}
            </select>
          </div>
          <div className="min-w-[200px] flex-1">
            <label className="mb-1 block text-[11px] font-medium text-slate-600">Candidate Run (Model B)</label>
            <select
              value={runBId}
              onChange={(e) => setRunBId(e.target.value)}
              className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800"
            >
              <option value="">Select Model B run...</option>
              {evalRuns.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.run_name} ({r.model_name} · F1 {(Number(r.summary?.f1 ?? 0) * 100).toFixed(1)}%)
                </option>
              ))}
            </select>
          </div>
          <button
            type="button"
            disabled={diffingRuns || !runAId || !runBId}
            onClick={async () => {
              setDiffingRuns(true);
              try {
                const d = await api.v3AnalyticsDiffEvalRuns({ project_id: projectId, run_a_id: runAId, run_b_id: runBId });
                setRunDiff(d);
              } catch (e) {
                onErrorRef.current?.(String(e));
              } finally {
                setDiffingRuns(false);
              }
            }}
            className="rounded-lg bg-indigo-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
          >
            {diffingRuns ? 'Diffing...' : 'Compare Runs'}
          </button>
        </div>

        {runDiff && (
          <div className="space-y-4 border-t border-slate-100 pt-3">
            <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
              {Object.entries(runDiff.drilldowns || {}).map(([key, bucket]: [string, any]) => {
                const isFix = key.includes('fixed');
                return (
                  <button
                    key={key}
                    type="button"
                    disabled={!bucket.count || !onInspectSlice}
                    onClick={() =>
                      onInspectSlice?.({
                        label: `${bucket.label} (${bucket.count})`,
                        paths: bucket.samples || [],
                        runAId: runDiff.run_a?.id,
                        runBId: runDiff.run_b?.id,
                      })
                    }
                    className={`flex flex-col justify-between rounded-xl border p-3 text-left transition disabled:opacity-50 ${
                      isFix
                        ? 'border-emerald-200 bg-emerald-50/60 hover:border-emerald-400'
                        : 'border-rose-200 bg-rose-50/60 hover:border-rose-400'
                    }`}
                  >
                    <div className="text-[11px] font-semibold text-slate-700">{bucket.label}</div>
                    <div className="mt-2 flex items-end justify-between">
                      <span className={`text-xl font-bold tabular-nums ${isFix ? 'text-emerald-700' : 'text-rose-700'}`}>
                        {bucket.count}
                      </span>
                      <span className="inline-flex items-center gap-1 text-[11px] font-semibold text-indigo-700">
                        Inspect in Catalog <ArrowRight className="h-3 w-3" />
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>

            {/* Clickable TIDE Error Buckets for Model B */}
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-[11px] font-semibold text-slate-500 uppercase">TIDE Click-to-Inspect (Model B):</span>
              {Object.entries(runDiff.tide_drilldowns?.run_b || {}).map(([errType, info]: [string, any]) => (
                <button
                  key={errType}
                  type="button"
                  disabled={!info.count || !onInspectSlice}
                  onClick={() =>
                    onInspectSlice?.({
                      label: `TIDE ${errType.toUpperCase()} Errors — ${runDiff.run_b?.run_name} (${info.count})`,
                      paths: info.samples || [],
                      runAId: runDiff.run_a?.id,
                      runBId: runDiff.run_b?.id,
                    })
                  }
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 font-mono text-[11px] font-semibold text-slate-700 transition hover:border-indigo-400 hover:bg-indigo-50 hover:text-indigo-700 disabled:opacity-40"
                >
                  <span className="uppercase">{errType}</span>
                  <span className="rounded bg-white px-1.5 py-0.2 text-[10px] tabular-nums">{info.count}</span>
                </button>
              ))}
            </div>

            {/* Clickable Slice Matrix Rows */}
            {Array.isArray(runDiff.slice_matrix) && runDiff.slice_matrix.length > 0 && (
              <div className="overflow-x-auto rounded-xl border border-slate-200">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 text-[11px] font-semibold text-slate-500 uppercase">
                    <tr>
                      <th className="px-3 py-2">Slice</th>
                      <th className="px-3 py-2">Samples</th>
                      <th className="px-3 py-2">Model A F1</th>
                      <th className="px-3 py-2">Model B F1</th>
                      <th className="px-3 py-2">Δ F1</th>
                      <th className="px-3 py-2 text-right">Visual Drill-Down</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {runDiff.slice_matrix.map((row: any) => (
                      <tr key={row.slice} className="hover:bg-slate-50/70">
                        <td className="px-3 py-2 font-mono font-semibold text-slate-800">{row.slice}</td>
                        <td className="px-3 py-2 tabular-nums">{row.sample_count}</td>
                        <td className="px-3 py-2 font-mono tabular-nums">{(row.f1_a * 100).toFixed(1)}%</td>
                        <td className="px-3 py-2 font-mono tabular-nums">{(row.f1_b * 100).toFixed(1)}%</td>
                        <td className={`px-3 py-2 font-mono font-bold tabular-nums ${row.delta_f1 >= 0 ? 'text-emerald-600' : 'text-rose-600'}`}>
                          {row.delta_f1 >= 0 ? '+' : ''}{(row.delta_f1 * 100).toFixed(1)}%
                        </td>
                        <td className="px-3 py-2 text-right">
                          <button
                            type="button"
                            onClick={() =>
                              onInspectSlice?.({
                                label: `Slice "${row.slice}" (${row.sample_count} samples)`,
                                paths: row.samples || [],
                                runAId: runDiff.run_a?.id,
                                runBId: runDiff.run_b?.id,
                              })
                            }
                            className="inline-flex items-center gap-1 rounded-md bg-indigo-50 px-2.5 py-1 text-[11px] font-semibold text-indigo-700 hover:bg-indigo-100"
                          >
                            Inspect Slice <ArrowRight className="h-3 w-3" />
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </section>

      <div className="grid gap-5 lg:grid-cols-2">
      {/* 1. Label Noise Auditor */}
      <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs space-y-3">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <h3 className="text-sm font-semibold text-slate-900">1. Label Noise &amp; Disagreement Auditor</h3>
            <InfoTooltip
              title="Label Noise Auditor"
              body="Compares human ground-truth boxes against a strong reference model to flag likely missing annotations, class swaps, and phantom labels before training."
              docSection="model-evaluation"
            />
          </div>
          <button
            type="button"
            onClick={async () => {
              try {
                setNoiseRes(
                  await api.v3EvalLabelNoise({
                    ground_truth: JSON.parse(noiseGt),
                    reference_predictions: JSON.parse(noisePred),
                  })
                );
              } catch (e) {
                onError?.(String(e));
              }
            }}
            className="rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700"
          >
            Audit Labels
          </button>
        </div>
        <div className="grid grid-cols-2 gap-2">
          <textarea rows={4} value={noiseGt} onChange={(e) => setNoiseGt(e.target.value)} className="rounded-lg border border-slate-300 p-2 font-mono text-[10px]" />
          <textarea rows={4} value={noisePred} onChange={(e) => setNoisePred(e.target.value)} className="rounded-lg border border-slate-300 p-2 font-mono text-[10px]" />
        </div>
        {noiseRes && (
          <div className="space-y-1.5 rounded-xl bg-slate-50 p-3 text-xs">
            <div className="flex items-center justify-between font-semibold">
              <span>Dataset Health Score: {noiseRes.dataset_health_score}%</span>
              <span className="font-mono text-rose-700">{noiseRes.total_issues} issue(s)</span>
            </div>
            {noiseRes.findings.slice(0, 4).map((f: any, i: number) => (
              <div key={i} className="rounded bg-white px-2 py-1 text-[11px] ring-1 ring-slate-200">
                <strong className="uppercase text-indigo-700">{f.issue_type}</strong>: {f.reason}
              </div>
            ))}
          </div>
        )}
      </section>

      {/* 2. Slice-by-Slice Model A vs Model B Regression Matrix */}
      <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs space-y-3">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <h3 className="text-sm font-semibold text-slate-900">2. Slice Regression Matrix: Model A vs. B</h3>
            <InfoTooltip
              title="Slice Regression Gate"
              body="Breaks down Model A vs. Model B F1 across slices (night/day, small/large boxes, tags) so an aggregate mAP gain cannot hide a silent night-time or small-object regression."
              docSection="model-evaluation"
              align="right"
            />
          </div>
          <button
            type="button"
            onClick={async () => {
              try {
                setRegRes(
                  await api.v3EvalSliceRegression({
                    ground_truth: JSON.parse(regGt),
                    model_a_predictions: JSON.parse(regA),
                    model_b_predictions: JSON.parse(regB),
                  })
                );
              } catch (e) {
                onError?.(String(e));
              }
            }}
            className="rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800"
          >
            Run Regression Gate
          </button>
        </div>
        <div className="grid grid-cols-3 gap-1.5">
          <textarea rows={4} value={regGt} onChange={(e) => setRegGt(e.target.value)} className="rounded-lg border border-slate-300 p-1.5 font-mono text-[10px]" title="Ground Truth" />
          <textarea rows={4} value={regA} onChange={(e) => setRegA(e.target.value)} className="rounded-lg border border-slate-300 p-1.5 font-mono text-[10px]" title="Model A Baseline" />
          <textarea rows={4} value={regB} onChange={(e) => setRegB(e.target.value)} className="rounded-lg border border-slate-300 p-1.5 font-mono text-[10px]" title="Model B Candidate" />
        </div>
        {regRes && (
          <div className="space-y-1.5 rounded-xl bg-slate-50 p-3 text-xs">
            <div className="flex items-center justify-between font-semibold">
              <span>Overall CI Gate</span>
              <span className={`rounded-full px-2 py-0.5 text-[11px] ${regRes.overall_gate === 'PASS' ? 'bg-emerald-100 text-emerald-800' : 'bg-rose-100 text-rose-800'}`}>
                {regRes.overall_gate} ({regRes.regression_slices_count} regression slices)
              </span>
            </div>
            <div className="max-h-36 overflow-y-auto space-y-1">
              {regRes.slices.map((s: any) => (
                <div key={s.slice} className="flex items-center justify-between rounded bg-white px-2 py-1 font-mono text-[10px] ring-1 ring-slate-200">
                  <span>{s.slice} (gt={s.gt_count})</span>
                  <span>
                    F1: {s.model_a.f1} → {s.model_b.f1} ({s.delta_f1 >= 0 ? '+' : ''}{s.delta_f1}) · <strong>{s.gate_status}</strong>
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}
      </section>

      {/* 3. Temporal Flicker Hard-Example Miner */}
      <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs space-y-3">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <h3 className="flex items-center gap-1.5 text-sm font-semibold text-slate-900">
              <Activity className="h-4 w-4 text-amber-600" />
              3. Temporal Flicker Hard-Example Miner
            </h3>
            <InfoTooltip
              title="Temporal Flicker Mining"
              body="Detects 1-frame dropouts and class flips across consecutive video frames (e.g. pallet → missing → pallet) to surface high-value hard frames for retraining."
              docSection="model-evaluation"
            />
          </div>
          <button
            type="button"
            onClick={async () => {
              try {
                setFlickerRes(await api.v3EvalTemporalFlicker({ frames: JSON.parse(flickerJson) }));
              } catch (e) {
                onError?.(String(e));
              }
            }}
            className="rounded-lg bg-amber-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-amber-700"
          >
            Mine Flicker Frames
          </button>
        </div>
        <textarea rows={4} value={flickerJson} onChange={(e) => setFlickerJson(e.target.value)} className="w-full rounded-lg border border-slate-300 p-2 font-mono text-[10px]" />
        {flickerRes && (
          <div className="space-y-1.5 rounded-xl bg-amber-50/70 p-3 text-xs text-amber-950">
            <div className="font-semibold">
              Found {flickerRes.flicker_events_count} instability event(s) — Hard Frames: [{flickerRes.hard_frame_indices.join(', ')}]
            </div>
            {flickerRes.events.map((ev: any, i: number) => (
              <div key={i} className="rounded bg-white px-2 py-1 font-mono text-[10px]">
                Frame #{ev.frame_index} ({ev.filename}) · <strong>{ev.event_type}</strong> · expected {ev.expected_label}{ev.observed_label ? ` (saw ${ev.observed_label})` : ''}
              </div>
            ))}
          </div>
        )}
      </section>

      {/* 4. FP32 vs INT8 Quantization Parity Audit */}
      <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs space-y-3">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <h3 className="flex items-center gap-1.5 text-sm font-semibold text-slate-900">
              <CheckCircle2 className="h-4 w-4 text-emerald-600" />
              4. FP32 vs. FP16/INT8 Quantization Parity Gate
            </h3>
            <InfoTooltip
              title="Quantization Parity Gate"
              body="Measures box IoU drift, score MAE, and dropped detections between your FP32 baseline and quantized ONNX/INT8/TensorRT model before edge deployment."
              docSection="model-evaluation"
              align="right"
            />
          </div>
          <button
            type="button"
            onClick={async () => {
              try {
                setParityRes(
                  await api.v3EvalQuantizationParity({
                    fp32_predictions: JSON.parse(parityFp32),
                    quantized_predictions: JSON.parse(parityQuant),
                  })
                );
              } catch (e) {
                onError?.(String(e));
              }
            }}
            className="rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-700"
          >
            Verify Parity
          </button>
        </div>
        <div className="grid grid-cols-2 gap-2">
          <textarea rows={4} value={parityFp32} onChange={(e) => setParityFp32(e.target.value)} className="rounded-lg border border-slate-300 p-2 font-mono text-[10px]" />
          <textarea rows={4} value={parityQuant} onChange={(e) => setParityQuant(e.target.value)} className="rounded-lg border border-slate-300 p-2 font-mono text-[10px]" />
        </div>
        {parityRes && (
          <div className="space-y-1 rounded-xl bg-slate-50 p-3 font-mono text-[11px]">
            <div className="flex items-center justify-between">
              <span className="font-bold">Parity Gate: {parityRes.gate_status}</span>
              <span>Match Rate: {(parityRes.match_rate * 100).toFixed(1)}%</span>
            </div>
            <div className="text-slate-600">
              Mean IoU Drift: {parityRes.mean_iou_drift} · Score MAE: {parityRes.score_mae} · Dropped: {parityRes.fp32_dropped_boxes}
            </div>
          </div>
        )}
      </section>
      </div>
    </div>
  );
}
