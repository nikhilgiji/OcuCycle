import { useState } from 'react';
import { Activity, CheckCircle2 } from 'lucide-react';
import { api } from '../api';
import { InfoTooltip } from './InfoTooltip';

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

export function PostTrainingAuditsPanel({ onError }: { onError?: (msg: string) => void }) {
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

  return (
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
  );
}
