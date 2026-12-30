import { useEffect, useState } from 'react';
import {
  Activity,
  Box,
  CheckCircle2,
  Compass,
  FileSearch,
  GitBranch,
  Layers,
  Play,
  ShieldAlert,
  Sliders,
  Trash2,
} from 'lucide-react';
import { api } from '../api';

interface ProductionBlueprintPanelProps {
  projectId: string;
  projectName: string;
  onError: (msg: string) => void;
  onOpenReviewQueue?: () => void;
}

type SubTab = 'splitting' | 'calibration' | 'vision_post' | 'ocr_vlm' | 'spatial3d' | 'shadow';

export function ProductionBlueprintPanel({
  projectId,
  projectName,
  onError,
  onOpenReviewQueue,
}: ProductionBlueprintPanelProps) {
  const [subTab, setSubTab] = useState<SubTab>('splitting');
  const [busy, setBusy] = useState(false);

  // 1. Smart Splitting & Golden Slices
  const [splitGroupBy, setSplitGroupBy] = useState('camera_id');
  const [valCount, setValCount] = useState('20');
  const [testCount, setTestCount] = useState('20');
  const [stratifyMl, setStratifyMl] = useState(true);
  const [splitResult, setSplitResult] = useState<Record<string, any> | null>(null);
  const [ltStrategy, setLtStrategy] = useState('effective_number');
  const [ltResult, setLtResult] = useState<Record<string, any> | null>(null);
  const [goldenSlices, setGoldenSlices] = useState<Record<string, any>[]>([]);
  const [sliceName, setSliceName] = useState('night_glare');
  const [sliceMinF1, setSliceMinF1] = useState('0.80');
  const [goldenGateRes, setGoldenGateRes] = useState<Record<string, any> | null>(null);

  // 2. Calibration, Multi-Label SLA & Per-Class NMS
  const [calMode, setCalMode] = useState<'multiclass' | 'multilabel'>('multiclass');
  const [tempRes, setTempRes] = useState<Record<string, any> | null>(null);
  const [slaObjective, setSlaObjective] = useState('max_recall_at_precision');
  const [slaMinPrec, setSlaMinPrec] = useState('0.90');
  const [mlThreshRes, setMlThreshRes] = useState<Record<string, any> | null>(null);
  const [nmsMode, setNmsMode] = useState<'class_aware' | 'class_agnostic' | 'nms_free'>('class_aware');
  const [nmsRes, setNmsRes] = useState<Record<string, any> | null>(null);

  // 3. SAHI + WBF, Mask Cleanup & Panoptic PQ
  const [sahiMergeMode, setSahiMergeMode] = useState<'wbf' | 'nms'>('wbf');
  const [sahiRes, setSahiRes] = useState<Record<string, any> | null>(null);
  const [maskRes, setMaskRes] = useState<Record<string, any> | null>(null);
  const [panopticRes, setPanopticRes] = useState<Record<string, any> | null>(null);

  // 4. OCR & VLM Audit
  const [ocrValidator, setOcrValidator] = useState('vin');
  const [ocrText, setOcrText] = useState('1HGCM82633A004352');
  const [ocrValRes, setOcrValRes] = useState<Record<string, any> | null>(null);
  const [ocrEvalRes, setOcrEvalRes] = useState<Record<string, any> | null>(null);
  const [vlmAuditRes, setVlmAuditRes] = useState<Record<string, any> | null>(null);

  // 5. 3D Calibration & Kalman-Hungarian Tracker
  const [calibInjectFlip, setCalibInjectFlip] = useState(false);
  const [calib3dRes, setCalib3dRes] = useState<Record<string, any> | null>(null);
  const [track3dRes, setTrack3dRes] = useState<Record<string, any> | null>(null);

  // 6. Shadow Mode Loop
  const [shadowTask, setShadowTask] = useState<'detection' | 'classification' | 'ocr'>('detection');
  const [shadowAutoEnqueue, setShadowAutoEnqueue] = useState(true);
  const [shadowRes, setShadowRes] = useState<Record<string, any> | null>(null);

  const loadGoldenSlices = async () => {
    try {
      const res = await api.v3BlueprintListGoldenSlices();
      setGoldenSlices(res.items || []);
    } catch {
      // ignore if empty
    }
  };

  useEffect(() => {
    loadGoldenSlices();
  }, [projectId]);

  const runSmartSplitDemo = async () => {
    setBusy(true);
    try {
      const samples = Array.from({ length: 240 }, (_, i) => {
        const cam = `cam_${i % 24}`;
        const labels = i % 15 === 0 ? ['rare_defect', 'scratch'] : i % 4 === 0 ? ['pedestrian', 'night'] : ['car'];
        return {
          sample_id: `frame_${String(i).padStart(4, '0')}`,
          relative_path: `${cam}/clip_${String(i).padStart(4, '0')}.jpg`,
          camera_id: cam,
          lat: 37.75 + (i % 12) * 0.02,
          lon: -122.42 + (i % 8) * 0.02,
          vendor_template: `tpl_${i % 10}`,
          labels,
        };
      });
      const res = await api.v3BlueprintSmartSplit({
        samples,
        val_count: Math.max(1, Number(valCount) || 20),
        test_count: Math.max(1, Number(testCount) || 20),
        group_by: splitGroupBy,
        stratify_multilabel: stratifyMl,
        seed: 42,
      });
      setSplitResult(res);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const runLongTailDemo = async () => {
    setBusy(true);
    try {
      const samples = [
        ...Array.from({ length: 400 }, (_, i) => ({ sample_id: `ok_${i}`, labels: ['normal'] })),
        ...Array.from({ length: 45 }, (_, i) => ({ sample_id: `sc_${i}`, labels: ['scratch'] })),
        ...Array.from({ length: 12 }, (_, i) => ({ sample_id: `cr_${i}`, labels: ['micro_crack'] })),
        ...Array.from({ length: 4 }, (_, i) => ({ sample_id: `dl_${i}`, labels: ['delamination', 'micro_crack'] })),
      ];
      const res = await api.v3BlueprintLongTailWeights({ samples, strategy: ltStrategy });
      setLtResult(res);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleSaveGoldenSlice = async () => {
    setBusy(true);
    try {
      await api.v3BlueprintUpsertGoldenSlice({
        name: sliceName.trim() || 'night_glare',
        description: 'CI/CD regression unit-test slice',
        sample_ids: ['ng_001', 'ng_002', 'ng_003'],
        min_f1: Number(sliceMinF1) || 0.8,
        min_recall: 0.75,
        min_precision: 0.75,
        tags: ['ci_gate', 'edge_case'],
      });
      await loadGoldenSlices();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleRunGoldenGate = async () => {
    setBusy(true);
    try {
      const res = await api.v3BlueprintEvalGoldenSlices({
        samples: [
          {
            sample_id: 'ng_001',
            gt_boxes: [{ bbox: [10, 10, 110, 110], label: 'pedestrian' }],
            pred_boxes: [{ bbox: [12, 12, 108, 108], label: 'pedestrian', score: 0.92 }],
          },
          {
            sample_id: 'ng_002',
            gt_boxes: [{ bbox: [20, 20, 120, 120], label: 'pedestrian' }],
            pred_boxes: [{ bbox: [21, 19, 118, 121], label: 'pedestrian', score: 0.88 }],
          },
          {
            sample_id: 'ng_003',
            gt_boxes: [{ bbox: [40, 40, 140, 140], label: 'cyclist' }],
            pred_boxes: [{ bbox: [42, 41, 138, 142], label: 'cyclist', score: 0.84 }],
          },
        ],
      });
      setGoldenGateRes(res);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const runTemperatureDemo = async () => {
    setBusy(true);
    try {
      // Simulate an overconfident classifier (logits scaled 3x too sharp)
      const logits: number[][] = [];
      const labels: any[] = [];
      for (let i = 0; i < 300; i += 1) {
        const y = i % 3;
        const noisy = i % 5 === 0 ? (y + 1) % 3 : y;
        const row = [-2.2, -2.2, -2.2];
        row[noisy] = 4.8;
        logits.push(row);
        labels.push(calMode === 'multiclass' ? y : [y === 0 ? 1 : 0, y === 1 ? 1 : 0, y === 2 ? 1 : 0]);
      }
      const res = await api.v3BlueprintTempScale({ logits, labels, mode: calMode, n_bins: 10 });
      setTempRes(res);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const runMultiLabelSlaDemo = async () => {
    setBusy(true);
    try {
      const probs: number[][] = [];
      const targets: number[][] = [];
      for (let i = 0; i < 200; i += 1) {
        const defect = i < 40 ? 1 : 0;
        const blur = i % 5 === 0 ? 1 : 0;
        const glare = i % 7 === 0 ? 1 : 0;
        probs.push([
          defect ? 0.35 + (i % 10) * 0.055 : 0.04 + (i % 8) * 0.03,
          blur ? 0.58 + (i % 6) * 0.06 : 0.1 + (i % 9) * 0.045,
          glare ? 0.42 + (i % 7) * 0.07 : 0.08 + (i % 6) * 0.05,
        ]);
        targets.push([defect, blur, glare]);
      }
      const res = await api.v3BlueprintMultiLabelThresholds({
        probs,
        targets,
        class_names: ['critical_defect', 'motion_blur', 'sun_glare'],
        objective: slaObjective,
        min_precision: Number(slaMinPrec) || 0.9,
      });
      setMlThreshRes(res);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const runPerClassNmsDemo = async () => {
    setBusy(true);
    try {
      const samples = [
        {
          gt_boxes: [
            { bbox: [10, 10, 90, 90], label: 'defect' },
            { bbox: [150, 120, 260, 240], label: 'worker' },
          ],
          pred_boxes: [
            { bbox: [11, 11, 89, 89], label: 'defect', score: 0.34 },
            { bbox: [14, 13, 92, 91], label: 'defect', score: 0.28 },
            { bbox: [152, 122, 258, 238], label: 'worker', score: 0.88 },
            { bbox: [155, 125, 262, 242], label: 'worker', score: 0.41 },
            { bbox: [300, 300, 360, 360], label: 'worker', score: 0.31 },
          ],
        },
      ];
      const res = await api.v3BlueprintPerClassNms({ samples, nms_mode: nmsMode });
      setNmsRes(res);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const runSahiWbfDemo = async () => {
    setBusy(true);
    try {
      const res = await api.v3BlueprintSahiMerge({
        merge_mode: sahiMergeMode,
        iou_thr: 0.5,
        detections: [
          { bbox: [120, 140, 152, 174], score: 0.86, label: 'tiny_bolt' },
          { bbox: [122, 141, 155, 175], score: 0.79, label: 'tiny_bolt' },
          { bbox: [119, 138, 151, 173], score: 0.72, label: 'tiny_bolt' },
          { bbox: [610, 420, 642, 454], score: 0.91, label: 'micro_crack' },
          { bbox: [612, 421, 644, 455], score: 0.83, label: 'micro_crack' },
        ],
      });
      setSahiRes(res);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const runMaskPostDemo = async () => {
    setBusy(true);
    try {
      const mask = Array.from({ length: 48 }, (_, y) =>
        Array.from({ length: 48 }, (_, x) => {
          const inMain = x >= 10 && x <= 36 && y >= 10 && y <= 36;
          const isHole = x >= 20 && x <= 24 && y >= 20 && y <= 24;
          const isSpeckle = (x === 2 && y === 2) || (x === 44 && y === 43);
          return (inMain && !isHole) || isSpeckle ? 1 : 0;
        })
      );
      const res = await api.v3BlueprintMaskPostprocess({ mask, min_area_px: 25, fill_holes: true, open_kernel: 3, close_kernel: 3 });
      setMaskRes(res);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const runPanopticDemo = async () => {
    setBusy(true);
    try {
      const mkBox = (x1: number, y1: number, x2: number, y2: number) =>
        Array.from({ length: 20 }, (_, y) => Array.from({ length: 20 }, (_, x) => (x >= x1 && x < x2 && y >= y1 && y < y2 ? 1 : 0)));
      const res = await api.v3BlueprintPanopticEval({
        thing_classes: ['car'],
        stuff_classes: ['road'],
        samples: [
          {
            gt_segments: [
              { id: 1, category: 'car', is_thing: true, mask: mkBox(2, 2, 10, 10) },
              { id: 2, category: 'road', is_thing: false, mask: mkBox(0, 12, 20, 20) },
            ],
            pred_segments: [
              { id: 1, category: 'car', is_thing: true, mask: mkBox(2, 2, 9, 10) },
              { id: 2, category: 'road', is_thing: false, mask: mkBox(0, 12, 20, 20) },
            ],
          },
        ],
      });
      setPanopticRes(res);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const runOcrValidate = async () => {
    setBusy(true);
    try {
      const res = await api.v3BlueprintOcrValidate({
        text: ocrText,
        validator: ocrValidator,
        pattern: ocrValidator === 'regex' ? '^[A-Z]{2}-[0-9]{4}$' : undefined,
        lexicon: ocrValidator === 'lexicon' ? ['INVOICE', 'TOTAL', 'SERIAL', 'APPROVED'] : undefined,
        auto_repair_confusables: true,
      });
      setOcrValRes(res);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const runOcrEvalAndVlmDemo = async () => {
    setBusy(true);
    try {
      const [oRes, vRes] = await Promise.all([
        api.v3BlueprintOcrEval({
          validator: 'vin',
          samples: [
            { sample_id: 'plate_1', gt_text: '1HGCM82633A004352', pred_text: '1HGCM82633A004352' },
            { sample_id: 'plate_2', gt_text: '1HGCM82633A004352', pred_text: '1HGCM82633AOO4352' },
            { sample_id: 'plate_3', gt_text: 'WBA3B5C50DF594821', pred_text: 'WBA3B5C50DF594821' },
          ],
        }),
        api.v3BlueprintVlmAudit({
          json_schema: {
            type: 'object',
            required: ['scene', 'pedestrian_count'],
            properties: {
              scene: { type: 'string', enum: ['urban', 'highway', 'warehouse'] },
              pedestrian_count: { type: 'integer', minimum: 0 },
            },
          },
          count_field: 'pedestrian_count',
          records: [
            {
              sample_id: 'vlm_01',
              vlm_output: '{"scene":"urban","pedestrian_count":2}',
              gt_boxes: [{ label: 'pedestrian' }, { label: 'pedestrian' }],
            },
            {
              sample_id: 'vlm_02',
              vlm_output: '{"scene":"urban","pedestrian_count":5}',
              gt_boxes: [{ label: 'pedestrian' }, { label: 'pedestrian' }],
            },
          ],
        }),
      ]);
      setOcrEvalRes(oRes);
      setVlmAuditRes(vRes);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const runSpatial3dChecks = async () => {
    setBusy(true);
    try {
      const sign = calibInjectFlip ? -1.0 : 1.0;
      const [cRes, tRes] = await Promise.all([
        api.v3BlueprintSpatialCalib({
          K: [
            [920, 0, 640],
            [0, 920, 360],
            [0, 0, 1],
          ],
          T_cam_lidar: [
            [0, -1 * sign, 0, 0],
            [0, 0, -1, 0.2],
            [1, 0, 0, -0.3],
            [0, 0, 0, 1],
          ],
          image_width: 1280,
          image_height: 720,
          points_xyz: [
            [12.0, 0.2, 0.0],
            [15.0, -1.0, 0.3],
            [18.0, 1.2, -0.1],
          ],
        }),
        api.v3BlueprintSpatialTrack({
          dt_seconds: 0.1,
          frames: Array.from({ length: 12 }, (_, k) => ({
            frame_id: k,
            cuboids: [
              {
                label: 'car',
                center: [10.0 + k * 1.2 + (k % 2 === 0 ? 0.35 : -0.35), 2.0 + (k % 2 === 0 ? 0.25 : -0.25), 0.8],
                size: [4.4, 1.8, 1.5],
                yaw: k === 6 ? Math.PI : 0.05,
                score: 0.91,
              },
            ],
          })),
        }),
      ]);
      setCalib3dRes(cRes);
      setTrack3dRes(tRes);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const runShadowDemo = async () => {
    setBusy(true);
    try {
      const observations =
        shadowTask === 'detection'
          ? [
              {
                sample_id: 'cam0_0001.jpg',
                relative_path: 'shadow/cam0_0001.jpg',
                prod_a: { latency_ms: 14.2, boxes: [{ bbox: [10, 10, 100, 100], label: 'car', score: 0.92 }] },
                shadow_b: { latency_ms: 16.5, boxes: [{ bbox: [11, 10, 99, 101], label: 'car', score: 0.91 }] },
              },
              {
                sample_id: 'cam0_0002.jpg',
                relative_path: 'shadow/cam0_0002.jpg',
                prod_a: { latency_ms: 15.1, boxes: [{ bbox: [20, 20, 120, 120], label: 'pedestrian', score: 0.88 }] },
                shadow_b: {
                  latency_ms: 18.0,
                  boxes: [
                    { bbox: [22, 20, 121, 121], label: 'pedestrian', score: 0.85 },
                    { bbox: [240, 160, 290, 240], label: 'cyclist', score: 0.77 },
                  ],
                },
              },
              {
                sample_id: 'cam0_0003.jpg',
                relative_path: 'shadow/cam0_0003.jpg',
                prod_a: { latency_ms: 13.8, boxes: [{ bbox: [30, 30, 130, 130], label: 'car', score: 0.91 }] },
                shadow_b: { latency_ms: 15.9, boxes: [] },
              },
            ]
          : shadowTask === 'classification'
            ? [
                { sample_id: 'cls_1.jpg', prod_a: { label: 'ok', confidence: 0.95, latency_ms: 4.1 }, shadow_b: { label: 'ok', confidence: 0.93, latency_ms: 4.5 } },
                { sample_id: 'cls_2.jpg', prod_a: { label: 'ok', confidence: 0.81, latency_ms: 4.2 }, shadow_b: { label: 'defect', confidence: 0.89, latency_ms: 4.7 } },
              ]
            : [
                { sample_id: 'ocr_1.jpg', prod_a: { text: '1HGCM82633A004352', confidence: 0.94, latency_ms: 9.0 }, shadow_b: { text: '1HGCM82633A004352', confidence: 0.96, latency_ms: 9.2 } },
                { sample_id: 'ocr_2.jpg', prod_a: { text: 'INV-9001', confidence: 0.78, latency_ms: 9.4 }, shadow_b: { text: 'INV-9OO1', confidence: 0.61, latency_ms: 9.8 } },
              ];
      const res = await api.v3BlueprintShadowEval({
        task: shadowTask,
        prod_model_name: 'rtdetr_v1_prod',
        shadow_model_name: 'rtdetr_v2_candidate',
        observations,
        auto_enqueue_review: shadowAutoEnqueue,
      });
      setShadowRes(res);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const tabs: { id: SubTab; label: string; icon: typeof GitBranch }[] = [
    { id: 'splitting', label: 'Smart Split & Golden Slices', icon: GitBranch },
    { id: 'calibration', label: 'Calibration & SLA Thresholds', icon: Sliders },
    { id: 'vision_post', label: 'SAHI, Mask & Panoptic PQ', icon: Layers },
    { id: 'ocr_vlm', label: 'OCR & VLM Audit', icon: FileSearch },
    { id: 'spatial3d', label: '3D Calib & Kalman', icon: Compass },
    { id: 'shadow', label: 'Shadow Mode Loop', icon: Activity },
  ];

  return (
    <div className="space-y-4">
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <span className="rounded-full bg-indigo-100 px-2.5 py-0.5 text-[10px] font-bold tracking-wider text-indigo-700 uppercase">
                Inference-Only SOTA Engine
              </span>
              <span className="text-xs text-slate-400">Project: {projectName}</span>
            </div>
            <h2 className="mt-1 text-base font-bold text-slate-900">Production CV Blueprint Lab</h2>
            <p className="mt-0.5 text-xs text-slate-500">
              All 12 inference-only data-engine, probability calibration, SLA threshold, SAHI+WBF, OCR, VLM schema, 3D calibration/Kalman &amp; shadow-mode rollout engines in one unified pure Apache-2.0 workspace.
            </p>
          </div>
        </div>

        <div className="mt-4 flex flex-wrap gap-1.5 border-t border-slate-100 pt-3">
          {tabs.map((t) => {
            const Icon = t.icon;
            return (
              <button
                key={t.id}
                type="button"
                onClick={() => setSubTab(t.id)}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                  subTab === t.id
                    ? 'bg-indigo-600 text-white shadow-2xs'
                    : 'bg-slate-50 text-slate-600 ring-1 ring-slate-200 hover:bg-slate-100'
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {t.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* TAB 1: SMART SPLITTING V2, LONG-TAIL WEIGHTS & GOLDEN SLICES */}
      {subTab === 'splitting' && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs space-y-3">
            <h3 className="text-sm font-bold text-slate-900">Smart Splitting v2 (Entity Grouping + Multi-Label Stratification)</h3>
            <p className="text-xs text-slate-500">
              Fixed val/test sample counts, zero-leakage entity/geo-fence/template grouping, and vectorized Group-Aware Iterative Multi-Label Stratification.
            </p>
            <div className="grid grid-cols-3 gap-2">
              <label className="text-xs text-slate-600">
                Group By
                <select value={splitGroupBy} onChange={(e) => setSplitGroupBy(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-300 px-2 py-1.5 text-xs">
                  <option value="camera_id">camera_id</option>
                  <option value="geo_fence">geo_fence (spatial grid)</option>
                  <option value="vendor_template">vendor_template (OCR)</option>
                  <option value="source">source (video clip)</option>
                </select>
              </label>
              <label className="text-xs text-slate-600">
                Fixed Val Count
                <input value={valCount} onChange={(e) => setValCount(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-300 px-2 py-1.5 text-xs" />
              </label>
              <label className="text-xs text-slate-600">
                Fixed Test Count
                <input value={testCount} onChange={(e) => setTestCount(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-300 px-2 py-1.5 text-xs" />
              </label>
            </div>
            <label className="flex items-center gap-2 text-xs text-slate-700">
              <input type="checkbox" checked={stratifyMl} onChange={(e) => setStratifyMl(e.target.checked)} />
              Enable Group-Aware Iterative Multi-Label Stratification
            </label>
            <button
              type="button"
              disabled={busy}
              onClick={runSmartSplitDemo}
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" /> Run Smart Split Benchmark
            </button>
            {splitResult && (
              <div className="rounded-xl border border-emerald-200 bg-emerald-50/60 p-3 text-xs space-y-1">
                <div className="flex items-center justify-between font-semibold text-emerald-900">
                  <span>Zero-Leakage Verified: {splitResult.zero_leakage_verified ? 'PASS (0 overlaps)' : 'FAIL'}</span>
                  <span className="font-mono">{splitResult.elapsed_ms} ms ({splitResult.throughput_samples_per_sec} samp/s)</span>
                </div>
                <div className="font-mono text-[11px] text-slate-700">
                  train={splitResult.counts?.train} · val={splitResult.counts?.val} · test={splitResult.counts?.test} · label TVD={splitResult.mean_label_distribution_tvd}
                </div>
              </div>
            )}

            <div className="border-t border-slate-100 pt-3 space-y-2">
              <h4 className="text-xs font-bold text-slate-800">Long-Tail Sampling Weights (WeightedRandomSampler)</h4>
              <div className="flex items-center gap-2">
                <select value={ltStrategy} onChange={(e) => setLtStrategy(e.target.value)} className="rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs">
                  <option value="effective_number">Cui Effective Number (CVPR 2019)</option>
                  <option value="temperature">Temperature Scaling (τ=2.0)</option>
                  <option value="sqrt_inverse">Sqrt Inverse Frequency</option>
                  <option value="inverse_freq">Inverse Frequency</option>
                </select>
                <button
                  type="button"
                  disabled={busy}
                  onClick={runLongTailDemo}
                  className="rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-1.5 text-xs font-semibold text-indigo-700 hover:bg-indigo-100"
                >
                  Compute Weights
                </button>
              </div>
              {ltResult && (
                <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 text-xs space-y-1">
                  <div className="font-semibold text-slate-800">
                    Imbalance Ratio: <span className="font-mono text-rose-600">{ltResult.imbalance_ratio_before}x</span> →{' '}
                    <span className="font-mono text-emerald-700">{ltResult.imbalance_ratio_after}x</span> ({ltResult.imbalance_reduction_factor}x reduction)
                  </div>
                  <div className="grid grid-cols-2 gap-1 font-mono text-[11px] text-slate-600">
                    {(ltResult.per_class || []).map((c: any) => (
                      <div key={c.label}>
                        {c.label}: n={c.count} · w={c.class_weight}
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>

          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs space-y-3">
            <h3 className="text-sm font-bold text-slate-900">Persistent Named Golden Evaluation Slices (CI/CD Unit Tests)</h3>
            <p className="text-xs text-slate-500">
              Save versioned edge-case slices (night/glare, tiny objects, rare defects) with strict min F1/Recall/Precision thresholds for automated CI pass/fail gating (exit 0 vs 2).
            </p>
            <div className="flex flex-wrap items-center gap-2">
              <input value={sliceName} onChange={(e) => setSliceName(e.target.value)} placeholder="Slice name" className="w-40 rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs" />
              <input value={sliceMinF1} onChange={(e) => setSliceMinF1(e.target.value)} placeholder="Min F1" className="w-24 rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs" />
              <button type="button" disabled={busy} onClick={handleSaveGoldenSlice} className="rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700">
                Save Slice
              </button>
              <button type="button" disabled={busy || goldenSlices.length === 0} onClick={handleRunGoldenGate} className="rounded-lg border border-emerald-300 bg-emerald-50 px-3 py-1.5 text-xs font-semibold text-emerald-800 hover:bg-emerald-100 disabled:opacity-50">
                Run CI Gate
              </button>
            </div>
            <div className="space-y-1.5">
              {goldenSlices.length === 0 ? (
                <div className="rounded-lg border border-dashed border-slate-200 p-4 text-center text-xs text-slate-400">
                  No golden slices saved for this project yet. Save one above to activate CI gating.
                </div>
              ) : (
                goldenSlices.map((s: any) => (
                  <div key={s.name} className="flex items-center justify-between rounded-lg border border-slate-200 px-3 py-2 text-xs">
                    <div>
                      <span className="font-mono font-semibold text-slate-800">{s.name}</span>{' '}
                      <span className="text-[11px] text-slate-400">v{s.version} · min F1 ≥ {s.thresholds?.min_f1}</span>
                    </div>
                    <button
                      type="button"
                      onClick={async () => {
                        await api.v3BlueprintDeleteGoldenSlice(s.name);
                        await loadGoldenSlices();
                      }}
                      className="text-slate-400 hover:text-rose-600"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                ))
              )}
            </div>
            {goldenGateRes && (
              <div className={`rounded-xl border p-3 text-xs ${goldenGateRes.ci_gate_passed ? 'border-emerald-200 bg-emerald-50 text-emerald-900' : 'border-rose-200 bg-rose-50 text-rose-900'}`}>
                <div className="font-bold">
                  CI Gate: {goldenGateRes.ci_gate_passed ? 'PASS (exit 0)' : 'FAIL (exit 2)'} · {goldenGateRes.slices_passed}/{goldenGateRes.slices_evaluated} slices passed
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* TAB 2: CALIBRATION & THRESHOLDS */}
      {subTab === 'calibration' && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs space-y-3">
            <h3 className="text-sm font-bold text-slate-900">Temperature Scaling &amp; ECE Reliability Calibration</h3>
            <p className="text-xs text-slate-500">
              Fits exact scalar temperature T minimizing NLL on validation logits without modifying model weights — eliminating neural overconfidence in &lt; 2 ms.
            </p>
            <div className="flex items-center gap-2">
              <select value={calMode} onChange={(e) => setCalMode(e.target.value as 'multiclass' | 'multilabel')} className="rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs">
                <option value="multiclass">Multi-Class Softmax</option>
                <option value="multilabel">Multi-Label Sigmoid</option>
              </select>
              <button type="button" disabled={busy} onClick={runTemperatureDemo} className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700">
                <Play className="h-3.5 w-3.5" /> Fit Temperature T
              </button>
            </div>
            {tempRes && (
              <div className="space-y-2 rounded-xl border border-indigo-200 bg-indigo-50/40 p-3 text-xs">
                <div className="grid grid-cols-3 gap-2 font-mono">
                  <div className="rounded-lg bg-white p-2 ring-1 ring-slate-200">
                    <div className="text-[10px] text-slate-400">Optimal T*</div>
                    <div className="text-sm font-bold text-indigo-700">{tempRes.optimal_temperature}</div>
                  </div>
                  <div className="rounded-lg bg-white p-2 ring-1 ring-slate-200">
                    <div className="text-[10px] text-slate-400">ECE Before → After</div>
                    <div className="text-sm font-bold text-emerald-700">
                      {tempRes.before?.ece} → {tempRes.after?.ece}
                    </div>
                  </div>
                  <div className="rounded-lg bg-white p-2 ring-1 ring-slate-200">
                    <div className="text-[10px] text-slate-400">ECE Reduction</div>
                    <div className="text-sm font-bold text-emerald-700">-{tempRes.ece_reduction_pct}%</div>
                  </div>
                </div>
                <div className="text-[11px] text-slate-600">
                  NLL: <span className="font-mono">{tempRes.before?.nll} → {tempRes.after?.nll}</span> · Brier:{' '}
                  <span className="font-mono">{tempRes.before?.brier_score} → {tempRes.after?.brier_score}</span> · Elapsed: {tempRes.elapsed_ms} ms
                </div>
              </div>
            )}
          </div>

          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs space-y-3">
            <h3 className="text-sm font-bold text-slate-900">Multi-Label Per-Class SLA Thresholds &amp; Per-Class Detection NMS</h3>
            <div className="flex flex-wrap items-center gap-2">
              <select value={slaObjective} onChange={(e) => setSlaObjective(e.target.value)} className="rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs">
                <option value="max_recall_at_precision">Max Recall @ Precision ≥ SLA</option>
                <option value="max_f1">Max F1</option>
                <option value="max_fbeta">Max F2 (Recall-Weighted)</option>
                <option value="min_expected_cost">Min Business Cost (FP vs FN)</option>
              </select>
              <input value={slaMinPrec} onChange={(e) => setSlaMinPrec(e.target.value)} className="w-20 rounded-lg border border-slate-300 px-2 py-1.5 text-xs" />
              <button type="button" disabled={busy} onClick={runMultiLabelSlaDemo} className="rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700">
                Optimize SLA
              </button>
            </div>
            {mlThreshRes && (
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 text-xs space-y-1">
                <div className="font-semibold text-slate-800">
                  Macro-F1: {mlThreshRes.baseline_macro_f1} → <span className="text-emerald-700">{mlThreshRes.optimized_macro_f1}</span> · mAP={mlThreshRes.mAP} ({mlThreshRes.elapsed_ms} ms)
                </div>
                {(mlThreshRes.per_class || []).map((c: any) => (
                  <div key={c.class} className="flex justify-between font-mono text-[11px] text-slate-600">
                    <span>{c.class}</span>
                    <span>
                      th={c.optimal_threshold} · P={c.optimal_precision} R={c.optimal_recall} F1={c.optimal_f1}
                    </span>
                  </div>
                ))}
              </div>
            )}

            <div className="border-t border-slate-100 pt-3 space-y-2">
              <div className="flex flex-wrap items-center gap-2">
                <select value={nmsMode} onChange={(e) => setNmsMode(e.target.value as any)} className="rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs">
                  <option value="class_aware">Class-Aware Per-Class NMS</option>
                  <option value="class_agnostic">Class-Agnostic NMS</option>
                  <option value="nms_free">NMS-Free (End-to-End DETR)</option>
                </select>
                <button type="button" disabled={busy} onClick={runPerClassNmsDemo} className="rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-1.5 text-xs font-semibold text-indigo-700 hover:bg-indigo-100">
                  Tune Detection NMS
                </button>
              </div>
              {nmsRes && (
                <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 font-mono text-[11px] text-slate-700">
                  Macro-F1: {nmsRes.baseline_macro_f1} → {nmsRes.optimized_macro_f1} (+{nmsRes.macro_f1_gain}) · Duplicates suppressed: {nmsRes.total_duplicates_suppressed}
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* TAB 3: SAHI + WBF, MORPHOLOGICAL MASK CLEANUP & PANOPTIC PQ */}
      {subTab === 'vision_post' && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs space-y-3">
            <h3 className="text-sm font-bold text-slate-900">SAHI Tiled Detection + Weighted Boxes Fusion (WBF)</h3>
            <p className="text-xs text-slate-500">Fuses overlapping cross-tile tiny-object detections via confidence-weighted box averaging or vectorized NMS.</p>
            <div className="flex items-center gap-2">
              <select value={sahiMergeMode} onChange={(e) => setSahiMergeMode(e.target.value as 'wbf' | 'nms')} className="rounded-lg border border-slate-300 px-2 py-1.5 text-xs">
                <option value="wbf">Weighted Boxes Fusion (WBF)</option>
                <option value="nms">Vectorized Cross-Tile NMS</option>
              </select>
              <button type="button" disabled={busy} onClick={runSahiWbfDemo} className="rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white">
                Fuse Tiles
              </button>
            </div>
            {sahiRes && (
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 font-mono text-[11px] text-slate-700 space-y-1">
                <div>
                  Input: {sahiRes.input_count} tile boxes → Fused: {sahiRes.fused_count} ({sahiRes.duplicates_merged} duplicates merged)
                </div>
                {(sahiRes.detections || []).map((d: any, i: number) => (
                  <div key={i}>
                    {d.label} ({d.score}) [{d.bbox.join(', ')}] · tiles={d.fused_from_tiles}
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs space-y-3">
            <h3 className="text-sm font-bold text-slate-900">Morphological Mask Cleanup</h3>
            <p className="text-xs text-slate-500">Removes stray speckles, fills internal holes, smooths edges, and outputs Douglas-Peucker simplified polygons.</p>
            <button type="button" disabled={busy} onClick={runMaskPostDemo} className="rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white">
              Clean Noisy Mask Demo
            </button>
            {maskRes && (
              <div className="rounded-xl border border-emerald-200 bg-emerald-50/50 p-3 font-mono text-[11px] text-slate-700 space-y-1">
                <div>Components: {maskRes.raw_components} → {maskRes.kept_components} (speckles removed: {maskRes.speckles_removed})</div>
                <div>Pixels modified: {maskRes.pixels_modified} · Clean polygons: {maskRes.polygon_count} · {maskRes.elapsed_ms} ms</div>
              </div>
            )}
          </div>

          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs space-y-3">
            <h3 className="text-sm font-bold text-slate-900">Panoptic Quality (PQ = SQ × RQ)</h3>
            <p className="text-xs text-slate-500">Evaluates countable things (IoU &gt; 0.5) and uncountable stuff regions simultaneously per Kirillov et al.</p>
            <button type="button" disabled={busy} onClick={runPanopticDemo} className="rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white">
              Evaluate Panoptic PQ
            </button>
            {panopticRes && (
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 font-mono text-[11px] text-slate-700 space-y-1">
                <div>PQ={panopticRes.summary?.pq} · SQ={panopticRes.summary?.sq} · RQ={panopticRes.summary?.rq}</div>
                <div>PQ_things={panopticRes.summary?.pq_things} · PQ_stuff={panopticRes.summary?.pq_stuff}</div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* TAB 4: OCR & VLM AUDIT */}
      {subTab === 'ocr_vlm' && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs space-y-3">
            <h3 className="text-sm font-bold text-slate-900">OCR Deterministic Validator (VIN / IBAN / Luhn / Regex / Lexicon)</h3>
            <p className="text-xs text-slate-500">Catches and auto-repairs OCR character confusions (0↔O, 1↔I, 5↔S) using ISO checksums and lexicon decoding.</p>
            <div className="flex flex-wrap gap-2">
              <select value={ocrValidator} onChange={(e) => setOcrValidator(e.target.value)} className="rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs">
                <option value="vin">ISO 3779 VIN</option>
                <option value="iban">ISO 7064 IBAN</option>
                <option value="luhn">Luhn Serial / Card</option>
                <option value="regex">Regex (AA-0000)</option>
                <option value="lexicon">Lexicon Snap</option>
              </select>
              <input value={ocrText} onChange={(e) => setOcrText(e.target.value)} className="min-w-[200px] flex-1 rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs" />
              <button type="button" disabled={busy} onClick={runOcrValidate} className="rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white">
                Validate
              </button>
            </div>
            {ocrValRes && (
              <div className={`rounded-xl border p-3 text-xs ${ocrValRes.valid ? 'border-emerald-200 bg-emerald-50 text-emerald-900' : 'border-rose-200 bg-rose-50 text-rose-900'}`}>
                <div className="font-bold">
                  {ocrValRes.valid ? 'VALID' : 'INVALID'} · Output: <code className="font-mono">{ocrValRes.validated_text}</code>
                </div>
                <div className="mt-0.5 text-[11px]">{ocrValRes.reason}</div>
              </div>
            )}
          </div>

          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs space-y-3">
            <h3 className="text-sm font-bold text-slate-900">OCR CER/WER &amp; VLM JSON-Schema + Count-Offload Auditor</h3>
            <p className="text-xs text-slate-500">Measures exact Character/Word Error Rate and catches VLM counting hallucinations deterministically against GT boxes.</p>
            <button type="button" disabled={busy} onClick={runOcrEvalAndVlmDemo} className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-indigo-700">
              <Play className="h-3.5 w-3.5" /> Run OCR CER/WER + VLM Audit
            </button>
            {ocrEvalRes && (
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 font-mono text-[11px] text-slate-700">
                OCR: CER={ocrEvalRes.summary?.cer} · WER={ocrEvalRes.summary?.wer} · Exact Match={ocrEvalRes.summary?.exact_field_match_rate} · Checksum Pass={ocrEvalRes.summary?.checksum_pass_rate}
              </div>
            )}
            {vlmAuditRes && (
              <div className="rounded-xl border border-amber-200 bg-amber-50/70 p-3 text-xs space-y-1">
                <div className="font-bold text-amber-900">
                  VLM Audit: Schema Pass={vlmAuditRes.schema_pass_rate} · Count Exact={vlmAuditRes.count_exact_accuracy} · Violations={vlmAuditRes.violations_count}
                </div>
                {(vlmAuditRes.violations || []).map((v: any) => (
                  <div key={v.sample_id} className="font-mono text-[11px] text-rose-700">
                    {v.sample_id}: {(v.errors || []).join('; ')}
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}

      {/* TAB 5: 3D CALIBRATION & KALMAN */}
      {subTab === 'spatial3d' && (
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-sm font-bold text-slate-900">3D Camera-to-LiDAR Calibration Gate &amp; 6-DOF Kalman + Hungarian Tracker</h3>
              <p className="text-xs text-slate-500">Verifies extrinsic rotation orthonormality (det=+1), FoV coverage, and suppresses 3D cuboid jitter while flagging 180° heading flips.</p>
            </div>
            <div className="flex items-center gap-3">
              <label className="flex items-center gap-1.5 text-xs text-slate-700">
                <input type="checkbox" checked={calibInjectFlip} onChange={(e) => setCalibInjectFlip(e.target.checked)} />
                Inject bad axis-flip (det = -1)
              </label>
              <button type="button" disabled={busy} onClick={runSpatial3dChecks} className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-indigo-700">
                <Play className="h-3.5 w-3.5" /> Run 3D Gate &amp; Tracker
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            {calib3dRes && (
              <div className={`rounded-xl border p-4 text-xs space-y-1.5 ${calib3dRes.status === 'PASS' ? 'border-emerald-200 bg-emerald-50/70' : 'border-rose-200 bg-rose-50/70'}`}>
                <div className="flex items-center gap-2 font-bold">
                  {calib3dRes.status === 'PASS' ? <CheckCircle2 className="h-4 w-4 text-emerald-600" /> : <ShieldAlert className="h-4 w-4 text-rose-600" />}
                  Calibration Gate: {calib3dRes.status} (exit {calib3dRes.exit_code}) · {calib3dRes.checks_passed}/{calib3dRes.checks_total} checks
                </div>
                {(calib3dRes.errors || []).map((err: string, i: number) => (
                  <div key={i} className="text-rose-700">• {err}</div>
                ))}
                <div className="font-mono text-[11px] text-slate-600">FoV Coverage: {calib3dRes.fov_coverage_ratio} · Elapsed: {calib3dRes.elapsed_ms} ms</div>
              </div>
            )}
            {track3dRes && (
              <div className="rounded-xl border border-indigo-200 bg-indigo-50/50 p-4 text-xs space-y-1.5">
                <div className="font-bold text-indigo-900">
                  3D Kalman + Hungarian Jitter Reduction: -{track3dRes.jitter_reduction_pct}% ({track3dRes.mean_raw_jitter_m}m → {track3dRes.mean_smoothed_jitter_m}m)
                </div>
                <div className="font-mono text-[11px] text-slate-700">
                  Frames: {track3dRes.frames_processed} · Tracks: {track3dRes.total_tracks_created} · Velocity violations: {track3dRes.velocity_violations_count} · Heading flips caught: {track3dRes.heading_flips_count}
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* TAB 6: SHADOW MODE & CANARY FEEDBACK LOOP */}
      {subTab === 'shadow' && (
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-sm font-bold text-slate-900">Shadow Mode &amp; Canary Rollout → Maker-Checker Review Loop</h3>
              <p className="text-xs text-slate-500">
                Compare Production Model A vs. Candidate Model B silently, measure PSI confidence drift &amp; p95 latency delta, and auto-route high-disagreement frames into your Maker-Checker Review Queue.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <select value={shadowTask} onChange={(e) => setShadowTask(e.target.value as any)} className="rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs">
                <option value="detection">Object Detection</option>
                <option value="classification">Classification</option>
                <option value="ocr">OCR</option>
              </select>
              <label className="flex items-center gap-1.5 text-xs text-slate-700">
                <input type="checkbox" checked={shadowAutoEnqueue} onChange={(e) => setShadowAutoEnqueue(e.target.checked)} />
                Auto-route hard frames to Review Queue
              </label>
              <button type="button" disabled={busy} onClick={runShadowDemo} className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-indigo-700">
                <Play className="h-3.5 w-3.5" /> Run Shadow Rollout Audit
              </button>
            </div>
          </div>

          {shadowRes && (
            <div className="space-y-3">
              <div className={`rounded-xl border p-4 text-xs ${shadowRes.canary_verdict === 'READY_FOR_CANARY' ? 'border-emerald-200 bg-emerald-50 text-emerald-900' : 'border-amber-200 bg-amber-50 text-amber-900'}`}>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-bold">
                    Canary Verdict: {shadowRes.canary_verdict} (exit {shadowRes.exit_code})
                  </span>
                  <span className="font-mono">
                    Mean Disagreement: {shadowRes.summary?.mean_disagreement_score} · PSI Drift: {shadowRes.summary?.confidence_drift_psi} · p95 Δ: +{shadowRes.summary?.p95_latency_delta_ms} ms
                  </span>
                </div>
                {(shadowRes.hold_reasons || []).map((r: string, i: number) => (
                  <div key={i} className="mt-1 text-[11px]">• {r}</div>
                ))}
                {shadowRes.enqueued_to_review_queue && (
                  <div className="mt-2 flex items-center justify-between rounded-lg bg-white/80 px-3 py-2 text-emerald-800 ring-1 ring-emerald-200">
                    <span>
                      Auto-routed <strong>{shadowRes.enqueued_to_review_queue.created + shadowRes.enqueued_to_review_queue.updated}</strong> hard disagreement frames into the Maker-Checker Review Queue!
                    </span>
                    {onOpenReviewQueue && (
                      <button type="button" onClick={onOpenReviewQueue} className="font-semibold text-indigo-600 hover:underline">
                        Open Review Queue →
                      </button>
                    )}
                  </div>
                )}
              </div>

              {(shadowRes.top_disagreements || []).length > 0 && (
                <div className="space-y-1">
                  <div className="text-[11px] font-semibold text-slate-600">Top High-Disagreement Frames</div>
                  {(shadowRes.top_disagreements || []).map((d: any) => (
                    <div key={d.sample_id} className="flex items-center justify-between rounded-lg border border-slate-200 px-3 py-2 font-mono text-[11px]">
                      <span className="flex items-center gap-2 text-slate-800">
                        <Box className="h-3.5 w-3.5 text-amber-600" />
                        {d.sample_id}
                      </span>
                      <span className="text-rose-700">disagreement = {d.disagreement_score}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
