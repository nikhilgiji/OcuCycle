import { useState } from 'react';
import { Award, CheckCircle2, FileCode2, ShieldCheck } from 'lucide-react';
import { api } from '../api';

interface SftAndRlvrPanelProps {
  projectId: string;
  onError?: (msg: string) => void;
}

const SAMPLE_SFT_SAMPLES = JSON.stringify(
  [
    {
      sample_id: 'warehouse_01.jpg',
      relative_path: 'warehouse_01.jpg',
      width: 1000,
      height: 1000,
      split: 'train',
      label_state: 'annotated',
      caption: 'A yellow forklift carrying stacked wooden pallets in aisle B.',
      annotations: [
        { ann_id: 'a1', kind: 'bbox', class_name: 'forklift', bbox_xyxy: [120, 200, 520, 680] },
        { ann_id: 'a2', kind: 'bbox', class_name: 'pallet', bbox_xyxy: [480, 420, 760, 700] },
      ],
    },
    {
      sample_id: 'warehouse_empty_02.jpg',
      relative_path: 'warehouse_empty_02.jpg',
      width: 1000,
      height: 1000,
      split: 'train',
      label_state: 'reviewed_negative',
      caption: 'Empty clean loading bay floor with no vehicles or obstacles.',
      annotations: [],
    },
  ],
  null,
  2
);

const SAMPLE_RLVR_GROUPS = JSON.stringify(
  [
    {
      group_id: 'grpo_frame_01',
      image: 'warehouse_01.jpg',
      prompt: 'Detect all forklifts and return JSON detections.',
      ground_truth: [{ label: 'forklift', box_xyxy: [120, 200, 520, 680] }],
      rollouts: [
        {
          model: 'qwen-vl-sample-1',
          output: '{"detections": [{"label": "forklift", "box_xyxy": [124, 204, 516, 678]}]}',
        },
        {
          model: 'qwen-vl-sample-2',
          output: '{"detections": [{"label": "car", "box_xyxy": [10, 10, 120, 120]}]}',
        },
        {
          model: 'qwen-vl-sample-3',
          output: 'There appears to be a forklift somewhere on the left.',
        },
      ],
    },
  ],
  null,
  2
);

export function SftAndRlvrPanelV3({ projectId, onError }: SftAndRlvrPanelProps) {
  // F123 Multimodal SFT Packager
  const [sftSourceMode, setSftSourceMode] = useState<'samples' | 'vcs'>('samples');
  const [sftVcsRef, setSftVcsRef] = useState('HEAD');
  const [sftFormat, setSftFormat] = useState<'openai_messages' | 'sharegpt' | 'llava'>('openai_messages');
  const [sftTask, setSftTask] = useState<'grounding' | 'caption' | 'mixed'>('mixed');
  const [sftCoords, setSftCoords] = useState<'norm_1000' | 'pixel'>('norm_1000');
  const [sftSamplesJson, setSftSamplesJson] = useState(SAMPLE_SFT_SAMPLES);
  const [sftRes, setSftRes] = useState<any | null>(null);

  // F135 Verifiable RLVR / GRPO & Best-of-N Builder
  const [rlvrJson, setRlvrJson] = useState(SAMPLE_RLVR_GROUPS);
  const [minBonReward, setMinBonReward] = useState(0.7);
  const [minDpoMargin, setMinDpoMargin] = useState(0.25);
  const [rlvrRes, setRlvrRes] = useState<any | null>(null);

  return (
    <div className="grid gap-5 lg:grid-cols-2">
      {/* F123: Multimodal SFT Dataset Packager & Hygiene Validator */}
      <section className="space-y-3 rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <FileCode2 className="h-4 w-4 text-indigo-600" />
            <h3 className="text-sm font-semibold text-slate-900">Multimodal SFT Packager &amp; Hygiene Gate</h3>
          </div>
          <span className="rounded-full bg-indigo-50 px-2 py-0.5 font-mono text-[10px] font-semibold text-indigo-700">
            TRL / Qwen-VL / ShareGPT / LLaVA
          </span>
        </div>
        <p className="text-xs text-slate-500">
          Converts verified annotations + <code>reviewed_negative</code> abstention frames into SFT JSONL and validates{' '}
          <code>&lt;image&gt;</code> token parity, duplicates, and train-vs-eval contamination.
        </p>

        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
          <select
            value={sftSourceMode}
            onChange={(e) => setSftSourceMode(e.target.value as 'samples' | 'vcs')}
            className="rounded-lg border border-slate-300 px-2 py-1.5 text-xs font-medium"
          >
            <option value="samples">Inline Samples</option>
            <option value="vcs">VisionVCS Ref</option>
          </select>
          <select
            value={sftFormat}
            onChange={(e) => setSftFormat(e.target.value as 'openai_messages' | 'sharegpt' | 'llava')}
            className="rounded-lg border border-slate-300 px-2 py-1.5 font-mono text-xs"
          >
            <option value="openai_messages">OpenAI / Qwen-VL</option>
            <option value="sharegpt">ShareGPT</option>
            <option value="llava">LLaVA</option>
          </select>
          <select
            value={sftTask}
            onChange={(e) => setSftTask(e.target.value as 'grounding' | 'caption' | 'mixed')}
            className="rounded-lg border border-slate-300 px-2 py-1.5 text-xs"
          >
            <option value="mixed">Mixed (Box + Cap)</option>
            <option value="grounding">Grounding Only</option>
            <option value="caption">Caption Only</option>
          </select>
          <select
            value={sftCoords}
            onChange={(e) => setSftCoords(e.target.value as 'norm_1000' | 'pixel')}
            className="rounded-lg border border-slate-300 px-2 py-1.5 font-mono text-xs"
          >
            <option value="norm_1000">[0..1000] norm</option>
            <option value="pixel">pixel xyxy</option>
          </select>
        </div>

        {sftSourceMode === 'vcs' ? (
          <input
            type="text"
            value={sftVcsRef}
            onChange={(e) => setSftVcsRef(e.target.value)}
            placeholder="VisionVCS ref (HEAD, v1.0.0, or INDEX)"
            className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
          />
        ) : (
          <textarea
            rows={8}
            value={sftSamplesJson}
            onChange={(e) => setSftSamplesJson(e.target.value)}
            className="w-full rounded-lg border border-slate-300 bg-slate-50 p-2 font-mono text-[11px]"
          />
        )}

        <button
          type="button"
          onClick={async () => {
            try {
              const payload: Record<string, unknown> = {
                project_id: projectId,
                sft_format: sftFormat,
                task_mode: sftTask,
                coord_mode: sftCoords,
                output_relative_dir: `sft_${sftFormat}`,
              };
              if (sftSourceMode === 'vcs') {
                payload.vcs_ref = sftVcsRef.trim() || 'HEAD';
              } else {
                payload.samples = JSON.parse(sftSamplesJson);
              }
              const r = await api.v3SftExport(payload);
              setSftRes(r);
            } catch (e) {
              onError?.(String(e));
            }
          }}
          className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-indigo-600 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
        >
          <ShieldCheck className="h-3.5 w-3.5" /> Export &amp; Validate Multimodal SFT JSONL
        </button>

        {sftRes && (
          <div className="rounded-xl border border-slate-200 bg-slate-950 p-3 font-mono text-[11px] text-emerald-200">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span>
                Hygiene Gate:{' '}
                <strong className={sftRes.hygiene?.gate_status === 'PASS' ? 'text-emerald-400' : 'text-amber-300'}>
                  {sftRes.hygiene?.gate_status}
                </strong>
              </span>
              <span>
                {sftRes.total_records} rows ({sftRes.grounding_turns} box · {sftRes.abstention_turns} neg · {sftRes.caption_turns} cap)
              </span>
            </div>
            <div className="mt-1 truncate text-[10px] text-slate-400">
              SHA256: {String(sftRes.recipe_sha256 || '').slice(0, 16)} · {sftRes.files?.all || 'in-memory'}
            </div>
          </div>
        )}
      </section>

      {/* F135: Verifiable RLVR / GRPO & Best-of-N Rejection-Sampling Builder */}
      <section className="space-y-3 rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Award className="h-4 w-4 text-emerald-600" />
            <h3 className="text-sm font-semibold text-slate-900">Verifiable RLVR / GRPO &amp; Best-of-N Builder</h3>
          </div>
          <span className="rounded-full bg-emerald-50 px-2 py-0.5 font-mono text-[10px] font-semibold text-emerald-700">
            BoN SFT + GRPO + Auto-DPO
          </span>
        </div>
        <p className="text-xs text-slate-500">
          Scores N candidate rollouts with deterministic visual rewards (JSON format + greedy IoU F1 + count accuracy −
          negative-frame hallucination penalty) to emit Best-of-N SFT, GRPO advantage groups, and Auto-Mined DPO pairs.
        </p>

        <div className="grid grid-cols-2 gap-2">
          <div>
            <label className="text-[11px] font-medium text-slate-600">Min BoN SFT Reward</label>
            <input
              type="number"
              min={0}
              max={1}
              step={0.05}
              value={minBonReward}
              onChange={(e) => setMinBonReward(Number(e.target.value))}
              className="mt-0.5 w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
            />
          </div>
          <div>
            <label className="text-[11px] font-medium text-slate-600">Min Auto-DPO Margin</label>
            <input
              type="number"
              min={0}
              max={1}
              step={0.05}
              value={minDpoMargin}
              onChange={(e) => setMinDpoMargin(Number(e.target.value))}
              className="mt-0.5 w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
            />
          </div>
        </div>

        <textarea
          rows={8}
          value={rlvrJson}
          onChange={(e) => setRlvrJson(e.target.value)}
          className="w-full rounded-lg border border-slate-300 bg-slate-50 p-2 font-mono text-[11px]"
        />

        <button
          type="button"
          onClick={async () => {
            try {
              const rollout_groups = JSON.parse(rlvrJson);
              const r = await api.v3RlvrGrpoBuild({
                project_id: projectId,
                rollout_groups,
                min_bon_reward: minBonReward,
                min_dpo_margin: minDpoMargin,
                output_relative_dir: 'rlvr_grpo_export',
              });
              setRlvrRes(r);
            } catch (e) {
              onError?.(String(e));
            }
          }}
          className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-emerald-600 py-2 text-xs font-semibold text-white hover:bg-emerald-700"
        >
          <CheckCircle2 className="h-3.5 w-3.5" /> Score Rollouts → Export BoN + GRPO + Auto-DPO
        </button>

        {rlvrRes && (
          <div className="rounded-xl border border-emerald-200 bg-slate-950 p-3 font-mono text-[11px] text-emerald-200">
            <div>
              Scored {rlvrRes.total_rollouts_scored} rollouts (mean R={rlvrRes.mean_verifiable_reward}) · BoN SFT:{' '}
              <strong>{rlvrRes.bon_sft_accepted}</strong> · Auto-DPO: <strong>{rlvrRes.auto_dpo_pairs_mined}</strong>
            </div>
            {rlvrRes.grpo_preview?.[0]?.rollouts && (
              <div className="mt-1.5 space-y-0.5 text-[10px] text-slate-300">
                {rlvrRes.grpo_preview[0].rollouts.map((ro: any) => (
                  <div key={ro.rollout_index}>
                    {ro.model}: R={ro.reward} (fmt={ro.format_reward}, iouF1={ro.iou_f1_reward}) · Adv={ro.advantage > 0 ? '+' : ''}{ro.advantage}
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </section>
    </div>
  );
}
