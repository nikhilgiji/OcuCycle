import { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  Download,
  GitBranch,
  GitCommit,
  GitMerge,
  Plus,
  RotateCcw,
  Split,
  Tag,
} from 'lucide-react';
import { api } from '../api';
import { MultiCamScrubber } from './MultiCamScrubber';

interface VisionVcsAndEpisodesProps {
  mode: 'vcs' | 'episodes';
  projectId: string;
  onError?: (msg: string) => void;
}

const SAMPLE_EPISODE_CAMERAS = JSON.stringify(
  [
    {
      camera_id: 'cam_front',
      role: 'rgb_front',
      fps: 30,
      frames: [
        { timestamp_ms: 1000.0, relative_path: 'front/f_0001.jpg' },
        { timestamp_ms: 1033.3, relative_path: 'front/f_0002.jpg' },
        { timestamp_ms: 1066.6, relative_path: 'front/f_0003.jpg' },
      ],
    },
    {
      camera_id: 'cam_left',
      role: 'rgb_left',
      fps: 30,
      frames: [
        { timestamp_ms: 1004.2, relative_path: 'left/l_0001.jpg' },
        { timestamp_ms: 1036.0, relative_path: 'left/l_0002.jpg' },
        { timestamp_ms: 1071.5, relative_path: 'left/l_0003.jpg' },
      ],
    },
    {
      camera_id: 'cam_wrist',
      role: 'wrist_rgb',
      fps: 30,
      frames: [
        { timestamp_ms: 998.5, relative_path: 'wrist/w_0001.jpg' },
        { timestamp_ms: 1035.1, relative_path: 'wrist/w_0002.jpg' },
        { timestamp_ms: 1120.0, relative_path: 'wrist/w_0003.jpg' },
      ],
    },
  ],
  null,
  2
);

export function VisionVcsAndEpisodesV3({ mode, projectId, onError }: VisionVcsAndEpisodesProps) {
  const [notice, setNotice] = useState<string | null>(null);

  // VisionVCS State
  const [vcsStatus, setVcsStatus] = useState<any | null>(null);
  const [commits, setCommits] = useState<any[]>([]);
  const [tags, setTags] = useState<any[]>([]);
  const [stageDir, setStageDir] = useState('');
  const [stageSplit, setStageSplit] = useState<'' | 'train' | 'val' | 'test'>('');
  const [commitMsg, setCommitMsg] = useState('Curated dataset checkpoint');
  const [newBranchName, setNewBranchName] = useState('');
  const [newTagName, setNewTagName] = useState('');
  const [mergeSource, setMergeSource] = useState('');
  const [diffFrom, setDiffFrom] = useState('HEAD');
  const [diffTo, setDiffTo] = useState('INDEX');
  const [diffRes, setDiffRes] = useState<any | null>(null);
  const [checkoutRef, setCheckoutRef] = useState('HEAD');
  const [checkoutDir, setCheckoutDir] = useState('vcs_checkout_v1');
  const [checkoutMode, setCheckoutMode] = useState<'full' | 'metadata_only' | 'split'>('full');
  const [checkoutRes, setCheckoutRes] = useState<any | null>(null);

  // Multi-Cam Episodes State
  const [episodes, setEpisodes] = useState<any[]>([]);
  const [epName, setEpName] = useState('warehouse_run_01');
  const [epTolMs, setEpTolMs] = useState(25);
  const [epRefCam, setEpRefCam] = useState('cam_front');
  const [epCamerasJson, setEpCamerasJson] = useState(SAMPLE_EPISODE_CAMERAS);
  const [epSplitRes, setEpSplitRes] = useState<any | null>(null);

  const onErrorRef = useRef(onError);
  onErrorRef.current = onError;

  const loadVcs = useCallback(async () => {
    try {
      const [st, lg, tg] = await Promise.all([
        api.v3VcsStatus(projectId),
        api.v3VcsLog(projectId, 'HEAD', 25),
        api.v3VcsTags(projectId),
      ]);
      setVcsStatus(st);
      setCommits(lg.items);
      setTags(tg.items);
    } catch (e) {
      onErrorRef.current?.(`VisionVCS refresh failed: ${String(e)}`);
    }
  }, [projectId]);

  const loadEpisodes = useCallback(async () => {
    try {
      const res = await api.v3EpisodesList(projectId);
      setEpisodes(res.items);
    } catch (e) {
      onErrorRef.current?.(`Episodes refresh failed: ${String(e)}`);
    }
  }, [projectId]);

  useEffect(() => {
    setNotice(null);
    setDiffRes(null);
    setCheckoutRes(null);
    setEpSplitRes(null);
    if (mode === 'vcs') {
      loadVcs();
    } else {
      loadEpisodes();
    }
  }, [mode, projectId, loadVcs, loadEpisodes]);

  if (mode === 'episodes') {
    return (
      <div className="space-y-5">
        <MultiCamScrubber projectId={projectId} onError={onError} />
        {notice && (
          <div className="flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-xs font-medium text-emerald-800">
            <CheckCircle2 className="h-4 w-4 shrink-0" />
            <span>{notice}</span>
          </div>
        )}

        <div className="grid gap-5 lg:grid-cols-12">
          {/* Left: Ingest & Temporally Align Multi-Camera Episode */}
          <section className="space-y-3 rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs lg:col-span-5">
            <div className="flex items-center gap-2">
              <Camera className="h-4 w-4 text-indigo-600" />
              <h3 className="text-sm font-semibold text-slate-900">Create Multi-Camera Synchronized Episode</h3>
            </div>
            <p className="text-xs text-slate-500">
              Aligns multi-view robotics / autonomous-vehicle camera streams by timestamp within ±tolerance (ms) and tracks skew telemetry.
            </p>
            <div className="grid grid-cols-3 gap-2">
              <div className="col-span-3">
                <label className="text-[11px] font-medium text-slate-600">Episode Name</label>
                <input
                  type="text"
                  value={epName}
                  onChange={(e) => setEpName(e.target.value)}
                  className="mt-0.5 w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
                />
              </div>
              <div className="col-span-2">
                <label className="text-[11px] font-medium text-slate-600">Reference Camera</label>
                <input
                  type="text"
                  value={epRefCam}
                  onChange={(e) => setEpRefCam(e.target.value)}
                  className="mt-0.5 w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                />
              </div>
              <div>
                <label className="text-[11px] font-medium text-slate-600">Tolerance (ms)</label>
                <input
                  type="number"
                  min={0}
                  step={1}
                  value={epTolMs}
                  onChange={(e) => setEpTolMs(Number(e.target.value))}
                  className="mt-0.5 w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                />
              </div>
            </div>
            <div>
              <label className="text-[11px] font-medium text-slate-600">Camera Streams JSON</label>
              <textarea
                rows={11}
                value={epCamerasJson}
                onChange={(e) => setEpCamerasJson(e.target.value)}
                className="mt-0.5 w-full rounded-lg border border-slate-300 bg-slate-50 p-2 font-mono text-[11px]"
              />
            </div>
            <button
              type="button"
              onClick={async () => {
                try {
                  const cameras = JSON.parse(epCamerasJson);
                  const created = await api.v3EpisodesCreate({
                    project_id: projectId,
                    name: epName.trim() || 'episode',
                    reference_camera: epRefCam.trim() || undefined,
                    sync_tolerance_ms: epTolMs,
                    cameras,
                  });
                  setNotice(
                    `Aligned episode "${created.episode_id}" — ${created.telemetry.complete_sync_frames}/${created.telemetry.total_ref_frames} complete sync groups (mean skew ${created.telemetry.mean_skew_ms} ms).`
                  );
                  await loadEpisodes();
                } catch (e) {
                  onError?.(String(e));
                }
              }}
              className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-indigo-600 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
            >
              <Plus className="h-3.5 w-3.5" /> Align &amp; Register Episode
            </button>
          </section>

          {/* Right: Episodes Registry + Leakage-Free Splitting + Stage to VisionVCS */}
          <div className="space-y-4 lg:col-span-7">
            <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-sm font-semibold text-slate-900">Synchronized Episodes ({episodes.length})</h3>
                <button
                  type="button"
                  disabled={episodes.length === 0}
                  onClick={async () => {
                    try {
                      const res = await api.v3EpisodesSplit({ project_id: projectId, seed: 42 });
                      setEpSplitRes(res);
                      setNotice(`Computed leakage-free group split across ${res.episode_count} episode(s).`);
                    } catch (e) {
                      onError?.(String(e));
                    }
                  }}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-40"
                >
                  <Split className="h-3.5 w-3.5" /> Leakage-Free Group Split (70/20/10)
                </button>
              </div>

              {epSplitRes && (
                <div className="mb-3 rounded-xl border border-indigo-200 bg-indigo-50/70 p-3 font-mono text-[11px] text-indigo-900">
                  <div>
                    <strong>Zero Cross-Camera / Cross-Timestep Leakage Guaranteed</strong> (seed={epSplitRes.seed})
                  </div>
                  <div className="mt-1">
                    train: [{(epSplitRes.splits?.train || []).join(', ')}] · val: [{(epSplitRes.splits?.val || []).join(', ')}] · test: [{(epSplitRes.splits?.test || []).join(', ')}]
                  </div>
                </div>
              )}

              {episodes.length === 0 ? (
                <p className="py-8 text-center text-xs text-slate-400">
                  No synchronized multi-camera episodes registered yet. Click &ldquo;Align &amp; Register Episode&rdquo; to test the sample 3-camera rig.
                </p>
              ) : (
                <div className="space-y-2.5">
                  {episodes.map((ep) => (
                    <div key={ep.episode_id} className="rounded-xl border border-slate-200 p-3.5">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div>
                          <div className="text-xs font-semibold text-slate-900">{ep.name}</div>
                          <div className="font-mono text-[11px] text-slate-500">
                            {ep.episode_id} · ref: {ep.reference_camera} · ±{ep.sync_tolerance_ms} ms · cams: {(ep.camera_ids || []).join(', ')}
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={async () => {
                            try {
                              const st = await api.v3EpisodeStageVcs(ep.episode_id, {
                                project_id: projectId,
                                only_complete_sync: true,
                              });
                              setNotice(`Staged ${st.staged_count} aligned multi-cam frame(s) from "${ep.episode_id}" into VisionVCS.`);
                            } catch (e) {
                              onError?.(String(e));
                            }
                          }}
                          className="inline-flex items-center gap-1 rounded-lg border border-indigo-200 bg-indigo-50 px-2.5 py-1 text-[11px] font-semibold text-indigo-700 hover:bg-indigo-100"
                        >
                          <GitCommit className="h-3 w-3" /> Stage to VisionVCS
                        </button>
                      </div>
                      <div className="mt-2 grid grid-cols-4 gap-2 rounded-lg bg-slate-50 p-2 font-mono text-[10px] text-slate-700">
                        <div>Complete: {ep.telemetry?.complete_sync_frames}/{ep.telemetry?.total_ref_frames}</div>
                        <div>Mean Skew: {ep.telemetry?.mean_skew_ms} ms</div>
                        <div>P95 Skew: {ep.telemetry?.p95_skew_ms} ms</div>
                        <div>Max Skew: {ep.telemetry?.max_skew_ms} ms</div>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </section>
          </div>
        </div>
      </div>
    );
  }

  // =========================================================================
  // MODE: GIT-STYLE DATASET VCS (F020 / F021 / F030 / F060 / F070)
  // =========================================================================
  return (
    <div className="space-y-4">
      {notice && (
        <div className="flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-xs font-medium text-emerald-800">
          <CheckCircle2 className="h-4 w-4 shrink-0" />
          <span>{notice}</span>
        </div>
      )}

      {/* Status Bar */}
      <div className="grid gap-3 md:grid-cols-4">
        <div className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-2xs">
          <div className="text-[10px] font-semibold tracking-wider text-slate-400 uppercase">Active Branch</div>
          <div className="mt-1 flex items-center gap-1.5 font-mono text-sm font-bold text-indigo-700">
            <GitBranch className="h-4 w-4" />
            {vcsStatus?.branch || (vcsStatus?.detached ? 'DETACHED HEAD' : 'main')}
          </div>
          <div className="mt-0.5 font-mono text-[10px] text-slate-500">
            HEAD: {vcsStatus?.head_commit ? vcsStatus.head_commit.slice(0, 12) : 'unborn'}
          </div>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-2xs">
          <div className="text-[10px] font-semibold tracking-wider text-slate-400 uppercase">Index vs HEAD</div>
          <div className="mt-1 font-mono text-sm font-bold text-slate-900">
            {vcsStatus?.staged_sample_count ?? 0} staged / {vcsStatus?.head_sample_count ?? 0} committed
          </div>
          <div className="mt-0.5 text-[10px] text-slate-500">
            {vcsStatus?.has_staged_changes ? 'Uncommitted changes ready' : 'Working index clean'}
          </div>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-2xs">
          <div className="text-[10px] font-semibold tracking-wider text-slate-400 uppercase">Versioned Ontology</div>
          <div className="mt-1 font-mono text-sm font-bold text-slate-900">
            v{vcsStatus?.ontology_version ?? 1} · {vcsStatus?.ontology_classes_count ?? 0} classes
          </div>
          <div className="mt-0.5 text-[10px] text-slate-500">Stable UUID class &amp; annotation IDs</div>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-2xs">
          <div className="text-[10px] font-semibold tracking-wider text-slate-400 uppercase">Branches / Tags / Conflicts</div>
          <div className="mt-1 font-mono text-sm font-bold text-slate-900">
            {vcsStatus?.branches?.length ?? 1} br · {vcsStatus?.tags_count ?? 0} tags ·{' '}
            <span className={(vcsStatus?.pending_conflicts_count ?? 0) > 0 ? 'text-rose-600' : 'text-emerald-600'}>
              {vcsStatus?.pending_conflicts_count ?? 0} conflicts
            </span>
          </div>
        </div>
      </div>

      {/* Unresolved 3-Way Merge Conflicts Resolver */}
      {(vcsStatus?.pending_conflicts?.length ?? 0) > 0 && (
        <section className="rounded-2xl border-2 border-rose-300 bg-rose-50/70 p-4">
          <div className="flex items-center gap-2 text-sm font-semibold text-rose-800">
            <AlertTriangle className="h-4 w-4" /> Unresolved 3-Way Merge Conflicts (Explicit Resolution Required)
          </div>
          <div className="mt-3 space-y-2">
            {vcsStatus.pending_conflicts.map((mc: any) =>
              (mc.conflicts || [])
                .filter((c: any) => !c.resolved)
                .map((c: any) => (
                  <div key={`${mc.merge_id}-${c.sample_id}`} className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-rose-200 bg-white p-3 text-xs">
                    <div>
                      <div className="font-mono font-semibold text-slate-900">{c.sample_id}</div>
                      <div className="text-[11px] text-rose-700">
                        Reasons: {(c.reasons || []).map((r: any) => r.reason).join(', ')}
                      </div>
                    </div>
                    <div className="flex gap-1.5">
                      {(['ours', 'theirs', 'delete'] as const).map((choice) => (
                        <button
                          key={choice}
                          type="button"
                          onClick={async () => {
                            try {
                              const r = await api.v3VcsResolveConflict({
                                project_id: projectId,
                                merge_id: mc.merge_id,
                                sample_id: c.sample_id,
                                resolution: choice,
                              });
                              setNotice(
                                r.completed
                                  ? `Resolved "${c.sample_id}" (${choice}) and completed 2-parent merge commit ${r.commit.commit_id.slice(0, 10)}.`
                                  : `Resolved "${c.sample_id}" (${choice}); ${r.remaining_conflicts} conflict(s) remaining.`
                              );
                              await loadVcs();
                            } catch (e) {
                              onError?.(String(e));
                            }
                          }}
                          className="rounded-lg border border-slate-300 bg-slate-50 px-2.5 py-1 text-[11px] font-semibold text-slate-800 hover:bg-indigo-600 hover:text-white"
                        >
                          Use {choice}
                        </button>
                      ))}
                    </div>
                  </div>
                ))
            )}
          </div>
        </section>
      )}

      <div className="grid gap-5 lg:grid-cols-12">
        {/* Left Column: Stage, Commit, Branches, Tags, Merge */}
        <div className="space-y-4 lg:col-span-5">
          {/* Stage Directory + Atomic Commit */}
          <section className="space-y-3 rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
            <h3 className="text-sm font-semibold text-slate-900">1. Stage &amp; Atomic CAS Commit</h3>
            <div className="flex gap-2">
              <input
                type="text"
                value={stageDir}
                onChange={(e) => setStageDir(e.target.value)}
                placeholder="Subfolder in output/ (blank = all)"
                className="flex-1 rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
              />
              <select
                value={stageSplit}
                onChange={(e) => setStageSplit(e.target.value as '' | 'train' | 'val' | 'test')}
                className="rounded-lg border border-slate-300 px-2 py-1.5 text-xs"
              >
                <option value="">No split</option>
                <option value="train">train</option>
                <option value="val">val</option>
                <option value="test">test</option>
              </select>
              <button
                type="button"
                onClick={async () => {
                  try {
                    const res = await api.v3VcsStageDir({
                      project_id: projectId,
                      root_alias: 'output',
                      parent_dir: stageDir.trim(),
                      split: stageSplit || undefined,
                    });
                    setNotice(`Staged ${res.staged_count} file(s) into CAS index (${res.deduplicated_blob_hits} dedup hits).`);
                    await loadVcs();
                  } catch (e) {
                    onError?.(String(e));
                  }
                }}
                className="rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800"
              >
                Stage
              </button>
            </div>
            <div className="flex gap-2">
              <input
                type="text"
                value={commitMsg}
                onChange={(e) => setCommitMsg(e.target.value)}
                placeholder="Commit message"
                className="flex-1 rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
              />
              <button
                type="button"
                onClick={async () => {
                  try {
                    const c = await api.v3VcsCommit({ project_id: projectId, message: commitMsg.trim() });
                    setNotice(`Committed ${c.commit_id.slice(0, 12)} (${c.stats.sample_count} samples).`);
                    await loadVcs();
                  } catch (e) {
                    onError?.(String(e));
                  }
                }}
                className="inline-flex items-center gap-1 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700"
              >
                <GitCommit className="h-3.5 w-3.5" /> Commit
              </button>
            </div>
          </section>

          {/* Branching, 3-Way Merge & Tags */}
          <section className="space-y-3 rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
            <h3 className="text-sm font-semibold text-slate-900">2. Branches, 3-Way Merge &amp; Release Tags</h3>
            <div className="flex flex-wrap gap-1.5">
              {(vcsStatus?.branches || []).map((b: any) => (
                <button
                  key={b.name}
                  type="button"
                  onClick={async () => {
                    if (b.current) return;
                    try {
                      await api.v3VcsSwitchBranch({ project_id: projectId, name: b.name });
                      setNotice(`Switched to branch "${b.name}".`);
                      await loadVcs();
                    } catch (e) {
                      onError?.(String(e));
                    }
                  }}
                  className={`rounded-full px-2.5 py-1 font-mono text-[11px] font-semibold transition ${
                    b.current ? 'bg-indigo-600 text-white' : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
                  }`}
                >
                  {b.name}
                </button>
              ))}
            </div>

            <div className="flex gap-2">
              <input
                type="text"
                value={newBranchName}
                onChange={(e) => setNewBranchName(e.target.value)}
                placeholder="New branch (e.g. experiment)"
                className="flex-1 rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
              />
              <button
                type="button"
                disabled={!newBranchName.trim()}
                onClick={async () => {
                  try {
                    await api.v3VcsCreateBranch({ project_id: projectId, name: newBranchName.trim() });
                    setNotice(`Created branch "${newBranchName.trim()}".`);
                    setNewBranchName('');
                    await loadVcs();
                  } catch (e) {
                    onError?.(String(e));
                  }
                }}
                className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-40"
              >
                Create Branch
              </button>
            </div>

            <div className="flex gap-2">
              <input
                type="text"
                value={mergeSource}
                onChange={(e) => setMergeSource(e.target.value)}
                placeholder="Merge branch/ref into current (e.g. experiment)"
                className="flex-1 rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
              />
              <button
                type="button"
                disabled={!mergeSource.trim()}
                onClick={async () => {
                  try {
                    const r = await api.v3VcsMerge({ project_id: projectId, source_ref: mergeSource.trim() });
                    setNotice(
                      r.status === 'conflicts'
                        ? `3-way merge paused with ${r.conflict_count} conflict(s) — resolve above.`
                        : `Merge result: ${r.status} (${(r.commit_id || '').slice(0, 12)}).`
                    );
                    await loadVcs();
                  } catch (e) {
                    onError?.(String(e));
                  }
                }}
                className="inline-flex items-center gap-1 rounded-lg bg-violet-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-violet-700 disabled:opacity-40"
              >
                <GitMerge className="h-3.5 w-3.5" /> Merge
              </button>
            </div>

            <div className="flex gap-2">
              <input
                type="text"
                value={newTagName}
                onChange={(e) => setNewTagName(e.target.value)}
                placeholder="Immutable tag (e.g. v1.0.0)"
                className="flex-1 rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
              />
              <button
                type="button"
                disabled={!newTagName.trim()}
                onClick={async () => {
                  try {
                    await api.v3VcsCreateTag({ project_id: projectId, name: newTagName.trim() });
                    setNotice(`Created immutable release tag "${newTagName.trim()}".`);
                    setNewTagName('');
                    await loadVcs();
                  } catch (e) {
                    onError?.(String(e));
                  }
                }}
                className="inline-flex items-center gap-1 rounded-lg border border-emerald-300 bg-emerald-50 px-3 py-1.5 text-xs font-semibold text-emerald-800 hover:bg-emerald-100 disabled:opacity-40"
              >
                <Tag className="h-3.5 w-3.5" /> Tag HEAD
              </button>
            </div>

            {tags.length > 0 && (
              <div className="flex flex-wrap gap-1.5 pt-1">
                {tags.map((t) => (
                  <span key={t.tag} className="rounded bg-emerald-50 px-2 py-0.5 font-mono text-[10px] font-semibold text-emerald-700 ring-1 ring-emerald-200">
                    {t.tag} → {String(t.commit_id).slice(0, 8)}
                  </span>
                ))}
              </div>
            )}
          </section>
        </div>

        {/* Right Column: Semantic Diff, Materializing Checkout & Commit Log */}
        <div className="space-y-4 lg:col-span-7">
          {/* Semantic Diff & Checkout */}
          <div className="grid gap-4 md:grid-cols-2">
            <section className="space-y-2.5 rounded-2xl border border-slate-200 bg-white p-4 shadow-2xs">
              <h3 className="text-xs font-semibold tracking-wider text-slate-600 uppercase">Semantic Diff</h3>
              <div className="flex gap-2">
                <input
                  type="text"
                  value={diffFrom}
                  onChange={(e) => setDiffFrom(e.target.value)}
                  placeholder="from_ref (HEAD~1)"
                  className="w-1/2 rounded-lg border border-slate-300 px-2 py-1 font-mono text-xs"
                />
                <input
                  type="text"
                  value={diffTo}
                  onChange={(e) => setDiffTo(e.target.value)}
                  placeholder="to_ref (INDEX or HEAD)"
                  className="w-1/2 rounded-lg border border-slate-300 px-2 py-1 font-mono text-xs"
                />
              </div>
              <button
                type="button"
                onClick={async () => {
                  try {
                    const r = await api.v3VcsDiff({ project_id: projectId, from_ref: diffFrom.trim(), to_ref: diffTo.trim() });
                    setDiffRes(r);
                  } catch (e) {
                    onError?.(String(e));
                  }
                }}
                className="w-full rounded-lg bg-slate-900 py-1.5 text-xs font-semibold text-white hover:bg-slate-800"
              >
                Compute Semantic Diff
              </button>
              {diffRes && (
                <div className="space-y-2 pt-1">
                  <div className="flex flex-wrap gap-1.5 text-[10px] font-semibold">
                    <span className="rounded bg-emerald-50 px-2 py-0.5 text-emerald-700 ring-1 ring-emerald-200">
                      +{diffRes.summary?.added ?? 0} added
                    </span>
                    <span className="rounded bg-indigo-50 px-2 py-0.5 text-indigo-700 ring-1 ring-indigo-200">
                      Δ {diffRes.summary?.annotation_changed ?? 0} annotations
                    </span>
                    <span className="rounded bg-amber-50 px-2 py-0.5 text-amber-700 ring-1 ring-amber-200">
                      Ontology +{diffRes.summary?.ontology_changed ?? 0}
                    </span>
                  </div>
                  <pre className="max-h-36 overflow-auto rounded-lg bg-slate-950 p-2.5 font-mono text-[10px] text-emerald-200">
                    {JSON.stringify(
                      {
                        summary: diffRes.summary,
                        annotation_iou_matches: (diffRes.annotation_changed ?? []).slice(0, 2).map((a: any) => ({
                          sample: a.sample_id,
                          modified: (a.modified ?? []).map((m: any) => ({
                            class: m.new_class,
                            iou: Number(m.iou).toFixed(3),
                          })),
                        })),
                      },
                      null,
                      2
                    )}
                  </pre>
                </div>
              )}
            </section>

            <section className="space-y-2.5 rounded-2xl border border-slate-200 bg-white p-4 shadow-2xs">
              <h3 className="text-xs font-semibold tracking-wider text-slate-600 uppercase">Materializing Checkout</h3>
              <div className="flex gap-2">
                <input
                  type="text"
                  value={checkoutRef}
                  onChange={(e) => setCheckoutRef(e.target.value)}
                  placeholder="Ref (HEAD / v1.0.0)"
                  className="w-1/2 rounded-lg border border-slate-300 px-2 py-1 font-mono text-xs"
                />
                <select
                  value={checkoutMode}
                  onChange={(e) => setCheckoutMode(e.target.value as 'full' | 'metadata_only' | 'split')}
                  className="w-1/2 rounded-lg border border-slate-300 px-2 py-1 text-xs"
                >
                  <option value="full">full (blobs + COCO)</option>
                  <option value="metadata_only">metadata_only</option>
                  <option value="split">split</option>
                </select>
              </div>
              <input
                type="text"
                value={checkoutDir}
                onChange={(e) => setCheckoutDir(e.target.value)}
                placeholder="output/ subfolder"
                className="w-full rounded-lg border border-slate-300 px-2 py-1 font-mono text-xs"
              />
              <button
                type="button"
                onClick={async () => {
                  try {
                    const r = await api.v3VcsCheckout({
                      project_id: projectId,
                      ref: checkoutRef.trim(),
                      output_relative_dir: checkoutDir.trim(),
                      mode: checkoutMode,
                    });
                    setCheckoutRes(r);
                    setNotice(`Checked out ${r.sample_count} sample(s) to output/${checkoutDir.trim()}.`);
                  } catch (e) {
                    onError?.(String(e));
                  }
                }}
                className="inline-flex w-full items-center justify-center gap-1 rounded-lg bg-indigo-600 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700"
              >
                <Download className="h-3.5 w-3.5" /> Checkout &amp; Export COCO
              </button>
              {checkoutRes && (
                <div className="rounded-lg bg-emerald-50 p-2 font-mono text-[10px] text-emerald-800">
                  {checkoutRes.sample_count} samples · {checkoutRes.files_materialized} blobs copied · CHECKOUT_RECEIPT.json written
                </div>
              )}
            </section>
          </div>

          {/* Commit History */}
          <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
            <h3 className="mb-3 text-sm font-semibold text-slate-900">Commit Ancestry Log ({commits.length})</h3>
            {commits.length === 0 ? (
              <p className="py-6 text-center text-xs text-slate-400">
                No VisionVCS commits yet. Stage your project folder on the left and create your first atomic commit.
              </p>
            ) : (
              <div className="space-y-2">
                {commits.map((c) => (
                  <div key={c.commit_id} className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-200 p-3 text-xs">
                    <div>
                      <div className="font-semibold text-slate-900">{c.message}</div>
                      <div className="mt-0.5 font-mono text-[10px] text-slate-500">
                        {String(c.commit_id).slice(0, 12)} · {c.author} · {c.stats?.sample_count ?? 0} samples · {c.stats?.total_annotations ?? 0} anns · parents: {(c.parents || []).length}
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={async () => {
                        try {
                          const rev = await api.v3VcsRevert({ project_id: projectId, target_ref: c.commit_id });
                          setNotice(`Safely reverted ${String(c.commit_id).slice(0, 10)} via new commit ${rev.commit_id.slice(0, 10)}.`);
                          await loadVcs();
                        } catch (e) {
                          onError?.(String(e));
                        }
                      }}
                      className="inline-flex items-center gap-1 rounded-lg border border-slate-300 px-2.5 py-1 text-[11px] font-semibold text-slate-700 hover:bg-slate-50"
                    >
                      <RotateCcw className="h-3 w-3" /> Revert
                    </button>
                  </div>
                ))}
              </div>
            )}
          </section>
        </div>
      </div>
    </div>
  );
}
