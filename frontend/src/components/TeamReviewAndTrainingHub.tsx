/**
 * Stage 3 — Native Maker-Checker Team Review Queues (Undo/Redo + Box Comments + Cohen's κ),
 * Closed-Loop External Training Dispatcher (8 Providers + Auto-Eval Diff) &
 * Sandboxed Python-Only `@ocucycle_operator` Plugin Runner (Auto-Generated Pydantic Forms).
 */

import { useCallback, useEffect, useState } from 'react';
import {
  CheckCircle2,
  ClipboardCheck,
  Copy,
  MessageSquare,
  Play,
  Plug,
  Redo2,
  Rocket,
  Undo2,
  XCircle,
} from 'lucide-react';
import { api } from '../api';
import { CatalogDrilldownSlice } from './PostTrainingAuditsPanel';

interface TeamReviewAndTrainingHubProps {
  projectId: string;
  projectName: string;
  onInspectSlice?: (slice: CatalogDrilldownSlice) => void;
  onJobSubmitted?: () => void;
  onError?: (msg: string) => void;
}

export function TeamReviewAndTrainingHub({
  projectId,
  projectName,
  onInspectSlice,
  onJobSubmitted,
  onError,
}: TeamReviewAndTrainingHubProps) {
  const [subTab, setSubTab] = useState<'review' | 'training' | 'plugins'>('review');

  // 1. Maker-Checker Review State
  const [statusFilter, setStatusFilter] = useState('all');
  const [queueData, setQueueData] = useState<any | null>(null);
  const [selectedItem, setSelectedItem] = useState<any | null>(null);
  const [comments, setComments] = useState<any[]>([]);
  const [commentBody, setCommentBody] = useState('');
  const [assigneeInput, setAssigneeInput] = useState('');
  const [judgeReviewer, setJudgeReviewer] = useState('reviewer_a');
  const [consensus, setConsensus] = useState<any | null>(null);
  const [reviewNotice, setReviewNotice] = useState<string | null>(null);

  // 2. Closed-Loop External Training State
  const [providers, setProviders] = useState<string[]>(['local_cli', 'docker', 'slurm', 'modal', 'runpod', 'skypilot', 'k8s', 'github_actions', 'webhook']);
  const [dispatches, setDispatches] = useState<any[]>([]);
  const [trainName, setTrainName] = useState('rtdetr_v2_finetune');
  const [trainProvider, setTrainProvider] = useState('slurm');
  const [trainVcsRef, setTrainVcsRef] = useState('HEAD');
  const [trainArch, setTrainArch] = useState('rtdetr_l');
  const [trainEpochs, setTrainEpochs] = useState(50);
  const [trainWebhook, setTrainWebhook] = useState('');
  const [activeSpec, setActiveSpec] = useState<string | null>(null);
  const [trainNotice, setTrainNotice] = useState<string | null>(null);

  // 3. Sandboxed Python Plugins State
  const [plugins, setPlugins] = useState<any[]>([]);
  const [selectedPlugin, setSelectedPlugin] = useState<any | null>(null);
  const [pluginParams, setPluginParams] = useState<Record<string, any>>({});
  const [pluginRunning, setPluginRunning] = useState(false);
  const [pluginOutput, setPluginOutput] = useState<any | null>(null);

  const loadReview = useCallback(async () => {
    try {
      const [q, cons] = await Promise.all([
        api.v3ReviewQueue(projectId, statusFilter),
        api.v3ReviewConsensus(projectId),
      ]);
      setQueueData(q);
      setConsensus(cons);
      if (selectedItem) {
        const refreshed = (q.items || []).find((it: any) => it.id === selectedItem.id);
        if (refreshed) setSelectedItem(refreshed);
      } else if ((q.items || []).length > 0) {
        setSelectedItem(q.items[0]);
      }
    } catch (e) {
      onError?.(String(e));
    }
  }, [projectId, statusFilter, selectedItem?.id, onError]);

  const loadComments = useCallback(async (itemId: string) => {
    try {
      const res = await api.v3ReviewComments(itemId);
      setComments(res.items);
    } catch {
      setComments([]);
    }
  }, []);

  const loadTraining = useCallback(async () => {
    try {
      const [p, d] = await Promise.all([api.v3TrainingProviders(), api.v3TrainingDispatches(projectId)]);
      setProviders(p.providers);
      setDispatches(d.items);
    } catch (e) {
      onError?.(String(e));
    }
  }, [projectId, onError]);

  const loadPlugins = useCallback(async () => {
    try {
      const res = await api.v3PluginsList();
      setPlugins(res.operators);
      if (res.operators.length > 0 && !selectedPlugin) {
        selectPlugin(res.operators[0]);
      }
    } catch (e) {
      onError?.(String(e));
    }
  }, [selectedPlugin, onError]);

  const selectPlugin = (op: any) => {
    setSelectedPlugin(op);
    setPluginOutput(null);
    const props = op.params_schema?.properties || {};
    const defaults: Record<string, any> = {};
    for (const [k, def] of Object.entries<any>(props)) {
      defaults[k] = def.default !== undefined ? def.default : def.type === 'boolean' ? false : def.type === 'integer' || def.type === 'number' ? 0 : '';
    }
    setPluginParams(defaults);
  };

  useEffect(() => {
    if (subTab === 'review') loadReview();
    if (subTab === 'training') loadTraining();
    if (subTab === 'plugins') loadPlugins();
  }, [subTab, projectId, statusFilter]);

  useEffect(() => {
    if (selectedItem?.id) loadComments(selectedItem.id);
    else setComments([]);
  }, [selectedItem?.id, loadComments]);

  return (
    <div className="space-y-5">
      {/* Sub-navigation */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-200 bg-white p-3.5 shadow-2xs">
        <div className="inline-flex flex-wrap rounded-xl border border-slate-200 bg-slate-50 p-1 text-xs">
          <button
            type="button"
            onClick={() => setSubTab('review')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 font-semibold transition ${
              subTab === 'review' ? 'bg-indigo-600 text-white shadow-2xs' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <ClipboardCheck className="h-3.5 w-3.5" /> Maker-Checker Review &amp; Cohen&apos;s κ
          </button>
          <button
            type="button"
            onClick={() => setSubTab('training')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 font-semibold transition ${
              subTab === 'training' ? 'bg-indigo-600 text-white shadow-2xs' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <Rocket className="h-3.5 w-3.5" /> External Training Loop
          </button>
          <button
            type="button"
            onClick={() => setSubTab('plugins')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 font-semibold transition ${
              subTab === 'plugins' ? 'bg-indigo-600 text-white shadow-2xs' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <Plug className="h-3.5 w-3.5" /> Sandboxed Python Plugins ({plugins.length})
          </button>
        </div>
        <span className="font-mono text-xs text-slate-500">{projectName}</span>
      </div>

      {/* ================================================================
          SUB-TAB 1: MAKER-CHECKER REVIEW QUEUE, COMMENTS & COHEN'S KAPPA
         ================================================================ */}
      {subTab === 'review' && (
        <div className="space-y-4">
          <section className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-slate-200 bg-white p-4 shadow-2xs">
            <div className="flex flex-wrap items-center gap-1.5 text-xs">
              {(['all', 'needs_review', 'auto_labeled', 'changes_requested', 'approved', 'unlabeled'] as const).map((st) => (
                <button
                  key={st}
                  type="button"
                  onClick={() => setStatusFilter(st)}
                  className={`rounded-lg px-2.5 py-1 font-semibold capitalize ${
                    statusFilter === st ? 'bg-indigo-600 text-white' : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
                  }`}
                >
                  {st.replace('_', ' ')} ({st === 'all' ? queueData?.total ?? 0 : queueData?.status_counts?.[st] ?? 0})
                </button>
              ))}
            </div>
            <button
              type="button"
              onClick={async () => {
                try {
                  const imgs = await api.images('output');
                  if (!imgs.items.length) {
                    onError?.('No images found in output/ to enqueue for review.');
                    return;
                  }
                  const res = await api.v3ReviewEnqueue({
                    project_id: projectId,
                    root_alias: 'output',
                    relative_paths: imgs.items.slice(0, 25).map((i) => i.relative_path),
                    initial_status: 'needs_review',
                  });
                  setReviewNotice(`Enqueued ${res.created} new + ${res.updated} existing samples into Maker-Checker Review Queue.`);
                  loadReview();
                } catch (e) {
                  onError?.(String(e));
                }
              }}
              className="rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800"
            >
              + Enqueue Top 25 Output Images
            </button>
          </section>

          {reviewNotice && (
            <div className="rounded-xl border border-emerald-200 bg-emerald-50 px-3.5 py-2 text-xs text-emerald-900">
              {reviewNotice}
            </div>
          )}

          <div className="grid gap-4 lg:grid-cols-12">
            {/* Queue List */}
            <aside className="max-h-[540px] space-y-1.5 overflow-y-auto rounded-2xl border border-slate-200 bg-white p-3 shadow-2xs lg:col-span-4">
              {(queueData?.items || []).length === 0 ? (
                <p className="p-4 text-center text-xs text-slate-400">Review queue is empty. Click &ldquo;+ Enqueue&rdquo; above.</p>
              ) : (
                (queueData?.items || []).map((it: any) => (
                  <button
                    key={it.id}
                    type="button"
                    onClick={() => setSelectedItem(it)}
                    className={`flex w-full items-center gap-2.5 rounded-xl border p-2 text-left transition ${
                      selectedItem?.id === it.id ? 'border-indigo-500 bg-indigo-50/70' : 'border-slate-200 hover:bg-slate-50'
                    }`}
                  >
                    <img
                      src={api.v3ThumbnailUrl(it.root_alias, it.relative_path, projectId, 120)}
                      alt={it.relative_path}
                      className="h-12 w-16 shrink-0 rounded-lg object-cover"
                    />
                    <div className="min-w-0 flex-1">
                      <div className="truncate font-mono text-[11px] font-semibold text-slate-900">{it.relative_path}</div>
                      <div className="mt-1 flex flex-wrap items-center gap-1.5 text-[10px]">
                        <span className="rounded bg-slate-200 px-1.5 py-0.5 font-mono font-semibold text-slate-800">{it.status}</span>
                        {it.assignee && <span className="text-indigo-700">@{it.assignee}</span>}
                        {it.comment_count > 0 && <span className="text-slate-500">💬 {it.comment_count}</span>}
                      </div>
                    </div>
                  </button>
                ))
              )}
            </aside>

            {/* Active Review Workspace */}
            <section className="space-y-4 rounded-2xl border border-slate-200 bg-white p-4 shadow-2xs lg:col-span-8">
              {selectedItem ? (
                <>
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
                    <div className="min-w-0">
                      <div className="truncate font-mono text-xs font-bold text-slate-900">{selectedItem.relative_path}</div>
                      <div className="text-[11px] text-slate-500">
                        Status: <strong>{selectedItem.status}</strong> · History depth: {selectedItem.history_depth}
                      </div>
                    </div>
                    <div className="flex flex-wrap items-center gap-1.5">
                      <button
                        type="button"
                        disabled={!selectedItem.can_undo}
                        onClick={async () => {
                          const r = await api.v3ReviewUndo(selectedItem.id);
                          setSelectedItem(r.item);
                          loadReview();
                        }}
                        className="inline-flex items-center gap-1 rounded-lg border border-slate-300 px-2.5 py-1 text-xs font-semibold text-slate-700 disabled:opacity-35"
                      >
                        <Undo2 className="h-3.5 w-3.5" /> Undo
                      </button>
                      <button
                        type="button"
                        disabled={!selectedItem.can_redo}
                        onClick={async () => {
                          const r = await api.v3ReviewRedo(selectedItem.id);
                          setSelectedItem(r.item);
                          loadReview();
                        }}
                        className="inline-flex items-center gap-1 rounded-lg border border-slate-300 px-2.5 py-1 text-xs font-semibold text-slate-700 disabled:opacity-35"
                      >
                        <Redo2 className="h-3.5 w-3.5" /> Redo
                      </button>
                      <button
                        type="button"
                        onClick={async () => {
                          const r = await api.v3ReviewUpdate(selectedItem.id, { status: 'approved' });
                          setSelectedItem(r.item);
                          loadReview();
                        }}
                        className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-3 py-1 text-xs font-semibold text-white hover:bg-emerald-700"
                      >
                        <CheckCircle2 className="h-3.5 w-3.5" /> Approve
                      </button>
                      <button
                        type="button"
                        onClick={async () => {
                          const r = await api.v3ReviewUpdate(selectedItem.id, { status: 'changes_requested' });
                          setSelectedItem(r.item);
                          loadReview();
                        }}
                        className="inline-flex items-center gap-1 rounded-lg bg-amber-600 px-3 py-1 text-xs font-semibold text-white hover:bg-amber-700"
                      >
                        <XCircle className="h-3.5 w-3.5" /> Request Changes
                      </button>
                    </div>
                  </div>

                  <div className="grid gap-4 md:grid-cols-2">
                    <div className="space-y-2">
                      <img
                        src={`/api/v1/media/preview?project_id=${encodeURIComponent(projectId)}&root_alias=${encodeURIComponent(selectedItem.root_alias)}&relative_path=${encodeURIComponent(selectedItem.relative_path)}`}
                        alt={selectedItem.relative_path}
                        className="max-h-64 w-full rounded-xl bg-slate-950 object-contain"
                      />
                      <div className="flex gap-2">
                        <input
                          type="text"
                          value={assigneeInput}
                          onChange={(e) => setAssigneeInput(e.target.value)}
                          placeholder="Assign reviewer username..."
                          className="flex-1 rounded-lg border border-slate-300 px-2.5 py-1 text-xs"
                        />
                        <button
                          type="button"
                          onClick={async () => {
                            const r = await api.v3ReviewUpdate(selectedItem.id, { assignee: assigneeInput });
                            setSelectedItem(r.item);
                            loadReview();
                          }}
                          className="rounded-lg bg-slate-800 px-3 py-1 text-xs font-semibold text-white"
                        >
                          Assign
                        </button>
                      </div>

                      {/* Multi-Reviewer Independent Consensus Vote */}
                      <div className="rounded-xl border border-indigo-200 bg-indigo-50/50 p-2.5 text-xs">
                        <div className="mb-1.5 font-semibold text-indigo-950">Record Independent Consensus Judgment (Cohen&apos;s κ)</div>
                        <div className="flex flex-wrap items-center gap-1.5">
                          <input
                            type="text"
                            value={judgeReviewer}
                            onChange={(e) => setJudgeReviewer(e.target.value)}
                            className="w-28 rounded-md border border-indigo-300 bg-white px-2 py-1 font-mono text-[11px]"
                          />
                          {(['approved', 'changes_requested', 'rejected'] as const).map((dec) => (
                            <button
                              key={dec}
                              type="button"
                              onClick={async () => {
                                await api.v3ReviewAddJudgment(selectedItem.id, {
                                  project_id: projectId,
                                  reviewer: judgeReviewer.trim() || 'reviewer_a',
                                  decision: dec,
                                });
                                loadReview();
                              }}
                              className="rounded-md bg-white px-2 py-1 text-[11px] font-semibold text-indigo-800 ring-1 ring-indigo-200 hover:bg-indigo-100"
                            >
                              {dec.replace('_', ' ')}
                            </button>
                          ))}
                        </div>
                      </div>
                    </div>

                    {/* Threaded Comments */}
                    <div className="flex flex-col justify-between rounded-xl border border-slate-200 bg-slate-50/60 p-3">
                      <div className="space-y-2">
                        <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-800">
                          <MessageSquare className="h-3.5 w-3.5 text-indigo-600" /> Sample &amp; Box Comment Thread ({comments.length})
                        </div>
                        <div className="max-h-48 space-y-2 overflow-y-auto">
                          {comments.map((c) => (
                            <div
                              key={c.id}
                              className={`rounded-lg border p-2 text-xs ${
                                c.resolved ? 'border-emerald-200 bg-emerald-50/50 opacity-70' : 'border-slate-200 bg-white'
                              }`}
                            >
                              <div className="flex items-center justify-between text-[10px] text-slate-500">
                                <span className="font-mono font-semibold text-slate-800">@{c.author}</span>
                                <button
                                  type="button"
                                  onClick={async () => {
                                    await api.v3ReviewResolveComment(c.id, !c.resolved);
                                    loadComments(selectedItem.id);
                                  }}
                                  className="text-indigo-600 hover:underline"
                                >
                                  {c.resolved ? 'Reopen' : 'Resolve'}
                                </button>
                              </div>
                              <p className="mt-1 text-slate-700">{c.body}</p>
                            </div>
                          ))}
                        </div>
                      </div>
                      <form
                        onSubmit={async (e) => {
                          e.preventDefault();
                          if (!commentBody.trim()) return;
                          await api.v3ReviewAddComment(selectedItem.id, {
                            project_id: projectId,
                            body: commentBody.trim(),
                          });
                          setCommentBody('');
                          loadComments(selectedItem.id);
                          loadReview();
                        }}
                        className="mt-2 flex gap-1.5"
                      >
                        <input
                          type="text"
                          value={commentBody}
                          onChange={(e) => setCommentBody(e.target.value)}
                          placeholder="Add review note or box feedback..."
                          className="flex-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                        />
                        <button type="submit" className="rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white">
                          Post
                        </button>
                      </form>
                    </div>
                  </div>
                </>
              ) : (
                <div className="flex h-64 items-center justify-center text-xs text-slate-400">
                  Select a sample from the queue on the left to begin Maker-Checker review.
                </div>
              )}

              {/* Live Cohen's Kappa Consensus Panel */}
              {consensus && (
                <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 text-xs">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-semibold text-slate-900">
                      Multi-Reviewer Consensus (Cohen&apos;s κ):{' '}
                      <span className="font-mono text-indigo-700">
                        {consensus.mean_cohens_kappa !== null ? consensus.mean_cohens_kappa : 'N/A'}
                      </span>
                    </span>
                    <span className="text-[11px] text-slate-600">{consensus.interpretation}</span>
                  </div>
                  {consensus.pairwise_kappa?.length > 0 && (
                    <div className="mt-2 flex flex-wrap gap-2 font-mono text-[10px]">
                      {consensus.pairwise_kappa.map((pk: any, i: number) => (
                        <span key={i} className="rounded bg-white px-2 py-1 ring-1 ring-slate-200">
                          {pk.reviewer_a} ↔ {pk.reviewer_b}: κ={pk.cohens_kappa} (n={pk.n_shared}, agree={(pk.observed_agreement * 100).toFixed(0)}%)
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </section>
          </div>
        </div>
      )}

      {/* ================================================================
          SUB-TAB 2: CLOSED-LOOP EXTERNAL TRAINING DISPATCHER
         ================================================================ */}
      {subTab === 'training' && (
        <div className="space-y-4">
          <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
            <h3 className="text-sm font-semibold text-slate-900">
              Closed-Loop External Training Dispatch (Inference-Only Preserved)
            </h3>
            <p className="mt-1 text-xs text-slate-500">
              Pin an immutable VisionVCS commit/tag, generate a reproducible compute manifest for Slurm, Docker, Modal, RunPod, SkyPilot, K8s, or GitHub Actions, and auto-ingest resulting predictions into Model Evaluation for instant SQL diffing.
            </p>
            <div className="mt-4 grid gap-3 md:grid-cols-3">
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">Training Run Name</label>
                <input
                  type="text"
                  value={trainName}
                  onChange={(e) => setTrainName(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">External Compute Provider</label>
                <select
                  value={trainProvider}
                  onChange={(e) => setTrainProvider(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium"
                >
                  {providers.map((p) => (
                    <option key={p} value={p}>
                      {p}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">Pinned VisionVCS Ref / Tag</label>
                <input
                  type="text"
                  value={trainVcsRef}
                  onChange={(e) => setTrainVcsRef(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">Model Architecture (Apache-2.0)</label>
                <input
                  type="text"
                  value={trainArch}
                  onChange={(e) => setTrainArch(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">Epochs</label>
                <input
                  type="number"
                  value={trainEpochs}
                  onChange={(e) => setTrainEpochs(Number(e.target.value) || 50)}
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">Optional Outbound Webhook URL</label>
                <input
                  type="text"
                  value={trainWebhook}
                  onChange={(e) => setTrainWebhook(e.target.value)}
                  placeholder="https://runner.internal/hooks/train"
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                />
              </div>
            </div>

            <div className="mt-4 flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={async () => {
                  try {
                    const res = await api.v3CreateTrainingDispatch({
                      project_id: projectId,
                      name: trainName.trim() || 'external_train',
                      provider: trainProvider,
                      vcs_ref: trainVcsRef.trim() || 'HEAD',
                      model_arch: trainArch.trim() || 'rtdetr_l',
                      hyperparams: { epochs: trainEpochs, batch_size: 16, lr: 0.0001, imgsz: 640, gpu: 'A100:1' },
                      webhook_url: trainWebhook.trim() || null,
                      trigger_webhook: Boolean(trainWebhook.trim()),
                    });
                    setActiveSpec(res.dispatch.generated_spec);
                    setTrainNotice(`Dispatched ${res.dispatch.name} (${res.dispatch.provider}) · Callback: ${res.dispatch.callback_url}`);
                    loadTraining();
                  } catch (e) {
                    onError?.(String(e));
                  }
                }}
                className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700"
              >
                <Rocket className="h-3.5 w-3.5" /> Generate Spec &amp; Dispatch
              </button>
            </div>

            {trainNotice && (
              <div className="mt-3 rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-2 font-mono text-[11px] text-emerald-900">
                {trainNotice}
              </div>
            )}

            {activeSpec && (
              <div className="mt-3">
                <div className="mb-1 flex items-center justify-between text-xs font-semibold text-slate-700">
                  <span>Generated External Launch Spec ({trainProvider})</span>
                  <button
                    type="button"
                    onClick={() => navigator.clipboard?.writeText(activeSpec)}
                    className="inline-flex items-center gap-1 text-[11px] text-indigo-600 hover:underline"
                  >
                    <Copy className="h-3 w-3" /> Copy
                  </button>
                </div>
                <pre className="max-h-56 overflow-auto rounded-xl bg-slate-950 p-3 font-mono text-[11px] text-cyan-300">
                  {activeSpec}
                </pre>
              </div>
            )}
          </section>

          {/* Dispatches History */}
          <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
            <h3 className="mb-3 text-sm font-semibold text-slate-900">Recent External Training Dispatches ({dispatches.length})</h3>
            {dispatches.length === 0 ? (
              <p className="text-xs text-slate-400">No training dispatches recorded yet.</p>
            ) : (
              <div className="space-y-2">
                {dispatches.map((d) => (
                  <div key={d.id} className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-200 p-3 text-xs">
                    <div>
                      <div className="font-semibold text-slate-900">
                        {d.name} <span className="font-mono text-[11px] text-indigo-600">[{d.provider}]</span>
                      </div>
                      <div className="font-mono text-[10px] text-slate-500">
                        arch: {d.model_arch} · ref: {d.vcs_ref} · status: {d.status}
                        {d.eval_run_id ? ` · eval_run: ${d.eval_run_id}` : ''}
                      </div>
                    </div>
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={() => setActiveSpec(d.generated_spec)}
                        className="rounded-lg border border-slate-300 px-2.5 py-1 text-[11px] font-semibold text-slate-700 hover:bg-slate-50"
                      >
                        View Spec
                      </button>
                      {d.diff_summary?.drilldowns?.b_regressed_fn?.samples?.length > 0 && onInspectSlice && (
                        <button
                          type="button"
                          onClick={() =>
                            onInspectSlice({
                              label: `${d.name} Regressed FN`,
                              paths: d.diff_summary.drilldowns.b_regressed_fn.samples,
                            })
                          }
                          className="rounded-lg bg-rose-600 px-2.5 py-1 text-[11px] font-semibold text-white"
                        >
                          Inspect Regressions →
                        </button>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </section>
        </div>
      )}

      {/* ================================================================
          SUB-TAB 3: SANDBOXED PYTHON-ONLY `@ocucycle_operator` PLUGINS
         ================================================================ */}
      {subTab === 'plugins' && (
        <div className="grid gap-5 lg:grid-cols-12">
          <aside className="space-y-2 rounded-2xl border border-slate-200 bg-white p-4 shadow-2xs lg:col-span-4">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-slate-900">Discovered Plugins</h3>
              <button type="button" onClick={loadPlugins} className="text-[11px] font-semibold text-indigo-600 hover:underline">
                Rescan plugins/
              </button>
            </div>
            <p className="text-[11px] text-slate-500">
              Drop any <code className="font-mono">.py</code> file decorated with <code className="font-mono">@ocucycle_operator</code> into <code className="font-mono">plugins/</code>. Executes strictly in an isolated subprocess.
            </p>
            {plugins.map((op) => (
              <button
                key={op.name}
                type="button"
                onClick={() => selectPlugin(op)}
                className={`w-full rounded-xl border p-3 text-left transition ${
                  selectedPlugin?.name === op.name ? 'border-indigo-500 bg-indigo-50/70' : 'border-slate-200 hover:bg-slate-50'
                }`}
              >
                <div className="text-xs font-semibold text-slate-900">{op.title}</div>
                <div className="mt-0.5 font-mono text-[10px] text-indigo-700">{op.mcp_tool_name}</div>
                <div className="mt-1 line-clamp-2 text-[11px] text-slate-500">{op.description}</div>
              </button>
            ))}
          </aside>

          <section className="space-y-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs lg:col-span-8">
            {selectedPlugin ? (
              <>
                <div className="flex flex-wrap items-start justify-between gap-2 border-b border-slate-100 pb-3">
                  <div>
                    <h3 className="text-sm font-semibold text-slate-900">{selectedPlugin.title}</h3>
                    <p className="mt-0.5 text-xs text-slate-500">{selectedPlugin.description}</p>
                    <div className="mt-1.5 flex flex-wrap gap-1.5 font-mono text-[10px]">
                      <span className="rounded bg-emerald-50 px-2 py-0.5 text-emerald-700">Sandboxed Subprocess</span>
                      <span className="rounded bg-slate-100 px-2 py-0.5 text-slate-700">CLI: {selectedPlugin.cli_command}</span>
                      <span className="rounded bg-indigo-50 px-2 py-0.5 text-indigo-700">MCP: {selectedPlugin.mcp_tool_name}</span>
                    </div>
                  </div>
                </div>

                {/* Auto-Generated Native Form from Pydantic JSON Schema */}
                <div className="grid gap-3 md:grid-cols-2">
                  {Object.entries<any>(selectedPlugin.params_schema?.properties || {}).map(([key, schema]) => (
                    <div key={key}>
                      <label className="mb-1 block text-xs font-medium text-slate-700">
                        {schema.title || key}
                        {schema.description && <span className="ml-1 font-normal text-slate-400">({schema.description})</span>}
                      </label>
                      {schema.type === 'boolean' ? (
                        <input
                          type="checkbox"
                          checked={Boolean(pluginParams[key])}
                          onChange={(e) => setPluginParams((p) => ({ ...p, [key]: e.target.checked }))}
                          className="accent-indigo-600"
                        />
                      ) : schema.type === 'integer' || schema.type === 'number' ? (
                        <input
                          type="number"
                          step={schema.type === 'integer' ? 1 : 0.1}
                          value={pluginParams[key] ?? 0}
                          onChange={(e) => setPluginParams((p) => ({ ...p, [key]: Number(e.target.value) }))}
                          className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                        />
                      ) : (
                        <input
                          type="text"
                          value={String(pluginParams[key] ?? '')}
                          onChange={(e) => setPluginParams((p) => ({ ...p, [key]: e.target.value }))}
                          className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                        />
                      )}
                    </div>
                  ))}
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    disabled={pluginRunning}
                    onClick={async () => {
                      setPluginRunning(true);
                      try {
                        const res = await api.v3PluginRun(selectedPlugin.name, {
                          project_id: projectId,
                          params: pluginParams,
                          background: false,
                        });
                        setPluginOutput(res);
                      } catch (e) {
                        onError?.(String(e));
                      } finally {
                        setPluginRunning(false);
                      }
                    }}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                  >
                    <Play className="h-3.5 w-3.5" /> {pluginRunning ? 'Running Sandboxed...' : 'Run Operator (Sandboxed)'}
                  </button>
                  <button
                    type="button"
                    disabled={pluginRunning}
                    onClick={async () => {
                      try {
                        const res = await api.v3PluginRun(selectedPlugin.name, {
                          project_id: projectId,
                          params: pluginParams,
                          background: true,
                        });
                        setPluginOutput(res);
                        onJobSubmitted?.();
                      } catch (e) {
                        onError?.(String(e));
                      }
                    }}
                    className="rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-1.5 text-xs font-semibold text-indigo-700 hover:bg-indigo-100"
                  >
                    Queue Durable Job
                  </button>
                </div>

                {pluginOutput && (
                  <pre className="max-h-72 overflow-auto rounded-xl bg-slate-950 p-3.5 font-mono text-[11px] text-emerald-300">
                    {JSON.stringify(pluginOutput, null, 2)}
                  </pre>
                )}
              </>
            ) : (
              <div className="flex h-48 items-center justify-center text-xs text-slate-400">
                Select a plugin operator on the left.
              </div>
            )}
          </section>
        </div>
      )}
    </div>
  );
}
