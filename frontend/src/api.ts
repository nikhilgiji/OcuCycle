export interface MediaEntry {
  root_alias: string;
  relative_path: string;
  name: string;
  size_bytes: number;
  mtime: number;
  extension: string;
}

export interface V3Project {
  id: string;
  slug: string;
  name: string;
  description: string;
  root_dir?: string;
  input_root_path: string;
  output_root_path: string;
  artifacts_root_path: string;
  is_default: boolean;
  visibility?: 'private' | 'team_viewer' | 'team_editor';
  my_role?: 'admin' | 'editor' | 'viewer';
  image_count: number;
  video_count: number;
  jobs_count?: number;
  inference_runs_count?: number;
  total_bytes: number;
  created_at: string | null;
}

export interface V3CatalogAsset {
  id: number;
  project_id: string;
  root_alias: string;
  media_type: 'image' | 'video';
  relative_path: string;
  parent_dir: string;
  name: string;
  extension: string;
  size_bytes: number;
  mtime: number;
  mtime_ns: number;
  width: number | null;
  height: number | null;
  duration_seconds: number | null;
  avg_fps: number | null;
  codec: string | null;
  nb_frames: number | null;
  metadata_cached: boolean;
}

export interface V3CatalogPage {
  project_id: string;
  root_alias: string;
  media_type: string;
  sort_by: string;
  count: number;
  total_matching: number | null;
  has_more: boolean;
  next_cursor: string | null;
  query_ms: number;
  items: V3CatalogAsset[];
}

export interface V3CatalogStats {
  catalog: {
    project_id: string;
    total_assets: number;
    total_images: number;
    total_videos: number;
    total_bytes: number;
    metadata_cached_count: number;
  };
  cache: {
    thumbnail_files: number;
    thumbnail_bytes: number;
    poster_files: number;
    poster_bytes: number;
    proxy_files: number;
    proxy_bytes: number;
    total_cache_bytes: number;
    max_thumb_bytes: number;
    max_proxy_bytes: number;
    max_total_bytes?: number;
    cache_max_gb?: number;
    utilization_pct?: number;
    last_evicted_files?: number;
    last_freed_bytes?: number;
  };
}

export interface VideoMetadata {
  width: number | null;
  height: number | null;
  duration_seconds: number | null;
  avg_fps: number | null;
  codec: string | null;
  pixel_format: string | null;
  nb_frames: number | null;
  size_bytes: number;
}

export interface JobRecord {
  id: string;
  operation: string;
  status: string;
  config: Record<string, unknown>;
  result: {
    total_videos?: number;
    total_frames_extracted?: number;
    total_images_processed?: number;
    elapsed_seconds?: number;
    output_relative_dir?: string;
  } | null;
  error_message: string | null;
  progress_current: number;
  progress_total: number;
  attempt: number;
  created_at: string | null;
  started_at: string | null;
  completed_at: string | null;
}

let _activeProjectId = (() => {
  try {
    return window.localStorage.getItem('visionops-active-project') || 'default';
  } catch {
    return 'default';
  }
})();

export function getApiActiveProject(): string {
  return _activeProjectId;
}

export function setApiActiveProject(projectId: string): void {
  _activeProjectId = (projectId || 'default').trim() || 'default';
  try {
    window.localStorage.setItem('visionops-active-project', _activeProjectId);
  } catch {
    // ignore storage errors
  }
}

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers || {});
  if (!headers.has('X-OcuCycle-Project')) {
    headers.set('X-OcuCycle-Project', _activeProjectId);
  }
  const res = await fetch(url, { credentials: 'same-origin', ...init, headers });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || `Request failed (${res.status})`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  mediaPreviewUrl: (rootAlias: string, relativePath: string, projectId?: string) =>
    `/api/v1/media/preview?project_id=${encodeURIComponent(projectId || _activeProjectId)}&root_alias=${encodeURIComponent(rootAlias)}&relative_path=${encodeURIComponent(relativePath)}`,
  ready: () => req<{ ready: boolean; ffmpeg_available: boolean; roots_mounted: boolean }>('/api/v1/health/ready'),
  devices: () => req<{ gpu_available: boolean; mode: string; note: string }>('/api/v1/devices'),
  sources: (relativeDir = '', rootAlias: 'input' | 'output' = 'input') =>
    req<{ count: number; items: MediaEntry[] }>(
      `/api/v1/sources?root_alias=${rootAlias}&relative_dir=${encodeURIComponent(relativeDir)}`
    ),
  uploadVideo: async (file: File, subDir = 'uploads', overwrite = false) => {
    const res = await fetch(
      `/api/v1/videos/uploads?filename=${encodeURIComponent(file.name)}&sub_dir=${encodeURIComponent(subDir)}&overwrite=${overwrite ? 'true' : 'false'}`,
      {
        method: 'POST',
        credentials: 'same-origin',
        headers: { 'X-OcuCycle-Project': _activeProjectId },
        body: file,
      }
    );
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.detail || `Upload failed (${res.status})`);
    }
    return res.json() as Promise<{ root_alias: string; relative_path: string; size_bytes: number }>;
  },
  uploadImage: async (file: File, subDir = 'uploads_images', overwrite = false) => {
    const res = await fetch(
      `/api/v1/images/uploads?filename=${encodeURIComponent(file.name)}&sub_dir=${encodeURIComponent(subDir)}&overwrite=${overwrite ? 'true' : 'false'}`,
      {
        method: 'POST',
        credentials: 'same-origin',
        headers: { 'X-OcuCycle-Project': _activeProjectId },
        body: file,
      }
    );
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.detail || `Image upload failed (${res.status})`);
    }
    return res.json() as Promise<{ root_alias: string; relative_path: string; size_bytes: number }>;
  },
  images: (rootAlias: 'output' | 'input' = 'output', relativeDir?: string, limit = 2000, offset = 0) =>
    req<{ count: number; total_count?: number; offset?: number; has_more?: boolean; items: MediaEntry[] }>(
      `/api/v1/images?root_alias=${rootAlias}&limit=${limit}&offset=${offset}${relativeDir ? `&relative_dir=${encodeURIComponent(relativeDir)}` : ''}`
    ),
  probe: (relative_path: string) =>
    req<{ metadata: VideoMetadata }>('/api/v1/videos/probe', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ root_alias: 'input', relative_path }),
    }),
  previewNames: (payload: {
    source_stem: string;
    count: number;
    naming: { prefix: string; suffix: string; zero_pad: number; start_index: number; include_source_stem: boolean; image_format: string };
  }) =>
    req<{ samples: string[] }>('/api/v1/preview/names', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  submitJob: (payload: Record<string, unknown>) =>
    req<{ created: boolean; job: JobRecord }>('/api/v1/jobs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Idempotency-Key': crypto.randomUUID() },
      body: JSON.stringify(payload),
    }),
  jobs: () => req<{ items: JobRecord[] }>('/api/v1/jobs'),
  job: (id: string) => req<{ job: JobRecord }>(`/api/v1/jobs/${encodeURIComponent(id)}`),
  cancelJob: (id: string) => req<{ job: JobRecord }>(`/api/v1/jobs/${id}/cancel`, { method: 'POST' }),
  retryJob: (id: string) => req<{ job: JobRecord }>(`/api/v1/jobs/${id}/retry`, { method: 'POST' }),
  jobArtifacts: (id: string) => req<{ job_id: string; images: string[]; manifests: string[] }>(`/api/v1/jobs/${id}/artifacts`),
  models: () =>
    req<{
      models: {
        model_id: string;
        display_name: string;
        supported_modes: string[];
        available: boolean;
        unavailable_reason: string | null;
      }[];
    }>('/api/v1/models'),
  datasetSplit: (payload: Record<string, unknown>) =>
    req<{ counts: { train: number; val: number; test: number }; group_count: number | null }>('/api/v1/datasets/split', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  datasetQC: (payload: Record<string, unknown>) =>
    req<{
      summary: { total_images: number; ok_count: number; flagged_count: number; corrupt_count: number; duplicate_count: number; blurry_count: number };
      findings: { relative_path: string; status: string; reasons: string[]; sharpness: number | null }[];
    }>('/api/v1/datasets/qc', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  previewRename: (payload: Record<string, unknown>) =>
    req<{
      plan_id: string;
      has_collisions: boolean;
      operations: { source_relative: string; target_relative: string; collision: boolean; reason: string | null }[];
    }>('/api/v1/files/rename/preview', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  executeRename: (payload: Record<string, unknown>) =>
    req<{ plan_id: string; renamed: number; skipped: number }>('/api/v1/files/rename/execute', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  runPipeline: (payload: Record<string, unknown>) =>
    req<{
      pipeline_name: string;
      total_elapsed_seconds: number;
      stages: { stage_index: number; operation: string; status: string; elapsed_seconds: number; frames_extracted?: number; images_processed?: number }[];
    }>('/api/v1/pipelines/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  presets: (operation?: string) =>
    req<{
      items: { id: string; name: string; operation: string; config: Record<string, unknown>; is_builtin: boolean }[];
    }>(operation ? `/api/v1/presets?operation=${operation}` : '/api/v1/presets'),
  createPreset: (payload: { name: string; operation: string; config: Record<string, unknown> }) =>
    req<{ preset: { id: string; name: string } }>('/api/v1/presets', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  conversionCapabilities: () =>
    req<{
      capabilities: {
        torch_available: boolean;
        onnx_available: boolean;
        onnxruntime_available: boolean;
        tensorrt_available: boolean;
        cuda_available: boolean;
      };
      supported_matrix?: {
        source_ext: string;
        model_family: string;
        supported_targets: string[];
        supported_precisions: string[];
        notes: string;
      }[];
    }>('/api/v1/conversion/capabilities'),
  convertModel: (payload: Record<string, unknown>) =>
    req<{ source_model: string; target_format: string; output_path: string; size_mb: number; onnxruntime_verified: boolean }>(
      '/api/v1/conversion/convert',
      { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) }
    ),
  exportLabelStudio: (payload: Record<string, unknown>) =>
    req<{ count: number; label_studio_json: unknown[] }>('/api/v1/exports/label-studio', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  runSam2Predict: (payload: Record<string, unknown>) =>
    req<{
      model_id: string;
      images_processed: number;
      output_dir?: string;
      output_file: string;
      overlay_relative_paths?: string[];
      overlay_video_file?: string | null;
      overlay_video_relative_path?: string | null;
      frames_saved?: boolean;
      label_studio_json: unknown[];
    }>(
      '/api/v1/segmentation/predict',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      }
    ),
  extractHardFrame: (payload: Record<string, unknown>) =>
    req<{ output_folder: string; record: { output_filename: string; timestamp_seconds: number; failure_reason: string } }>(
      '/api/v1/videos/extract-hard-frame',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      }
    ),
  datasetDoctor: (payload: Record<string, unknown>) =>
    req<{
      diagnostics_count: number;
      diagnostics: { code: string; severity: string; count: number; remediation: string }[];
      analytics: { total_images: number; resolution_distribution: Record<string, number> };
    }>('/api/v1/datasets/doctor', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  searchSimilar: (payload: Record<string, unknown>) =>
    req<{
      index_stats: { total_indexed: number; computed: number; reused: number };
      matches: { relative_path: string; score: number }[];
    }>('/api/v1/search/similar', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  exportSimilarMatches: (payload: {
    input_root_alias?: string;
    output_relative_dir: string;
    matches: Record<string, unknown>[];
    copy_images?: boolean;
  }) =>
    req<{
      output_dir: string;
      matches_exported: number;
      images_copied: number;
      files: { json: string; csv: string; xml: string };
    }>('/api/v1/search/similar/export', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  sqlExport: (payload: Record<string, unknown>) =>
    req<{ target: string; written: Record<string, number> }>('/api/v1/sql/export-manifest', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  tileImage: (payload: Record<string, unknown>) =>
    req<{ tile_count: number; orig_width: number; orig_height: number }>('/api/v1/images/tile', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  augmentImage: (payload: Record<string, unknown>) =>
    req<{ count: number; seed: number }>('/api/v1/images/augment', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  pickFolder: (title?: string) =>
    req<{ path: string; cancelled: boolean; native_unavailable?: boolean }>('/api/v1/system/pick-folder', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title: title || 'Select Folder' }),
    }),
  revealPath: (payload: { project_id?: string; root_alias: string; relative_path: string }) =>
    req<{
      opened: boolean;
      mode: string;
      absolute_path: string;
      parent_dir: string;
      relative_path: string;
      error?: string;
    }>('/api/v1/system/reveal-path', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  pickFile: (title?: string) =>
    req<{ path: string; cancelled: boolean; native_unavailable?: boolean }>('/api/v1/system/pick-file', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title: title || 'Select Image File' }),
    }),
  browseServerFs: (root = 'output', rel = '', includeFiles = false) =>
    req<{
      root: string;
      current_rel: string;
      current_abs: string;
      parent_rel: string | null;
      native_picker_available: boolean;
      server_mode?: string;
      roots: { id: string; label?: string; path: string; kind?: 'workspace' | 'host' }[];
      dirs: { name: string; rel_path: string; abs_path: string }[];
      files: { name: string; rel_path: string; abs_path: string; size_bytes: number }[];
    }>(
      `/api/v1/system/browse-fs?root=${encodeURIComponent(root)}&rel=${encodeURIComponent(rel)}&include_files=${includeFiles ? 'true' : 'false'}`
    ),
  mkdirServerFs: (root: string, rel: string, name: string) =>
    req<{ created: boolean; rel_path: string; abs_path: string }>('/api/v1/system/mkdir', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ root, rel, name }),
    }),
  // Team Auth, Project RBAC & Personal API Keys (V3.5)
  authStatus: () =>
    req<{
      auth_mode: 'off' | 'local' | 'proxy';
      server_mode: 'local' | 'docker' | 'team' | string;
      initialized: boolean;
      user_count: number;
      requires_login: boolean;
      user: {
        id: string;
        username: string;
        email: string;
        display_name: string;
        global_role: 'admin' | 'member';
        is_active: boolean;
      } | null;
      project_roles: Record<string, 'admin' | 'editor' | 'viewer'>;
    }>('/api/v1/auth/status'),
  authBootstrap: (payload: {
    username: string;
    email: string;
    display_name?: string;
    password: string;
    bootstrap_token?: string;
  }) =>
    req<{ user: Record<string, unknown>; token: string }>('/api/v1/auth/bootstrap', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  authLogin: (payload: { identifier: string; password: string }) =>
    req<{ user: Record<string, unknown>; token: string }>('/api/v1/auth/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  authLogout: () => req<{ ok: boolean }>('/api/v1/auth/logout', { method: 'POST' }),
  authListUsers: () =>
    req<{
      count: number;
      items: {
        id: string;
        username: string;
        email: string;
        display_name: string;
        global_role: 'admin' | 'member';
        is_active: boolean;
        created_at: string | null;
      }[];
    }>('/api/v1/auth/users'),
  authCreateUser: (payload: {
    username: string;
    email: string;
    display_name?: string;
    password: string;
    global_role: 'admin' | 'member';
  }) =>
    req<{ user: Record<string, unknown> }>('/api/v1/auth/users', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  authUpdateUser: (userId: string, payload: { global_role?: 'admin' | 'member'; is_active?: boolean }) =>
    req<{ user: Record<string, unknown> }>(`/api/v1/auth/users/${encodeURIComponent(userId)}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  authListApiKeys: () =>
    req<{
      count: number;
      items: {
        id: string;
        name: string;
        key_prefix: string;
        scopes: string;
        created_at: string | null;
        last_used_at: string | null;
        active: boolean;
      }[];
    }>('/api/v1/auth/api-keys'),
  authCreateApiKey: (name: string, scopes: 'all' | 'read' = 'all') =>
    req<{ api_key: { id: string; name: string; key_prefix: string; secret: string; scopes: string } }>('/api/v1/auth/api-keys', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, scopes }),
    }),
  authRevokeApiKey: (keyId: string) =>
    req<{ revoked: boolean }>(`/api/v1/auth/api-keys/${encodeURIComponent(keyId)}`, { method: 'DELETE' }),
  listProjectMembers: (projectId: string) =>
    req<{
      project_id: string;
      count: number;
      items: {
        project_id: string;
        user_id: string;
        username: string;
        email: string;
        display_name: string;
        global_role: string;
        role: 'admin' | 'editor' | 'viewer';
        added_by: string;
      }[];
    }>(`/api/v1/v3/projects/${encodeURIComponent(projectId)}/members`),
  assignProjectMember: (projectId: string, userId: string, role: 'admin' | 'editor' | 'viewer') =>
    req<{ member: Record<string, unknown> }>(`/api/v1/v3/projects/${encodeURIComponent(projectId)}/members`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ user_id: userId, role }),
    }),
  removeProjectMember: (projectId: string, userId: string) =>
    req<{ removed: boolean }>(`/api/v1/v3/projects/${encodeURIComponent(projectId)}/members/${encodeURIComponent(userId)}`, {
      method: 'DELETE',
    }),
  depthModels: () =>
    req<{ models: { model_id: string; display_name: string; depth_type: string; available: boolean; unavailable_reason: string | null }[] }>('/api/v1/depth/models'),
  runDepthPredict: (payload: Record<string, unknown>) =>
    req<{
      images_processed: number;
      output_dir: string;
      preview_relative_paths: string[];
      overlay_video_file?: string | null;
      overlay_video_relative_path?: string | null;
      frames_saved?: boolean;
      manifest_file: string;
    }>('/api/v1/depth/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  detectionModels: () =>
    req<{ models: { model_id: string; display_name: string; supported_modes: string[]; available: boolean; unavailable_reason: string | null }[] }>('/api/v1/detection/models'),
  runDetectionPredict: (payload: Record<string, unknown>) =>
    req<{
      model_id: string;
      images_processed: number;
      total_boxes: number;
      output_dir: string;
      output_file: string;
      preview_relative_paths: string[];
      overlay_video_file?: string | null;
      overlay_video_relative_path?: string | null;
      frames_saved?: boolean;
    }>('/api/v1/detection/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  exportBoxes: (payload: Record<string, unknown>) =>
    req<{ format: string; data: unknown }>('/api/v1/exports/boxes', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  evaluateTide: (payload: Record<string, unknown>) =>
    req<{ precision: number; recall: number; counts: Record<string, number> }>('/api/v1/evaluation/tide', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  evaluateSegmentation: (payload: Record<string, unknown>) =>
    req<{
      task: string;
      samples_evaluated: number;
      total_pixels: number;
      summary: { mIoU: number; mean_dice: number; pixel_accuracy: number; frequency_weighted_iou: number };
      per_class: { class_id: number; class_name: string; iou: number; dice: number; precision: number; recall: number; support_pixels: number }[];
      recommendations: string[];
    }>('/api/v1/evaluation/segmentation', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  evaluateDepth: (payload: Record<string, unknown>) =>
    req<{
      task: string;
      samples_evaluated: number;
      align_scale: boolean;
      summary: { abs_rel: number; sq_rel: number; rmse: number; rmse_log: number; silog: number; delta1: number; delta2: number; delta3: number };
      per_sample: { sample_id: string; valid_pixels: number; median_scale_applied: number; abs_rel: number; rmse: number; delta1: number }[];
      recommendations: string[];
    }>('/api/v1/evaluation/depth', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  evaluateClassification: (payload: Record<string, unknown>) =>
    req<{
      task: string;
      samples_evaluated: number;
      summary: { top1_accuracy: number; top5_accuracy: number; macro_precision: number; macro_recall: number; macro_f1: number; weighted_f1: number };
      per_class: { label: string; tp: number; fp: number; fn: number; precision: number; recall: number; f1: number; support: number }[];
      confusion_matrix: { labels: string[]; matrix: number[][] };
      misclassified_samples: { sample_id: string; gt_label: string; pred_label: string; confidence: number | null }[];
      recommendations: string[];
    }>('/api/v1/evaluation/classification', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  autoOptimizeTide: (payload: Record<string, unknown>) =>
    req<{
      baseline_metrics: { precision: number; recall: number; f1: number; counts: Record<string, number> };
      best_metrics: { precision: number; recall: number; f1: number; counts: Record<string, number> };
      f1_gain: number;
      best_config: { box_threshold: number; max_boxes: number; text_prompt: string; prompt_suggestions: string[] };
      iterations_run: number;
      history: {
        iteration: number;
        box_threshold: number;
        max_boxes: number;
        precision: number;
        recall: number;
        f1: number;
        dominant_error: string;
        action: string;
        kept: boolean;
      }[];
      saved_preset: { id: string; name: string } | null;
    }>('/api/v1/evaluation/auto-optimize', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  mcpManifest: () =>
    req<{
      protocol: string;
      server_name: string;
      transport: string;
      tools: { name: string; description: string; requires_approval: boolean }[];
      resources: { uri: string; description: string }[];
    }>('/api/v1/mcp/manifest'),
  agentPlan: (payload: Record<string, unknown>) =>
    req<{
      id: string;
      plan_hash: string;
      provider: string;
      model: string;
      status: string;
      requires_approval: boolean;
      steps: { tool: string; requires_approval: boolean; arguments: Record<string, unknown> }[];
    }>('/api/v1/agent/plan', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  agentExecute: (plan_id: string, approve: boolean) =>
    req<{ executed: boolean; dispatched: { tool: string; status: string; job_id?: string; count?: number; reason?: string; note?: string }[] }>(
      '/api/v1/agent/execute',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ plan_id, approve }),
      }
    ),
  agentTestConnection: (payload: Record<string, unknown>) =>
    req<{ connected: boolean; provider: string; model: string; message: string; available_models?: string[] }>(
      '/api/v1/agent/test-connection',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      }
    ),
  runEvalArena: () =>
    req<{ total_tasks: number; passed: number; pass_rate: number; unauthorized_operations_executed: number }>(
      '/api/v1/advisors/eval-arena',
      { method: 'POST' }
    ),
  recommendModel: (objective: string, vram_gb: number) =>
    req<{ recommended: { model_id: string; est_vram_gb: number; modes: string[] }; note: string }>(
      '/api/v1/advisors/model-recommend',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ objective, vram_gb }),
      }
    ),
  prioritizeActiveLearning: (predictions: { image: string; score: number }[], top_k = 5) =>
    req<{ queue_size: number; review_queue: { image: string; score: number; uncertainty: number }[] }>(
      '/api/v1/active-learning/prioritize',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ predictions, top_k }),
      }
    ),
  inferenceModels: () =>
    req<{
      models: { name: string; size_bytes: number; size_mb: number; format: string }[];
      configs?: { name: string; size_bytes: number; format: string }[];
      supported_extensions?: string[];
      supported_config_extensions?: string[];
    }>('/api/v1/inference/models'),
  uploadInferenceModel: async (file: File) => {
    const res = await fetch(`/api/v1/inference/models/upload?filename=${encodeURIComponent(file.name)}`, {
      method: 'POST',
      body: file,
    });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.detail || `Model upload failed (${res.status})`);
    }
    return res.json() as Promise<{ name: string; size_bytes: number; size_mb: number; format: string }>;
  },
  uploadInferenceConfig: async (file: File) => {
    const res = await fetch(`/api/v1/inference/configs/upload?filename=${encodeURIComponent(file.name)}`, {
      method: 'POST',
      body: file,
    });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.detail || `Config upload failed (${res.status})`);
    }
    return res.json() as Promise<{ name: string; size_bytes: number; format: string }>;
  },
  inferenceRuns: () =>
    req<{
      runs: {
        run_id: string;
        run_name?: string;
        model_name: string;
        model_task?: string;
        runtime_backend?: string;
        runtime_note?: string | null;
        video_relative_path: string;
        annotated_video_relative_path?: string | null;
        class_counts?: Record<string, number>;
        created_at_utc: string;
        params: Record<string, unknown>;
        metrics: {
          frames_evaluated: number;
          total_detections: number;
          mean_latency_ms: number;
          p95_latency_ms: number;
          mean_fps: number;
          mean_confidence: number;
        };
        series: {
          frame_index: number;
          filename: string;
          latency_ms: number;
          fps: number;
          detections: number;
          avg_confidence: number;
        }[];
      }[];
    }>('/api/v1/inference/runs'),
  runInference: (payload: {
    video_relative_path?: string;
    video_folder_relative_path?: string;
    model_name: string;
    config_name?: string | null;
    output_relative_dir?: string;
    run_name?: string;
    model_task?: string;
    prompt?: string;
    every_nth?: number;
    conf_threshold?: number;
    max_frames?: number;
    input_width?: number | null;
    input_height?: number | null;
    auto_resize?: boolean;
    resize_mode?: 'letterbox' | 'stretch';
    save_frames?: boolean;
  }) =>
    req<{
      run: {
        run_id: string;
        run_name?: string;
        model_name: string;
        model_task?: string;
        runtime_backend?: string;
        runtime_note?: string | null;
        video_relative_path: string;
        annotated_video_relative_path?: string | null;
        class_counts?: Record<string, number>;
        created_at_utc: string;
        params: Record<string, unknown>;
        metrics: {
          frames_evaluated: number;
          total_detections: number;
          mean_latency_ms: number;
          p95_latency_ms: number;
          mean_fps: number;
          mean_confidence: number;
        };
        series: {
          frame_index: number;
          filename: string;
          latency_ms: number;
          fps: number;
          detections: number;
          avg_confidence: number;
        }[];
      };
    }>('/api/v1/inference/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  integrationsS3List: (payload: Record<string, unknown>) =>
    req<{ bucket: string; count: number; objects: { key: string; size_bytes: number; last_modified?: string }[] }>(
      '/api/v1/integrations/s3/list',
      { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) }
    ),
  integrationsS3Download: (payload: Record<string, unknown>) =>
    req<{ downloaded: boolean; key: string; target_root: string; target_relative_path: string }>(
      '/api/v1/integrations/s3/download',
      { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) }
    ),
  integrationsS3Upload: (payload: Record<string, unknown>) =>
    req<{ uploaded: boolean; bucket: string; key: string }>(
      '/api/v1/integrations/s3/upload',
      { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) }
    ),
  integrationsLabelStudioPush: (payload: Record<string, unknown>) =>
    req<{ pushed_tasks: number; project_id: number; endpoint: string }>(
      '/api/v1/integrations/label-studio/push',
      { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) }
    ),
  integrationsMlflowPush: (payload: Record<string, unknown>) =>
    req<{ mlflow_run_id: string; experiment_id: string; experiment_name: string; params_logged: number; metrics_logged: number }>(
      '/api/v1/integrations/mlflow/push',
      { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) }
    ),

  // V3.0 Multi-Project & Million-Scale Catalog APIs
  v3Projects: () => req<{ count: number; items: V3Project[] }>('/api/v1/v3/projects'),
  v3CreateProject: (payload: {
    name: string;
    slug?: string;
    description?: string;
    root_dir?: string;
    visibility?: 'private' | 'team_viewer' | 'team_editor';
  }) =>
    req<{ project: V3Project; shared_with_count?: number }>('/api/v1/v3/projects', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3RelocateProjectRoot: (
    projectId: string,
    payload: { root_dir: string; mode: 'point_only' | 'move' | 'copy_and_switch' }
  ) =>
    req<{
      project: V3Project;
      mode: 'point_only' | 'move' | 'copy_and_switch';
      old_root_dir: string;
      new_root_dir: string;
      files_migrated: number;
      bytes_migrated: number;
    }>(`/api/v1/v3/projects/${encodeURIComponent(projectId)}/root`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3DeleteProject: (projectId: string) =>
    req<{ deleted: boolean; project_id: string }>(`/api/v1/v3/projects/${encodeURIComponent(projectId)}`, {
      method: 'DELETE',
    }),
  v3CatalogScan: (payload: {
    project_id?: string;
    root_alias?: string;
    media_type?: 'image' | 'video' | 'all';
    relative_dir?: string;
    background?: boolean;
  }) =>
    req<{
      mode: 'sync' | 'background';
      scan?: {
        scan_id: string;
        files_scanned: number;
        files_added: number;
        files_updated: number;
        files_removed: number;
        elapsed_seconds: number;
        rate_files_per_sec: number;
      };
      job?: JobRecord;
    }>('/api/v1/v3/catalog/scan', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3CatalogAssets: (params: {
    project_id?: string;
    root_alias?: string;
    media_type?: 'image' | 'video' | 'all';
    parent_dir?: string;
    q?: string;
    sort_by?: 'id_asc' | 'mtime_desc' | 'size_desc' | 'name_asc';
    cursor?: string | null;
    limit?: number;
    auto_scan_if_empty?: boolean;
  }) => {
    const qs = new URLSearchParams();
    if (params.project_id) qs.set('project_id', params.project_id);
    if (params.root_alias) qs.set('root_alias', params.root_alias);
    if (params.media_type) qs.set('media_type', params.media_type);
    if (params.parent_dir) qs.set('parent_dir', params.parent_dir);
    if (params.q) qs.set('q', params.q);
    if (params.sort_by) qs.set('sort_by', params.sort_by);
    if (params.cursor) qs.set('cursor', params.cursor);
    if (params.limit) qs.set('limit', String(params.limit));
    if (params.auto_scan_if_empty) qs.set('auto_scan_if_empty', 'true');
    return req<V3CatalogPage>(`/api/v1/v3/catalog/assets?${qs.toString()}`);
  },
  v3CatalogFolders: (projectId = 'default', rootAlias = 'output', mediaType: 'image' | 'video' | 'all' = 'image') =>
    req<{ count: number; items: { folder: string; relative_dir: string; count: number; total_bytes: number }[] }>(
      `/api/v1/v3/catalog/folders?project_id=${encodeURIComponent(projectId)}&root_alias=${encodeURIComponent(rootAlias)}&media_type=${mediaType}`
    ),
  v3CatalogStats: (projectId = 'default') =>
    req<V3CatalogStats>(`/api/v1/v3/catalog/stats?project_id=${encodeURIComponent(projectId)}`),
  v3CatalogCacheEvict: (payload?: { max_gb?: number; target_ratio?: number; clear_all?: boolean }) =>
    req<{
      eviction: { evicted_files: number; freed_bytes: number; remaining_bytes: number; max_total_bytes: number };
      cache: V3CatalogStats['cache'];
    }>('/api/v1/v3/catalog/cache/evict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload || {}),
    }),
  systemMigrations: () =>
    req<{
      dialect: string;
      current_revision: string | null;
      head_revision: string | null;
      up_to_date: boolean;
      revisions: string[];
      pending_revisions: string[];
    }>('/api/v1/system/migrations'),

  // Stage 2: Embedded DuckDB Live Facets, NL-to-SQL, Overlays, Versioned Eval Runs & Brain Quality Scoring
  v3AnalyticsFacets: (payload: Record<string, unknown>) =>
    req<{
      engine: string;
      readonly_sandbox: boolean;
      query_ms: number;
      input_mode: string | null;
      compiled_sql: string | null;
      total_samples: number;
      total_matching: number;
      count: number;
      has_more: boolean;
      items: (V3CatalogAsset & {
        blur_score?: number | null;
        brightness?: number | null;
        uniqueness?: number;
        representativeness?: number;
        hardness?: number;
        mistakenness?: number;
        box_count?: number;
        label_state?: string;
        split?: string;
        classes?: string[];
        tp_count?: number;
        fp_count?: number;
        fn_count?: number;
        error_types?: string[];
      })[];
      facets: {
        splits: { label: string; count: number }[];
        label_states: { label: string; count: number }[];
        blur_buckets: { label: string; count: number }[];
        brightness_buckets: { label: string; count: number }[];
        resolution_buckets: { label: string; count: number }[];
        box_buckets: { label: string; count: number }[];
        classes: { label: string; count: number }[];
        error_types: { label: string; count: number }[];
      };
    }>('/api/v1/v3/analytics/facets', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3AnalyticsBatchOverlays: (payload: {
    project_id?: string;
    relative_paths: string[];
    run_a_id?: string | null;
    run_b_id?: string | null;
    include_gt?: boolean;
    min_confidence?: number;
  }) =>
    req<{ query_ms: number; overlays: Record<string, any> }>('/api/v1/v3/analytics/overlays/batch', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3AnalyticsEvalRuns: (projectId = 'default') =>
    req<{ count: number; items: any[] }>(
      `/api/v1/v3/analytics/eval-runs?project_id=${encodeURIComponent(projectId)}`
    ),
  v3AnalyticsRegisterEvalRun: (payload: Record<string, unknown>) =>
    req<{ run: any }>('/api/v1/v3/analytics/eval-runs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3AnalyticsDiffEvalRuns: (payload: { project_id?: string; run_a_id: string; run_b_id: string }) =>
    req<any>('/api/v1/v3/analytics/eval-runs/diff', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3AnalyticsSeedDemoRuns: (payload: { project_id?: string; root_alias?: string; max_images?: number }) =>
    req<{ run_a: any; run_b: any; diff: any }>('/api/v1/v3/analytics/eval-runs/seed-demo', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3AnalyticsScoreQuality: (payload: {
    project_id?: string;
    root_alias?: string;
    max_samples?: number;
    run_id?: string | null;
    background?: boolean;
  }) =>
    req<{ mode: 'sync' | 'background'; quality?: any; job?: JobRecord }>('/api/v1/v3/analytics/quality/score', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3CatalogBatchTransform: (payload: Record<string, unknown>) =>
    req<{ created: boolean; matched_total: number; job: JobRecord }>('/api/v1/v3/catalog/jobs/batch-transform', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Idempotency-Key': crypto.randomUUID() },
      body: JSON.stringify(payload),
    }),
  v3CatalogBatchExtract: (payload: Record<string, unknown>) =>
    req<{ created: boolean; matched_total: number; job: JobRecord }>('/api/v1/v3/catalog/jobs/batch-extract', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Idempotency-Key': crypto.randomUUID() },
      body: JSON.stringify(payload),
    }),
  v3ProbeVideoCached: (payload: { project_id?: string; root_alias?: string; relative_path: string; force_refresh?: boolean }) =>
    req<{ cache_hit: boolean; metadata: VideoMetadata }>('/api/v1/v3/videos/probe-cached', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3ThumbnailUrl: (rootAlias: string, relativePath: string, projectId = 'default', w = 320) =>
    `/api/v1/media/thumbnail?project_id=${encodeURIComponent(projectId)}&root_alias=${encodeURIComponent(rootAlias)}&relative_path=${encodeURIComponent(relativePath)}&w=${w}`,
  v3PosterUrl: (rootAlias: string, relativePath: string, projectId = 'default', w = 360) =>
    `/api/v1/media/poster?project_id=${encodeURIComponent(projectId)}&root_alias=${encodeURIComponent(rootAlias)}&relative_path=${encodeURIComponent(relativePath)}&w=${w}`,
  v3ProxyUrl: (rootAlias: string, relativePath: string, projectId = 'default', maxHeight = 720) =>
    `/api/v1/media/proxy?project_id=${encodeURIComponent(projectId)}&root_alias=${encodeURIComponent(rootAlias)}&relative_path=${encodeURIComponent(relativePath)}&max_height=${maxHeight}`,

  // V3.0 Phase 3B: Dataset Versioning & Pipeline Versioning
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  v3Datasets: (projectId = 'default') =>
    req<{ count: number; items: Record<string, any>[] }>(`/api/v1/v3/datasets?project_id=${encodeURIComponent(projectId)}`),
  v3CreateDataset: (payload: { project_id: string; name: string; description?: string }) =>
    req<{ dataset: Record<string, any> }>('/api/v1/v3/datasets', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3DatasetDetail: (datasetId: string) =>
    req<{
      dataset: Record<string, any>;
      split_versions: Record<string, any>[];
      snapshots: Record<string, any>[];
    }>(`/api/v1/v3/datasets/${encodeURIComponent(datasetId)}`),
  v3CreateSplitVersion: (datasetId: string, payload: Record<string, unknown>) =>
    req<{ split_version: Record<string, any> }>(`/api/v1/v3/datasets/${encodeURIComponent(datasetId)}/splits`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3PartitionDataset: (datasetId: string, payload: Record<string, unknown>) =>
    req<{ splits: Record<string, any>; snapshot: Record<string, any> | null }>(
      `/api/v1/v3/datasets/${encodeURIComponent(datasetId)}/partition`,
      { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) }
    ),
  v3DiffSplits: (fromId: string, toId: string) =>
    req<{
      summary: { added_count: number; removed_count: number; modified_count: number; unchanged_count: number };
      samples: { added: string[]; removed: string[]; modified: string[] };
    }>(`/api/v1/v3/splits/diff?from_version_id=${encodeURIComponent(fromId)}&to_version_id=${encodeURIComponent(toId)}`),
  v3CreateSnapshot: (datasetId: string, payload: { tag: string; notes?: string }) =>
    req<{ snapshot: Record<string, any> }>(`/api/v1/v3/datasets/${encodeURIComponent(datasetId)}/snapshots`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3ExportSnapshot: (snapshotId: string, output_relative_dir: string) =>
    req<{ manifest_file: string; total_items: number; output_dir: string }>(
      `/api/v1/v3/snapshots/${encodeURIComponent(snapshotId)}/export`,
      { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ output_relative_dir }) }
    ),

  v3Pipelines: (projectId = 'default') =>
    req<{ count: number; items: Record<string, any>[] }>(`/api/v1/v3/pipelines?project_id=${encodeURIComponent(projectId)}`),
  v3CreatePipelineVersion: (payload: Record<string, unknown>) =>
    req<{ pipeline: Record<string, any>; version: Record<string, any> }>('/api/v1/v3/pipelines', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3PipelineVersions: (pipelineId: string) =>
    req<{ count: number; items: Record<string, any>[] }>(`/api/v1/v3/pipelines/${encodeURIComponent(pipelineId)}/versions`),
  v3DiffPipelineVersions: (fromId: string, toId: string) =>
    req<{
      spec_changed: boolean;
      stage_changes: { stage_index: number; before: unknown; after: unknown }[];
      config_changes: Record<string, { before: unknown; after: unknown }>;
    }>(`/api/v1/v3/pipelines/versions/diff?from_version_id=${encodeURIComponent(fromId)}&to_version_id=${encodeURIComponent(toId)}`),
  v3RollbackPipeline: (pipelineId: string, target_version_number: number) =>
    req<{ rolled_back: boolean; active_version: Record<string, any> }>(
      `/api/v1/v3/pipelines/${encodeURIComponent(pipelineId)}/rollback`,
      { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ target_version_number }) }
    ),
  v3PipelineRuns: (pipelineId: string) =>
    req<{ count: number; items: Record<string, any>[] }>(`/api/v1/v3/pipelines/${encodeURIComponent(pipelineId)}/runs`),
  v3ExecutePipeline: (pipelineId: string, payload: Record<string, unknown>) =>
    req<{ run: Record<string, any>; version: Record<string, any> }>(
      `/api/v1/v3/pipelines/${encodeURIComponent(pipelineId)}/execute`,
      { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) }
    ),

  // V3.0 Phase 3C: Embedding Similarity, Leakage & One-Shot VLM Pipeline
  v3SimilarityBackends: () =>
    req<{ embedders: { embedder_id: string; display_name: string; dim: number; available: boolean; unavailable_reason: string | null }[] }>(
      '/api/v1/v3/similarity/backends'
    ),
  v3SimilarityIndex: (payload: Record<string, unknown>) =>
    req<{ mode: string; index?: Record<string, unknown>; job?: JobRecord }>('/api/v1/v3/similarity/index', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3SimilaritySearch: (payload: Record<string, unknown>) =>
    req<{
      vectors_searched: number;
      search_ms: number;
      results: { id: number; root_alias: string; relative_path: string; cosine_similarity: number }[];
    }>('/api/v1/v3/similarity/search', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3SimilarityDuplicates: (payload: Record<string, unknown>) =>
    req<{
      vectors_analyzed: number;
      exact_duplicate_groups_count: number;
      near_duplicate_groups_count: number;
      exact_duplicate_clusters: { sha256: string; count: number; members: { root_alias: string; relative_path: string }[] }[];
      near_duplicate_clusters: { cluster_id: string; size: number; mean_similarity: number; is_exact_only: boolean; members: { root_alias: string; relative_path: string }[] }[];
    }>('/api/v1/v3/similarity/duplicates', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3SimilarityLeakage: (payload: { snapshot_id: string; embedder_id?: string; near_threshold?: number }) =>
    req<{
      has_leakage: boolean;
      total_leak_pairs: number;
      matrix: Record<string, { split_a: string; split_b: string; exact_leak_count: number; near_leak_count: number; total_leak_pairs: number; severity: string }>;
      top_leaking_pairs: { pair: string; type: string; cosine_similarity: number; split_a: string; path_a: string; split_b: string; path_b: string }[];
    }>('/api/v1/v3/similarity/leakage', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3SimilarityScatter: (
    projectId = 'default',
    embedderId = 'visionops-spatial-v1',
    limit = 20000,
    method: 'pca' | 'umap' | 'tsne' = 'pca',
    colorBy: 'folder' | 'split' | 'class' | 'uniqueness' | 'hardness' = 'folder',
    forceRecompute = false
  ) =>
    req<{
      count: number;
      total_indexed?: number;
      method: string;
      color_by: string;
      backend_used: string;
      cached: boolean;
      unique_groups: number;
      elapsed_ms: number;
      points: {
        id: number;
        root_alias: string;
        relative_path: string;
        folder: string;
        group?: string;
        score?: number | null;
        x: number;
        y: number;
      }[];
    }>(
      `/api/v1/v3/similarity/scatter?project_id=${encodeURIComponent(projectId)}&embedder_id=${encodeURIComponent(embedderId)}&limit=${limit}&method=${method}&color_by=${colorBy}&force_recompute=${forceRecompute}`
    ),
  v3SimilarityIndexStatus: (projectId = 'default', embedderId = 'visionops-spatial-v1') =>
    req<{
      project_id: string;
      embedder_id: string;
      backend: string;
      vector_count: number;
      dim: number;
      disk_bytes: number;
      warm_hit: boolean;
      faiss_available: boolean;
    }>(
      `/api/v1/v3/similarity/index-status?project_id=${encodeURIComponent(projectId)}&embedder_id=${encodeURIComponent(embedderId)}`
    ),
  v3SimilarityTextSearch: (payload: {
    project_id: string;
    query_text: string;
    embedder_id?: string;
    top_k?: number;
    min_score?: number;
  }) =>
    req<{
      query_text: string;
      backend_used: string;
      hint?: string;
      index_backend: string;
      warm_hit: boolean;
      vectors_searched: number;
      search_ms: number;
      results: {
        id: number;
        root_alias: string;
        relative_path: string;
        cosine_similarity: number;
        score: number;
        match_reason?: string;
      }[];
    }>('/api/v1/v3/similarity/text-search', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3SimilarityPatchSearch: (payload: {
    project_id: string;
    root_alias?: string;
    relative_path: string;
    box_xyxy: [number, number, number, number];
    embedder_id?: string;
    top_k?: number;
    search_scope?: 'patches_and_images' | 'patches_only' | 'images_only';
  }) =>
    req<{
      patches_searched: number;
      images_searched: number;
      search_ms: number;
      results: {
        match_type: 'object_patch' | 'image';
        source_kind?: string;
        root_alias: string;
        relative_path: string;
        label: string;
        box_xyxy: [number, number, number, number] | null;
        cosine_similarity: number;
      }[];
    }>('/api/v1/v3/similarity/patch-search', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3SimilarityLassoAction: (payload: {
    project_id: string;
    relative_paths: string[];
    action: 'tag_outliers' | 'cut_vcs_branch' | 'export_json';
    tag_name?: string;
    branch_name?: string;
    output_relative_dir?: string;
  }) =>
    req<Record<string, any>>('/api/v1/v3/similarity/lasso-action', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3OneShotCapabilities: () =>
    req<{
      proposers: { id: string; display_name: string; available: boolean; unavailable_reason: string | null }[];
      judges: { id: string; display_name: string; available: boolean }[];
      student_export_formats: string[];
    }>('/api/v1/v3/autolabel/oneshot/capabilities'),
  v3OneShotRun: (payload: Record<string, unknown>) =>
    req<{
      images_processed: number;
      total_proposed: number;
      total_accepted: number;
      total_rejected: number;
      precision_filter_ratio: number;
      elapsed_seconds: number;
      rfdetr_export: { output_dir: string; manifest_file: string; total_verified_boxes: number; splits: Record<string, { images: number; annotations: number }> } | null;
      items: {
        relative_path: string;
        target_root_alias?: string;
        width: number;
        height: number;
        proposed_count: number;
        accepted_count: number;
        rejected_count: number;
        audit_overlay_relative_path: string;
        candidates: { candidate_id: number; label: string; box_xyxy: [number, number, number, number]; proposer_score: number; exemplar_similarity: number; verdict: string; judge_reason: string }[];
      }[];
    }>('/api/v1/v3/autolabel/oneshot/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3OneShotExportReviewed: (payload: Record<string, unknown>) =>
    req<{
      project_id: string;
      reviewed_images: number;
      total_approved_boxes: number;
      rfdetr_export: { output_dir: string; manifest_file: string; total_verified_boxes: number; splits: Record<string, { images: number; annotations: number }> };
    }>('/api/v1/v3/autolabel/oneshot/export-reviewed', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  // V3.0 Virtual S3 / MinIO Cloud Catalog Mounts
  v3CloudMounts: (projectId = 'default') =>
    req<{
      count: number;
      items: {
        id: string;
        project_id: string;
        alias: string;
        root_alias: string;
        provider: string;
        bucket: string;
        prefix: string;
        endpoint_url: string;
        region_name: string;
        local_mirror_dir: string | null;
        last_scanned_at: string | null;
        created_at: string | null;
      }[];
    }>(`/api/v1/v3/cloud/mounts?project_id=${encodeURIComponent(projectId)}`),
  v3CreateCloudMount: (payload: Record<string, unknown>) =>
    req<{ mount: Record<string, any> }>('/api/v1/v3/cloud/mounts', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3DeleteCloudMount: (mountId: string) =>
    req<{ deleted: boolean; mount_id: string }>(`/api/v1/v3/cloud/mounts/${encodeURIComponent(mountId)}`, {
      method: 'DELETE',
    }),
  v3ScanCloudMount: (mountId: string, payload: Record<string, unknown> = {}) =>
    req<{ scan: Record<string, any> }>(`/api/v1/v3/cloud/mounts/${encodeURIComponent(mountId)}/scan`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  // Direct MCP Tool Invocation (V3 MCP Server Bridge)
  mcpCall: (payload: { tool: string; arguments?: Record<string, unknown>; approve?: boolean }) =>
    req<{ tool: string; status: string; result: Record<string, any> }>('/api/v1/mcp/call', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  // V3.5 Frontier Lab & VisionVCS Shard Engine
  v3BlobsIngest: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/frontier/blobs/ingest', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3BlobsFsck: (projectId = 'default') =>
    req<Record<string, any>>(`/api/v1/v3/frontier/blobs/fsck?project_id=${encodeURIComponent(projectId)}`),
  v3BlobsGc: (project_id: string, dry_run = true) =>
    req<Record<string, any>>('/api/v1/v3/frontier/blobs/gc', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ project_id, dry_run }),
    }),
  v3ExportShards: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/frontier/shards/export', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3MotionKeyframes: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/frontier/curation/motion-keyframes', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3SemDeDupCoreset: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/frontier/curation/semdedup-coreset', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3EvalLabelNoise: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/frontier/eval/label-noise', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3EvalSliceRegression: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/frontier/eval/slice-regression', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3EvalTemporalFlicker: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/frontier/eval/temporal-flicker', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3EvalQuantizationParity: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/frontier/eval/quantization-parity', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3PiiRedact: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/frontier/curation/pii-redact', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3MixturesList: (projectId = 'default') =>
    req<{ project_id: string; count: number; items: Record<string, any>[] }>(
      `/api/v1/v3/frontier/mixtures?project_id=${encodeURIComponent(projectId)}`
    ),
  v3MixturesCompose: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/frontier/mixtures/compose', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3SliceHistograms: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/frontier/curation/slice-histograms', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3ArenaList: (projectId = 'default') =>
    req<Record<string, any>>(`/api/v1/v3/frontier/arena/preferences?project_id=${encodeURIComponent(projectId)}`),
  v3ArenaVote: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/frontier/arena/preferences', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3ArenaDelete: (prefId: string, projectId = 'default') =>
    req<{ deleted: boolean; id: string }>(
      `/api/v1/v3/frontier/arena/preferences/${encodeURIComponent(prefId)}?project_id=${encodeURIComponent(projectId)}`,
      { method: 'DELETE' }
    ),
  v3ArenaExportDpo: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/frontier/arena/export-dpo', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  // V3.5 Wave 2: Git-Style VisionVCS & Multi-Camera Synchronized Episodes
  v3VcsStatus: (projectId = 'default') =>
    req<Record<string, any>>(`/api/v1/v3/vcs/status?project_id=${encodeURIComponent(projectId)}`),
  v3VcsStageDir: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/vcs/stage-dir', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3VcsStageSamples: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/vcs/stage-samples', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3VcsCommit: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/vcs/commit', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3VcsLog: (projectId = 'default', ref = 'HEAD', limit = 30) =>
    req<{ ref: string; count: number; items: Record<string, any>[] }>(
      `/api/v1/v3/vcs/log?project_id=${encodeURIComponent(projectId)}&ref=${encodeURIComponent(ref)}&limit=${limit}`
    ),
  v3VcsCreateBranch: (payload: { project_id: string; name: string; from_ref?: string }) =>
    req<Record<string, any>>('/api/v1/v3/vcs/branches', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3VcsSwitchBranch: (payload: { project_id: string; name: string }) =>
    req<Record<string, any>>('/api/v1/v3/vcs/branches/switch', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3VcsTags: (projectId = 'default') =>
    req<{ count: number; items: Record<string, any>[] }>(`/api/v1/v3/vcs/tags?project_id=${encodeURIComponent(projectId)}`),
  v3VcsCreateTag: (payload: { project_id: string; name: string; ref?: string; message?: string }) =>
    req<Record<string, any>>('/api/v1/v3/vcs/tags', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3VcsDiff: (payload: { project_id: string; from_ref: string; to_ref: string; iou_threshold?: number }) =>
    req<Record<string, any>>('/api/v1/v3/vcs/diff', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3VcsCheckout: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/vcs/checkout', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3VcsRevert: (payload: { project_id: string; target_ref: string; author?: string }) =>
    req<Record<string, any>>('/api/v1/v3/vcs/revert', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3VcsMerge: (payload: { project_id: string; source_ref: string; author?: string; message?: string }) =>
    req<Record<string, any>>('/api/v1/v3/vcs/merge', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3VcsResolveConflict: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/vcs/conflicts/resolve', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3EpisodesList: (projectId = 'default') =>
    req<{ count: number; items: Record<string, any>[] }>(`/api/v1/v3/episodes?project_id=${encodeURIComponent(projectId)}`),
  v3EpisodesCreate: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/episodes', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3EpisodesSplit: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/episodes/split', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3EpisodeStageVcs: (episodeId: string, payload: Record<string, unknown>) =>
    req<Record<string, any>>(`/api/v1/v3/episodes/${encodeURIComponent(episodeId)}/stage-vcs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  // V3.5 Wave 3: High-Speed Pre-Training Scale & Optional Accelerators
  v3ScaleAccelerators: () => req<Record<string, any>>('/api/v1/v3/scale/accelerators'),
  v3ScaleMetadataFilter: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/scale/metadata-filter', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3ScaleAsyncIngest: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/scale/async-ingest', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3ScaleAnnDedup: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/scale/ann-dedup', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3ScaleVlFunnel: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/scale/vl-funnel', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3ScaleRecaptionOcr: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/scale/recaption-ocr', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3ScaleStreamProbe: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/scale/stream-probe', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3ScaleDistributedHash: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/scale/distributed-hash', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3ScaleBenchmark: (profile: 'quick' | 'standard' = 'quick') =>
    req<Record<string, any>>('/api/v1/v3/scale/benchmark', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ profile }),
    }),
  v3ArenaAudit: (projectId = 'default') =>
    req<Record<string, any>>(`/api/v1/v3/frontier/arena/audit?project_id=${encodeURIComponent(projectId)}`),
  v3SftExport: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/frontier/sft/export', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3SftValidate: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/frontier/sft/validate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3RlvrGrpoBuild: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/frontier/rlvr/grpo-build', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  // Stage 2 Wave 2B: Format Interop, Lance Multimodal Export & DuckDB httpfs Cloud SQL
  v3InteropFormats: () => req<Record<string, any>>('/api/v1/v3/interop/formats'),
  v3InteropExport: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/interop/export', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3InteropImport: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/interop/import', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3InteropLanceExport: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/interop/lance/export', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3InteropHttpfsQuery: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/interop/httpfs/query', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3InteropHfPush: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/interop/hf/push', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3InteropHfPull: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/interop/hf/pull', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  // Stage 3: Multi-Cam Sync Scrubber, Maker-Checker Review Queues, External Training & Sandboxed Plugins
  v3MultiCamExtractSync: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/multicam/extract-sync-hard-frame', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3ReviewQueue: (projectId = 'default', status?: string, assignee?: string) => {
    const qs = new URLSearchParams({ project_id: projectId });
    if (status && status !== 'all') qs.set('status', status);
    if (assignee) qs.set('assignee', assignee);
    return req<Record<string, any>>(`/api/v1/v3/review/queue?${qs.toString()}`);
  },
  v3ReviewEnqueue: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/review/enqueue', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3ReviewUpdate: (itemId: string, payload: Record<string, unknown>) =>
    req<Record<string, any>>(`/api/v1/v3/review/items/${encodeURIComponent(itemId)}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3ReviewUndo: (itemId: string) =>
    req<Record<string, any>>(`/api/v1/v3/review/items/${encodeURIComponent(itemId)}/undo`, { method: 'POST' }),
  v3ReviewRedo: (itemId: string) =>
    req<Record<string, any>>(`/api/v1/v3/review/items/${encodeURIComponent(itemId)}/redo`, { method: 'POST' }),
  v3ReviewComments: (itemId: string) =>
    req<{ count: number; items: Record<string, any>[] }>(`/api/v1/v3/review/items/${encodeURIComponent(itemId)}/comments`),
  v3ReviewAddComment: (itemId: string, payload: Record<string, unknown>) =>
    req<Record<string, any>>(`/api/v1/v3/review/items/${encodeURIComponent(itemId)}/comments`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3ReviewResolveComment: (commentId: string, resolved = true) =>
    req<Record<string, any>>(`/api/v1/v3/review/comments/${encodeURIComponent(commentId)}/resolve`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ resolved }),
    }),
  v3ReviewAddJudgment: (itemId: string, payload: Record<string, unknown>) =>
    req<Record<string, any>>(`/api/v1/v3/review/items/${encodeURIComponent(itemId)}/judgments`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3ReviewConsensus: (projectId = 'default') =>
    req<Record<string, any>>(`/api/v1/v3/review/consensus?project_id=${encodeURIComponent(projectId)}`),

  v3TrainingProviders: () => req<{ providers: string[] }>('/api/v1/v3/training/providers'),
  v3TrainingDispatches: (projectId = 'default') =>
    req<{ count: number; items: Record<string, any>[] }>(
      `/api/v1/v3/training/dispatches?project_id=${encodeURIComponent(projectId)}`
    ),
  v3CreateTrainingDispatch: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/training/dispatches', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3IngestTrainingPredictions: (dispatchId: string, payload: Record<string, unknown>) =>
    req<Record<string, any>>(`/api/v1/v3/training/dispatches/${encodeURIComponent(dispatchId)}/ingest-predictions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  v3PluginsList: () => req<{ count: number; plugin_dirs: string[]; operators: Record<string, any>[] }>('/api/v1/v3/plugins'),
  v3PluginRun: (operatorName: string, payload: Record<string, unknown>) =>
    req<Record<string, any>>(`/api/v1/v3/plugins/${encodeURIComponent(operatorName)}/run`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  // Stage 4 (Experimental): 3D Spatial (PCD/PLY/LAS/BEV), MCAP Ring Buffer & Distributed Ray Cluster
  v3Spatial3dDemoScene: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/spatial3d/demo-scene', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3Spatial3dParse: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/spatial3d/parse', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3Spatial3dUpload: async (file: File, projectId = 'default', subfolder = 'spatial3d_uploads') => {
    const qs = new URLSearchParams({
      filename: file.name || 'scene.pcd',
      project_id: projectId,
      subfolder,
    });
    return req<Record<string, any>>(`/api/v1/v3/spatial3d/upload-pointcloud?${qs.toString()}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: await file.arrayBuffer(),
    });
  },
  v3Spatial3dMcapIngest: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/spatial3d/mcap/ingest', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3Spatial3dStreamFrame: (streamId: string, frameIndex: number, includeBev = false) =>
    req<Record<string, any>>(
      `/api/v1/v3/spatial3d/stream/${encodeURIComponent(streamId)}/frame/${frameIndex}?encoding=webgl_b64&include_bev=${includeBev}`
    ),
  v3DistributedStatus: (rayAddress?: string) =>
    req<Record<string, any>>(
      `/api/v1/v3/distributed/status${rayAddress ? `?ray_address=${encodeURIComponent(rayAddress)}` : ''}`
    ),
  v3DistributedDispatch: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/distributed/dispatch', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  // Production CV Blueprint Lab (12 Inference-Only & Data-Engine SOTA Modules)
  v3BlueprintSmartSplit: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/blueprint/smart-split', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3BlueprintLongTailWeights: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/blueprint/long-tail-weights', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3BlueprintListGoldenSlices: () =>
    req<{ project_id: string; count: number; items: Record<string, any>[] }>('/api/v1/v3/blueprint/golden-slices'),
  v3BlueprintUpsertGoldenSlice: (payload: Record<string, unknown>) =>
    req<{ slice: Record<string, any> }>('/api/v1/v3/blueprint/golden-slices', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3BlueprintDeleteGoldenSlice: (name: string) =>
    req<{ deleted: boolean; name: string }>(`/api/v1/v3/blueprint/golden-slices/${encodeURIComponent(name)}`, {
      method: 'DELETE',
    }),
  v3BlueprintEvalGoldenSlices: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/blueprint/golden-slices/evaluate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3BlueprintTempScale: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/blueprint/calibration/temperature-scale', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3BlueprintMultiLabelThresholds: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/blueprint/calibration/multilabel-thresholds', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3BlueprintPerClassNms: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/blueprint/detection/per-class-nms', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3BlueprintSahiMerge: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/blueprint/detection/sahi-merge', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3BlueprintMaskPostprocess: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/blueprint/segmentation/postprocess-mask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3BlueprintPanopticEval: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/blueprint/evaluation/panoptic', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3BlueprintOcrValidate: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/blueprint/ocr/validate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3BlueprintOcrEval: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/blueprint/ocr/evaluate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3BlueprintVlmAudit: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/blueprint/vlm/audit-json-counts', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3BlueprintSpatialCalib: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/blueprint/spatial3d/verify-calibration', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3BlueprintSpatialTrack: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/blueprint/spatial3d/track-audit', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v3BlueprintShadowEval: (payload: Record<string, unknown>) =>
    req<Record<string, any>>('/api/v1/v3/blueprint/shadow/evaluate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
};
