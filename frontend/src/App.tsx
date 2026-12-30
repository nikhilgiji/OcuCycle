import { useEffect, useRef, useState } from 'react';
import {
  Activity,
  ArrowRight,
  Bookmark,
  Check,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Code2,
  Cpu,
  Database,
  Download,
  Eye,
  Film,
  FolderOpen,
  GitBranch,
  HardDrive,
  Image as ImageIcon,
  Layers,
  LayoutDashboard,
  PanelLeftClose,
  PanelLeftOpen,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  Scan,
  ShieldCheck,
  Sparkles,
  Trash2,
  Users,
  Wrench,
  X,
  XCircle,
} from 'lucide-react';
import { api, getApiActiveProject, JobRecord, MediaEntry, setApiActiveProject, V3Project, VideoMetadata } from './api';
import { FrontierLabV3 } from './components/FrontierLabV3';
import { InfoTooltip } from './components/InfoTooltip';
import { OcuCycleLogo } from './components/OcuCycleLogo';
import { CatalogDrilldownSlice, PostTrainingAuditsPanel } from './components/PostTrainingAuditsPanel';
import { ScaleExplorerV3 } from './components/ScaleExplorerV3';
import { ServerBrowseModal } from './components/ServerBrowseModal';
import { SimilarityAndOneShotV3 } from './components/SimilarityAndOneShotV3';
import { ProductionBlueprintPanel } from './components/ProductionBlueprintPanel';
import { Spatial3DLab } from './components/Spatial3DLab';
import { AuthUser, TeamLoginScreen, TeamWorkspaceModal } from './components/TeamAuthModals';
import { TeamReviewAndTrainingHub } from './components/TeamReviewAndTrainingHub';
import { VersioningHubV3 } from './components/VersioningHubV3';

type Tab = 'dashboard' | 'scale_explorer' | 'versioning_v3' | 'similarity_oneshot_v3' | 'frontier_lab_v3' | 'production_blueprint' | 'review_train_hub' | 'spatial_3d_lab' | 'extract' | 'image' | 'dataset' | 'pipelines' | 'segmentation' | 'auto_depth' | 'auto_detect' | 'live_inference' | 'tide_eval' | 'conversion' | 'copilot' | 'integrations' | 'jobs';

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function downloadTextFile(filename: string, content: string, mime = 'text/plain;charset=utf-8'): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function escapeXml(str: string): string {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}

function FilePickerInput({
  value,
  onChange,
  placeholder,
  title = 'Select File',
  initialRoot = 'input',
}: {
  value: string;
  onChange: (val: string) => void;
  placeholder?: string;
  title?: string;
  initialRoot?: 'output' | 'input' | 'project' | 'data' | 'models';
}) {
  const [picking, setPicking] = useState(false);
  const [serverModalOpen, setServerModalOpen] = useState(false);
  return (
    <div className="flex gap-1.5">
      <input
        type="text"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
        className="min-w-0 flex-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-800"
      />
      <button
        type="button"
        disabled={picking}
        onClick={async () => {
          setPicking(true);
          try {
            const res = await api.pickFile(title);
            if (res.native_unavailable) {
              setServerModalOpen(true);
            } else if (!res.cancelled && res.path) {
              onChange(res.path);
            }
          } catch {
            setServerModalOpen(true);
          } finally {
            setPicking(false);
          }
        }}
        title={title}
        className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-slate-300 bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50"
      >
        <FolderOpen className="h-3.5 w-3.5" />
        {picking ? '...' : 'Browse'}
      </button>
      <ServerBrowseModal
        open={serverModalOpen}
        mode="file"
        title={title}
        initialRoot={initialRoot}
        returnAbsolute
        onSelect={onChange}
        onClose={() => setServerModalOpen(false)}
      />
    </div>
  );
}

function FolderPickerInput({
  value,
  onChange,
  placeholder,
  title = 'Select Folder',
  initialRoot = 'output',
  preferHostRoot = false,
  returnAbsolute = true,
}: {
  value: string;
  onChange: (val: string) => void;
  placeholder?: string;
  title?: string;
  initialRoot?: string;
  preferHostRoot?: boolean;
  returnAbsolute?: boolean;
}) {
  const [picking, setPicking] = useState(false);
  const [serverModalOpen, setServerModalOpen] = useState(false);
  return (
    <div className="flex gap-1.5">
      <input
        type="text"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
        className="min-w-0 flex-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-800"
      />
      <button
        type="button"
        disabled={picking}
        onClick={async () => {
          setPicking(true);
          try {
            const res = await api.pickFolder(title);
            if (res.native_unavailable) {
              setServerModalOpen(true);
            } else if (!res.cancelled && res.path) {
              onChange(res.path);
            }
          } catch {
            setServerModalOpen(true);
          } finally {
            setPicking(false);
          }
        }}
        title={title}
        className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-slate-300 bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50"
      >
        <FolderOpen className="h-3.5 w-3.5" />
        {picking ? '...' : 'Browse'}
      </button>
      <ServerBrowseModal
        open={serverModalOpen}
        mode="folder"
        title={title}
        initialRoot={initialRoot}
        preferHostRoot={preferHostRoot}
        returnAbsolute={returnAbsolute}
        onSelect={onChange}
        onClose={() => setServerModalOpen(false)}
      />
    </div>
  );
}

function StatusBadge({ status }: { status: string }) {
  const styles: Record<string, string> = {
    completed: 'bg-emerald-50 text-emerald-700 ring-1 ring-emerald-600/20',
    running: 'bg-indigo-50 text-indigo-700 ring-1 ring-indigo-600/20',
    queued: 'bg-amber-50 text-amber-700 ring-1 ring-amber-600/20',
    failed: 'bg-rose-50 text-rose-700 ring-1 ring-rose-600/20',
    cancelled: 'bg-slate-100 text-slate-600 ring-1 ring-slate-500/20',
    interrupted: 'bg-orange-50 text-orange-700 ring-1 ring-orange-600/20',
  };
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium capitalize ${styles[status] || styles.cancelled}`}>
      <span
        className={`h-1.5 w-1.5 rounded-full ${
          status === 'completed' ? 'bg-emerald-500' : status === 'running' ? 'bg-indigo-500 animate-pulse' : status === 'failed' ? 'bg-rose-500' : 'bg-slate-400'
        }`}
      />
      {status}
    </span>
  );
}

export default function App() {
  const [tab, setTab] = useState<Tab>('dashboard');
  const [sidebarCollapsed, setSidebarCollapsed] = useState<boolean>(false);
  const [syncing, setSyncing] = useState<boolean>(false);
  const [syncBadge, setSyncBadge] = useState<string | null>(null);
  const [projects, setProjects] = useState<V3Project[]>([]);
  const [activeProjectId, setActiveProjectId] = useState<string>(() => getApiActiveProject());
  const [overviewProjectOpened, setOverviewProjectOpened] = useState<boolean>(false);
  const [projectFilter, setProjectFilter] = useState<string>('');
  // Team Collaboration Auth, RBAC & Docker-Safe Browse Modal State (V3.5)
  const [authChecked, setAuthChecked] = useState<boolean>(false);
  const [authMode, setAuthMode] = useState<'off' | 'local' | 'proxy'>('off');
  const [serverMode, setServerMode] = useState<string>('local');
  const [authInitialized, setAuthInitialized] = useState<boolean>(false);
  const [requiresLogin, setRequiresLogin] = useState<boolean>(false);
  const [currentUser, setCurrentUser] = useState<AuthUser | null>(null);
  const [teamModalOpen, setTeamModalOpen] = useState<boolean>(false);
  const [globalBrowseModal, setGlobalBrowseModal] = useState<{
    open: boolean;
    mode: 'folder' | 'file';
    title: string;
    initialRoot: 'output' | 'input' | 'project' | 'data' | 'models';
    onSelect: (p: string) => void;
  } | null>(null);
  const [newProjectOpen, setNewProjectOpen] = useState<boolean>(false);
  const [newProjectName, setNewProjectName] = useState<string>('');
  const [newProjectDesc, setNewProjectDesc] = useState<string>('');
  const [newProjectRootDir, setNewProjectRootDir] = useState<string>('');
  const [newProjectFolderManual, setNewProjectFolderManual] = useState<boolean>(false);
  const [newProjectVisibility, setNewProjectVisibility] = useState<'private' | 'team_editor' | 'team_viewer'>('private');
  const [creatingProject, setCreatingProject] = useState<boolean>(false);
  const [relocateProject, setRelocateProject] = useState<V3Project | null>(null);
  const [relocateRootDir, setRelocateRootDir] = useState<string>('');
  const [relocateMode, setRelocateMode] = useState<'point_only' | 'move' | 'copy_and_switch'>('point_only');
  const [relocatingProject, setRelocatingProject] = useState<boolean>(false);
  const [relocateNotice, setRelocateNotice] = useState<string | null>(null);
  const [projectRelocateTick, setProjectRelocateTick] = useState<number>(0);
  const [catalogDrilldown, setCatalogDrilldown] = useState<CatalogDrilldownSlice | null>(null);
  const [ready, setReady] = useState<boolean | null>(null);
  const [deviceNote, setDeviceNote] = useState<string>('Checking compute devices...');
  const [sources, setSources] = useState<MediaEntry[]>([]);
  const [selected, setSelected] = useState<string[]>([]);
  const [probed, setProbed] = useState<{ path: string; meta: VideoMetadata } | null>(null);

  // Video Studio
  const [videoSubTab, setVideoSubTab] = useState<'extract' | 'compare'>('extract');
  const [sourceSubdir, setSourceSubdir] = useState<string>('');
  const [previewVideoIdx, setPreviewVideoIdx] = useState<number>(0);
  const [uploadingVideo, setUploadingVideo] = useState(false);
  const [mode, setMode] = useState<'every_nth' | 'fps'>('every_nth');
  const [everyNth, setEveryNth] = useState<number>(10);
  const [targetFps, setTargetFps] = useState<number>(2);
  const [outputDir, setOutputDir] = useState<string>('dataset_run_01');
  const [videoMergeSingleFolder, setVideoMergeSingleFolder] = useState<boolean>(false);
  const [activeVideoJobId, setActiveVideoJobId] = useState<string | null>(null);
  const [prefix, setPrefix] = useState<string>('frame');
  const [zeroPad, setZeroPad] = useState<number>(5);
  const [imageFormat, setImageFormat] = useState<'jpg' | 'png' | 'webp'>('jpg');
  const [namePreview, setNamePreview] = useState<string[]>([]);
  const [copiedSdk, setCopiedSdk] = useState(false);

  // Side-by-Side Compare & Hard-Frame Extractor (VO-048)
  const rawVideoRef = useRef<HTMLVideoElement | null>(null);
  const predVideoRef = useRef<HTMLVideoElement | null>(null);
  const [cmpRawFolder, setCmpRawFolder] = useState<string>('');
  const [cmpPredFolder, setCmpPredFolder] = useState<string>('');
  const [cmpMatchedPairs, setCmpMatchedPairs] = useState<{ name: string; raw: string; pred: string }[]>([]);
  const [cmpRawVideo, setCmpRawVideo] = useState<string>('');
  const [cmpPredVideo, setCmpPredVideo] = useState<string>('');
  const [cmpPredRoot, setCmpPredRoot] = useState<'input' | 'output'>('output');
  const [outputVideos, setOutputVideos] = useState<MediaEntry[]>([]);
  const [cmpPrefix, setCmpPrefix] = useState<string>('hard');
  const [cmpFolder, setCmpFolder] = useState<string>('hard_frames_raw');
  const [cmpPredOutFolder, setCmpPredOutFolder] = useState<string>('hard_frames_seg');
  const [cmpFormat, setCmpFormat] = useState<'jpg' | 'png' | 'webp'>('jpg');
  const [cmpReasonClasses, setCmpReasonClasses] = useState<string[]>(() => {
    try {
      const saved = window.localStorage.getItem('ocucycle_failure_reasons');
      if (saved) {
        const parsed = JSON.parse(saved);
        if (Array.isArray(parsed) && parsed.length > 0) return parsed;
      }
    } catch {
      // ignore
    }
    return ['missed_object', 'false_positive', 'bad_boundary', 'wrong_class'];
  });
  const [cmpNewReasonInput, setCmpNewReasonInput] = useState<string>('');
  const [cmpReason, setCmpReason] = useState<string>('missed_object');
  const [cmpExtracted, setCmpExtracted] = useState<{ output_filename: string; timestamp_seconds: number; failure_reason: string }[]>([]);

  // Presets
  const [presets, setPresets] = useState<{ id: string; name: string; operation: string; config: Record<string, unknown>; is_builtin: boolean }[]>([]);

  // Live Video Inference & MLflow-Style Metrics Studio (VO-049)
  type InferenceRun = {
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
  const [infModels, setInfModels] = useState<{ name: string; size_bytes: number; size_mb: number; format: string }[]>([]);
  const [infConfigs, setInfConfigs] = useState<{ name: string; size_bytes: number; format: string }[]>([]);
  const [infSelectedConfig, setInfSelectedConfig] = useState<string>('');
  const [infUploadingConfig, setInfUploadingConfig] = useState<boolean>(false);
  const [infRuns, setInfRuns] = useState<InferenceRun[]>([]);
  const [infActiveRun, setInfActiveRun] = useState<InferenceRun | null>(null);
  const [infSelectedModel, setInfSelectedModel] = useState<string>('builtin_telemetry_probe');
  const [infModelTask, setInfModelTask] = useState<string>('detection');
  const [infPrompt, setInfPrompt] = useState<string>('');
  const [infSelectedVideo, setInfSelectedVideo] = useState<string>('');
  const [infVideoFolder, setInfVideoFolder] = useState<string>('');
  const [infInputMode, setInfInputMode] = useState<'single' | 'folder'>('single');
  const [infRunName, setInfRunName] = useState<string>('eval-run-01');
  const [infOutputDir, setInfOutputDir] = useState<string>('inference_runs');
  const [infEveryNth, setInfEveryNth] = useState<number>(5);
  const [infConfThreshold, setInfConfThreshold] = useState<number>(0.25);
  const [infMaxFrames, setInfMaxFrames] = useState<number>(60);
  const [infInputWidth, setInfInputWidth] = useState<string>('');
  const [infInputHeight, setInfInputHeight] = useState<string>('');
  const [infAutoResize, setInfAutoResize] = useState<boolean>(true);
  const [infResizeMode, setInfResizeMode] = useState<'letterbox' | 'stretch'>('letterbox');
  const [infUploadingModel, setInfUploadingModel] = useState<boolean>(false);
  const [infRunning, setInfRunning] = useState<boolean>(false);

  // Image Studio
  const [imgRoot, setImgRoot] = useState<'output' | 'input'>('output');
  const [imageEntries, setImageEntries] = useState<MediaEntry[]>([]);
  const [imgHasMore, setImgHasMore] = useState<boolean>(false);
  const [imgPreviewIndex, setImgPreviewIndex] = useState<number | null>(null);
  const [activeImageJobId, setActiveImageJobId] = useState<string | null>(null);
  const [selectedImages, setSelectedImages] = useState<string[]>([]);
  const [imgResizeMode, setImgResizeMode] = useState<'none' | 'exact' | 'fit' | 'letterbox'>('letterbox');
  const [imgWidth, setImgWidth] = useState<number>(640);
  const [imgHeight, setImgHeight] = useState<number>(640);
  const [imgRotate, setImgRotate] = useState<0 | 90 | 180 | 270>(0);
  const [imgFlipH, setImgFlipH] = useState<boolean>(false);
  const [imgFlipV, setImgFlipV] = useState<boolean>(false);
  const [imgColor, setImgColor] = useState<'keep' | 'rgb' | 'grayscale'>('keep');
  const [imgFormat, setImgFormat] = useState<'jpg' | 'png' | 'webp'>('jpg');
  const [imgOutputDir, setImgOutputDir] = useState<string>('image_studio_run_01');

  // Dataset & QC (all user-configurable)
  const [dsSubTab, setDsSubTab] = useState<'split' | 'qc' | 'doctor' | 'similarity' | 'sql'>('split');
  const [dsSubdir, setDsSubdir] = useState<string>('');
  const [splitOutDir, setSplitOutDir] = useState<string>('dataset_split_01');
  const [splitTrain, setSplitTrain] = useState<number>(0.7);
  const [splitVal, setSplitVal] = useState<number>(0.2);
  const [splitTest, setSplitTest] = useState<number>(0.1);
  const [splitSeed, setSplitSeed] = useState<number>(42);
  const [splitGroupBySource, setSplitGroupBySource] = useState<boolean>(false);
  const [qcBlurThreshold, setQcBlurThreshold] = useState<number>(15.0);
  const [qcReportDir, setQcReportDir] = useState<string>('qc_report_latest');
  const [simQueryImg, setSimQueryImg] = useState<string>('');
  const [simTopK, setSimTopK] = useState<number>(10);
  const [simOutDir, setSimOutDir] = useState<string>('similar_matches');
  const [simExportMsg, setSimExportMsg] = useState<string | null>(null);
  const [sqlOutDir, setSqlOutDir] = useState<string>('sql_exports');
  const [splitResult, setSplitResult] = useState<{ counts: { train: number; val: number; test: number }; group_count: number | null } | null>(null);
  const [qcResult, setQcResult] = useState<{
    summary: { total_images: number; ok_count: number; flagged_count: number; corrupt_count: number; duplicate_count: number; blurry_count: number };
  } | null>(null);

  // Pipelines & File Manager (all user-configurable)
  const [pipeInputMode, setPipeInputMode] = useState<'single' | 'folder'>('single');
  const [pipeVideoPath, setPipeVideoPath] = useState<string>('');
  const [pipeFolderPath, setPipeFolderPath] = useState<string>('');
  const [pipeOutDir, setPipeOutDir] = useState<string>('pipeline_run_01');
  const [pipeMode, setPipeMode] = useState<'every_nth' | 'fps'>('every_nth');
  const [pipeEveryNth, setPipeEveryNth] = useState<number>(10);
  const [pipeTargetFps, setPipeTargetFps] = useState<number>(2.0);
  const [pipeEnableTransform, setPipeEnableTransform] = useState<boolean>(true);
  const [pipeResizeMode, setPipeResizeMode] = useState<'letterbox' | 'fit' | 'exact'>('letterbox');
  const [pipeWidth, setPipeWidth] = useState<number>(640);
  const [pipeHeight, setPipeHeight] = useState<number>(640);
  const [pipeEnableQC, setPipeEnableQC] = useState<boolean>(true);
  const [pipeBlurThreshold, setPipeBlurThreshold] = useState<number>(15.0);
  const [pipeEnableSplit, setPipeEnableSplit] = useState<boolean>(true);
  const [pipeTrain, setPipeTrain] = useState<number>(0.7);
  const [pipeVal, setPipeVal] = useState<number>(0.2);
  const [pipeTest, setPipeTest] = useState<number>(0.1);
  const [pipeRunning, setPipeRunning] = useState(false);
  const [pipeResult, setPipeResult] = useState<{
    pipeline_name: string;
    total_elapsed_seconds: number;
    stages: { stage_index: number; operation: string; status: string; elapsed_seconds: number }[];
  } | null>(null);
  const [renamePrefix, setRenamePrefix] = useState<string>('clean_');
  const [renameSuffix, setRenameSuffix] = useState<string>('');
  const [renameRemove, setRenameRemove] = useState<string>('');
  const [renameReplace, setRenameReplace] = useState<string>('');
  const [renamePlan, setRenamePlan] = useState<{
    plan_id: string;
    has_collisions: boolean;
    operations: { source_relative: string; target_relative: string; collision: boolean; reason: string | null }[];
  } | null>(null);
  const [renameDone, setRenameDone] = useState<string | null>(null);

  // AI & Conversion
  const [models, setModels] = useState<{ model_id: string; display_name: string; supported_modes: string[]; available: boolean; unavailable_reason: string | null }[]>([]);
  const [samLabel, setSamLabel] = useState<string>('Object');
  const [samModelChoice, setSamModelChoice] = useState<string>('sam2-hiera-large');
  const [samVideoPath, setSamVideoPath] = useState<string>('');
  const [samVideoEveryNth, setSamVideoEveryNth] = useState<number>(30);
  const [samExtractingVideo, setSamExtractingVideo] = useState<boolean>(false);
  const [samOverlays, setSamOverlays] = useState<string[]>([]);
  const [samStatus, setSamStatus] = useState<string | null>(null);

  // Integrations Hub (MinIO/S3, Label Studio, MLflow, SQL)
  const [s3Endpoint, setS3Endpoint] = useState<string>('http://localhost:9000');
  const [s3Bucket, setS3Bucket] = useState<string>('ocucycle');
  const [s3AccessKey, setS3AccessKey] = useState<string>('minioadmin');
  const [s3SecretKey, setS3SecretKey] = useState<string>('minioadmin');
  const [s3Prefix, setS3Prefix] = useState<string>('');
  const [s3Objects, setS3Objects] = useState<{ key: string; size_bytes: number }[]>([]);
  const [s3UploadPath, setS3UploadPath] = useState<string>('');
  const [lsUrl, setLsUrl] = useState<string>('http://localhost:8080');
  const [lsToken, setLsToken] = useState<string>('');
  const [lsProjectId, setLsProjectId] = useState<number>(1);
  const [lsPredFile, setLsPredFile] = useState<string>('sam2_polygons/label_studio_predictions.json');
  const [mlfUri, setMlfUri] = useState<string>('http://localhost:5000');
  const [mlfExp, setMlfExp] = useState<string>('OcuCycle');
  const [mlfRunId, setMlfRunId] = useState<string>('');
  const [intSqlUrl, setIntSqlUrl] = useState<string>('');
  const [intSqlRun, setIntSqlRun] = useState<string>('workspace_sync_01');
  const [intStatus, setIntStatus] = useState<string | null>(null);
  const [samMaxPolygons, setSamMaxPolygons] = useState<number>(20);
  const [samMaxPoints, setSamMaxPoints] = useState<number>(24);
  const [samOutDir, setSamOutDir] = useState<string>('sam2_polygons');
  const [samInputMode, setSamInputMode] = useState<'videos' | 'images'>('videos');
  const [samSaveVideo, setSamSaveVideo] = useState<boolean>(true);
  const [samSaveFrames, setSamSaveFrames] = useState<boolean>(false);
  const [samVideoRel, setSamVideoRel] = useState<string | null>(null);
  const [depthInputMode, setDepthInputMode] = useState<'videos' | 'images'>('videos');
  const [depthSaveVideo, setDepthSaveVideo] = useState<boolean>(true);
  const [depthSaveFrames, setDepthSaveFrames] = useState<boolean>(false);
  const [depthVideoRel, setDepthVideoRel] = useState<string | null>(null);
  const [detInputMode, setDetInputMode] = useState<'videos' | 'images'>('videos');
  const [detSaveVideo, setDetSaveVideo] = useState<boolean>(true);
  const [detSaveFrames, setDetSaveFrames] = useState<boolean>(false);
  const [detVideoRel, setDetVideoRel] = useState<string | null>(null);
  const [infSaveFrames, setInfSaveFrames] = useState<boolean>(false);
  const [infCompareRunId, setInfCompareRunId] = useState<string>('');
  const [uploadingImages, setUploadingImages] = useState<boolean>(false);
  const [imgSourceLabel, setImgSourceLabel] = useState<string>('');
  const [samRunning, setSamRunning] = useState<boolean>(false);
  const [lsExportPreview, setLsExportPreview] = useState<string | null>(null);
  const [convCaps, setConvCaps] = useState<Record<string, boolean> | null>(null);
  const [convMatrix, setConvMatrix] = useState<{ source_ext: string; model_family: string; supported_targets: string[]; supported_precisions: string[]; notes: string }[]>([]);
  const [convModel, setConvModel] = useState<string>('yolo11n-seg.pt');
  const [convFormat, setConvFormat] = useState<'onnx' | 'jit' | 'torchscript' | 'coreml'>('onnx');
  const [convPrecision, setConvPrecision] = useState<'fp32' | 'fp16' | 'int8'>('fp32');
  const [convImgsz, setConvImgsz] = useState<number>(640);
  const [convOpset, setConvOpset] = useState<number>(17);
  const [convOutDir, setConvOutDir] = useState<string>('converted_models');
  const [convRunning, setConvRunning] = useState<boolean>(false);
  const [convResult, setConvResult] = useState<{ output_path: string; size_mb: number; onnxruntime_verified: boolean; target_format: string } | null>(null);

  // V2 UI State: Doctor, Search, SQL Export, Depth, Detection, TIDE, Tiling/Augment
  const [doctorResult, setDoctorResult] = useState<{
    diagnostics_count: number;
    diagnostics: { code: string; severity: string; count: number; remediation: string }[];
    analytics: { total_images: number; resolution_distribution: Record<string, number> };
  } | null>(null);
  const [searchMatches, setSearchMatches] = useState<{ relative_path: string; score: number }[]>([]);
  const [sqlExportMsg, setSqlExportMsg] = useState<string | null>(null);
  const [sqlConnUrl, setSqlConnUrl] = useState<string>('');
  const [tileAugMsg, setTileAugMsg] = useState<string | null>(null);
  const [depthModels, setDepthModels] = useState<{ model_id: string; display_name: string; depth_type: string; available: boolean; unavailable_reason: string | null }[]>([]);
  const [depthModelChoice, setDepthModelChoice] = useState<string>('depth-anything-v2-large');
  const [depthOutDir, setDepthOutDir] = useState<string>('depth_maps');
  const [depthColormap, setDepthColormap] = useState<'inferno' | 'viridis' | 'plasma' | 'magma' | 'grayscale'>('inferno');
  const [depthRunning, setDepthRunning] = useState<boolean>(false);
  const [depthPreviews, setDepthPreviews] = useState<string[]>([]);
  const [depthStatus, setDepthStatus] = useState<string | null>(null);
  const [detModelChoice, setDetModelChoice] = useState<string>('grounding-dino-tiny');
  const [detPrompt, setDetPrompt] = useState<string>('"person", "car", "phone", "cup"');
  const [detMaxBoxes, setDetMaxBoxes] = useState<number>(30);
  const [detThreshold, setDetThreshold] = useState<number>(0.3);
  const [detOutDir, setDetOutDir] = useState<string>('grounding_dino_boxes');
  const [detRunning, setDetRunning] = useState<boolean>(false);
  const [detPreviews, setDetPreviews] = useState<string[]>([]);
  const [detStatus, setDetStatus] = useState<string | null>(null);
  const [detModels, setDetModels] = useState<{ model_id: string; display_name: string; supported_modes: string[]; available: boolean; unavailable_reason: string | null }[]>([]);
  const [boxExportFmt, setBoxExportFmt] = useState<'coco' | 'yolo' | 'label_studio'>('coco');
  const [boxExportOut, setBoxExportOut] = useState<string | null>(null);
  const [tideOut, setTideOut] = useState<{ precision: number; recall: number; counts: Record<string, number> } | null>(null);
  const [optIterations, setOptIterations] = useState<number>(6);
  const [optPresetName, setOptPresetName] = useState<string>('');
  const [optRunning, setOptRunning] = useState<boolean>(false);
  const [optResult, setOptResult] = useState<{
    baseline_metrics: { precision: number; recall: number; f1: number };
    best_metrics: { precision: number; recall: number; f1: number };
    f1_gain: number;
    best_config: { box_threshold: number; max_boxes: number; text_prompt: string; prompt_suggestions: string[] };
    iterations_run: number;
    history: { iteration: number; box_threshold: number; max_boxes: number; precision: number; recall: number; f1: number; dominant_error: string; action: string; kept: boolean }[];
    saved_preset: { id: string; name: string } | null;
  } | null>(null);
  const [tideGtJson, setTideGtJson] = useState<string>(
    JSON.stringify(
      [
        { label: 'person', box_xyxy: [100, 80, 220, 300] },
        { label: 'car', box_xyxy: [320, 140, 500, 250] },
        { label: 'cup', box_xyxy: [50, 60, 95, 120] },
      ],
      null,
      2
    )
  );
  const [tidePredJson, setTidePredJson] = useState<string>(
    JSON.stringify(
      [
        { label: 'person', box_xyxy: [105, 82, 223, 297], score: 0.94 },
        { label: 'person', box_xyxy: [108, 84, 223, 294], score: 0.62 },
        { label: 'truck', box_xyxy: [322, 142, 497, 250], score: 0.81 },
        { label: 'bottle', box_xyxy: [400, 200, 440, 290], score: 0.55 },
      ],
      null,
      2
    )
  );
  const [tideIou, setTideIou] = useState<number>(0.5);
  const [evalSubTab, setEvalSubTab] = useState<'detection' | 'segmentation' | 'depth' | 'classification' | 'audits'>('detection');
  const [segEvalJson, setSegEvalJson] = useState<string>(
    JSON.stringify(
      [
        {
          gt_mask: [[0, 0, 1, 1], [0, 1, 1, 1], [2, 2, 1, 0], [2, 2, 0, 0]],
          pred_mask: [[0, 0, 1, 1], [0, 1, 1, 0], [2, 2, 1, 0], [2, 0, 0, 0]],
        },
      ],
      null,
      2
    )
  );
  const [segEvalOut, setSegEvalOut] = useState<{
    samples_evaluated: number;
    total_pixels: number;
    summary: { mIoU: number; mean_dice: number; pixel_accuracy: number; frequency_weighted_iou: number };
    per_class: { class_id: number; class_name: string; iou: number; dice: number; precision: number; recall: number; support_pixels: number }[];
    recommendations: string[];
  } | null>(null);
  const [depthEvalAlign, setDepthEvalAlign] = useState<boolean>(true);
  const [depthEvalJson, setDepthEvalJson] = useState<string>(
    JSON.stringify(
      [
        { sample_id: 'frame_001', gt_depth: [1.5, 2.0, 3.5, 5.0, 8.2], pred_depth: [1.45, 2.1, 3.3, 5.4, 7.9] },
        { sample_id: 'frame_002', gt_depth: [2.2, 4.0, 6.5, 10.0, 12.5], pred_depth: [2.3, 3.8, 6.9, 9.6, 13.1] },
      ],
      null,
      2
    )
  );
  const [depthEvalOut, setDepthEvalOut] = useState<{
    samples_evaluated: number;
    align_scale: boolean;
    summary: { abs_rel: number; sq_rel: number; rmse: number; rmse_log: number; silog: number; delta1: number; delta2: number; delta3: number };
    per_sample: { sample_id: string; valid_pixels: number; median_scale_applied: number; abs_rel: number; rmse: number; delta1: number }[];
    recommendations: string[];
  } | null>(null);
  const [clsEvalJson, setClsEvalJson] = useState<string>(
    JSON.stringify(
      [
        { sample_id: 'img_01', gt_label: 'scratch', pred_label: 'scratch', top_k_preds: ['scratch', 'dent', 'ok'], confidence: 0.94 },
        { sample_id: 'img_02', gt_label: 'dent', pred_label: 'scratch', top_k_preds: ['scratch', 'dent', 'ok'], confidence: 0.61 },
        { sample_id: 'img_03', gt_label: 'ok', pred_label: 'ok', top_k_preds: ['ok', 'scratch', 'dent'], confidence: 0.98 },
        { sample_id: 'img_04', gt_label: 'dent', pred_label: 'dent', top_k_preds: ['dent', 'ok', 'scratch'], confidence: 0.87 },
      ],
      null,
      2
    )
  );
  const [clsEvalOut, setClsEvalOut] = useState<{
    samples_evaluated: number;
    summary: { top1_accuracy: number; top5_accuracy: number; macro_precision: number; macro_recall: number; macro_f1: number; weighted_f1: number };
    per_class: { label: string; tp: number; fp: number; fn: number; precision: number; recall: number; f1: number; support: number }[];
    confusion_matrix: { labels: string[]; matrix: number[][] };
    misclassified_samples: { sample_id: string; gt_label: string; pred_label: string; confidence: number | null }[];
    recommendations: string[];
  } | null>(null);

  // Copilot & MCP State (BYOM: Local Open-Weight or Cloud API)
  const [llmProvider, setLlmProvider] = useState<'deterministic_local' | 'ollama' | 'vllm' | 'openai' | 'gemini'>('ollama');
  const [llmEndpoint, setLlmEndpoint] = useState<string>('http://127.0.0.1:11434/v1');
  const [llmModel, setLlmModel] = useState<string>('qwen2.5:7b');
  const [llmApiKey, setLlmApiKey] = useState<string>('');
  const [copilotPrompt, setCopilotPrompt] = useState<string>('Extract frames at 2 fps, run dataset QC, and create a train/val/test split');
  const [copilotPlan, setCopilotPlan] = useState<{
    id: string;
    plan_hash: string;
    provider: string;
    model: string;
    status: string;
    requires_approval: boolean;
    steps: { tool: string; requires_approval: boolean; arguments: Record<string, unknown> }[];
  } | null>(null);
  const [copilotDispatched, setCopilotDispatched] = useState<{ tool: string; status: string; job_id?: string; count?: number; reason?: string; note?: string }[]>([]);
  const [mcpInfo, setMcpInfo] = useState<{ server_name: string; transport: string; tools: { name: string; description: string; requires_approval: boolean; category?: string }[] } | null>(null);
  const [mcpLiveOut, setMcpLiveOut] = useState<{ tool: string; result: unknown } | null>(null);
  const [llmStatus, setLlmStatus] = useState<{ connected: boolean; message: string; available_models?: string[] } | null>(null);
  const [arenaRes, setArenaRes] = useState<{ total_tasks: number; passed: number; pass_rate: number; unauthorized_operations_executed: number } | null>(null);
  const [modelObj, setModelObj] = useState<'speed_first' | 'accuracy_first' | 'memory_constrained'>('speed_first');
  const [modelVram, setModelVram] = useState<number>(16);
  const [modelRec, setModelRec] = useState<{ recommended: { model_id: string; est_vram_gb: number; modes: string[] }; note: string } | null>(null);
  const [alQueue, setAlQueue] = useState<{ image: string; score: number; uncertainty: number }[]>([]);
  const [chatDrawerOpen, setChatDrawerOpen] = useState<boolean>(false);
  const [theme, setTheme] = useState<'system' | 'light' | 'dark'>(
    () => (localStorage.getItem('visionops_theme') as 'system' | 'light' | 'dark') || 'system'
  );

  useEffect(() => {
    localStorage.setItem('visionops_theme', theme);
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const apply = () => {
      const isDark = theme === 'dark' || (theme === 'system' && mq.matches);
      document.documentElement.classList.toggle('dark', isDark);
    };
    apply();
    mq.addEventListener('change', apply);
    return () => mq.removeEventListener('change', apply);
  }, [theme]);

  // Jobs
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [expandedJob, setExpandedJob] = useState<{ id: string; images: string[]; manifests: string[] } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  async function extractAndSelectFrames(targetVid: string, folderPrefix: string, filePrefix: string) {
    setSamExtractingVideo(true);
    setError(null);
    try {
      const uniqueSuffix = `${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
      const outFolder = `${folderPrefix}_${uniqueSuffix}`;
      const res = await api.submitJob({
        operation: 'video.extract',
        input_root_alias: 'input',
        output_root_alias: 'output',
        output_relative_dir: outFolder,
        source_paths: [targetVid],
        mode: 'every_nth',
        every_nth: samVideoEveryNth,
        target_fps: 2,
        offset: 0,
        naming: { prefix: filePrefix, suffix: '', zero_pad: 5, start_index: 0, include_source_stem: true, image_format: 'jpg' },
      });
      const jobId = res.job.id;
      for (let attempt = 0; attempt < 60; attempt++) {
        await new Promise((r) => setTimeout(r, 600));
        const jobsRes = await api.jobs();
        const curJob = jobsRes.items.find((j) => j.id === jobId);
        if (curJob && curJob.status === 'failed') {
          setError(`Frame extraction failed: ${curJob.error_message || 'Unknown error'}`);
          return;
        }
        if (curJob && curJob.status === 'cancelled') {
          setError('Frame extraction was cancelled.');
          return;
        }
        if (curJob && curJob.status === 'completed') {
          const art = await api.jobArtifacts(jobId);
          const finalImages = (art.images || []).filter((rel) => !rel.split('/').some((seg) => seg.startsWith('.')));
          if (finalImages.length === 0) {
            setError('Frame extraction completed, but 0 frames were produced. Try lowering "Sample Every Nth Frame".');
            return;
          }
          setImgRoot('output');
          setSelectedImages(finalImages.map((rel) => `${outFolder}/${rel}`));
          api.images('output').then((imgs) => setImageEntries(imgs.items)).catch(() => {});
          return;
        }
      }
      setError('Frame extraction is still running — check Jobs & Gallery or click Load Frames again.');
    } catch (err) {
      setError(String(err));
    } finally {
      setSamExtractingVideo(false);
    }
  }

  const activeProject = projects.find((p) => p.id === activeProjectId) || null;
  const activeProjectName = activeProject?.name || (activeProjectId === 'default' ? 'Default Workspace' : activeProjectId);
  const activeProjectRootLabel = activeProject
    ? activeProject.is_default
      ? 'data/'
      : `projects/${activeProject.slug}/`
    : activeProjectId === 'default'
      ? 'data/'
      : `projects/${activeProjectId}/`;

  const switchProject = (nextProjectId: string, nextTab?: Tab) => {
    const cleanId = (nextProjectId || 'default').trim() || 'default';
    setApiActiveProject(cleanId);
    setActiveProjectId(cleanId);
    // Clear all ephemeral selections/previews from the previous project so nothing leaks across projects
    setSelected([]);
    setSelectedImages([]);
    setProbed(null);
    setPreviewVideoIdx(0);
    setSourceSubdir('');
    setDsSubdir('');
    setCmpRawVideo('');
    setCmpPredVideo('');
    setCmpMatchedPairs([]);
    setCmpExtracted([]);
    setInfRuns([]);
    setInfActiveRun(null);
    setInfSelectedVideo('');
    setMlfRunId('');
    setSamVideoPath('');
    setSamOverlays([]);
    setSamVideoRel(null);
    setSamStatus(null);
    setDepthPreviews([]);
    setDepthVideoRel(null);
    setDepthStatus(null);
    setDetPreviews([]);
    setDetVideoRel(null);
    setDetStatus(null);
    setExpandedJob(null);
    setSplitResult(null);
    setQcResult(null);
    setPipeResult(null);
    setPipeVideoPath('');
    setPipeFolderPath('');
    setDoctorResult(null);
    setSearchMatches([]);
    setError(null);
    if (nextTab) setTab(nextTab);
  };

  const handleDeleteProject = async (proj: V3Project) => {
    if (proj.is_default) return;
    if (!window.confirm(`Delete project "${proj.name}"? Its local catalog entries, job history, and dataset versions will be removed.`)) {
      return;
    }
    setError(null);
    try {
      await api.v3DeleteProject(proj.id);
      const pr = await api.v3Projects();
      setProjects(pr.items);
      if (activeProjectId === proj.id) {
        switchProject('default');
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to delete project');
    }
  };

  const loadAll = async (showFeedback = false) => {
    if (showFeedback) setSyncing(true);
    try {
      setApiActiveProject(activeProjectId);
      const [r, d, s, imgs, j, p, runsRes, prRes] = await Promise.all([
        api.ready(),
        api.devices(),
        api.sources(),
        api.images(imgRoot, imgSourceLabel || undefined, 2000, 0),
        api.jobs(),
        api.presets(),
        api.inferenceRuns().catch(() => ({ runs: [] })),
        api.v3Projects().catch(() => ({ count: 0, items: [] as V3Project[] })),
      ]);
      setReady(r.ready);
      setDeviceNote(d.note);
      setSources(s.items);
      api.sources('', 'output').then((ov) => setOutputVideos(ov.items)).catch(() => setOutputVideos([]));
      setSelected((prev) => {
        const valid = prev.filter((rel) => s.items.some((item) => item.relative_path === rel));
        if (valid.length > 0) return valid;
        return s.items.length > 0 ? [s.items[0].relative_path] : [];
      });
      setImageEntries(imgs.items);
      setImgHasMore(Boolean(imgs.has_more));
      setSelectedImages((prev) => {
        const valid = prev.filter((rel) => imgs.items.some((item) => item.relative_path === rel));
        if (valid.length > 0) return valid;
        return imgs.items.length > 0 ? imgs.items.slice(0, 30).map((i) => i.relative_path) : [];
      });
      setJobs(j.items);
      setPresets(p.items);
      setInfRuns(runsRes.runs);
      setInfActiveRun((prev) => {
        if (prev && runsRes.runs.some((run) => run.run_id === prev.run_id)) return prev;
        return runsRes.runs.length > 0 ? runsRes.runs[0] : null;
      });
      if (runsRes.runs.length > 0) {
        setMlfRunId((prev) => (prev && runsRes.runs.some((run) => run.run_id === prev) ? prev : runsRes.runs[0].run_id));
      } else {
        setMlfRunId('');
      }
      if (prRes.items.length > 0) setProjects(prRes.items);
      // Also refresh tab-specific registries when user manually clicks Sync
      if (showFeedback) {
        api.models().then((res) => setModels(res.models)).catch(() => {});
        api.depthModels().then((res) => setDepthModels(res.models)).catch(() => {});
        api.detectionModels().then((res) => setDetModels(res.models)).catch(() => {});
        api.inferenceModels().then((res) => { setInfModels(res.models); setInfConfigs(res.configs || []); }).catch(() => {});
        setSyncBadge(`Synced · ${new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })}`);
        setTimeout(() => setSyncBadge(null), 3000);
      }
    } catch (e) {
      const msg = e instanceof Error ? e.message : 'Failed to connect to OcuCycle API';
      if (activeProjectId !== 'default' && msg.toLowerCase().includes('unknown project')) {
        switchProject('default');
        return;
      }
      setError(msg);
    } finally {
      if (showFeedback) setSyncing(false);
    }
  };

  const loadImagesFromPath = async (pickedPath: string, isSingleFile = false) => {
    try {
      const res = await api.images('output', pickedPath, 2000, 0);
      setImgRoot('output');
      setImageEntries(res.items);
      setImgHasMore(isSingleFile ? false : Boolean(res.has_more));
      setSelectedImages(res.items.map((i) => i.relative_path));
      setImgSourceLabel(pickedPath);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to load selected path');
    }
  };

  const browseImagesWithDockerFallback = async (mode: 'folder' | 'file', title: string) => {
    setError(null);
    try {
      const picked = mode === 'file' ? await api.pickFile(title) : await api.pickFolder(title);
      if (picked.native_unavailable) {
        setGlobalBrowseModal({
          open: true,
          mode,
          title,
          initialRoot: 'output',
          onSelect: (p) => loadImagesFromPath(p, mode === 'file'),
        });
      } else if (!picked.cancelled && picked.path) {
        await loadImagesFromPath(picked.path, mode === 'file');
      }
    } catch {
      setGlobalBrowseModal({
        open: true,
        mode,
        title,
        initialRoot: 'output',
        onSelect: (p) => loadImagesFromPath(p, mode === 'file'),
      });
    }
  };

  const refreshAuthStatus = async () => {
    try {
      const st = await api.authStatus();
      setAuthMode(st.auth_mode);
      setServerMode(st.server_mode || 'local');
      setAuthInitialized(st.initialized);
      setRequiresLogin(st.requires_login);
      setCurrentUser(st.user);
    } catch {
      setAuthMode('off');
      setServerMode('local');
      setRequiresLogin(false);
    } finally {
      setAuthChecked(true);
    }
  };

  useEffect(() => {
    refreshAuthStatus();
  }, []);

  useEffect(() => {
    if (!authChecked || requiresLogin) return;
    setApiActiveProject(activeProjectId);
    loadAll();
    const timer = setInterval(() => {
      api.jobs().then((j) => setJobs(j.items)).catch(() => {});
    }, 3000);
    return () => clearInterval(timer);
  }, [activeProjectId, authChecked, requiresLogin]);

  useEffect(() => {
    const stem = selected[0] ? selected[0].split('/').pop()!.replace(/\.[^.]+$/, '') : 'sample_clip';
    api
      .previewNames({
        source_stem: stem,
        count: 4,
        naming: { prefix, suffix: '', zero_pad: zeroPad, start_index: 0, include_source_stem: true, image_format: imageFormat },
      })
      .then((res) => setNamePreview(res.samples))
      .catch(() => {});
  }, [selected, prefix, zeroPad, imageFormat]);

  useEffect(() => {
    if (tab === 'dashboard') {
      api.v3Projects().then((pr) => setProjects(pr.items)).catch(() => {});
      api.sources().then((s) => setSources(s.items)).catch(() => {});
      api.images(imgRoot).then((imgs) => setImageEntries(imgs.items)).catch(() => {});
    }
    if (tab === 'image' || tab === 'dataset' || tab === 'pipelines') {
      api.images(imgRoot).then((res) => {
        setImageEntries(res.items);
        setSelectedImages(res.items.slice(0, 30).map((i) => i.relative_path));
      }).catch(() => {});
    }
    if (tab === 'segmentation') api.models().then((res) => setModels(res.models)).catch(() => {});
    if (tab === 'auto_depth' || tab === 'auto_detect') {
      api.depthModels().then((res) => setDepthModels(res.models)).catch(() => {});
      api.detectionModels().then((res) => setDetModels(res.models)).catch(() => {});
    }
    if (tab === 'conversion') api.conversionCapabilities().then((res) => { setConvCaps(res.capabilities); setConvMatrix(res.supported_matrix || []); }).catch(() => {});
    if (tab === 'copilot') api.mcpManifest().then((res) => setMcpInfo(res)).catch(() => {});
  }, [tab, imgRoot, activeProjectId]);

  const handleExtractSyncedHardFrame = async () => {
    if (!cmpRawVideo) return;
    setError(null);
    const ts = predVideoRef.current?.currentTime ?? rawVideoRef.current?.currentTime ?? 0;
    try {
      const res = await api.extractHardFrame({
        raw_root_alias: 'input',
        raw_relative_path: cmpRawVideo,
        pred_root_alias: cmpPredRoot,
        pred_relative_path: cmpPredVideo || null,
        timestamp_seconds: ts,
        output_root_alias: 'output',
        output_folder_name: cmpFolder.trim() || 'hard_frames_raw',
        pred_output_folder_name: cmpPredOutFolder.trim() || 'hard_frames_seg',
        prefix: cmpPrefix,
        image_format: cmpFormat,
        failure_reason: cmpReason,
      });
      setCmpExtracted((prev) => [res.record, ...prev]);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Hard-frame extraction failed');
    }
  };

  useEffect(() => {
    if (tab !== 'extract' || videoSubTab !== 'compare') return;
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
      const step = 1 / 30;
      if (e.key === 'ArrowRight') {
        e.preventDefault();
        const nextT = (predVideoRef.current?.currentTime ?? rawVideoRef.current?.currentTime ?? 0) + step;
        if (predVideoRef.current) predVideoRef.current.currentTime = nextT;
        if (rawVideoRef.current) rawVideoRef.current.currentTime = nextT;
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        const prevT = Math.max(0, (predVideoRef.current?.currentTime ?? rawVideoRef.current?.currentTime ?? 0) - step);
        if (predVideoRef.current) predVideoRef.current.currentTime = prevT;
        if (rawVideoRef.current) rawVideoRef.current.currentTime = prevT;
      } else if (e.key.toLowerCase() === 'e' || e.key.toLowerCase() === 'f') {
        e.preventDefault();
        handleExtractSyncedHardFrame();
      } else if (e.key === ' ') {
        e.preventDefault();
        if (predVideoRef.current) {
          if (predVideoRef.current.paused) {
            predVideoRef.current.play().catch(() => {});
            rawVideoRef.current?.play().catch(() => {});
          } else {
            predVideoRef.current.pause();
            rawVideoRef.current?.pause();
          }
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [tab, videoSubTab, cmpRawVideo, cmpPredVideo, cmpFolder, cmpPredOutFolder, cmpPrefix, cmpFormat, cmpReason]);

  const applyPreset = (preset: { operation: string; config: Record<string, unknown> }) => {
    const c = preset.config;
    if (preset.operation === 'video.extract') {
      if (c.mode === 'every_nth' || c.mode === 'fps') setMode(c.mode);
      if (typeof c.every_nth === 'number') setEveryNth(c.every_nth);
      if (typeof c.target_fps === 'number') setTargetFps(c.target_fps);
      if (c.image_format === 'jpg' || c.image_format === 'png' || c.image_format === 'webp') setImageFormat(c.image_format);
    } else if (preset.operation === 'image.transform') {
      if (c.resize_mode === 'none' || c.resize_mode === 'exact' || c.resize_mode === 'fit' || c.resize_mode === 'letterbox') setImgResizeMode(c.resize_mode);
      if (typeof c.width === 'number') setImgWidth(c.width);
      if (typeof c.height === 'number') setImgHeight(c.height);
      if (c.output_format === 'jpg' || c.output_format === 'png' || c.output_format === 'webp') setImgFormat(c.output_format);
    }
  };

  const handleSubmitVideo = async () => {
    if (selected.length === 0) return setError('Select at least one video first.');
    setSubmitting(true);
    setError(null);
    try {
      const created = await api.submitJob({
        operation: 'video.extract',
        input_root_alias: 'input',
        output_root_alias: 'output',
        output_relative_dir: outputDir.trim() || 'dataset_run_01',
        source_paths: selected,
        mode,
        every_nth: everyNth,
        target_fps: targetFps,
        offset: 0,
        merge_into_single_folder: videoMergeSingleFolder,
        naming: { prefix, suffix: '', zero_pad: zeroPad, start_index: 0, include_source_stem: true, image_format: imageFormat },
      });
      setActiveVideoJobId(created.job.id);
      setJobs((await api.jobs()).items);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to submit job');
    } finally {
      setSubmitting(false);
    }
  };

  const handleSubmitImage = async () => {
    if (selectedImages.length === 0) return setError('Select at least one image first.');
    setSubmitting(true);
    setError(null);
    try {
      const created = await api.submitJob({
        operation: 'image.transform',
        input_root_alias: imgRoot,
        output_root_alias: 'output',
        output_relative_dir: imgOutputDir.trim() || 'image_studio_run_01',
        source_paths: selectedImages,
        resize_mode: imgResizeMode,
        width: imgResizeMode === 'none' ? null : imgWidth,
        height: imgResizeMode === 'none' ? null : imgHeight,
        rotate_deg: imgRotate,
        flip_horizontal: imgFlipH,
        flip_vertical: imgFlipV,
        color_mode: imgColor,
        output_format: imgFormat,
        quality: 90,
      });
      setActiveImageJobId(created.job.id);
      setJobs((await api.jobs()).items);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to submit image job');
    } finally {
      setSubmitting(false);
    }
  };

  const activeVideoJob = activeVideoJobId ? jobs.find((j) => j.id === activeVideoJobId) || null : null;
  const activeImageJob = activeImageJobId ? jobs.find((j) => j.id === activeImageJobId) || null : null;

  useEffect(() => {
    if (imgPreviewIndex === null) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setImgPreviewIndex(null);
      else if (e.key === 'ArrowRight') setImgPreviewIndex((idx) => (idx === null ? null : Math.min(imageEntries.length - 1, idx + 1)));
      else if (e.key === 'ArrowLeft') setImgPreviewIndex((idx) => (idx === null ? null : Math.max(0, idx - 1)));
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [imgPreviewIndex, imageEntries.length]);

  const completedJobsCount = jobs.filter((j) => j.status === 'completed').length;

  useEffect(() => {
    if (tab !== 'live_inference' && tab !== 'integrations' && tab !== 'auto_depth' && tab !== 'auto_detect' && tab !== 'conversion') return;
    api.inferenceModels().then((r) => {
      setInfModels(r.models);
      setInfConfigs(r.configs || []);
    }).catch(() => {});
    api.inferenceRuns().then((r) => {
      setInfRuns(r.runs);
      if (r.runs.length > 0 && !infActiveRun) setInfActiveRun(r.runs[0]);
      if (r.runs.length > 0 && !mlfRunId) setMlfRunId(r.runs[0].run_id);
    }).catch(() => {});
    if (!infSelectedVideo && sources.length > 0) {
      setInfSelectedVideo(sources[0].relative_path);
    }
  }, [tab, sources, activeProjectId]);

  const navGroups: { label: string; items: { id: Tab; title: string; icon: typeof Film; badge?: string }[] }[] = [
    {
      label: 'Workspace',
      items: [{ id: 'dashboard', title: 'Overview', icon: LayoutDashboard }],
    },
    {
      label: 'Data Engine',
      items: [
        { id: 'scale_explorer', title: 'Dataset Catalog', icon: HardDrive, badge: '1M+' },
        { id: 'versioning_v3', title: 'Versioning & VCS', icon: GitBranch, badge: 'VCS' },
        { id: 'similarity_oneshot_v3', title: 'Embeddings & 1-Shot', icon: Sparkles, badge: 'VLM' },
        { id: 'frontier_lab_v3', title: 'Data Curation & SFT', icon: Database, badge: 'SFT' },
        { id: 'extract', title: 'Video Studio', icon: Film, badge: String(sources.length) },
        { id: 'image', title: 'Image Studio', icon: ImageIcon, badge: String(imageEntries.length) },
        { id: 'dataset', title: 'Dataset & QC', icon: Database },
        { id: 'pipelines', title: 'Pipelines & Files', icon: GitBranch },
      ],
    },
    {
      label: 'AI & Deployment',
      items: [
        { id: 'segmentation', title: 'Auto Segment', icon: Scan },
        { id: 'auto_depth', title: 'Auto Depth', icon: Layers },
        { id: 'auto_detect', title: 'Auto Detect', icon: Sparkles },
        { id: 'live_inference', title: 'Live Inference & Metrics', icon: Play, badge: infRuns.length ? String(infRuns.length) : undefined },
        { id: 'tide_eval', title: 'Model Evaluation', icon: ShieldCheck },
        { id: 'production_blueprint', title: 'Production Blueprint Lab', icon: Activity, badge: 'SOTA' },
        { id: 'conversion', title: 'Conversion Studio', icon: Wrench },
      ],
    },
    {
      label: 'Operations',
      items: [
        { id: 'review_train_hub', title: 'Review, Train & Plugins', icon: ShieldCheck, badge: 'Team' },
        { id: 'copilot', title: 'Agent & MCP', icon: Code2 },
        { id: 'integrations', title: 'Integrations Hub', icon: HardDrive },
        { id: 'jobs', title: 'Jobs & Gallery', icon: Activity, badge: String(jobs.length) },
      ],
    },
    {
      label: 'Experimental',
      items: [
        { id: 'spatial_3d_lab', title: '3D Spatial & Ray Cluster', icon: Layers, badge: '3D · Exp' },
      ],
    },
  ];

  const tabTitles: Record<Tab, { title: string; subtitle: string }> = {
    dashboard: { title: 'Workspace Overview', subtitle: 'Manage isolated local projects and open studio workflows inside each project.' },
    scale_explorer: { title: 'Dataset Catalog (1M+)', subtitle: 'Indexed keyset-paginated catalog, virtualized grid, cached WebP thumbnails, S3 mounts & streaming batch jobs.' },
    versioning_v3: { title: 'Dataset & Pipeline Versioning', subtitle: 'Independent train/val/test split versioning, Git-style Dataset VCS, multi-camera episodes & pipeline DAG rollback.' },
    similarity_oneshot_v3: { title: 'Embeddings & One-Shot Labeling', subtitle: 'Embedding-based similarity search, cross-split leakage matrix, and One-/Few-Shot Proposer + VLM Judge -> RF-DETR/YOLO export.' },
    frontier_lab_v3: { title: 'Data Curation, Shards & Post-Training', subtitle: 'WebDataset .tar sharding, motion-gated & SemDeDup curation, PII redaction, mixtures, post-training audits, and SFT / RLHF / GRPO packaging.' },
    extract: { title: 'Video Studio', subtitle: 'Extract frames or compare raw vs. predicted videos side-by-side.' },
    image: { title: 'Image Studio', subtitle: 'Visual batch image transforms with exact inverse-coordinate provenance.' },
    dataset: { title: 'Dataset Builder & QC', subtitle: 'Source-grouped train/val/test splits, blur/duplicate QC, Dataset Doctor, visual similarity & SQL exports.' },
    pipelines: { title: 'Pipelines & Safe File Manager', subtitle: 'Chain multi-stage workflows or execute collision-checked batch renames.' },
    segmentation: { title: 'Auto Segment & Label Studio Export', subtitle: 'Automatic segmentation on images or videos with polygon controls, overlays, and Label Studio export.' },
    auto_depth: { title: 'Auto Depth', subtitle: 'Generate 16-bit lossless depth maps and colorized previews using Depth Anything V2 (Relative & Metric).' },
    auto_detect: { title: 'Auto Detect', subtitle: 'Automatic bounding-box detection using Grounding DINO or RT-DETR-Large on images or videos, plus COCO/YOLO/Label Studio export.' },
    live_inference: { title: 'Live Video Inference & MLflow-Style Metrics', subtitle: 'Load local trained weights, run video inference, and compare runs with latency & confidence telemetry.' },
    tide_eval: { title: 'Multi-Task Model Evaluation & Safe RSI', subtitle: 'Evaluate Object Detection (TIDE + Safe RSI), Segmentation (mIoU/Dice), Depth (AbsRel/RMSE/δ), and Classification (Top-1/5 & F1).' },
    production_blueprint: { title: 'Production CV Blueprint Lab (Inference-Only SOTA)', subtitle: 'Smart Splitting v2, Golden Slices, Temperature Scaling, Multi-Label SLA Thresholds, SAHI+WBF, OBB Aug, Panoptic PQ, Static INT8 Mixed PTQ, OCR Deskew/Checksum, VLM Schema/Count Audit, 3D Calib/Kalman & Shadow Mode.' },
    conversion: { title: 'Conversion Studio', subtitle: 'PyTorch → ONNX / TorchScript / CoreML conversion with compatibility validation and ONNX Runtime verification.' },
    copilot: { title: 'OcuCycle Agent & MCP', subtitle: 'Connect open-weight local LLMs (Ollama/vLLM) or OpenAI/Gemini APIs to plan and execute MCP workflows.' },
    review_train_hub: { title: 'Team Review, External Training & Plugins', subtitle: 'Maker-Checker review queues with Cohen’s κ consensus, closed-loop external training dispatchers, and sandboxed @ocucycle_operator Python plugins.' },
    spatial_3d_lab: { title: 'Experimental 3D Spatial, MCAP & Ray Cluster', subtitle: 'Hardware-accelerated WebGL2 LiDAR/cuboid viewer (.pcd/.ply/.las), bounded MCAP/ROS2/nuScenes/Waymo ring-buffer streaming, BEV projections & Ray multi-node compute.' },
    integrations: { title: 'Integrations Hub', subtitle: 'Connect MinIO/S3 buckets, push polygons directly to Label Studio, sync runs to MLflow, and export to SQL databases.' },
    jobs: { title: 'Jobs & Artifact Gallery', subtitle: 'Durable background job queue with live status, cancel/retry, and visual output inspection.' },
  };

  const tabDocSections: Record<Tab, string> = {
    dashboard: 'workspaces-projects',
    scale_explorer: 'dataset-catalog',
    versioning_v3: 'dataset-versioning',
    similarity_oneshot_v3: 'embeddings-oneshot',
    frontier_lab_v3: 'curation-post-training',
    extract: 'video-studio',
    image: 'image-studio',
    dataset: 'dataset-qc',
    pipelines: 'pipelines-files',
    segmentation: 'auto-segment',
    auto_depth: 'auto-depth',
    auto_detect: 'auto-detect',
    live_inference: 'live-inference',
    tide_eval: 'model-evaluation',
    production_blueprint: 'production-blueprint',
    conversion: 'conversion-studio',
    copilot: 'agent-mcp',
    review_train_hub: 'curation-post-training',
    spatial_3d_lab: 'dataset-catalog',
    integrations: 'integrations-jobs',
    jobs: 'integrations-jobs',
  };

  if (authChecked && requiresLogin) {
    return (
      <TeamLoginScreen
        initialized={authInitialized}
        onAuthenticated={async () => {
          await refreshAuthStatus();
        }}
      />
    );
  }

  return (
    <div className="flex h-screen overflow-hidden bg-[#F6F8FB] text-slate-900">
      {/* Executive Dark Sidebar (Collapsible) */}
      {!sidebarCollapsed && (
      <aside className="flex w-64 shrink-0 flex-col border-r border-slate-800/70 bg-[#0B0F19] text-slate-300">
        <div className="flex items-center gap-3 border-b border-slate-800/70 px-4 py-3.5">
          <div className="flex h-8 w-8 shrink-0 items-center justify-center">
            <OcuCycleLogo className="h-8 w-8" />
          </div>
          <div className="min-w-0">
            <div className="flex items-center gap-1.5">
              <span className="text-sm font-bold tracking-tight text-white">OcuCycle</span>
              <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[9px] font-semibold text-cyan-300">v4.1</span>
            </div>
            <div className="truncate text-[11px] font-medium text-slate-400">End-to-End CV Studio</div>
          </div>
        </div>

        <nav className="flex-1 space-y-5 overflow-y-auto px-2.5 py-4">
          {navGroups.map((group) => (
            <div key={group.label}>
              <div className="mb-1.5 px-2.5 text-[10px] font-semibold tracking-wider text-slate-500 uppercase">{group.label}</div>
              <div className="space-y-0.5">
                {group.items.map(({ id, title, icon: Icon, badge }) => {
                  const active = tab === id;
                  return (
                    <button
                      key={id}
                      onClick={() => setTab(id)}
                      className={`flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-2 text-left text-[12.5px] font-medium transition ${
                        active
                          ? 'bg-indigo-500/15 text-white ring-1 ring-indigo-400/30 shadow-2xs'
                          : 'text-slate-400 hover:bg-slate-800/60 hover:text-slate-100'
                      }`}
                    >
                      <span className="flex min-w-0 flex-1 items-center gap-2.5">
                        <Icon className={`h-4 w-4 shrink-0 ${active ? 'text-indigo-400' : 'text-slate-500'}`} />
                        <span className="truncate">{title}</span>
                      </span>
                      {badge && (
                        <span className={`shrink-0 rounded-md px-1.5 py-0.5 text-[10px] font-semibold tabular-nums ${active ? 'bg-indigo-500/25 text-indigo-200' : 'bg-slate-800/90 text-slate-400'}`}>
                          {badge}
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>
            </div>
          ))}
        </nav>

        <div className="border-t border-slate-800/70 p-3">
          <div className="rounded-xl bg-slate-900/80 p-3 ring-1 ring-slate-800/80">
            <div className="mb-1.5 flex items-center justify-between text-xs">
              <span className="font-medium text-slate-300">Engine Status</span>
              <span className={`inline-flex items-center gap-1.5 font-semibold ${ready ? 'text-emerald-400' : 'text-amber-400'}`}>
                <span className={`h-1.5 w-1.5 rounded-full ${ready ? 'bg-emerald-400' : 'bg-amber-400'}`} />
                {ready ? 'Online' : 'Checking'}
              </span>
            </div>
            <div title={deviceNote} className="flex items-center gap-1.5 text-[11px] text-slate-400">
              <Cpu className="h-3.5 w-3.5 shrink-0 text-slate-500" />
              <span className="truncate">{authMode !== 'off' ? 'Team RBAC · Safe Root I/O' : 'SQLite WAL · Safe Root I/O'}</span>
            </div>
          </div>
        </div>
      </aside>
      )}

      {/* Main Content Shell */}
      <div className="flex flex-1 flex-col overflow-hidden">
        {/* Clean Production Command Header */}
        <header className="flex h-14 shrink-0 items-center justify-between gap-4 border-b border-slate-200/80 bg-white/95 px-5 backdrop-blur">
          <div className="flex min-w-0 items-center gap-2 text-sm">
            <button
              type="button"
              onClick={() => setSidebarCollapsed((c) => !c)}
              title={sidebarCollapsed ? 'Show Navigation Sidebar' : 'Hide Navigation Sidebar'}
              aria-label={sidebarCollapsed ? 'Show Sidebar' : 'Hide Sidebar'}
              className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-slate-200 bg-white text-slate-600 transition hover:bg-slate-50 hover:text-slate-900"
            >
              {sidebarCollapsed ? <PanelLeftOpen className="h-4 w-4" /> : <PanelLeftClose className="h-4 w-4" />}
            </button>
            <div className="flex items-center gap-1 rounded-lg border border-slate-200 bg-slate-50/80 p-0.5">
              <select
                value={activeProjectId}
                onChange={(e) => {
                  switchProject(e.target.value);
                  setOverviewProjectOpened(true);
                }}
                aria-label="Active Project"
                title="Switch Isolated Project Workspace"
                className="max-w-[165px] rounded-md border-0 bg-transparent px-2 py-1 text-xs font-semibold text-slate-800 focus:outline-none"
              >
                {projects.length === 0 ? (
                  <option value="default">Default Workspace</option>
                ) : (
                  projects.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name}
                    </option>
                  ))
                )}
              </select>
              <button
                type="button"
                onClick={() => setNewProjectOpen(true)}
                title="Create New Isolated Project"
                className="inline-flex h-6 w-6 items-center justify-center rounded-md bg-white text-xs font-bold text-slate-600 shadow-2xs hover:bg-indigo-50 hover:text-indigo-700"
              >
                <Plus className="h-3.5 w-3.5" />
              </button>
            </div>
            <ChevronRight className="h-3.5 w-3.5 shrink-0 text-slate-300" />
            <span className="truncate font-semibold text-slate-900">{tabTitles[tab].title}</span>
            <InfoTooltip
              title={tabTitles[tab].title}
              body={tabTitles[tab].subtitle}
              docSection={tabDocSections[tab]}
            />
          </div>

          <div className="flex shrink-0 items-center gap-2">
            <button
              onClick={() => setChatDrawerOpen((v) => !v)}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                chatDrawerOpen
                  ? 'bg-indigo-600 text-white shadow-xs'
                  : 'bg-indigo-50 text-indigo-700 hover:bg-indigo-100'
              }`}
            >
              <Sparkles className="h-3.5 w-3.5" />
              {chatDrawerOpen ? 'Close Agent' : 'Ask Agent'}
            </button>
            <button
              type="button"
              onClick={() => setTeamModalOpen(true)}
              title="Team Collaboration, Project RBAC & Personal API Keys"
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-50"
            >
              <Users className="h-3.5 w-3.5 text-indigo-600" />
              <span className="max-w-[100px] truncate">{currentUser ? currentUser.username : 'Team'}</span>
            </button>
            <a
              href={`/docs-portal/docs.html#${tabDocSections[tab]}`}
              target="_blank"
              rel="noreferrer"
              title="Open Full OcuCycle Documentation"
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-50"
            >
              <Bookmark className="h-3.5 w-3.5 text-indigo-600" /> Docs
            </a>
            <select
              value={theme}
              onChange={(e) => setTheme(e.target.value as 'system' | 'light' | 'dark')}
              aria-label="Theme"
              className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700"
            >
              <option value="system">System</option>
              <option value="dark">Dark</option>
              <option value="light">Light</option>
            </select>
            <button
              type="button"
              title="Export Diagnostic Logs"
              onClick={async () => {
                try {
                  const res = await fetch('/api/v1/diagnostics/logs/export');
                  if (!res.ok) throw new Error(`HTTP ${res.status}`);
                  const text = await res.text();
                  const blob = new Blob([text], { type: 'text/plain;charset=utf-8' });
                  const url = URL.createObjectURL(blob);
                  const a = document.createElement('a');
                  a.href = url;
                  a.download = 'ocucycle_diagnostics.log';
                  document.body.appendChild(a);
                  a.click();
                  a.remove();
                  URL.revokeObjectURL(url);
                } catch (err) {
                  setError(`Export logs failed: ${String(err)}`);
                }
              }}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-50"
            >
              <Download className="h-3.5 w-3.5 text-slate-500" /> Logs
            </button>
            <button
              type="button"
              disabled={syncing}
              title="Refresh Workspace State"
              onClick={() => loadAll(true)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-50 disabled:opacity-60"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${syncing ? 'animate-spin text-indigo-600' : 'text-slate-500'}`} />
              {syncing ? 'Syncing' : syncBadge ? 'Synced ✓' : 'Sync'}
            </button>
          </div>
        </header>

        {/* Scrollable Workspace Body — full-width responsive canvas with zero wasted margins */}
        <main className="flex-1 overflow-y-auto px-4 py-5 sm:px-6">
          <div className="mx-auto w-full max-w-[2200px] space-y-5">
            {error && (
              <div className="flex items-center justify-between rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
                <span>{error}</span>
                <button onClick={() => setError(null)} className="text-xs font-semibold underline">Dismiss</button>
              </div>
            )}
            {relocateNotice && (
              <div className="flex items-center justify-between rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-3 text-xs font-medium text-emerald-800">
                <span>{relocateNotice}</span>
                <button onClick={() => setRelocateNotice(null)} className="text-xs font-semibold underline">Dismiss</button>
              </div>
            )}

            {/* V3 SCALE EXPLORER */}
            {tab === 'scale_explorer' && (
              <ScaleExplorerV3
                key={`${activeProjectId}-${projectRelocateTick}`}
                projectId={activeProjectId}
                projectName={projects.find((p) => p.id === activeProjectId)?.name || 'Default Workspace'}
                drilldownFilter={catalogDrilldown}
                onClearDrilldown={() => setCatalogDrilldown(null)}
                onJobSubmitted={() => {
                  api.jobs().then((j) => setJobs(j.items)).catch(() => {});
                  api.v3Projects().then((pr) => setProjects(pr.items)).catch(() => {});
                }}
                onError={(msg) => setError(msg)}
              />
            )}

            {/* V3 PHASE 3B: DATASET & PIPELINE VERSIONING HUB */}
            {tab === 'versioning_v3' && (
              <VersioningHubV3
                projectId={activeProjectId}
                projectName={projects.find((p) => p.id === activeProjectId)?.name || 'Default Workspace'}
                onError={(msg) => setError(msg)}
              />
            )}

            {/* V3 PHASE 3C: EMBEDDING SIMILARITY & ONE-SHOT VLM */}
            {tab === 'similarity_oneshot_v3' && (
              <SimilarityAndOneShotV3
                projectId={activeProjectId}
                projectName={projects.find((p) => p.id === activeProjectId)?.name || 'Default Workspace'}
                onInspectSlice={(slice) => {
                  setCatalogDrilldown(slice);
                  setTab('scale_explorer');
                }}
                onJobSubmitted={() => api.jobs().then((j) => setJobs(j.items)).catch(() => {})}
                onError={(msg) => setError(msg)}
              />
            )}

            {/* V3.5 FRONTIER LAB: SHARDS, MOTION-GATED, SEMDEDUP, PII, MIXTURES, DPO ARENA & POST-TRAINING AUDITS */}
            {tab === 'frontier_lab_v3' && (
              <FrontierLabV3
                projectId={activeProjectId}
                projectName={activeProjectName}
                videos={sources}
                images={imageEntries}
                onError={(msg) => setError(msg)}
              />
            )}

            {/* PRODUCTION CV BLUEPRINT LAB: ALL 12 INFERENCE-ONLY SOTA ENGINES */}
            {tab === 'production_blueprint' && (
              <ProductionBlueprintPanel
                projectId={activeProjectId}
                projectName={activeProjectName}
                onError={(msg) => setError(msg)}
                onOpenReviewQueue={() => setTab('review_train_hub')}
              />
            )}

            {/* STAGE 3: MAKER-CHECKER TEAM REVIEW, EXTERNAL TRAINING LOOP & SANDBOXED PLUGINS */}
            {tab === 'review_train_hub' && (
              <TeamReviewAndTrainingHub
                projectId={activeProjectId}
                projectName={activeProjectName}
                onInspectSlice={(slice) => {
                  setCatalogDrilldown(slice);
                  setTab('scale_explorer');
                }}
                onJobSubmitted={() => api.jobs().then((j) => setJobs(j.items)).catch(() => {})}
                onError={(msg) => setError(msg)}
              />
            )}

            {/* STAGE 4 (EXPERIMENTAL): WEBGL2 3D SPATIAL, MCAP RING BUFFER & MULTI-NODE RAY CLUSTER */}
            {tab === 'spatial_3d_lab' && (
              <Spatial3DLab
                projectId={activeProjectId}
                projectName={activeProjectName}
                onError={(msg) => setError(msg)}
              />
            )}

            {/* DASHBOARD OVERVIEW — Projects first; Quick-Launch Workflows appear ONLY after opening a project */}
            {tab === 'dashboard' && (() => {
              const totalVideos = projects.reduce((acc, p) => acc + (p.video_count || 0), 0);
              const totalImages = projects.reduce((acc, p) => acc + (p.image_count || 0), 0);
              const totalJobs = projects.reduce((acc, p) => acc + (p.jobs_count || 0), 0);
              const totalRuns = projects.reduce((acc, p) => acc + (p.inference_runs_count || 0), 0);
              const q = projectFilter.trim().toLowerCase();
              const filteredProjects = q
                ? projects.filter(
                    (p) =>
                      p.name.toLowerCase().includes(q) ||
                      (p.description || '').toLowerCase().includes(q) ||
                      (p.root_dir || '').toLowerCase().includes(q)
                  )
                : projects;

              return (
              <div className="space-y-6">
                {overviewProjectOpened ? (
                  <div className="space-y-6">
                    {/* Opened Project Workspace Banner */}
                    <section className="rounded-2xl border border-slate-200/90 bg-white p-6 shadow-xs">
                      <div className="flex flex-wrap items-start justify-between gap-4">
                        <div className="flex items-start gap-3.5 min-w-0">
                          <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl bg-indigo-600 text-white shadow-sm">
                            <FolderOpen className="h-5 w-5" />
                          </div>
                          <div className="min-w-0">
                            <div className="flex flex-wrap items-center gap-2">
                              <h2 className="truncate text-lg font-bold tracking-tight text-slate-900">{activeProjectName}</h2>
                              <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-50 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-700 ring-1 ring-emerald-200">
                                <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
                                Active Workspace
                              </span>
                            </div>
                            <p className="mt-1 truncate font-mono text-xs text-slate-500" title={activeProject?.root_dir || activeProject?.output_root_path}>
                              {activeProject?.root_dir || activeProject?.output_root_path || activeProjectRootLabel}
                            </p>
                          </div>
                        </div>
                        <div className="flex flex-wrap items-center gap-2">
                          {activeProject && (
                            <button
                              type="button"
                              onClick={() => {
                                setRelocateProject(activeProject);
                                setRelocateRootDir(activeProject.root_dir || '');
                                setRelocateMode('point_only');
                              }}
                              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 transition hover:bg-slate-50"
                            >
                              <FolderOpen className="h-3.5 w-3.5 text-indigo-600" /> Change Path
                            </button>
                          )}
                          <button
                            type="button"
                            onClick={() => setOverviewProjectOpened(false)}
                            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 transition hover:bg-slate-50"
                          >
                            <ChevronLeft className="h-3.5 w-3.5" /> All Projects
                          </button>
                          <button
                            type="button"
                            onClick={() => setNewProjectOpen(true)}
                            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white shadow-xs transition hover:bg-indigo-700"
                          >
                            <Plus className="h-3.5 w-3.5" /> New Project
                          </button>
                        </div>
                      </div>

                      <div className="mt-5 grid grid-cols-2 gap-3 sm:grid-cols-4">
                        {[
                          { label: 'Videos', value: (activeProject?.video_count ?? sources.length).toLocaleString(), sub: 'input/' },
                          { label: 'Images', value: (activeProject?.image_count ?? imageEntries.length).toLocaleString(), sub: 'output/' },
                          { label: 'Durable Jobs', value: (activeProject?.jobs_count ?? jobs.length).toLocaleString(), sub: 'SQLite WAL' },
                          { label: 'Inference Runs', value: (activeProject?.inference_runs_count ?? infRuns.length).toLocaleString(), sub: 'Telemetry' },
                        ].map((stat) => (
                          <div key={stat.label} className="rounded-xl border border-slate-100 bg-slate-50/80 px-4 py-3">
                            <div className="text-[11px] font-medium text-slate-500">{stat.label}</div>
                            <div className="mt-1 flex items-baseline justify-between gap-2">
                              <span className="text-lg font-bold tracking-tight text-slate-900 tabular-nums">{stat.value}</span>
                              <span className="font-mono text-[10px] text-slate-400">{stat.sub}</span>
                            </div>
                          </div>
                        ))}
                      </div>
                    </section>

                    {/* Quick-Launch Workflows inside the Opened Project */}
                    <div>
                      <div className="mb-3 flex items-center justify-between">
                        <h3 className="text-xs font-semibold tracking-wider text-slate-500 uppercase">Quick-Launch Studios</h3>
                        <a
                          href="/docs-portal/docs.html#workspaces-projects"
                          target="_blank"
                          rel="noreferrer"
                          className="text-xs font-medium text-indigo-600 hover:underline"
                        >
                          Workspace Guide ↗
                        </a>
                      </div>
                      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                        {[
                          { id: 'extract' as Tab, title: 'Video Studio', desc: 'Batch extract frames by Nth frame or FPS, or review model predictions side-by-side.', icon: Film, tag: 'Data Engine' },
                          { id: 'image' as Tab, title: 'Image Studio', desc: 'Scroll all images, inspect details, and apply letterbox, resize, crop, or WebP transforms.', icon: ImageIcon, tag: 'Data Engine' },
                          { id: 'dataset' as Tab, title: 'Dataset & Quality Control', desc: 'Split train/val/test, audit blur & Dataset Doctor issues, find visual duplicates, or export SQL.', icon: Database, tag: 'Curation' },
                          { id: 'scale_explorer' as Tab, title: 'Dataset Catalog (1M+)', desc: 'Browse million-scale datasets with keyset pagination, 720p proxies, and virtual S3 mounts.', icon: HardDrive, tag: 'Scale' },
                          { id: 'segmentation' as Tab, title: 'Auto Segment & Label', desc: 'Generate masks & polygon JSON on images or videos with SAM 2, SAM 3, or DINOv3 + SAM 2.', icon: Scan, tag: 'AI Studio' },
                          { id: 'live_inference' as Tab, title: 'Live Inference & Metrics', desc: 'Run custom checkpoints on video with overlays, MLflow telemetry charts, and run history.', icon: Play, tag: 'Evaluation' },
                        ].map((card) => (
                          <button
                            key={card.id}
                            onClick={() => setTab(card.id)}
                            className="group flex flex-col justify-between rounded-2xl border border-slate-200/90 bg-white p-5 text-left shadow-2xs transition hover:-translate-y-0.5 hover:border-indigo-300 hover:shadow-md"
                          >
                            <div>
                              <div className="mb-3.5 flex items-center justify-between">
                                <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-slate-900 text-white transition group-hover:bg-indigo-600">
                                  <card.icon className="h-5 w-5" />
                                </div>
                                <span className="rounded-md bg-slate-100 px-2 py-0.5 text-[10px] font-semibold text-slate-500">
                                  {card.tag}
                                </span>
                              </div>
                              <div className="text-sm font-semibold text-slate-900">{card.title}</div>
                              <p className="mt-1 text-xs leading-relaxed text-slate-500">{card.desc}</p>
                            </div>
                            <div className="mt-4 inline-flex items-center gap-1 text-xs font-semibold text-indigo-600">
                              Open Studio <ArrowRight className="h-3.5 w-3.5 transition group-hover:translate-x-0.5" />
                            </div>
                          </button>
                        ))}
                      </div>
                    </div>
                  </div>
                ) : (
                /* Locally Hosted Isolated Projects (Homepage Default View) */
                <div className="space-y-6">
                  {/* Production Workspace Header & Aggregate Strip */}
                  <section className="rounded-2xl border border-slate-200/90 bg-white p-6 shadow-xs">
                    <div className="flex flex-wrap items-center justify-between gap-4">
                      <div className="flex items-center gap-3.5">
                        <OcuCycleLogo className="h-10 w-10 shrink-0" />
                        <div>
                          <div className="flex items-center gap-2">
                            <h2 className="text-lg font-bold tracking-tight text-slate-900">Local Workspaces</h2>
                            <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-[11px] font-semibold text-slate-600 tabular-nums">
                              {projects.length || 1} {projects.length === 1 ? 'project' : 'projects'}
                            </span>
                          </div>
                          <p className="mt-0.5 text-xs text-slate-500">
                            Every project isolates its own root directory, videos, frames, datasets, version history, and inference runs on disk.
                          </p>
                        </div>
                      </div>
                      <div className="flex flex-wrap items-center gap-2.5">
                        <input
                          type="search"
                          value={projectFilter}
                          onChange={(e) => setProjectFilter(e.target.value)}
                          placeholder="Filter projects..."
                          className="w-48 rounded-lg border border-slate-200 bg-slate-50/70 px-3 py-1.5 text-xs text-slate-800 placeholder:text-slate-400 focus:border-indigo-400 focus:bg-white focus:outline-none"
                        />
                        <button
                          type="button"
                          onClick={() => setNewProjectOpen(true)}
                          className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white shadow-xs transition hover:bg-indigo-700"
                        >
                          <Plus className="h-3.5 w-3.5" />
                          New Project
                        </button>
                      </div>
                    </div>

                    <div className="mt-5 grid grid-cols-2 gap-3 border-t border-slate-100 pt-4 sm:grid-cols-4">
                      <div className="rounded-xl bg-slate-50/80 px-3.5 py-2.5">
                        <div className="text-[11px] font-medium text-slate-500">Total Videos</div>
                        <div className="mt-0.5 text-base font-bold text-slate-900 tabular-nums">{totalVideos.toLocaleString()}</div>
                      </div>
                      <div className="rounded-xl bg-slate-50/80 px-3.5 py-2.5">
                        <div className="text-[11px] font-medium text-slate-500">Total Images</div>
                        <div className="mt-0.5 text-base font-bold text-slate-900 tabular-nums">{totalImages.toLocaleString()}</div>
                      </div>
                      <div className="rounded-xl bg-slate-50/80 px-3.5 py-2.5">
                        <div className="text-[11px] font-medium text-slate-500">Durable Jobs</div>
                        <div className="mt-0.5 text-base font-bold text-slate-900 tabular-nums">{totalJobs.toLocaleString()}</div>
                      </div>
                      <div className="rounded-xl bg-slate-50/80 px-3.5 py-2.5">
                        <div className="text-[11px] font-medium text-slate-500">Inference Runs</div>
                        <div className="mt-0.5 text-base font-bold text-slate-900 tabular-nums">{totalRuns.toLocaleString()}</div>
                      </div>
                    </div>
                  </section>

                  <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                    {filteredProjects.map((proj) => {
                      const isActive = proj.id === activeProjectId;
                      const relLocation = proj.root_dir || (proj.is_default ? 'data/' : `projects/${proj.slug}/`);
                      return (
                        <div
                          key={proj.id}
                          onClick={() => {
                            if (!isActive) switchProject(proj.id);
                          }}
                          className={`group relative flex flex-col justify-between rounded-2xl border p-5 transition duration-150 ${
                            isActive
                              ? 'border-indigo-400/90 bg-white ring-2 ring-indigo-500/15 shadow-sm'
                              : 'cursor-pointer border-slate-200/90 bg-white shadow-2xs hover:-translate-y-0.5 hover:border-indigo-300 hover:shadow-md'
                          }`}
                        >
                          <div>
                            <div className="flex items-start justify-between gap-2">
                              <div className="flex items-center gap-3 min-w-0">
                                <div
                                  className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-xl transition ${
                                    isActive
                                      ? 'bg-indigo-600 text-white shadow-xs'
                                      : 'bg-slate-100 text-slate-600 group-hover:bg-indigo-50 group-hover:text-indigo-600'
                                  }`}
                                >
                                  <FolderOpen className="h-4.5 w-4.5" />
                                </div>
                                <div className="min-w-0">
                                  <div className="truncate text-sm font-semibold text-slate-900">{proj.name}</div>
                                  <div className="mt-0.5 truncate font-mono text-[11px] text-slate-400" title={relLocation}>
                                    {relLocation}
                                  </div>
                                </div>
                              </div>
                              <div className="flex shrink-0 items-center gap-1">
                                {authMode !== 'off' && (
                                  <span
                                    title={
                                      proj.visibility === 'team_editor'
                                        ? 'Shared with team members (Editor access)'
                                        : proj.visibility === 'team_viewer'
                                        ? 'Shared with team members (Viewer access)'
                                        : 'Private project — visible only to invited members & admins'
                                    }
                                    className={`inline-flex items-center rounded-full px-2 py-0.5 text-[10px] font-semibold ring-1 ${
                                      proj.visibility === 'team_editor'
                                        ? 'bg-emerald-50 text-emerald-700 ring-emerald-200/80'
                                        : proj.visibility === 'team_viewer'
                                        ? 'bg-sky-50 text-sky-700 ring-sky-200/80'
                                        : 'bg-slate-100 text-slate-600 ring-slate-200/80'
                                    }`}
                                  >
                                    {proj.visibility === 'team_editor'
                                      ? 'Team · Editor'
                                      : proj.visibility === 'team_viewer'
                                      ? 'Team · Viewer'
                                      : 'Private'}
                                  </span>
                                )}
                                {isActive && (
                                  <span className="inline-flex items-center gap-1 rounded-full bg-indigo-50 px-2 py-0.5 text-[10px] font-semibold text-indigo-700 ring-1 ring-indigo-200/80">
                                    <span className="h-1.5 w-1.5 rounded-full bg-indigo-500" />
                                    Active
                                  </span>
                                )}
                                {!proj.is_default && (
                                  <button
                                    type="button"
                                    title={`Delete project ${proj.name}`}
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      handleDeleteProject(proj);
                                    }}
                                    className="rounded-md p-1 text-slate-400 transition hover:bg-rose-50 hover:text-rose-600"
                                  >
                                    <Trash2 className="h-3.5 w-3.5" />
                                  </button>
                                )}
                              </div>
                            </div>

                            <p className="mt-3 line-clamp-2 min-h-[2.25rem] text-xs leading-relaxed text-slate-500">
                              {proj.description || (proj.is_default ? 'Primary local root workspace (data/input & data/output).' : 'Isolated local project with dedicated input, output, jobs, and catalog.')}
                            </p>

                            <div className="mt-4 grid grid-cols-4 gap-2 rounded-xl border border-slate-100 bg-slate-50/80 px-2.5 py-2.5 text-center">
                              <div>
                                <div className="text-xs font-bold text-slate-900 tabular-nums">{proj.video_count.toLocaleString()}</div>
                                <div className="text-[10px] text-slate-500">Videos</div>
                              </div>
                              <div>
                                <div className="text-xs font-bold text-slate-900 tabular-nums">{proj.image_count.toLocaleString()}</div>
                                <div className="text-[10px] text-slate-500">Images</div>
                              </div>
                              <div>
                                <div className="text-xs font-bold text-slate-900 tabular-nums">{(proj.jobs_count ?? 0).toLocaleString()}</div>
                                <div className="text-[10px] text-slate-500">Jobs</div>
                              </div>
                              <div>
                                <div className="text-xs font-bold text-slate-900 tabular-nums">{(proj.inference_runs_count ?? 0).toLocaleString()}</div>
                                <div className="text-[10px] text-slate-500">Runs</div>
                              </div>
                            </div>
                          </div>

                          <div className="mt-4 flex items-center justify-between gap-2 border-t border-slate-100 pt-3.5">
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                if (!isActive) switchProject(proj.id);
                                setOverviewProjectOpened(true);
                              }}
                              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white shadow-2xs transition hover:bg-indigo-700"
                            >
                              Open Project <ArrowRight className="h-3.5 w-3.5" />
                            </button>
                            <div className="flex items-center gap-1.5">
                              <button
                                type="button"
                                title="Change project root folder (switch, move, or keep a copy)"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  setRelocateProject(proj);
                                  setRelocateRootDir(proj.root_dir || '');
                                  setRelocateMode('point_only');
                                }}
                                className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-[11px] font-medium text-slate-600 transition hover:bg-slate-50 hover:text-indigo-700"
                              >
                                Change Path
                              </button>
                              <button
                                type="button"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  switchProject(proj.id, 'scale_explorer');
                                }}
                                className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-[11px] font-medium text-slate-600 transition hover:bg-slate-50 hover:text-slate-900"
                              >
                                Catalog
                              </button>
                            </div>
                          </div>
                        </div>
                      );
                    })}

                    {/* Quick Create Project Card */}
                    <button
                      type="button"
                      onClick={() => setNewProjectOpen(true)}
                      className="flex min-h-[215px] flex-col items-center justify-center gap-2 rounded-2xl border border-dashed border-slate-300 bg-white/60 p-6 text-center transition hover:border-indigo-400 hover:bg-indigo-50/30"
                    >
                      <span className="flex h-10 w-10 items-center justify-center rounded-xl bg-slate-100 text-slate-500">
                        <Plus className="h-5 w-5" />
                      </span>
                      <span className="text-sm font-semibold text-slate-800">Create New Project</span>
                      <span className="max-w-[220px] text-xs text-slate-500">
                        Bind a local folder for isolated videos, frames, datasets, and runs.
                      </span>
                    </button>
                  </div>
                </div>
                )}
              </div>
              );
            })()}

            {/* VIDEO STUDIO — SUB-TABS: EXTRACT FRAMES | SIDE-BY-SIDE COMPARE */}
            {tab === 'extract' && (
              <div className="space-y-5">
                <div className="inline-flex rounded-xl border border-slate-200 bg-white p-1 shadow-2xs">
                  <button
                    onClick={() => setVideoSubTab('extract')}
                    className={`rounded-lg px-4 py-1.5 text-xs font-semibold transition ${
                      videoSubTab === 'extract' ? 'bg-indigo-600 text-white shadow-2xs' : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    Extract Frames
                  </button>
                  <button
                    onClick={() => setVideoSubTab('compare')}
                    className={`rounded-lg px-4 py-1.5 text-xs font-semibold transition ${
                      videoSubTab === 'compare' ? 'bg-indigo-600 text-white shadow-2xs' : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    Side-by-Side Compare &amp; Hard Frames
                  </button>
                </div>

                {videoSubTab === 'extract' && (
              <div className="grid gap-6 lg:grid-cols-12">
                {/* Left 7 cols: Media Browser & Live Preview */}
                <div className="space-y-6 lg:col-span-7">
                  <section className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-2xs">
                    <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 px-5 py-4">
                      <div>
                        <h2 className="text-sm font-semibold text-slate-900">Source Media Browser · {activeProjectName}</h2>
                        <p className="text-xs text-slate-500">Isolated project root: <code className="font-mono">{activeProjectRootLabel}input</code></p>
                      </div>
                      <div className="flex items-center gap-2">
                        <label className="cursor-pointer rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800">
                          {uploadingVideo ? 'Uploading...' : '+ Upload Video(s)'}
                          <input
                            type="file"
                            accept=".mp4,.mov,.avi,.mkv,.webm,.mpeg,.mpg,.ts"
                            multiple
                            disabled={uploadingVideo}
                            className="hidden"
                            onChange={async (e) => {
                              const files = Array.from(e.target.files || []);
                              if (files.length === 0) return;
                              setUploadingVideo(true);
                              setError(null);
                              try {
                                const uploadedPaths: string[] = [];
                                for (const f of files) {
                                  const res = await api.uploadVideo(f);
                                  uploadedPaths.push(res.relative_path);
                                }
                                const refreshed = await api.sources(sourceSubdir);
                                setSources(refreshed.items);
                                setSelected((prev) => Array.from(new Set([...prev, ...uploadedPaths])));
                                api.v3Projects().then((pr) => setProjects(pr.items)).catch(() => {});
                              } catch (err) {
                                setError(err instanceof Error ? err.message : 'Upload failed');
                              } finally {
                                setUploadingVideo(false);
                                e.target.value = '';
                              }
                            }}
                          />
                        </label>
                        <span className="rounded-full bg-indigo-50 px-2.5 py-0.5 text-xs font-semibold text-indigo-700">
                          {selected.length} selected
                        </span>
                      </div>
                    </div>

                    {/* Folder Path Filter Bar */}
                    <div className="flex items-center gap-2 border-b border-slate-100 bg-slate-50/70 px-5 py-2.5">
                      <span className="font-mono text-xs text-slate-400">input/</span>
                      <input
                        type="text"
                        value={sourceSubdir}
                        onChange={(e) => setSourceSubdir(e.target.value)}
                        placeholder="Optional subfolder path (e.g. uploads or camera_01)"
                        className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1 font-mono text-xs text-slate-800"
                      />
                      <button
                        type="button"
                        onClick={async () => {
                          setError(null);
                          try {
                            const res = await api.sources(sourceSubdir.trim());
                            setSources(res.items);
                          } catch (err) {
                            setError(err instanceof Error ? err.message : 'Folder scan failed');
                          }
                        }}
                        className="shrink-0 rounded-lg border border-slate-200 bg-white px-3 py-1 text-xs font-semibold text-slate-700 hover:bg-slate-100"
                      >
                        Scan Folder
                      </button>
                    </div>
                    {sources.length === 0 ? (
                      <div className="p-8 text-center text-sm text-slate-500">
                        No videos in <code className="font-mono text-xs">{activeProjectRootLabel}input</code> yet. Click <span className="font-semibold text-slate-700">+ Upload Video(s)</span> above to add videos to <span className="font-semibold text-slate-700">{activeProjectName}</span>.
                      </div>
                    ) : (
                      <div className="divide-y divide-slate-100">
                        {sources.map((src) => {
                          const isChecked = selected.includes(src.relative_path);
                          return (
                            <div key={src.relative_path} className={`flex items-center justify-between px-5 py-3.5 transition ${isChecked ? 'bg-indigo-50/40' : 'hover:bg-slate-50'}`}>
                              <label className="flex cursor-pointer items-center gap-3">
                                <input
                                  type="checkbox"
                                  checked={isChecked}
                                  onChange={() =>
                                    setSelected((prev) =>
                                      prev.includes(src.relative_path) ? prev.filter((p) => p !== src.relative_path) : [...prev, src.relative_path]
                                    )
                                  }
                                  className="h-4 w-4 rounded border-slate-300 text-indigo-600"
                                />
                                <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-slate-100 text-slate-600">
                                  <Film className="h-4 w-4" />
                                </div>
                                <div>
                                  <div className="text-sm font-medium text-slate-900">{src.relative_path}</div>
                                  <div className="text-xs text-slate-500 tabular-nums">{formatBytes(src.size_bytes)} · {src.extension.toUpperCase()}</div>
                                </div>
                              </label>
                              <button
                                onClick={async () => {
                                  try {
                                    const res = await api.probe(src.relative_path);
                                    setProbed({ path: src.relative_path, meta: res.metadata });
                                  } catch (e) { setError(e instanceof Error ? e.message : 'Probe failed'); }
                                }}
                                className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:border-indigo-300 hover:text-indigo-700"
                              >
                                Inspect
                              </button>
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </section>

                  {sources.length > 0 && (
                    <section className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-2xs">
                      <div className="flex items-center justify-between border-b border-slate-100 px-5 py-3">
                        <div className="truncate text-xs font-semibold text-slate-900">
                          Video Preview ({Math.min(previewVideoIdx + 1, sources.length)} / {sources.length}):{' '}
                          <code className="font-mono text-indigo-700">{sources[Math.min(previewVideoIdx, sources.length - 1)]?.relative_path}</code>
                        </div>
                        <div className="flex items-center gap-1.5">
                          <button
                            type="button"
                            disabled={previewVideoIdx <= 0}
                            onClick={() => setPreviewVideoIdx((i) => Math.max(0, i - 1))}
                            className="rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-40"
                          >
                            ← Prev
                          </button>
                          <button
                            type="button"
                            disabled={previewVideoIdx >= sources.length - 1}
                            onClick={() => setPreviewVideoIdx((i) => Math.min(sources.length - 1, i + 1))}
                            className="rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-40"
                          >
                            Next →
                          </button>
                        </div>
                      </div>
                      <div className="bg-slate-950">
                        <video
                          key={`${activeProjectId}:${sources[Math.min(previewVideoIdx, sources.length - 1)]?.relative_path}`}
                          controls
                          src={api.mediaPreviewUrl(
                            'input',
                            sources[Math.min(previewVideoIdx, sources.length - 1)]?.relative_path || '',
                            activeProjectId
                          )}
                          className="aspect-video max-h-[340px] w-full"
                        />
                      </div>
                    </section>
                  )}

                  {probed && (
                    <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                      <div className="mb-3 flex items-center justify-between">
                        <span className="text-xs font-semibold tracking-wide text-slate-500 uppercase">FFprobe Stream Metadata</span>
                        <span className="font-mono text-xs text-slate-500">{probed.path}</span>
                      </div>
                      <div className="grid grid-cols-4 gap-3">
                        {[
                          ['Resolution', `${probed.meta.width}×${probed.meta.height}`],
                          ['Frame Rate', `${probed.meta.avg_fps?.toFixed(2) ?? 'N/A'} FPS`],
                          ['Duration', `${probed.meta.duration_seconds?.toFixed(2) ?? 'N/A'}s`],
                          ['Codec', probed.meta.codec ?? 'N/A'],
                        ].map(([k, v]) => (
                          <div key={k} className="rounded-xl bg-slate-50 p-3 ring-1 ring-slate-200/70">
                            <div className="text-[11px] text-slate-500">{k}</div>
                            <div className="mt-0.5 text-sm font-bold text-slate-900 tabular-nums">{v}</div>
                          </div>
                        ))}
                      </div>
                    </section>
                  )}

                  {namePreview.length > 0 && (
                    <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                      <div className="mb-2.5 flex items-center gap-2 text-xs font-semibold tracking-wide text-slate-500 uppercase">
                        <FolderOpen className="h-3.5 w-3.5 text-indigo-500" /> Live Output Naming Preview
                      </div>
                      <div className="space-y-1.5 font-mono text-xs text-slate-700">
                        {namePreview.map((n) => (
                          <div key={n} className="rounded-lg bg-slate-50 px-3 py-1.5 ring-1 ring-slate-200/60">
                            output/{outputDir}/{n}
                          </div>
                        ))}
                      </div>
                    </section>
                  )}
                </div>

                {/* Right 5 cols: Configuration Inspector */}
                <div className="lg:col-span-5">
                  <section className="sticky top-6 rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                    <h2 className="mb-4 text-sm font-semibold text-slate-900">Extraction Inspector</h2>

                    {presets.filter((p) => p.operation === 'video.extract').length > 0 && (
                      <div className="mb-5">
                        <div className="mb-1.5 flex items-center gap-1.5 text-[11px] font-semibold text-slate-500 uppercase">
                          <Bookmark className="h-3 w-3" /> Quick Presets
                        </div>
                        <div className="flex flex-wrap gap-1.5">
                          {presets.filter((p) => p.operation === 'video.extract').map((p) => (
                            <button
                              key={p.id}
                              onClick={() => applyPreset(p)}
                              className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-700 hover:border-indigo-400 hover:bg-indigo-50 hover:text-indigo-700"
                            >
                              {p.name}
                            </button>
                          ))}
                        </div>
                      </div>
                    )}

                    <div className="space-y-4">
                      <div>
                        <label className="mb-1.5 block text-xs font-semibold text-slate-700">Sampling Strategy</label>
                        <div className="grid grid-cols-2 gap-2">
                          <button onClick={() => setMode('every_nth')} className={`rounded-xl border px-3 py-2 text-xs font-semibold transition ${mode === 'every_nth' ? 'border-indigo-600 bg-indigo-50 text-indigo-700' : 'border-slate-200 text-slate-600 hover:bg-slate-50'}`}>
                            Every Nth Frame
                          </button>
                          <button onClick={() => setMode('fps')} className={`rounded-xl border px-3 py-2 text-xs font-semibold transition ${mode === 'fps' ? 'border-indigo-600 bg-indigo-50 text-indigo-700' : 'border-slate-200 text-slate-600 hover:bg-slate-50'}`}>
                            Target FPS
                          </button>
                        </div>
                      </div>

                      {mode === 'every_nth' ? (
                        <div>
                          <label className="mb-1.5 block text-xs font-semibold text-slate-700">Step Interval (Every Nth Frame)</label>
                          <input type="number" min={1} value={everyNth} onChange={(e) => setEveryNth(Math.max(1, Number(e.target.value)))} className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm tabular-nums" />
                        </div>
                      ) : (
                        <div>
                          <label className="mb-1.5 block text-xs font-semibold text-slate-700">Target Frames Per Second</label>
                          <input type="number" min={0.1} step={0.5} value={targetFps} onChange={(e) => setTargetFps(Math.max(0.1, Number(e.target.value)))} className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm tabular-nums" />
                        </div>
                      )}

                      <div>
                        <label className="mb-1.5 block text-xs font-semibold text-slate-700">Output Directory</label>
                        <FolderPickerInput value={outputDir} onChange={setOutputDir} placeholder="dataset_run_01" title="Select Video Studio Output Folder" />
                        <p className="mt-1 truncate font-mono text-[10px] text-slate-500" title={activeProject?.output_root_path}>
                          {outputDir.startsWith('/') || /^[A-Za-z]:/.test(outputDir)
                            ? `Custom folder: ${outputDir}`
                            : `Inside project root: ${activeProject?.output_root_path || `${activeProjectRootLabel}output`}/${outputDir || 'dataset_run_01'}`}
                        </p>
                      </div>

                      {selected.length > 1 && (
                        <label className="flex cursor-pointer items-center gap-2 rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-xs font-medium text-slate-700">
                          <input
                            type="checkbox"
                            checked={videoMergeSingleFolder}
                            onChange={(e) => setVideoMergeSingleFolder(e.target.checked)}
                            className="h-4 w-4 rounded border-slate-300 text-indigo-600"
                          />
                          <span>Save all {selected.length} videos&apos; frames into one single folder (no per-video subfolders)</span>
                        </label>
                      )}

                      <div className="grid grid-cols-3 gap-2">
                        <div>
                          <label className="mb-1 block text-xs font-semibold text-slate-700">Prefix</label>
                          <input type="text" value={prefix} onChange={(e) => setPrefix(e.target.value)} className="w-full rounded-xl border border-slate-300 px-2.5 py-2 text-sm" />
                        </div>
                        <div>
                          <label className="mb-1 block text-xs font-semibold text-slate-700">Zero Pad</label>
                          <input type="number" min={1} max={10} value={zeroPad} onChange={(e) => setZeroPad(Math.max(1, Number(e.target.value)))} className="w-full rounded-xl border border-slate-300 px-2.5 py-2 text-sm" />
                        </div>
                        <div>
                          <label className="mb-1 block text-xs font-semibold text-slate-700">Format</label>
                          <select value={imageFormat} onChange={(e) => setImageFormat(e.target.value as 'jpg' | 'png' | 'webp')} className="w-full rounded-xl border border-slate-300 bg-white px-2.5 py-2 text-sm">
                            <option value="jpg">JPG</option><option value="png">PNG</option><option value="webp">WEBP</option>
                          </select>
                        </div>
                      </div>

                      <div className="space-y-2.5 pt-2">
                        <button
                          onClick={handleSubmitVideo}
                          disabled={submitting || selected.length === 0}
                          className="flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-700 disabled:opacity-50"
                        >
                          <Play className="h-4 w-4" />
                          {submitting ? 'Submitting Job...' : `Run Extraction (${selected.length} video${selected.length === 1 ? '' : 's'})`}
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            const snippet = `from ocucycle import OcuCycle\n\nwith OcuCycle.from_env() as client:\n    job = client.video.extract_frames(\n        source_paths=${JSON.stringify(selected)},\n        output_relative_dir=${JSON.stringify(outputDir || 'dataset_run_01')},\n        mode=${JSON.stringify(mode)},\n        every_nth=${everyNth},\n        target_fps=${targetFps},\n        prefix=${JSON.stringify(prefix)},\n        image_format=${JSON.stringify(imageFormat)},\n    )\n    print(job.wait())`;
                            navigator.clipboard?.writeText(snippet).catch(() => {});
                            setCopiedSdk(true);
                            setTimeout(() => setCopiedSdk(false), 2000);
                          }}
                          className="flex w-full items-center justify-center gap-2 rounded-xl border border-slate-200 bg-slate-50 px-4 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-100"
                        >
                          <Code2 className="h-3.5 w-3.5" />
                          {copiedSdk ? 'Copied Python SDK Snippet!' : 'Copy as Python (SDK)'}
                        </button>

                        {/* Inline Extraction Status (stays right inside Video Studio!) */}
                        {activeVideoJob && (
                          <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5 text-xs">
                            <div className="flex items-center justify-between gap-2">
                              <span className="font-semibold text-slate-900">Extraction Status</span>
                              <StatusBadge status={activeVideoJob.status} />
                            </div>
                            {activeVideoJob.progress_total > 0 && (
                              <div className="mt-2">
                                <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-200">
                                  <div
                                    className="h-full rounded-full bg-indigo-600 transition-all"
                                    style={{ width: `${Math.min(100, Math.round((activeVideoJob.progress_current / activeVideoJob.progress_total) * 100))}%` }}
                                  />
                                </div>
                                <div className="mt-1 text-[11px] text-slate-500 tabular-nums">
                                  Video {activeVideoJob.progress_current} / {activeVideoJob.progress_total}
                                </div>
                              </div>
                            )}
                            {activeVideoJob.status === 'completed' && activeVideoJob.result && (
                              <div className="mt-2 space-y-2 text-emerald-700">
                                <div className="font-semibold">
                                  Extracted {activeVideoJob.result.total_frames_extracted ?? 0} frame(s) in {activeVideoJob.result.elapsed_seconds ?? 0}s → <code className="font-mono">{activeVideoJob.result.output_relative_dir}</code>
                                </div>
                                <div className="flex flex-wrap gap-2">
                                  <button
                                    type="button"
                                    onClick={async () => {
                                      const target = activeVideoJob.result?.output_relative_dir || outputDir;
                                      const res = await api.images('output', target, 2000, 0);
                                      setImgRoot('output');
                                      setImgSourceLabel(target);
                                      setImageEntries(res.items);
                                      setImgHasMore(Boolean(res.has_more));
                                      setSelectedImages(res.items.map((i) => i.relative_path));
                                      setTab('image');
                                    }}
                                    className="rounded-lg bg-indigo-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-indigo-700"
                                  >
                                    Open in Image Studio
                                  </button>
                                  <button
                                    type="button"
                                    onClick={() => setTab('jobs')}
                                    className="rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-[11px] font-semibold text-slate-700 hover:bg-slate-50"
                                  >
                                    Jobs &amp; Gallery
                                  </button>
                                </div>
                              </div>
                            )}
                            {activeVideoJob.status === 'failed' && (
                              <div className="mt-2 rounded-lg bg-rose-50 p-2 text-[11px] text-rose-700">
                                {activeVideoJob.error_message || 'Extraction failed.'}
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    </div>
                  </section>
                </div>
              </div>
                )}

            {/* SIDE-BY-SIDE VIDEO COMPARE & HARD-FRAME EXTRACTOR (VO-048) */}
            {videoSubTab === 'compare' && (
              <div className="space-y-5">
                {/* Auto-Match Folder Loader */}
                <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                  <div className="mb-3 flex flex-wrap items-end gap-3">
                    <div className="flex-1 min-w-[220px]">
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Segmentation / Predicted Folder</label>
                      <FolderPickerInput value={cmpPredFolder} onChange={setCmpPredFolder} placeholder="e.g. seg_videos or Browse folder" title="Select Segmentation Videos Folder" />
                    </div>
                    <div className="flex-1 min-w-[220px]">
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Raw Videos Folder</label>
                      <FolderPickerInput value={cmpRawFolder} onChange={setCmpRawFolder} placeholder="e.g. raw_videos or Browse folder" title="Select Raw Videos Folder" />
                    </div>
                    <button
                      onClick={async () => {
                        setError(null);
                        try {
                          const [rawRes, predInRes, predOutRes] = await Promise.all([
                            api.sources(cmpRawFolder.trim(), 'input'),
                            api.sources(cmpPredFolder.trim(), 'input').catch(() => ({ count: 0, items: [] as MediaEntry[] })),
                            api.sources(cmpPredFolder.trim(), 'output').catch(() => ({ count: 0, items: [] as MediaEntry[] })),
                          ]);
                          const predItems = predOutRes.items.length > 0 ? predOutRes.items : predInRes.items;
                          const predAlias: 'input' | 'output' = predOutRes.items.length > 0 ? 'output' : 'input';
                          const rawMap = new Map(rawRes.items.map((i) => [i.name.toLowerCase(), i.relative_path]));
                          const pairs = predItems
                            .filter((p) => rawMap.has(p.name.toLowerCase()))
                            .map((p) => ({ name: p.name, raw: rawMap.get(p.name.toLowerCase())!, pred: p.relative_path }));
                          setCmpMatchedPairs(pairs);
                          if (pairs.length > 0) {
                            setCmpPredRoot(predAlias);
                            setCmpRawVideo(pairs[0].raw);
                            setCmpPredVideo(pairs[0].pred);
                          } else if (predItems.length > 0 || rawRes.items.length > 0) {
                            if (predItems[0]) { setCmpPredRoot(predAlias); setCmpPredVideo(predItems[0].relative_path); }
                            if (rawRes.items[0]) setCmpRawVideo(rawRes.items[0].relative_path);
                          }
                        } catch (e) {
                          setError(e instanceof Error ? e.message : 'Folder matching failed');
                        }
                      }}
                      className="rounded-lg bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800"
                    >
                      Load &amp; Auto-Match Folders
                    </button>
                  </div>

                  {cmpMatchedPairs.length > 0 && (
                    <div className="mb-3 flex flex-wrap items-center gap-2 rounded-lg bg-indigo-50/70 px-3 py-2 text-xs">
                      <span className="font-semibold text-indigo-800">Auto-Matched ({cmpMatchedPairs.length}):</span>
                      {cmpMatchedPairs.map((pair) => (
                        <button
                          key={pair.name}
                          onClick={() => { setCmpRawVideo(pair.raw); setCmpPredVideo(pair.pred); }}
                          className={`rounded-md px-2.5 py-1 font-mono text-[11px] ${cmpPredVideo === pair.pred ? 'bg-indigo-600 text-white' : 'bg-white text-slate-700 ring-1 ring-slate-200'}`}
                        >
                          {pair.name}
                        </button>
                      ))}
                    </div>
                  )}

                  <div className="grid gap-3 sm:grid-cols-2">
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Segmentation / Predicted Video (Primary)</label>
                      <select
                        value={cmpPredVideo ? `${cmpPredRoot}::${cmpPredVideo}` : ''}
                        onChange={(e) => {
                          const val = e.target.value;
                          if (!val) {
                            setCmpPredVideo('');
                            return;
                          }
                          const sep = val.indexOf('::');
                          if (sep > 0) {
                            setCmpPredRoot(val.slice(0, sep) as 'input' | 'output');
                            setCmpPredVideo(val.slice(sep + 2));
                          } else {
                            setCmpPredRoot('input');
                            setCmpPredVideo(val);
                          }
                        }}
                        className="w-full rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs"
                      >
                        <option value="">Select predicted / overlay video...</option>
                        {outputVideos.length > 0 && (
                          <optgroup label="Generated Overlay / Inference Videos (output/)">
                            {outputVideos.map((s) => (
                              <option key={`output::${s.relative_path}`} value={`output::${s.relative_path}`}>
                                output/{s.relative_path}
                              </option>
                            ))}
                          </optgroup>
                        )}
                        <optgroup label="Input Videos (input/)">
                          {sources.map((s) => (
                            <option key={`input::${s.relative_path}`} value={`input::${s.relative_path}`}>
                              input/{s.relative_path}
                            </option>
                          ))}
                        </optgroup>
                      </select>
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Raw Unlabeled Video (Reference)</label>
                      <select value={cmpRawVideo} onChange={(e) => setCmpRawVideo(e.target.value)} className="w-full rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs">
                        <option value="">Select raw video...</option>
                        {sources.map((s) => <option key={s.relative_path} value={s.relative_path}>{s.relative_path}</option>)}
                      </select>
                    </div>
                  </div>
                </section>

                {/* Bigger Segmentation Window (8 cols) + Smaller Raw Reference Window (4 cols) */}
                <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                  <div className="grid gap-4 lg:grid-cols-12">
                    <div className="overflow-hidden rounded-xl border border-indigo-200 bg-slate-950 lg:col-span-8">
                      <div className="flex items-center justify-between border-b border-slate-800 px-3 py-1.5 text-[11px] font-semibold text-indigo-300">
                        <span>SEGMENTATION OVERLAY (PRIMARY)</span>
                        <span className="font-mono text-slate-400">Keys: ← Prev · → Next · Space Play · E Extract</span>
                      </div>
                      {cmpPredVideo ? (
                        <video
                          ref={predVideoRef}
                          controls
                          src={api.mediaPreviewUrl(cmpPredRoot, cmpPredVideo, activeProjectId)}
                          onPlay={() => rawVideoRef.current?.play().catch(() => {})}
                          onPause={() => rawVideoRef.current?.pause()}
                          onSeeked={() => {
                            if (predVideoRef.current && rawVideoRef.current) {
                              rawVideoRef.current.currentTime = predVideoRef.current.currentTime;
                            }
                          }}
                          className="aspect-video w-full"
                        />
                      ) : (
                        <div className="flex aspect-video items-center justify-center text-xs text-slate-500">Select a segmentation video above</div>
                      )}
                    </div>

                    <div className="overflow-hidden rounded-xl border border-slate-200 bg-slate-950 lg:col-span-4">
                      <div className="border-b border-slate-800 px-3 py-1.5 text-[11px] font-semibold text-slate-300">RAW UNLABELED (SYNCED)</div>
                      {cmpRawVideo ? (
                        <video
                          ref={rawVideoRef}
                          controls
                          src={api.mediaPreviewUrl('input', cmpRawVideo, activeProjectId)}
                          className="aspect-video w-full"
                        />
                      ) : (
                        <div className="flex aspect-video items-center justify-center text-xs text-slate-500">Select a raw video above</div>
                      )}
                    </div>
                  </div>

                  {/* Dual-Folder Extraction Controls (with Browse + Customizable Failure Classes) */}
                  <div className="mt-4 space-y-3 rounded-xl bg-slate-50 p-4 ring-1 ring-slate-200/80">
                    <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                      <div>
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">Raw Output Folder</label>
                        <FolderPickerInput value={cmpFolder} onChange={setCmpFolder} placeholder="hard_frames_raw" title="Select Raw Hard-Frame Output Folder" />
                      </div>
                      <div>
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">Seg / Pred Output Folder</label>
                        <FolderPickerInput value={cmpPredOutFolder} onChange={setCmpPredOutFolder} placeholder="hard_frames_seg" title="Select Segmentation Hard-Frame Output Folder" />
                      </div>
                      <div>
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">Prefix &amp; Format</label>
                        <div className="flex gap-1.5">
                          <input type="text" value={cmpPrefix} onChange={(e) => setCmpPrefix(e.target.value)} className="min-w-0 flex-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs" />
                          <select value={cmpFormat} onChange={(e) => setCmpFormat(e.target.value as 'jpg' | 'png' | 'webp')} className="rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-xs">
                            <option value="jpg">JPG</option><option value="png">PNG</option><option value="webp">WEBP</option>
                          </select>
                        </div>
                      </div>
                      <div className="flex items-end">
                        <button
                          disabled={!cmpRawVideo}
                          onClick={handleExtractSyncedHardFrame}
                          className="w-full rounded-lg bg-rose-600 px-3 py-2 text-xs font-semibold text-white hover:bg-rose-700 disabled:opacity-50"
                        >
                          Extract Synced (E)
                        </button>
                      </div>
                    </div>

                    {/* Editable / Custom Failure Reason Classes */}
                    <div className="flex flex-wrap items-center gap-2 border-t border-slate-200/80 pt-3">
                      <span className="text-[11px] font-semibold text-slate-600">Failure Reason Classes:</span>
                      <select value={cmpReason} onChange={(e) => setCmpReason(e.target.value)} className="rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium">
                        {cmpReasonClasses.map((cls) => (
                          <option key={cls} value={cls}>{cls.replace(/_/g, ' ')}</option>
                        ))}
                      </select>
                      <div className="flex flex-wrap items-center gap-1">
                        {cmpReasonClasses.map((cls) => (
                          <span key={cls} className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium ${cmpReason === cls ? 'bg-indigo-600 text-white' : 'bg-white text-slate-700 ring-1 ring-slate-200'}`}>
                            <button type="button" onClick={() => setCmpReason(cls)}>{cls}</button>
                            {cmpReasonClasses.length > 1 && (
                              <button
                                type="button"
                                title={`Remove ${cls}`}
                                onClick={() => {
                                  const next = cmpReasonClasses.filter((c) => c !== cls);
                                  setCmpReasonClasses(next);
                                  try { window.localStorage.setItem('ocucycle_failure_reasons', JSON.stringify(next)); } catch {}
                                  if (cmpReason === cls) setCmpReason(next[0] || 'unspecified');
                                }}
                                className="ml-0.5 opacity-70 hover:opacity-100"
                              >
                                ×
                              </button>
                            )}
                          </span>
                        ))}
                      </div>
                      <div className="ml-auto flex items-center gap-1">
                        <input
                          type="text"
                          value={cmpNewReasonInput}
                          onChange={(e) => setCmpNewReasonInput(e.target.value)}
                          placeholder="Add failure class (e.g. glare_occlusion)"
                          className="w-48 rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-xs"
                        />
                        <button
                          type="button"
                          onClick={() => {
                            const clean = cmpNewReasonInput.trim().toLowerCase().replace(/\s+/g, '_');
                            if (!clean) return;
                            if (!cmpReasonClasses.includes(clean)) {
                              const next = [...cmpReasonClasses, clean];
                              setCmpReasonClasses(next);
                              try { window.localStorage.setItem('ocucycle_failure_reasons', JSON.stringify(next)); } catch {}
                            }
                            setCmpReason(clean);
                            setCmpNewReasonInput('');
                          }}
                          className="rounded-lg border border-indigo-200 bg-indigo-50 px-2.5 py-1 text-xs font-semibold text-indigo-700 hover:bg-indigo-100"
                        >
                          + Add Class
                        </button>
                      </div>
                    </div>
                  </div>

                  {cmpExtracted.length > 0 && (
                    <div className="mt-4 rounded-xl bg-emerald-50 p-3 text-xs text-emerald-900">
                      <div className="mb-1 font-semibold">
                        Saved {cmpExtracted.length} synced pair(s) to <code className="font-mono">output/{cmpFolder}/</code> &amp; <code className="font-mono">output/{cmpPredOutFolder}/</code>:
                      </div>
                      {cmpExtracted.slice(0, 5).map((r) => (
                        <div key={r.output_filename} className="font-mono text-[11px]">
                          • {r.output_filename} @ {r.timestamp_seconds}s ({r.failure_reason})
                        </div>
                      ))}
                    </div>
                  )}
                </section>
              </div>
            )}
              </div>
            )}

            {/* IMAGE STUDIO — VISUAL THUMBNAIL GRID + RIGHT INSPECTOR */}
            {tab === 'image' && (
              <div className="grid gap-6 lg:grid-cols-12">
                <div className="lg:col-span-7">
                  <section className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-2xs">
                    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 px-5 py-4">
                      <div>
                        <h2 className="text-sm font-semibold text-slate-900">Visual Asset Grid</h2>
                        <p className="text-xs text-slate-500">
                          Click thumbnails to select ({selectedImages.length} of {imageEntries.length})
                          {imgSourceLabel ? ` · ${imgSourceLabel}` : ''}
                        </p>
                      </div>
                      <div className="flex flex-wrap items-center gap-2">
                        <select
                          value={imgRoot}
                          onChange={(e) => {
                            setImgSourceLabel('');
                            setImgRoot(e.target.value as 'output' | 'input');
                          }}
                          className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700"
                        >
                          <option value="output">Root: output</option>
                          <option value="input">Root: input</option>
                        </select>
                        <button
                          type="button"
                          onClick={() => browseImagesWithDockerFallback('folder', 'Select Image Folder')}
                          className="inline-flex items-center gap-1 rounded-lg border border-indigo-200 bg-indigo-50 px-2.5 py-1.5 text-xs font-semibold text-indigo-700 hover:bg-indigo-100"
                        >
                          <FolderOpen className="h-3.5 w-3.5" /> Browse Folder
                        </button>
                        <button
                          type="button"
                          onClick={() => browseImagesWithDockerFallback('file', 'Select Single Image')}
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100"
                        >
                          <ImageIcon className="h-3.5 w-3.5" /> Browse Image
                        </button>
                        <button onClick={() => setSelectedImages(imageEntries.map((i) => i.relative_path))} className="rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50">
                          All ({imageEntries.length})
                        </button>
                        <button onClick={() => setSelectedImages([])} className="rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50">
                          Clear
                        </button>
                        {imageEntries.length > 0 && (
                          <button
                            type="button"
                            onClick={() => {
                              const firstIdx = selectedImages.length > 0
                                ? Math.max(0, imageEntries.findIndex((x) => x.relative_path === selectedImages[0]))
                                : 0;
                              setImgPreviewIndex(firstIdx);
                            }}
                            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                          >
                            <Eye className="h-3.5 w-3.5" /> Step Preview
                          </button>
                        )}
                      </div>
                    </div>
                    {imageEntries.length === 0 ? (
                      <div className="p-10 text-center text-sm text-slate-500">No images found in <code className="font-mono text-xs">{imgRoot}</code>. Extract frames in Video Studio or click Browse Folder above.</div>
                    ) : (
                      <div className="space-y-3 p-5">
                        {/* Inline Selected-Image Stepper (Prev / Next right inside Image Studio!) */}
                        {imgPreviewIndex !== null && imageEntries[imgPreviewIndex] && (
                          <div className="overflow-hidden rounded-xl border border-indigo-200 bg-slate-950 text-white shadow-sm">
                            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-3.5 py-2 text-xs">
                              <span className="truncate font-mono text-indigo-300">
                                ({imgPreviewIndex + 1} / {imageEntries.length}) {imageEntries[imgPreviewIndex].relative_path}
                              </span>
                              <div className="flex items-center gap-1.5">
                                <button
                                  type="button"
                                  disabled={imgPreviewIndex <= 0}
                                  onClick={() => setImgPreviewIndex((i) => (i === null ? 0 : Math.max(0, i - 1)))}
                                  className="rounded-md bg-slate-800 px-2.5 py-1 text-xs font-semibold text-white hover:bg-slate-700 disabled:opacity-40"
                                >
                                  ← Prev
                                </button>
                                <button
                                  type="button"
                                  disabled={imgPreviewIndex >= imageEntries.length - 1}
                                  onClick={() => setImgPreviewIndex((i) => (i === null ? 0 : Math.min(imageEntries.length - 1, i + 1)))}
                                  className="rounded-md bg-slate-800 px-2.5 py-1 text-xs font-semibold text-white hover:bg-slate-700 disabled:opacity-40"
                                >
                                  Next →
                                </button>
                                <button
                                  type="button"
                                  onClick={() => {
                                    const rel = imageEntries[imgPreviewIndex].relative_path;
                                    setSelectedImages((prev) => (prev.includes(rel) ? prev.filter((p) => p !== rel) : [...prev, rel]));
                                  }}
                                  className={`rounded-md px-2.5 py-1 text-xs font-semibold ${
                                    selectedImages.includes(imageEntries[imgPreviewIndex].relative_path)
                                      ? 'bg-emerald-600 text-white'
                                      : 'bg-indigo-600 text-white'
                                  }`}
                                >
                                  {selectedImages.includes(imageEntries[imgPreviewIndex].relative_path) ? 'Selected ✓' : 'Select'}
                                </button>
                                <button
                                  type="button"
                                  onClick={() => setImgPreviewIndex(null)}
                                  className="rounded-md bg-slate-800 p-1 text-slate-300 hover:bg-slate-700"
                                  title="Close Preview"
                                >
                                  <X className="h-3.5 w-3.5" />
                                </button>
                              </div>
                            </div>
                            <div className="flex max-h-[340px] items-center justify-center bg-slate-950 p-2">
                              <img
                                src={api.mediaPreviewUrl(imgRoot, imageEntries[imgPreviewIndex].relative_path, activeProjectId)}
                                alt={imageEntries[imgPreviewIndex].name}
                                className="max-h-[320px] max-w-full rounded object-contain"
                              />
                            </div>
                          </div>
                        )}

                        <div className="grid max-h-[600px] grid-cols-3 gap-3 overflow-y-auto pr-1 sm:grid-cols-4">
                          {imageEntries.map((img, idx) => {
                            const isSel = selectedImages.includes(img.relative_path);
                            return (
                              <div
                                key={img.relative_path}
                                className={`group relative overflow-hidden rounded-xl border text-left transition ${
                                  isSel ? 'border-indigo-600 ring-2 ring-indigo-600/20' : 'border-slate-200 hover:border-slate-300'
                                }`}
                              >
                                <button
                                  type="button"
                                  onClick={() =>
                                    setSelectedImages((prev) =>
                                      prev.includes(img.relative_path) ? prev.filter((p) => p !== img.relative_path) : [...prev, img.relative_path]
                                    )
                                  }
                                  className="block w-full text-left"
                                >
                                  <img
                                    src={api.v3ThumbnailUrl(imgRoot, img.relative_path, activeProjectId, 320)}
                                    alt={img.name}
                                    loading="lazy"
                                    decoding="async"
                                    className="aspect-video w-full bg-slate-100 object-cover"
                                  />
                                  <div className="truncate bg-white px-2 py-1.5 text-[11px] font-medium text-slate-700">{img.name}</div>
                                </button>
                                <button
                                  type="button"
                                  title="Inspect & Step Through Images"
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    setImgPreviewIndex(idx);
                                  }}
                                  className="absolute top-2 left-2 flex h-6 w-6 items-center justify-center rounded-full bg-slate-900/75 text-white opacity-0 shadow transition group-hover:opacity-100"
                                >
                                  <Eye className="h-3 w-3" />
                                </button>
                                {isSel && (
                                  <span className="pointer-events-none absolute top-2 right-2 flex h-5 w-5 items-center justify-center rounded-full bg-indigo-600 text-white shadow">
                                    <Check className="h-3 w-3" />
                                  </span>
                                )}
                              </div>
                            );
                          })}
                        </div>
                        {imgHasMore && (
                          <div className="flex justify-center pt-1">
                            <button
                              type="button"
                              onClick={async () => {
                                try {
                                  const next = await api.images(imgRoot, imgSourceLabel || undefined, 2000, imageEntries.length);
                                  setImageEntries((prev) => [...prev, ...next.items]);
                                  setImgHasMore(Boolean(next.has_more));
                                } catch (e) {
                                  setError(e instanceof Error ? e.message : 'Failed to load more images');
                                }
                              }}
                              className="rounded-lg border border-indigo-200 bg-indigo-50 px-4 py-1.5 text-xs font-semibold text-indigo-700 hover:bg-indigo-100"
                            >
                              Load Next 2,000 Images (Showing {imageEntries.length})
                            </button>
                          </div>
                        )}
                      </div>
                    )}
                  </section>
                </div>

                <div className="lg:col-span-5">
                  <section className="sticky top-6 rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                    <h2 className="mb-4 text-sm font-semibold text-slate-900">Transform Inspector</h2>
                    {presets.filter((p) => p.operation === 'image.transform').length > 0 && (
                      <div className="mb-4 flex flex-wrap gap-1.5">
                        {presets.filter((p) => p.operation === 'image.transform').map((p) => (
                          <button key={p.id} onClick={() => applyPreset(p)} className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-700 hover:border-indigo-400 hover:text-indigo-700">
                            {p.name}
                          </button>
                        ))}
                      </div>
                    )}
                    <div className="space-y-4">
                      <div>
                        <label className="mb-1.5 block text-xs font-semibold text-slate-700">Resize Mode</label>
                        <select value={imgResizeMode} onChange={(e) => setImgResizeMode(e.target.value as 'none' | 'exact' | 'fit' | 'letterbox')} className="w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm">
                          <option value="none">Keep Original Size</option>
                          <option value="letterbox">Letterbox (Pad to Target)</option>
                          <option value="fit">Fit (Preserve Aspect)</option>
                          <option value="exact">Exact Dimensions</option>
                        </select>
                      </div>
                      <div className="grid grid-cols-2 gap-3">
                        <div>
                          <label className="mb-1 block text-xs font-semibold text-slate-700">Width (px)</label>
                          <input type="number" disabled={imgResizeMode === 'none'} value={imgWidth} onChange={(e) => setImgWidth(Number(e.target.value))} className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm disabled:bg-slate-100" />
                        </div>
                        <div>
                          <label className="mb-1 block text-xs font-semibold text-slate-700">Height (px)</label>
                          <input type="number" disabled={imgResizeMode === 'none'} value={imgHeight} onChange={(e) => setImgHeight(Number(e.target.value))} className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm disabled:bg-slate-100" />
                        </div>
                      </div>
                      <div className="grid grid-cols-3 gap-2">
                        <div>
                          <label className="mb-1 block text-xs font-semibold text-slate-700">Rotate</label>
                          <select value={imgRotate} onChange={(e) => setImgRotate(Number(e.target.value) as 0 | 90 | 180 | 270)} className="w-full rounded-xl border border-slate-300 bg-white px-2.5 py-2 text-sm">
                            <option value={0}>0°</option><option value={90}>90°</option><option value={180}>180°</option><option value={270}>270°</option>
                          </select>
                        </div>
                        <div>
                          <label className="mb-1 block text-xs font-semibold text-slate-700">Color</label>
                          <select value={imgColor} onChange={(e) => setImgColor(e.target.value as 'keep' | 'rgb' | 'grayscale')} className="w-full rounded-xl border border-slate-300 bg-white px-2.5 py-2 text-sm">
                            <option value="keep">Keep</option><option value="rgb">RGB</option><option value="grayscale">Gray</option>
                          </select>
                        </div>
                        <div>
                          <label className="mb-1 block text-xs font-semibold text-slate-700">Format</label>
                          <select value={imgFormat} onChange={(e) => setImgFormat(e.target.value as 'jpg' | 'png' | 'webp')} className="w-full rounded-xl border border-slate-300 bg-white px-2.5 py-2 text-sm">
                            <option value="jpg">JPG</option><option value="png">PNG</option><option value="webp">WEBP</option>
                          </select>
                        </div>
                      </div>
                      <div className="flex gap-5 text-xs font-medium text-slate-700">
                        <label className="flex items-center gap-2"><input type="checkbox" checked={imgFlipH} onChange={(e) => setImgFlipH(e.target.checked)} className="rounded" /> Flip Horizontal</label>
                        <label className="flex items-center gap-2"><input type="checkbox" checked={imgFlipV} onChange={(e) => setImgFlipV(e.target.checked)} className="rounded" /> Flip Vertical</label>
                      </div>
                      <div>
                        <label className="mb-1 block text-xs font-semibold text-slate-700">Output Directory</label>
                        <FolderPickerInput value={imgOutputDir} onChange={setImgOutputDir} placeholder="image_studio_run_01" title="Select Image Studio Output Folder" />
                        <p className="mt-1 truncate font-mono text-[10px] text-slate-500" title={activeProject?.output_root_path}>
                          {imgOutputDir.startsWith('/') || /^[A-Za-z]:/.test(imgOutputDir)
                            ? `Custom folder: ${imgOutputDir}`
                            : `Inside project root: ${activeProject?.output_root_path || `${activeProjectRootLabel}output`}/${imgOutputDir || 'image_studio_run_01'}`}
                        </p>
                      </div>
                      <button
                        onClick={handleSubmitImage}
                        disabled={submitting || selectedImages.length === 0}
                        className="flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm hover:bg-indigo-700 disabled:opacity-50"
                      >
                        <Play className="h-4 w-4" /> Transform {selectedImages.length} Image{selectedImages.length === 1 ? '' : 's'}
                      </button>

                      {/* Inline Image Transform Job Status (no forced redirect to Jobs & Gallery!) */}
                      {activeImageJob && (
                        <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5 text-xs">
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-semibold text-slate-900">Transform Status</span>
                            <StatusBadge status={activeImageJob.status} />
                          </div>
                          {activeImageJob.progress_total > 0 && (
                            <div className="mt-2">
                              <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-200">
                                <div
                                  className="h-full rounded-full bg-indigo-600 transition-all"
                                  style={{ width: `${Math.min(100, Math.round((activeImageJob.progress_current / activeImageJob.progress_total) * 100))}%` }}
                                />
                              </div>
                              <div className="mt-1 text-[11px] text-slate-500 tabular-nums">
                                Image {activeImageJob.progress_current} / {activeImageJob.progress_total}
                              </div>
                            </div>
                          )}
                          {activeImageJob.status === 'completed' && activeImageJob.result && (
                            <div className="mt-2 space-y-2 text-emerald-700">
                              <div className="font-semibold">
                                Transformed {activeImageJob.result.total_images_processed ?? 0} image(s) in {activeImageJob.result.elapsed_seconds ?? 0}s → <code className="font-mono">{activeImageJob.result.output_relative_dir}</code>
                              </div>
                              <div className="flex flex-wrap gap-2">
                                <button
                                  type="button"
                                  onClick={async () => {
                                    const target = activeImageJob.result?.output_relative_dir || imgOutputDir;
                                    const res = await api.images('output', target, 2000, 0);
                                    setImgRoot('output');
                                    setImgSourceLabel(target);
                                    setImageEntries(res.items);
                                    setImgHasMore(Boolean(res.has_more));
                                    setSelectedImages(res.items.map((i) => i.relative_path));
                                  }}
                                  className="rounded-lg bg-indigo-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-indigo-700"
                                >
                                  View Output Here
                                </button>
                                <button
                                  type="button"
                                  onClick={() => setTab('jobs')}
                                  className="rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-[11px] font-semibold text-slate-700 hover:bg-slate-50"
                                >
                                  Jobs &amp; Gallery
                                </button>
                              </div>
                            </div>
                          )}
                          {activeImageJob.status === 'failed' && (
                            <div className="mt-2 rounded-lg bg-rose-50 p-2 text-[11px] text-rose-700">
                              {activeImageJob.error_message || 'Transform failed.'}
                            </div>
                          )}
                        </div>
                      )}

                      {/* V2 Tiling & Seeded Augmentation Quick Actions */}
                      <div className="border-t border-slate-100 pt-4">
                        <div className="mb-2 text-xs font-semibold text-slate-700">Tiling &amp; Seeded Augmentation (First Selected)</div>
                        <div className="grid grid-cols-2 gap-2">
                          <button
                            type="button"
                            disabled={selectedImages.length === 0}
                            onClick={async () => {
                              setError(null);
                              try {
                                const r = await api.tileImage({ input_root_alias: imgRoot, relative_path: selectedImages[0], output_relative_dir: 'tiled_output', tile_size: 256, overlap: 32 });
                                setTileAugMsg(`Created ${r.tile_count} tiles in output/tiled_output/`);
                              } catch (e) { setError(e instanceof Error ? e.message : 'Tiling failed'); }
                            }}
                            className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-100 disabled:opacity-50"
                          >
                            Tile (256px)
                          </button>
                          <button
                            type="button"
                            disabled={selectedImages.length === 0}
                            onClick={async () => {
                              setError(null);
                              try {
                                const r = await api.augmentImage({ input_root_alias: imgRoot, relative_path: selectedImages[0], output_relative_dir: 'augmented_output', seed: 42, copies: 3 });
                                setTileAugMsg(`Generated ${r.count} seeded augmentations in output/augmented_output/`);
                              } catch (e) { setError(e instanceof Error ? e.message : 'Augmentation failed'); }
                            }}
                            className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-100 disabled:opacity-50"
                          >
                            Augment (3x)
                          </button>
                        </div>
                        {tileAugMsg && <div className="mt-2 text-xs font-medium text-emerald-700">{tileAugMsg}</div>}
                      </div>
                    </div>
                  </section>
                </div>
              </div>
            )}

            {/* DATASET & QC — Top Sub-Tab Navigation with Browse Pickers, Explainers & CSV/JSON/XML Exports */}
            {tab === 'dataset' && (
              <div className="space-y-5">
                {/* Shared Source Folder Selector with Browse */}
                <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                  <div className="flex flex-wrap items-end gap-3">
                    <div>
                      <label className="mb-1 block text-xs font-semibold text-slate-700">Source Root</label>
                      <select value={imgRoot} onChange={(e) => setImgRoot(e.target.value as 'output' | 'input')} className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium">
                        <option value="output">output</option>
                        <option value="input">input</option>
                      </select>
                    </div>
                    <div className="flex-1 min-w-[260px]">
                      <label className="mb-1 block text-xs font-semibold text-slate-700">Dataset Source Folder (under {imgRoot}/ or Browse any local folder)</label>
                      <FolderPickerInput value={dsSubdir} onChange={setDsSubdir} placeholder="Leave empty for all project images, or Browse folder" title="Select Dataset Source Folder" />
                    </div>
                    <button
                      onClick={async () => {
                        setError(null);
                        try {
                          const res = await api.images(imgRoot, dsSubdir.trim(), 2000, 0);
                          setImageEntries(res.items || []);
                          setImgHasMore(Boolean(res.has_more));
                          setSelectedImages((res.items || []).map((i: MediaEntry) => i.relative_path));
                          if ((res.items || []).length > 0) setSimQueryImg(res.items[0].relative_path);
                        } catch (e) { setError(e instanceof Error ? e.message : 'Scan failed'); }
                      }}
                      className="rounded-lg bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800"
                    >
                      Load Folder ({selectedImages.length} images)
                    </button>
                  </div>
                </section>

                {/* Top Header Sub-Tabs (Matches Video Studio pattern) */}
                <div className="inline-flex flex-wrap gap-1 rounded-xl border border-slate-200 bg-white p-1 shadow-2xs">
                  {([
                    ['split', 'Dataset Split'],
                    ['qc', 'Quality Control (Blur)'],
                    ['doctor', 'Dataset Doctor'],
                    ['similarity', 'Visual Similarity Search'],
                    ['sql', 'SQL Metadata Export'],
                  ] as const).map(([id, label]) => (
                    <button
                      key={id}
                      type="button"
                      onClick={() => setDsSubTab(id)}
                      className={`rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
                        dsSubTab === id ? 'bg-indigo-600 text-white shadow-2xs' : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>

                {/* Sub-Tab 1: Dataset Split */}
                {dsSubTab === 'split' && (
                  <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                    <div className="mb-4 flex items-center gap-1.5">
                      <h2 className="text-sm font-semibold text-slate-900">Dataset Split Configuration</h2>
                      <InfoTooltip
                        title="Deterministic Source-Grouped Splits"
                        body="Partitions loaded images into train/, val/, and test/ folders using a reproducible random seed. Enable 'Group by Source Video' so frames from the same video clip never leak across splits."
                        docSection="dataset-qc"
                      />
                    </div>
                    <div className="grid grid-cols-3 gap-3 mb-4">
                      <div>
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">Train Ratio</label>
                        <input type="number" step="0.05" min="0" max="1" value={splitTrain} onChange={(e) => setSplitTrain(Number(e.target.value))} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs tabular-nums" />
                      </div>
                      <div>
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">Val Ratio</label>
                        <input type="number" step="0.05" min="0" max="1" value={splitVal} onChange={(e) => setSplitVal(Number(e.target.value))} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs tabular-nums" />
                      </div>
                      <div>
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">Test Ratio</label>
                        <input type="number" step="0.05" min="0" max="1" value={splitTest} onChange={(e) => setSplitTest(Number(e.target.value))} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs tabular-nums" />
                      </div>
                    </div>
                    <div className="grid grid-cols-2 gap-3 mb-4">
                      <div>
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">Random Seed</label>
                        <input type="number" value={splitSeed} onChange={(e) => setSplitSeed(Number(e.target.value))} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs tabular-nums" />
                      </div>
                      <label className="flex items-end gap-2 pb-1.5 text-xs font-medium text-slate-700">
                        <input type="checkbox" checked={splitGroupBySource} onChange={(e) => setSplitGroupBySource(e.target.checked)} className="rounded" />
                        Group by Source Video (Zero Leakage)
                      </label>
                    </div>
                    <div className="mb-3">
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Output Split Folder</label>
                      <FolderPickerInput value={splitOutDir} onChange={setSplitOutDir} placeholder="dataset_split_01" title="Select Dataset Split Output Folder" />
                    </div>
                    <button
                      disabled={selectedImages.length === 0}
                      onClick={async () => {
                        setError(null);
                        try {
                          setSplitResult(await api.datasetSplit({ input_root_alias: imgRoot, output_root_alias: 'output', output_relative_dir: splitOutDir, relative_paths: selectedImages, train_ratio: splitTrain, val_ratio: splitVal, test_ratio: splitTest, seed: splitSeed, group_by_source: splitGroupBySource }));
                        } catch (e) { setError(e instanceof Error ? e.message : 'Split failed'); }
                      }}
                      className="rounded-xl bg-indigo-600 px-5 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                    >
                      Generate Split ({selectedImages.length} images)
                    </button>
                    {splitResult && (
                      <div className="mt-4 grid grid-cols-3 gap-3">
                        {(['train', 'val', 'test'] as const).map((k) => (
                          <div key={k} className="rounded-xl bg-emerald-50 p-3 text-center ring-1 ring-emerald-200">
                            <div className="text-[11px] font-semibold text-emerald-700 uppercase">{k}</div>
                            <div className="text-lg font-bold text-emerald-900 tabular-nums">{splitResult.counts[k]}</div>
                          </div>
                        ))}
                      </div>
                    )}
                  </section>
                )}

                {/* Sub-Tab 2: Quality Control (Blur, Duplicates, Corrupt) */}
                {dsSubTab === 'qc' && (
                  <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                    <div className="mb-4 flex items-center gap-1.5">
                      <h2 className="text-sm font-semibold text-slate-900">Dataset Quality Control (Blur, Duplicates &amp; Corruption)</h2>
                      <InfoTooltip
                        title="Quality Control & Laplacian Blur Threshold"
                        body="Decodes every image to detect corrupt files, SHA-256 hashes for exact duplicates, and measures edge sharpness (Laplacian variance). Images below your threshold are flagged blurry: 5–15 = lenient (heavy blur only), 15–45 = balanced 1080p default, 60+ = strict studio focus."
                        docSection="dataset-qc"
                      />
                    </div>
                    <div className="grid gap-4 sm:grid-cols-2 mb-4">
                      <div>
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">Blur / Sharpness Threshold (Current: {qcBlurThreshold})</label>
                        <input type="number" step="1" min="0" value={qcBlurThreshold} onChange={(e) => setQcBlurThreshold(Number(e.target.value))} className="w-full rounded-lg border border-slate-300 px-3 py-1.5 text-xs tabular-nums" />
                        <div className="mt-1.5 flex gap-1.5 text-[10px]">
                          {[
                            ['Lenient (10)', 10],
                            ['Balanced (20)', 20],
                            ['Strict (50)', 50],
                          ].map(([lbl, val]) => (
                            <button key={String(lbl)} type="button" onClick={() => setQcBlurThreshold(Number(val))} className="rounded border border-slate-200 bg-slate-50 px-2 py-0.5 font-semibold text-slate-600 hover:bg-slate-100">
                              {lbl}
                            </button>
                          ))}
                        </div>
                      </div>
                      <div>
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">Save QC Report Folder</label>
                        <FolderPickerInput value={qcReportDir} onChange={setQcReportDir} placeholder="qc_report_latest" title="Select QC Report Output Folder" />
                      </div>
                    </div>
                    <button
                      disabled={selectedImages.length === 0}
                      onClick={async () => {
                        setError(null);
                        try {
                          setQcResult(await api.datasetQC({ input_root_alias: imgRoot, relative_paths: selectedImages, blur_threshold: qcBlurThreshold, save_report_dir: qcReportDir.trim() || 'qc_report_latest' }));
                        } catch (e) { setError(e instanceof Error ? e.message : 'QC failed'); }
                      }}
                      className="rounded-xl bg-slate-900 px-5 py-2.5 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-50"
                    >
                      Run Full QC Scan ({selectedImages.length} images)
                    </button>
                    {qcResult && (
                      <div className="mt-4 grid grid-cols-4 gap-3">
                        {[
                          ['OK', qcResult.summary.ok_count, 'bg-emerald-50 text-emerald-900'],
                          ['Dupes', qcResult.summary.duplicate_count, 'bg-amber-50 text-amber-900'],
                          ['Blurry', qcResult.summary.blurry_count, 'bg-orange-50 text-orange-900'],
                          ['Corrupt', qcResult.summary.corrupt_count, 'bg-rose-50 text-rose-900'],
                        ].map(([label, val, cls]) => (
                          <div key={label as string} className={`rounded-xl p-3 text-center ${cls}`}>
                            <div className="text-[11px] font-semibold uppercase">{label}</div>
                            <div className="text-lg font-bold tabular-nums">{val}</div>
                          </div>
                        ))}
                      </div>
                    )}
                  </section>
                )}

                {/* Sub-Tab 3: Dataset Doctor (Promoted to top tab + CSV / JSON / XML Export!) */}
                {dsSubTab === 'doctor' && (
                  <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                    <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5">
                        <h2 className="text-sm font-semibold text-slate-900">Dataset Doctor — Automated Health Audit</h2>
                        <InfoTooltip
                          title="Dataset Doctor"
                          body="Audits your entire loaded folder in one pass for corrupt files, exact duplicates, blur outliers below your threshold, resolution/aspect skew, and split imbalances — with 1-click JSON, CSV, and XML export."
                          docSection="dataset-qc"
                        />
                      </div>
                      {doctorResult && (
                        <div className="flex flex-wrap items-center gap-1.5">
                          <button
                            type="button"
                            onClick={() => downloadTextFile('dataset_doctor_report.json', JSON.stringify(doctorResult, null, 2), 'application/json')}
                            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                          >
                            <Download className="h-3 w-3" /> Export JSON
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              const header = 'code,severity,count,remediation';
                              const rows = doctorResult.diagnostics.map((d) =>
                                [d.code, d.severity, d.count, `"${String(d.remediation).replace(/"/g, '""')}"`].join(',')
                              );
                              downloadTextFile('dataset_doctor_report.csv', [header, ...rows].join('\n'), 'text/csv');
                            }}
                            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                          >
                            <Download className="h-3 w-3" /> Export CSV
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              const lines = [
                                '<?xml version="1.0" encoding="UTF-8"?>',
                                `<dataset_doctor total_images="${doctorResult.analytics.total_images}" diagnostics_count="${doctorResult.diagnostics_count}">`,
                                ...doctorResult.diagnostics.map(
                                  (d) => `  <diagnostic code="${escapeXml(d.code)}" severity="${escapeXml(d.severity)}" count="${d.count}">${escapeXml(d.remediation)}</diagnostic>`
                                ),
                                '</dataset_doctor>',
                              ];
                              downloadTextFile('dataset_doctor_report.xml', lines.join('\n'), 'application/xml');
                            }}
                            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                          >
                            <Download className="h-3 w-3" /> Export XML
                          </button>
                        </div>
                      )}
                    </div>
                    <button
                      disabled={selectedImages.length === 0}
                      onClick={async () => {
                        setError(null);
                        try {
                          setDoctorResult(await api.datasetDoctor({ input_root_alias: imgRoot, relative_paths: selectedImages, blur_threshold: qcBlurThreshold }));
                        } catch (e) { setError(e instanceof Error ? e.message : 'Doctor failed'); }
                      }}
                      className="rounded-xl bg-indigo-600 px-5 py-2.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                    >
                      Run Dataset Doctor ({selectedImages.length} images)
                    </button>
                    {doctorResult && (
                      <div className="mt-4 space-y-3 text-xs">
                        <div className="flex flex-wrap items-center gap-3 rounded-xl bg-slate-50 px-4 py-2.5 ring-1 ring-slate-200">
                          <span className="font-semibold text-slate-800">Audited: {doctorResult.analytics.total_images} images</span>
                          <span className="text-slate-400">·</span>
                          <span className="font-semibold text-slate-800">Findings: {doctorResult.diagnostics_count}</span>
                          <span className="text-slate-400">·</span>
                          <span className="text-slate-600">
                            Resolutions: {Object.entries(doctorResult.analytics.resolution_distribution || {}).slice(0, 4).map(([k, v]) => `${k} (${v})`).join(', ') || 'N/A'}
                          </span>
                        </div>
                        {doctorResult.diagnostics.length === 0 ? (
                          <div className="rounded-xl bg-emerald-50 p-3 font-medium text-emerald-800">
                            No dataset health issues found! Your dataset passed all checks.
                          </div>
                        ) : (
                          doctorResult.diagnostics.map((d) => (
                            <div key={d.code} className="rounded-xl border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
                              <div className="flex items-center justify-between">
                                <strong className="font-mono">{d.code}</strong>
                                <span className="rounded-full bg-amber-100 px-2 py-0.5 text-[10px] font-bold uppercase">{d.severity} · {d.count} item(s)</span>
                              </div>
                              <p className="mt-1">{d.remediation}</p>
                            </div>
                          ))
                        )}
                      </div>
                    )}
                  </section>
                )}

                {/* Sub-Tab 4: Visual Similarity Search (With Query Picker, Explainer & CSV/JSON/XML/Folder Export!) */}
                {dsSubTab === 'similarity' && (
                  <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                    <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5">
                        <h2 className="text-sm font-semibold text-slate-900">Visual Similarity Search</h2>
                        <InfoTooltip
                          title="Visual Similarity Search"
                          body="Computes compact perceptual color + spatial vectors into an incremental local index and ranks images by cosine similarity (0–1) against your reference query image. Export matches as CSV/JSON/XML or copy matched files to a folder."
                          docSection="dataset-qc"
                        />
                      </div>
                      {searchMatches.length > 0 && (
                        <div className="flex flex-wrap items-center gap-1.5">
                          <button
                            type="button"
                            onClick={() => downloadTextFile('similar_matches.json', JSON.stringify({ query: simQueryImg || selectedImages[0], matches: searchMatches }, null, 2), 'application/json')}
                            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                          >
                            <Download className="h-3 w-3" /> JSON
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              const lines = ['rank,relative_path,similarity_score', ...searchMatches.map((m, i) => `${i + 1},"${m.relative_path.replace(/"/g, '""')}",${m.score}`)];
                              downloadTextFile('similar_matches.csv', lines.join('\n'), 'text/csv');
                            }}
                            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                          >
                            <Download className="h-3 w-3" /> CSV
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              const lines = [
                                '<?xml version="1.0" encoding="UTF-8"?>',
                                `<similar_matches query="${escapeXml(simQueryImg || selectedImages[0] || '')}" count="${searchMatches.length}">`,
                                ...searchMatches.map((m, i) => `  <match rank="${i + 1}" score="${m.score}" relative_path="${escapeXml(m.relative_path)}" />`),
                                '</similar_matches>',
                              ];
                              downloadTextFile('similar_matches.xml', lines.join('\n'), 'application/xml');
                            }}
                            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                          >
                            <Download className="h-3 w-3" /> XML
                          </button>
                        </div>
                      )}
                    </div>
                    <div className="grid gap-3 sm:grid-cols-3 mb-4">
                      <div className="sm:col-span-2">
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">Query Reference Image</label>
                        <select
                          value={simQueryImg || selectedImages[0] || ''}
                          onChange={(e) => setSimQueryImg(e.target.value)}
                          className="w-full rounded-lg border border-slate-300 bg-white px-3 py-1.5 font-mono text-xs"
                        >
                          {selectedImages.slice(0, 500).map((rel) => (
                            <option key={rel} value={rel}>{rel}</option>
                          ))}
                        </select>
                      </div>
                      <div>
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">Top-K Matches</label>
                        <input type="number" min={1} max={50} value={simTopK} onChange={(e) => setSimTopK(Math.max(1, Math.min(50, Number(e.target.value))))} className="w-full rounded-lg border border-slate-300 px-3 py-1.5 text-xs tabular-nums" />
                      </div>
                    </div>
                    <button
                      disabled={selectedImages.length === 0}
                      onClick={async () => {
                        setError(null);
                        setSimExportMsg(null);
                        try {
                          const qPath = simQueryImg || selectedImages[0];
                          const r = await api.searchSimilar({ input_root_alias: imgRoot, index_paths: selectedImages, query_relative_path: qPath, top_k: simTopK });
                          setSearchMatches(r.matches);
                        } catch (e) { setError(e instanceof Error ? e.message : 'Search failed'); }
                      }}
                      className="rounded-xl bg-slate-900 px-5 py-2.5 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-50"
                    >
                      Find Top-{simTopK} Similar Images
                    </button>

                    {searchMatches.length > 0 && (
                      <div className="mt-5 space-y-4">
                        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-5">
                          {searchMatches.map((m, idx) => (
                            <div key={m.relative_path} className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-2xs">
                              <img
                                src={api.v3ThumbnailUrl(imgRoot, m.relative_path, activeProjectId, 320)}
                                alt={m.relative_path}
                                loading="lazy"
                                className="aspect-video w-full bg-slate-100 object-cover"
                              />
                              <div className="flex items-center justify-between gap-1 px-2 py-1.5 text-[11px]">
                                <span className="truncate font-mono text-slate-700" title={m.relative_path}>#{idx + 1} {m.relative_path.split('/').pop()}</span>
                                <span className="shrink-0 font-bold text-indigo-700 tabular-nums">{Number(m.score).toFixed(3)}</span>
                              </div>
                            </div>
                          ))}
                        </div>
                        <div className="flex flex-wrap items-end gap-3 rounded-xl border border-slate-200 bg-slate-50 p-3.5">
                          <div className="flex-1 min-w-[220px]">
                            <label className="mb-1 block text-[11px] font-semibold text-slate-600">Export Matched Images &amp; CSV/JSON/XML to Folder</label>
                            <FolderPickerInput value={simOutDir} onChange={setSimOutDir} placeholder="similar_matches" title="Select Output Folder for Similar Matches" />
                          </div>
                          <button
                            type="button"
                            onClick={async () => {
                              setError(null);
                              try {
                                const res = await api.exportSimilarMatches({
                                  input_root_alias: imgRoot,
                                  output_relative_dir: simOutDir.trim() || 'similar_matches',
                                  matches: searchMatches,
                                  copy_images: true,
                                });
                                setSimExportMsg(`Saved ${res.images_copied} image(s) + CSV/JSON/XML to ${res.output_dir}`);
                              } catch (e) { setError(e instanceof Error ? e.message : 'Export failed'); }
                            }}
                            className="rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
                          >
                            Save Matches to Folder
                          </button>
                        </div>
                        {simExportMsg && <div className="rounded-lg bg-emerald-50 px-3 py-2 text-xs font-medium text-emerald-800">{simExportMsg}</div>}
                      </div>
                    )}
                  </section>
                )}

                {/* Sub-Tab 5: SQL Metadata Export */}
                {dsSubTab === 'sql' && (
                  <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                    <div className="mb-4 flex items-center gap-1.5">
                      <h2 className="text-sm font-semibold text-slate-900">SQL Metadata Export</h2>
                      <InfoTooltip
                        title="SQL Metadata Sink"
                        body="Writes normalized frame_records, qc_findings, and inference_predictions tables to a portable metadata.sqlite database or any SQLAlchemy-compatible PostgreSQL/MySQL URL."
                        docSection="dataset-qc"
                      />
                    </div>
                    <div className="grid gap-4 sm:grid-cols-2 mb-4">
                      <div>
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">Output Folder (when using local SQLite)</label>
                        <FolderPickerInput value={sqlOutDir} onChange={setSqlOutDir} placeholder="sql_exports" title="Select SQL Export Output Folder" />
                      </div>
                      <div>
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">External SQL Connection URL (optional)</label>
                        <input
                          type="text"
                          value={sqlConnUrl}
                          onChange={(e) => setSqlConnUrl(e.target.value)}
                          placeholder="Leave blank for local metadata.sqlite, or postgresql://..."
                          className="w-full rounded-lg border border-slate-300 px-3 py-1.5 font-mono text-xs"
                        />
                      </div>
                    </div>
                    <button
                      disabled={selectedImages.length === 0}
                      onClick={async () => {
                        setError(null);
                        try {
                          const r = await api.sqlExport({
                            run_name: dsSubdir || 'dataset_export',
                            output_relative_dir: sqlOutDir.trim() || 'sql_exports',
                            connection_url: sqlConnUrl.trim() || null,
                            frame_records: selectedImages.map((p, idx) => ({ source_relative_path: p, output_filename: p.split('/').pop(), sequence_index: idx })),
                          });
                          setSqlExportMsg(`Exported ${r.written.frame_records} rows to ${r.target}`);
                        } catch (e) { setError(e instanceof Error ? e.message : 'SQL export failed'); }
                      }}
                      className="rounded-xl bg-emerald-600 px-5 py-2.5 text-xs font-semibold text-white hover:bg-emerald-700 disabled:opacity-50"
                    >
                      Export {selectedImages.length} Records to SQL
                    </button>
                    {sqlExportMsg && <div className="mt-3 break-all rounded-lg bg-emerald-50 px-3 py-2 text-xs font-medium text-emerald-800">{sqlExportMsg}</div>}
                  </section>
                )}
              </div>
            )}

            {/* PIPELINES & FILE MANAGER */}
            {tab === 'pipelines' && (
              <div className="space-y-6">
                <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                  <h2 className="text-sm font-semibold text-slate-900">Configurable Sequential Pipeline Runner</h2>
                  <p className="mt-1 mb-4 text-xs text-slate-500">Chain Video Extraction (Nth Frame or Target FPS) → Image Transform → Dataset QC → Train/Val/Test Split in a single deterministic run.</p>

                  <div className="mb-4 inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-xs">
                    <button type="button" onClick={() => setPipeInputMode('single')} className={`rounded-md px-3 py-1 font-semibold ${pipeInputMode === 'single' ? 'bg-white text-indigo-700 shadow-2xs' : 'text-slate-600'}`}>
                      Single Video
                    </button>
                    <button type="button" onClick={() => setPipeInputMode('folder')} className={`rounded-md px-3 py-1 font-semibold ${pipeInputMode === 'folder' ? 'bg-white text-indigo-700 shadow-2xs' : 'text-slate-600'}`}>
                      Entire Folder of Videos
                    </button>
                  </div>

                  <div className="grid gap-4 sm:grid-cols-3 mb-4">
                    <div>
                      {pipeInputMode === 'single' ? (
                        <div className="space-y-1.5">
                          <label className="block text-xs font-semibold text-slate-700">Input Video (Project or Browse)</label>
                          <FilePickerInput
                            value={pipeVideoPath || selected[0] || ''}
                            onChange={setPipeVideoPath}
                            placeholder="e.g. uploads/clip.mp4 or Browse video"
                            title="Select Input Video File"
                          />
                          {sources.length > 0 && (
                            <select
                              value={pipeVideoPath || selected[0] || ''}
                              onChange={(e) => setPipeVideoPath(e.target.value)}
                              className="w-full rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-[11px] text-slate-700"
                            >
                              <option value="">Or pick from project input/ videos...</option>
                              {sources.map((s) => <option key={s.relative_path} value={s.relative_path}>{s.relative_path}</option>)}
                            </select>
                          )}
                        </div>
                      ) : (
                        <div>
                          <label className="mb-1 block text-xs font-semibold text-slate-700">Input Videos Folder (Browse or Subfolder)</label>
                          <FolderPickerInput
                            value={pipeFolderPath}
                            onChange={setPipeFolderPath}
                            placeholder="Leave empty for all input/, or Browse folder"
                            title="Select Input Videos Folder"
                          />
                        </div>
                      )}
                    </div>
                    <div>
                      <label className="mb-1 block text-xs font-semibold text-slate-700">Stage 1: Frame Sampling</label>
                      <div className="mb-1.5 grid grid-cols-2 gap-1 rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-[11px]">
                        <button type="button" onClick={() => setPipeMode('every_nth')} className={`rounded py-1 font-semibold ${pipeMode === 'every_nth' ? 'bg-white text-indigo-700 shadow-2xs' : 'text-slate-600'}`}>
                          Every Nth
                        </button>
                        <button type="button" onClick={() => setPipeMode('fps')} className={`rounded py-1 font-semibold ${pipeMode === 'fps' ? 'bg-white text-indigo-700 shadow-2xs' : 'text-slate-600'}`}>
                          Target FPS
                        </button>
                      </div>
                      {pipeMode === 'every_nth' ? (
                        <input type="number" min="1" value={pipeEveryNth} onChange={(e) => setPipeEveryNth(Math.max(1, Number(e.target.value)))} placeholder="Every Nth frame" className="w-full rounded-lg border border-slate-300 px-3 py-1.5 text-xs tabular-nums" />
                      ) : (
                        <input type="number" min="0.1" step="0.5" value={pipeTargetFps} onChange={(e) => setPipeTargetFps(Math.max(0.1, Number(e.target.value)))} placeholder="Target FPS (e.g. 2.0)" className="w-full rounded-lg border border-slate-300 px-3 py-1.5 text-xs tabular-nums" />
                      )}
                    </div>
                    <div>
                      <label className="mb-1 block text-xs font-semibold text-slate-700">Output Folder</label>
                      <FolderPickerInput value={pipeOutDir} onChange={setPipeOutDir} placeholder="pipeline_run_01" title="Select Pipeline Output Folder" />
                      <p className="mt-1 truncate font-mono text-[10px] text-slate-500">
                        {pipeOutDir.startsWith('/') || /^[A-Za-z]:/.test(pipeOutDir) ? `Custom: ${pipeOutDir}` : `Project: ${activeProjectRootLabel}output/${pipeOutDir || 'pipeline_run_01'}`}
                      </p>
                    </div>
                  </div>

                  {/* Stage Toggles & Parameters */}
                  <div className="grid gap-3 sm:grid-cols-3 mb-5">
                    <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5">
                      <label className="mb-2 flex items-center gap-2 text-xs font-semibold text-slate-900">
                        <input type="checkbox" checked={pipeEnableTransform} onChange={(e) => setPipeEnableTransform(e.target.checked)} className="rounded" />
                        Stage 2: Resize / Crop Transform
                      </label>
                      {pipeEnableTransform && (
                        <div className="space-y-2">
                          <select value={pipeResizeMode} onChange={(e) => setPipeResizeMode(e.target.value as 'letterbox' | 'fit' | 'exact')} className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1 text-xs">
                            <option value="letterbox">Letterbox</option>
                            <option value="fit">Fit (Keep Aspect)</option>
                            <option value="exact">Exact</option>
                          </select>
                          <div className="grid grid-cols-2 gap-2">
                            <input type="number" value={pipeWidth} onChange={(e) => setPipeWidth(Number(e.target.value))} placeholder="Width" className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1 text-xs" />
                            <input type="number" value={pipeHeight} onChange={(e) => setPipeHeight(Number(e.target.value))} placeholder="Height" className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1 text-xs" />
                          </div>
                        </div>
                      )}
                    </div>

                    <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5">
                      <label className="mb-2 flex items-center gap-2 text-xs font-semibold text-slate-900">
                        <input type="checkbox" checked={pipeEnableQC} onChange={(e) => setPipeEnableQC(e.target.checked)} className="rounded" />
                        Stage 3: Dataset QC
                      </label>
                      {pipeEnableQC && (
                        <div>
                          <label className="mb-1 block text-[11px] text-slate-600">Blur Threshold (Laplacian)</label>
                          <input type="number" value={pipeBlurThreshold} onChange={(e) => setPipeBlurThreshold(Number(e.target.value))} className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1 text-xs" />
                        </div>
                      )}
                    </div>

                    <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5">
                      <label className="mb-2 flex items-center gap-2 text-xs font-semibold text-slate-900">
                        <input type="checkbox" checked={pipeEnableSplit} onChange={(e) => setPipeEnableSplit(e.target.checked)} className="rounded" />
                        Stage 4: Train / Val / Test Split
                      </label>
                      {pipeEnableSplit && (
                        <div className="grid grid-cols-3 gap-1.5">
                          <input type="number" step="0.05" value={pipeTrain} onChange={(e) => setPipeTrain(Number(e.target.value))} className="w-full rounded-lg border border-slate-300 bg-white px-1.5 py-1 text-xs" title="Train" />
                          <input type="number" step="0.05" value={pipeVal} onChange={(e) => setPipeVal(Number(e.target.value))} className="w-full rounded-lg border border-slate-300 bg-white px-1.5 py-1 text-xs" title="Val" />
                          <input type="number" step="0.05" value={pipeTest} onChange={(e) => setPipeTest(Number(e.target.value))} className="w-full rounded-lg border border-slate-300 bg-white px-1.5 py-1 text-xs" title="Test" />
                        </div>
                      )}
                    </div>
                  </div>

                  <button
                    disabled={pipeRunning || (pipeInputMode === 'single' && !(pipeVideoPath || selected[0]))}
                    onClick={async () => {
                      setPipeRunning(true);
                      setError(null);
                      const stages: { operation: string; params: Record<string, unknown> }[] = [
                        {
                          operation: 'video.extract',
                          params: pipeMode === 'fps' ? { mode: 'fps', target_fps: pipeTargetFps } : { mode: 'every_nth', every_nth: pipeEveryNth },
                        },
                      ];
                      if (pipeEnableTransform) {
                        stages.push({ operation: 'image.transform', params: { resize_mode: pipeResizeMode, width: pipeWidth, height: pipeHeight } });
                      }
                      if (pipeEnableQC) {
                        stages.push({ operation: 'dataset.qc', params: { blur_threshold: pipeBlurThreshold } });
                      }
                      if (pipeEnableSplit) {
                        stages.push({ operation: 'dataset.split', params: { train_ratio: pipeTrain, val_ratio: pipeVal, test_ratio: pipeTest } });
                      }
                      try {
                        const body: Record<string, unknown> = {
                          name: 'custom_pipeline',
                          input_root_alias: 'input',
                          output_root_alias: 'output',
                          output_relative_dir: pipeOutDir.trim() || 'pipeline_run_01',
                          stages,
                        };
                        if (pipeInputMode === 'folder') {
                          body.source_folder = pipeFolderPath.trim();
                        } else {
                          body.source_video_path = (pipeVideoPath || selected[0]).trim();
                        }
                        setPipeResult(await api.runPipeline(body));
                      } catch (e) { setError(e instanceof Error ? e.message : 'Pipeline failed'); } finally { setPipeRunning(false); }
                    }}
                    className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                  >
                    <Play className="h-4 w-4" /> {pipeRunning ? 'Running Pipeline...' : pipeInputMode === 'folder' ? 'Run Pipeline on All Videos in Folder' : 'Run Configured Pipeline'}
                  </button>
                  {pipeResult && (
                    <div className="mt-5 grid gap-3 sm:grid-cols-4">
                      {pipeResult.stages.map((s) => (
                        <div key={s.stage_index} className="rounded-xl border border-emerald-200 bg-emerald-50/70 p-3.5">
                          <div className="text-xs font-bold text-emerald-900">{s.stage_index + 1}. {s.operation}</div>
                          <div className="mt-1 text-xs text-emerald-700 tabular-nums">{s.elapsed_seconds}s · {s.status}</div>
                        </div>
                      ))}
                    </div>
                  )}
                </section>

                <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                  <div className="mb-4 flex items-center gap-1.5">
                    <h2 className="text-sm font-semibold text-slate-900">Safe Batch File Manager (Dry-Run First)</h2>
                    <InfoTooltip
                      title="Safe Batch File Manager"
                      body="Bulk-renames selected project images using Prefix, Suffix, Find/Replace, and sequential zero-padding. Always runs a Dry-Run collision check first and moves files in two atomic phases so nothing is overwritten."
                      docSection="pipelines-files"
                    />
                  </div>
                  <div className="grid gap-3 sm:grid-cols-4 mb-3">
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Prefix</label>
                      <input type="text" value={renamePrefix} onChange={(e) => setRenamePrefix(e.target.value)} placeholder="clean_" className="w-full rounded-lg border border-slate-300 px-3 py-1.5 text-xs" />
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Suffix (optional)</label>
                      <input type="text" value={renameSuffix} onChange={(e) => setRenameSuffix(e.target.value)} placeholder="_v2" className="w-full rounded-lg border border-slate-300 px-3 py-1.5 text-xs" />
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Remove / Find Text</label>
                      <input type="text" value={renameRemove} onChange={(e) => setRenameRemove(e.target.value)} placeholder="raw_" className="w-full rounded-lg border border-slate-300 px-3 py-1.5 text-xs" />
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Replace With</label>
                      <input type="text" value={renameReplace} onChange={(e) => setRenameReplace(e.target.value)} placeholder="frame_" className="w-full rounded-lg border border-slate-300 px-3 py-1.5 text-xs" />
                    </div>
                  </div>
                  <div className="flex flex-wrap items-center gap-3">
                    <button
                      disabled={selectedImages.length === 0}
                      onClick={async () => {
                        setRenameDone(null);
                        try {
                          setRenamePlan(
                            await api.previewRename({
                              root_alias: 'output',
                              relative_paths: selectedImages.slice(0, 100),
                              prefix: renamePrefix,
                              suffix: renameSuffix,
                              remove_text: renameRemove,
                              replace_with: renameReplace,
                              sequential: true,
                              zero_pad: 4,
                              start_index: 1,
                            })
                          );
                        } catch (e) { setError(e instanceof Error ? e.message : 'Preview failed'); }
                      }}
                      className="rounded-xl border border-slate-300 px-4 py-2 text-xs font-semibold text-slate-800 hover:bg-slate-50 disabled:opacity-50"
                    >
                      Preview Dry-Run Plan ({Math.min(selectedImages.length, 100)} files)
                    </button>
                    {renamePlan && !renamePlan.has_collisions && (
                      <button
                        onClick={async () => {
                          const res = await api.executeRename({
                            root_alias: 'output',
                            relative_paths: selectedImages.slice(0, 100),
                            prefix: renamePrefix,
                            suffix: renameSuffix,
                            remove_text: renameRemove,
                            replace_with: renameReplace,
                            sequential: true,
                            zero_pad: 4,
                            start_index: 1,
                          });
                          setRenameDone(`Renamed ${res.renamed} files safely (0 collisions).`);
                          setRenamePlan(null);
                        }}
                        className="rounded-xl bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800"
                      >
                        Execute Approved Plan
                      </button>
                    )}
                    {renamePlan && renamePlan.has_collisions && (
                      <span className="text-xs font-semibold text-rose-700">Collision detected — adjust prefix/suffix before executing.</span>
                    )}
                  </div>
                  {renameDone && <div className="mt-3 text-xs font-medium text-emerald-700">{renameDone}</div>}
                  {renamePlan && (
                    <div className="mt-4 max-h-48 overflow-y-auto rounded-xl bg-slate-50 p-3 font-mono text-xs ring-1 ring-slate-200">
                      {renamePlan.operations.slice(0, 12).map((op) => (
                        <div key={op.source_relative} className="flex items-center justify-between py-1">
                          <span className="truncate text-slate-500">{op.source_relative}</span>
                          <span className="mx-2 text-slate-300">→</span>
                          <span className="font-semibold text-slate-900">{op.target_relative}</span>
                        </div>
                      ))}
                    </div>
                  )}
                </section>
              </div>
            )}

            {/* SEGMENTATION */}
            {tab === 'segmentation' && (
              <div className="space-y-6">
                <div className="grid gap-4 sm:grid-cols-3">
                  {models.map((m) => (
                    <div key={m.model_id} className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                      <div className="mb-2 flex items-center justify-between">
                        <span className="text-sm font-bold text-slate-900">{m.display_name}</span>
                        <span className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${m.available ? 'bg-emerald-50 text-emerald-700' : 'bg-amber-50 text-amber-700'}`}>
                          {m.available ? 'Ready' : 'GPU Extra'}
                        </span>
                      </div>
                      <div className="mb-2 text-xs text-slate-600">Modes: {m.supported_modes.join(', ')}</div>
                      {m.unavailable_reason && <p className="text-xs text-slate-500">{m.unavailable_reason}</p>}
                    </div>
                  ))}
                </div>
                <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                  <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h2 className="text-sm font-semibold text-slate-900">Automatic Segmentation &amp; Polygon Control</h2>
                      <p className="text-xs text-slate-500">
                        Segment <strong>{selectedImages.length}</strong> selected image(s)/frame(s) using SAM 2, SAM 3, or DINOv3 + SAM 2 and export Label Studio polygon labels.
                      </p>
                    </div>
                    <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800">
                      {infUploadingModel ? 'Uploading Weight...' : 'Upload Model Weight (./models/)'}
                      <input
                        type="file"
                        accept=".pt,.pth,.safetensors,.onnx"
                        className="hidden"
                        onChange={async (e) => {
                          const file = e.target.files?.[0];
                          if (!file) return;
                          setInfUploadingModel(true);
                          setError(null);
                          try {
                            await api.uploadInferenceModel(file);
                            api.models().then((m) => setModels(m.models)).catch(() => {});
                          } catch (err) {
                            setError(String(err));
                          } finally {
                            setInfUploadingModel(false);
                            e.target.value = '';
                          }
                        }}
                      />
                    </label>
                  </div>

                  {/* Input Mode Switcher: Videos vs. Images */}
                  <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                    <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-xs">
                      <button
                        type="button"
                        onClick={() => { setSamInputMode('videos'); setSamSaveVideo(true); setSamSaveFrames(false); }}
                        className={`rounded-md px-3 py-1 font-semibold ${samInputMode === 'videos' ? 'bg-indigo-600 text-white shadow-2xs' : 'text-slate-600 hover:text-slate-900'}`}
                      >
                        Segment Videos
                      </button>
                      <button
                        type="button"
                        onClick={() => { setSamInputMode('images'); setSamSaveFrames(true); setSamSaveVideo(false); }}
                        className={`rounded-md px-3 py-1 font-semibold ${samInputMode === 'images' ? 'bg-indigo-600 text-white shadow-2xs' : 'text-slate-600 hover:text-slate-900'}`}
                      >
                        Segment Images
                      </button>
                    </div>
                    <span className="text-[11px] text-slate-500">
                      {samInputMode === 'images'
                        ? 'Image mode saves annotated image overlays + polygon JSON by default.'
                        : 'Video mode saves an overlay MP4 by default (optionally save frames too).'}
                    </span>
                  </div>

                  {samInputMode === 'videos' ? (
                    <div className="mb-4 grid gap-3 rounded-xl border border-slate-200 bg-slate-50/70 p-4 sm:grid-cols-4">
                      <div className="sm:col-span-2">
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">Select Video (from Video Studio / input/)</label>
                        <select
                          value={samVideoPath || (sources[0]?.relative_path ?? '')}
                          onChange={(e) => setSamVideoPath(e.target.value)}
                          className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-900"
                        >
                          {sources.length === 0 && <option value="">No videos uploaded yet</option>}
                          {sources.map((s) => (
                            <option key={s.relative_path} value={s.relative_path}>{s.relative_path}</option>
                          ))}
                        </select>
                      </div>
                      <div>
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">Sample Every Nth Frame</label>
                        <input
                          type="number"
                          min={1}
                          value={samVideoEveryNth}
                          onChange={(e) => setSamVideoEveryNth(Math.max(1, Number(e.target.value)))}
                          className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs tabular-nums"
                        />
                      </div>
                      <div className="flex items-end gap-2">
                        <label className="inline-flex cursor-pointer items-center justify-center rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100">
                          {uploadingVideo ? 'Uploading...' : 'Upload Video'}
                          <input
                            type="file"
                            accept="video/*"
                            className="hidden"
                            onChange={async (e) => {
                              const file = e.target.files?.[0];
                              if (!file) return;
                              setUploadingVideo(true);
                              setError(null);
                              try {
                                const up = await api.uploadVideo(file);
                                const list = await api.sources(sourceSubdir);
                                setSources(list.items);
                                setSamVideoPath(up.relative_path);
                              } catch (err) {
                                setError(String(err));
                              } finally {
                                setUploadingVideo(false);
                                e.target.value = '';
                              }
                            }}
                          />
                        </label>
                        <button
                          disabled={samExtractingVideo || !(samVideoPath || sources[0]?.relative_path)}
                          onClick={() => {
                            const targetVid = samVideoPath || sources[0]?.relative_path;
                            if (targetVid) extractAndSelectFrames(targetVid, 'sam2_frames', 'sam');
                          }}
                          className="flex-1 rounded-lg bg-indigo-600 px-2.5 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                        >
                          {samExtractingVideo ? 'Extracting...' : 'Load Frames'}
                        </button>
                      </div>
                    </div>
                  ) : (
                    <div className="mb-4 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-slate-50/70 p-4">
                      <div className="text-xs text-slate-700">
                        <strong>{selectedImages.length}</strong> image(s) queued from <code className="font-mono">{imgSourceLabel || `${imgRoot}/`}</code>. Upload images or browse any folder/image below:
                      </div>
                      <div className="flex flex-wrap items-center gap-2">
                        <label className="inline-flex cursor-pointer items-center gap-1 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700">
                          {uploadingImages ? 'Uploading...' : '+ Upload Image(s)'}
                          <input
                            type="file"
                            accept="image/*"
                            multiple
                            className="hidden"
                            onChange={async (e) => {
                              const files = Array.from(e.target.files || []);
                              if (files.length === 0) return;
                              setUploadingImages(true);
                              setError(null);
                              try {
                                const uploaded: string[] = [];
                                for (const f of files) {
                                  const up = await api.uploadImage(f, 'seg_uploads');
                                  uploaded.push(up.relative_path);
                                }
                                setImgRoot('output');
                                setImgSourceLabel('seg_uploads');
                                setSelectedImages(uploaded);
                                api.images('output', 'seg_uploads', 2000, 0).then((r) => setImageEntries(r.items)).catch(() => {});
                              } catch (err) { setError(String(err)); }
                              finally { setUploadingImages(false); e.target.value = ''; }
                            }}
                          />
                        </label>
                        <button
                          type="button"
                          onClick={() => browseImagesWithDockerFallback('folder', 'Select Image Folder for Segmentation')}
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100"
                        >
                          <FolderOpen className="h-3.5 w-3.5" /> Browse Image Folder
                        </button>
                      </div>
                    </div>
                  )}

                  <div className="grid gap-3 sm:grid-cols-5 mb-3">
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Segmentation Model</label>
                      <select value={samModelChoice} onChange={(e) => setSamModelChoice(e.target.value)} className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs">
                        <option value="sam2-hiera-large">SAM 2 (Hiera Large · Open-Source)</option>
                        <option value="sam3-text">SAM 3 (Text / Exemplar · Gated)</option>
                        <option value="dinov3-sam2">DINOv3 + SAM 2 (Few-Shot)</option>
                      </select>
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Class Label(s) (comma-separated)</label>
                      <input type="text" value={samLabel} onChange={(e) => setSamLabel(e.target.value)} placeholder="e.g. person, car, defect" className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs" />
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Max Polygons / Image</label>
                      <input type="number" min={1} max={200} value={samMaxPolygons} onChange={(e) => setSamMaxPolygons(Number(e.target.value))} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs tabular-nums" />
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Max Points / Polygon</label>
                      <input type="number" min={3} max={256} value={samMaxPoints} onChange={(e) => setSamMaxPoints(Number(e.target.value))} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs tabular-nums" />
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Output Folder</label>
                      <FolderPickerInput value={samOutDir} onChange={setSamOutDir} placeholder="sam2_polygons" title="Select Auto Segment Output Folder" />
                    </div>
                  </div>
                  <p className="mb-3 text-[11px] text-slate-500">
                    Note: Foundation segmentation models have different label vocabularies — <strong>SAM 2</strong> generates class-agnostic instance masks tagged with your class labels; <strong>SAM 3</strong> supports open-vocabulary text labels; <strong>DINOv3 + SAM 2</strong> matches visual exemplars (see <em>Embeddings &amp; One-Shot Labeling</em> for interactive box-prompted few-shot labeling).
                  </p>
                  <div className="mb-3 flex flex-wrap items-center gap-5">
                    {samInputMode === 'videos' && (
                      <label className="inline-flex cursor-pointer items-center gap-2 text-xs font-medium text-slate-700">
                        <input
                          type="checkbox"
                          checked={samSaveVideo}
                          onChange={(e) => setSamSaveVideo(e.target.checked)}
                          className="h-4 w-4 rounded border-slate-300 text-indigo-600"
                        />
                        Save overlay video (.mp4)
                      </label>
                    )}
                    <label className="inline-flex cursor-pointer items-center gap-2 text-xs font-medium text-slate-700">
                      <input
                        type="checkbox"
                        checked={samSaveFrames}
                        onChange={(e) => setSamSaveFrames(e.target.checked)}
                        className="h-4 w-4 rounded border-slate-300 text-indigo-600"
                      />
                      {samInputMode === 'images' ? 'Save annotated images (.jpg)' : 'Also save individual overlay frames (.jpg)'}
                    </label>
                  </div>
                  <div className="flex flex-wrap items-center gap-3 mb-4">
                    <button
                      disabled={samRunning || selectedImages.length === 0}
                      onClick={async () => {
                        setSamRunning(true);
                        setSamStatus(null);
                        setSamVideoRel(null);
                        setError(null);
                        try {
                          const labelsList = samLabel.split(',').map((s) => s.trim()).filter(Boolean);
                          const res = await api.runSam2Predict({
                            model_id: samModelChoice,
                            input_mode: samInputMode,
                            input_root_alias: imgRoot,
                            relative_paths: selectedImages.slice(0, 25),
                            output_relative_dir: samOutDir.trim() || 'sam2_polygons',
                            label: labelsList[0] || 'Object',
                            labels: labelsList.length > 0 ? labelsList : ['Object'],
                            max_polygons: samMaxPolygons,
                            max_points_per_polygon: samMaxPoints,
                            save_frames: samSaveFrames,
                            save_video: samInputMode === 'videos' ? samSaveVideo : false,
                          });
                          setSamOverlays(res.overlay_relative_paths || []);
                          setSamVideoRel(res.overlay_video_relative_path || null);
                          setLsExportPreview(JSON.stringify(res.label_studio_json, null, 2));
                          const vidNote = res.overlay_video_file ? ` · Saved overlay video: ${res.overlay_video_file}` : '';
                          setSamStatus(`Finished — segmented ${res.images_processed} image(s)${res.frames_saved ? ' + saved images' : ''}${vidNote}`);
                        } catch (e) {
                          setError(e instanceof Error ? e.message : 'Segmentation prediction failed');
                        } finally {
                          setSamRunning(false);
                        }
                      }}
                      className="rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                    >
                      {samRunning ? 'Running Segmentation...' : 'Run Automatic Segmentation'}
                    </button>
                    <button
                      onClick={async () => {
                        setError(null);
                        try {
                          let res = await api.exportLabelStudio({
                            model_version: 'sam2-hiera-large',
                            output_relative_dir: samOutDir.trim() || 'sam2_polygons',
                          });
                          if (!res.label_studio_json || (Array.isArray(res.label_studio_json) && res.label_studio_json.length === 0)) {
                            res = await api.exportLabelStudio({
                              model_version: 'sam2-hiera-large',
                              tasks: [{ image_url: '/data/local-files/?d=output/sample.jpg', original_width: 640, original_height: 360, predictions: [{ label: samLabel || 'Object', points_xy: [[64, 36], [320, 36], [320, 180], [64, 180]], score: 0.94 }] }],
                            });
                          }
                          const text = JSON.stringify(res.label_studio_json, null, 2);
                          setLsExportPreview(text);
                          const blob = new Blob([text], { type: 'application/json' });
                          const url = URL.createObjectURL(blob);
                          const a = document.createElement('a');
                          a.href = url;
                          a.download = 'sam2_polygon_labels.json';
                          a.click();
                          URL.revokeObjectURL(url);
                        } catch (err) {
                          setError(String(err));
                        }
                      }}
                      className="rounded-xl border border-slate-200 bg-slate-50 px-4 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-100"
                    >
                      Export Polygon Labels (.json)
                    </button>
                  </div>
                  {samStatus && (
                    <div className="mb-4 flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-xs font-semibold text-emerald-800">
                      <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                      <span>{samStatus}</span>
                    </div>
                  )}
                  {samVideoRel && (
                    <div className="mb-4">
                      <div className="mb-1.5 text-xs font-semibold text-slate-700">Saved Segmentation Overlay Video</div>
                      <video
                        controls
                        className="max-h-72 w-full rounded-xl border border-slate-200 bg-black"
                        src={api.mediaPreviewUrl('output', samVideoRel, activeProjectId)}
                      />
                    </div>
                  )}
                  {samOverlays.length > 0 && (
                    <div className="mb-4">
                      <div className="mb-2 text-xs font-semibold text-slate-700">Saved Segmented Overlay Frames ({samOverlays.length})</div>
                      <div className="grid gap-3 sm:grid-cols-3 lg:grid-cols-4">
                        {samOverlays.map((ov) => (
                          <div key={ov} className="overflow-hidden rounded-xl border border-slate-200 bg-slate-50">
                            <img
                              src={api.mediaPreviewUrl('output', ov, activeProjectId)}
                              alt={ov}
                              className="aspect-video w-full object-cover"
                            />
                            <div className="truncate px-2 py-1 font-mono text-[10px] text-slate-600">{ov}</div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                  {lsExportPreview && <pre className="max-h-72 overflow-auto rounded-xl bg-slate-950 p-4 text-xs text-emerald-300">{lsExportPreview}</pre>}
                </section>
              </div>
            )}

            {/* LIVE VIDEO INFERENCE & MLFLOW-STYLE METRICS STUDIO (VO-049) */}
            {tab === 'live_inference' && (
              <div className="space-y-6">
                {/* Launcher Card */}
                <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                  <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <div className="flex items-center gap-1.5">
                        <h2 className="text-sm font-semibold text-slate-900">Run Video Inference Session</h2>
                        <InfoTooltip
                          title="Supported Weights & Run Tracking"
                          body="Detection, Segmentation & Classification run pure Apache-2.0/MIT/BSD runtimes: ONNX Runtime (.onnx), HuggingFace Transformers dirs, and PyTorch TorchScript (.pt/.torchscript). Depth runs Depth Anything V2 (HF dir) or *depth*.onnx. Unsupported weights raise explicit errors instead of falling back silently. Every execution logs a separate run in this project."
                          docSection="live-inference"
                        />
                      </div>
                      <p className="text-xs text-slate-500">
                        Select or upload a trained weight and optional YAML/JSON config to run tracked inference.
                      </p>
                    </div>
                    <div className="flex items-center gap-2">
                      <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800">
                        {infUploadingModel ? 'Uploading Model...' : 'Upload Model Weight'}
                        <input
                          type="file"
                          accept=".onnx,.pt,.pth,.safetensors,.torchscript,.jit,.engine,.plan,.tflite,.mlpackage,.mlmodel,.gguf,.bin,.h5,.pb"
                          className="hidden"
                          onChange={async (e) => {
                            const file = e.target.files?.[0];
                            if (!file) return;
                            setInfUploadingModel(true);
                            setError(null);
                            try {
                              const uploaded = await api.uploadInferenceModel(file);
                              const list = await api.inferenceModels();
                              setInfModels(list.models);
                              setInfSelectedModel(uploaded.name);
                            } catch (err) {
                              setError(String(err));
                            } finally {
                              setInfUploadingModel(false);
                              e.target.value = '';
                            }
                          }}
                        />
                      </label>
                      <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-800 hover:bg-slate-50">
                        {infUploadingConfig ? 'Uploading Config...' : 'Upload Config (YAML/JSON)'}
                        <input
                          type="file"
                          accept=".yaml,.yml,.json,.toml,.cfg,.ini"
                          className="hidden"
                          onChange={async (e) => {
                            const file = e.target.files?.[0];
                            if (!file) return;
                            setInfUploadingConfig(true);
                            setError(null);
                            try {
                              const uploaded = await api.uploadInferenceConfig(file);
                              const list = await api.inferenceModels();
                              setInfModels(list.models);
                              setInfConfigs(list.configs || []);
                              setInfSelectedConfig(uploaded.name);
                            } catch (err) {
                              setError(String(err));
                            } finally {
                              setInfUploadingConfig(false);
                              e.target.value = '';
                            }
                          }}
                        />
                      </label>
                      <button
                        onClick={() => {
                          api.inferenceModels().then((r) => {
                            setInfModels(r.models);
                            setInfConfigs(r.configs || []);
                          }).catch(() => {});
                          api.inferenceRuns().then((r) => setInfRuns(r.runs)).catch(() => {});
                        }}
                        className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100"
                      >
                        <RefreshCw className="h-3.5 w-3.5" /> Refresh
                      </button>
                    </div>
                  </div>

                  <div className="grid gap-4 sm:grid-cols-4">
                    <div>
                      <label className="mb-1 block text-xs font-semibold text-slate-700">Model Weight (./models/)</label>
                      <select
                        value={infSelectedModel}
                        onChange={(e) => setInfSelectedModel(e.target.value)}
                        className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs text-slate-900"
                      >
                        <option value="builtin_telemetry_probe">builtin_telemetry_probe (Built-in Telemetry)</option>
                        {infModels
                          .filter((m) => {
                            const n = m.name.toLowerCase();
                            if (infModelTask === 'depth') return /depth|dpt|midas/.test(n);
                            if (infModelTask === 'segmentation') return /seg|sam|mask/.test(n) && !/depth/.test(n);
                            if (infModelTask === 'detection') return !/depth|dpt|midas|ocr|vlm|clip/.test(n) && !/-seg\./.test(n) && n !== 'model.safetensors';
                            if (infModelTask === 'ocr') return /ocr|trocr|paddle|text|easyocr/.test(n);
                            if (infModelTask === 'vlm') return /vlm|vl|qwen|llava|florence|gguf/.test(n);
                            return !/depth|dpt|midas/.test(n);
                          })
                          .map((m) => (
                            <option key={m.name} value={m.name}>
                              {m.name} ({m.size_mb} MB · {m.format})
                            </option>
                          ))}
                      </select>
                    </div>

                    <div>
                      <label className="mb-1 block text-xs font-semibold text-slate-700">Model Type / Task</label>
                      <select
                        value={infModelTask}
                        onChange={(e) => setInfModelTask(e.target.value)}
                        className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs text-slate-900"
                      >
                        <option value="detection">Object Detection</option>
                        <option value="segmentation">Segmentation</option>
                        <option value="classification">Classification</option>
                        <option value="ocr">OCR (Text Recognition)</option>
                        <option value="vlm">Vision-Language Model (VLM)</option>
                        <option value="depth">Depth Estimation</option>
                        <option value="custom">Custom Vision Model</option>
                      </select>
                    </div>

                    <div>
                      <div className="mb-1 flex items-center justify-between">
                        <label className="text-xs font-semibold text-slate-700">Input Source</label>
                        <div className="flex gap-1 text-[10px]">
                          <button
                            type="button"
                            onClick={() => setInfInputMode('single')}
                            className={`rounded px-1.5 py-0.5 font-semibold ${infInputMode === 'single' ? 'bg-indigo-600 text-white' : 'bg-slate-100 text-slate-600'}`}
                          >
                            Video
                          </button>
                          <button
                            type="button"
                            onClick={() => setInfInputMode('folder')}
                            className={`rounded px-1.5 py-0.5 font-semibold ${infInputMode === 'folder' ? 'bg-indigo-600 text-white' : 'bg-slate-100 text-slate-600'}`}
                          >
                            Folder
                          </button>
                        </div>
                      </div>
                      {infInputMode === 'single' ? (
                        <div className="space-y-1.5">
                          <FilePickerInput
                            value={infSelectedVideo}
                            onChange={setInfSelectedVideo}
                            placeholder="Pick project video or Browse file"
                            title="Select Video File for Live Inference"
                          />
                          {sources.length > 0 && (
                            <select
                              value={infSelectedVideo}
                              onChange={(e) => setInfSelectedVideo(e.target.value)}
                              className="w-full rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-[11px] text-slate-700"
                            >
                              <option value="">Or choose from project input/...</option>
                              {sources.map((s) => (
                                <option key={s.relative_path} value={s.relative_path}>{s.relative_path}</option>
                              ))}
                            </select>
                          )}
                        </div>
                      ) : (
                        <FolderPickerInput
                          value={infVideoFolder}
                          onChange={setInfVideoFolder}
                          placeholder="e.g. uploads or Browse folder"
                          title="Select Video Folder for Batch Live Inference"
                        />
                      )}
                    </div>

                    <div>
                      <label className="mb-1 block text-xs font-semibold text-slate-700">Config File (Optional · YAML/JSON)</label>
                      <select
                        value={infSelectedConfig}
                        onChange={(e) => setInfSelectedConfig(e.target.value)}
                        className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs text-slate-900"
                      >
                        <option value="">None (Use Default / UI Settings)</option>
                        {infConfigs.map((c) => (
                          <option key={c.name} value={c.name}>
                            {c.name} ({c.format})
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>

                  <div className="mt-4 grid gap-4 sm:grid-cols-3">
                    <div>
                      <label className="mb-1 block text-xs font-semibold text-slate-700">Run Name (MLflow-style)</label>
                      <input
                        value={infRunName}
                        onChange={(e) => setInfRunName(e.target.value)}
                        className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs text-slate-900"
                        placeholder="eval-run-01"
                      />
                    </div>
                    <div>
                      <label className="mb-1 block text-xs font-semibold text-slate-700">Output Folder (output/)</label>
                      <FolderPickerInput value={infOutputDir} onChange={setInfOutputDir} placeholder="inference_runs" title="Select Live Inference Output Folder" />
                    </div>
                    <div className="flex items-end text-[11px] text-slate-500">
                      {infSelectedConfig
                        ? `Active config '${infSelectedConfig}' overrides matching keys (conf, classes, imgsz, boxes, masks, auto_resize).`
                        : 'No config selected — running with default / UI settings below.'}
                    </div>
                  </div>

                  {(infModelTask === 'vlm' || infModelTask === 'ocr') && (
                    <div className="mt-4">
                      <label className="mb-1 block text-xs font-semibold text-slate-700">
                        {infModelTask === 'vlm' ? 'VLM Prompt / Instruction' : 'OCR Target / Language Hint (Optional)'}
                      </label>
                      <input
                        value={infPrompt}
                        onChange={(e) => setInfPrompt(e.target.value)}
                        className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs text-slate-900"
                        placeholder={infModelTask === 'vlm' ? 'e.g., Describe safety hazards or count objects in this frame' : 'e.g., Extract license plates or serial numbers'}
                      />
                    </div>
                  )}

                  {/* Model Input Size & Auto-Resize Policy */}
                  <div className="mt-4 grid gap-4 rounded-xl border border-slate-200 bg-slate-50/70 p-4 sm:grid-cols-4">
                    <div>
                      <label className="mb-1 block text-xs font-semibold text-slate-700">Model Input Width (px)</label>
                      <input
                        type="number"
                        min={16}
                        placeholder="Auto (Native)"
                        value={infInputWidth}
                        onChange={(e) => setInfInputWidth(e.target.value)}
                        className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs text-slate-900"
                      />
                    </div>
                    <div>
                      <label className="mb-1 block text-xs font-semibold text-slate-700">Model Input Height (px)</label>
                      <input
                        type="number"
                        min={16}
                        placeholder="Auto (Native)"
                        value={infInputHeight}
                        onChange={(e) => setInfInputHeight(e.target.value)}
                        className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs text-slate-900"
                      />
                    </div>
                    <div className="flex flex-col justify-center">
                      <label className="flex cursor-pointer items-center gap-2 text-xs font-semibold text-slate-800">
                        <input
                          type="checkbox"
                          checked={infAutoResize}
                          onChange={(e) => setInfAutoResize(e.target.checked)}
                          className="h-4 w-4 rounded border-slate-300 text-indigo-600"
                        />
                        Auto-Resize Video to Input Size
                      </label>
                      <span className="mt-1 text-[11px] text-slate-500">
                        {infAutoResize
                          ? 'Mismatched videos will be resized automatically.'
                          : 'Strict mode: rejects videos whose resolution differs.'}
                      </span>
                    </div>
                    <div>
                      <label className="mb-1 block text-xs font-semibold text-slate-700">Resize Mode</label>
                      <select
                        disabled={!infAutoResize}
                        value={infResizeMode}
                        onChange={(e) => setInfResizeMode(e.target.value as 'letterbox' | 'stretch')}
                        className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs text-slate-900 disabled:opacity-50"
                      >
                        <option value="letterbox">Letterbox (Preserve Aspect)</option>
                        <option value="stretch">Stretch (Exact W×H)</option>
                      </select>
                    </div>
                  </div>

                  <div className="mt-4 grid gap-4 sm:grid-cols-4">
                    <div>
                      <label className="mb-1 block text-xs font-semibold text-slate-700">Every Nth Frame</label>
                      <input
                        type="number"
                        min={1}
                        value={infEveryNth}
                        onChange={(e) => setInfEveryNth(Math.max(1, Number(e.target.value)))}
                        className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs text-slate-900"
                      />
                    </div>
                    <div>
                      <label className="mb-1 block text-xs font-semibold text-slate-700">Confidence Threshold</label>
                      <input
                        type="number"
                        step={0.05}
                        min={0}
                        max={1}
                        value={infConfThreshold}
                        onChange={(e) => setInfConfThreshold(Number(e.target.value))}
                        className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs text-slate-900"
                      />
                    </div>
                    <div>
                      <label className="mb-1 block text-xs font-semibold text-slate-700">Max Frames</label>
                      <input
                        type="number"
                        min={1}
                        max={500}
                        value={infMaxFrames}
                        onChange={(e) => setInfMaxFrames(Math.max(1, Number(e.target.value)))}
                        className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs text-slate-900"
                      />
                    </div>
                    <div className="flex flex-col justify-end gap-2">
                      <label className="inline-flex cursor-pointer items-center gap-1.5 text-[11px] font-medium text-slate-700">
                        <input
                          type="checkbox"
                          checked={infSaveFrames}
                          onChange={(e) => setInfSaveFrames(e.target.checked)}
                          className="h-3.5 w-3.5 rounded border-slate-300 text-indigo-600"
                        />
                        Save individual frames
                      </label>
                      <button
                        disabled={infRunning || (infInputMode === 'single' ? !infSelectedVideo : !infVideoFolder.trim())}
                        onClick={async () => {
                          setInfRunning(true);
                          setError(null);
                          try {
                            const res = await api.runInference({
                              video_relative_path: infInputMode === 'single' ? infSelectedVideo : undefined,
                              video_folder_relative_path: infInputMode === 'folder' ? infVideoFolder.trim() : undefined,
                              model_name: infSelectedModel,
                              config_name: infSelectedConfig || null,
                              output_relative_dir: infOutputDir.trim() || 'inference_runs',
                              run_name: infRunName || 'inference-run',
                              model_task: infModelTask,
                              prompt: infPrompt || undefined,
                              every_nth: infEveryNth,
                              conf_threshold: infConfThreshold,
                              max_frames: infMaxFrames,
                              input_width: infInputWidth ? Number(infInputWidth) : null,
                              input_height: infInputHeight ? Number(infInputHeight) : null,
                              auto_resize: infAutoResize,
                              resize_mode: infResizeMode,
                              save_frames: infSaveFrames,
                            });
                            setInfActiveRun(res.run);
                            const all = await api.inferenceRuns();
                            setInfRuns(all.runs);
                          } catch (err) {
                            setError(String(err));
                          } finally {
                            setInfRunning(false);
                          }
                        }}
                        className="flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white shadow-sm hover:bg-indigo-700 disabled:opacity-50"
                      >
                        <Play className="h-3.5 w-3.5" /> {infRunning ? 'Running Inference...' : 'Run Live Inference'}
                      </button>
                    </div>
                  </div>
                </section>

                {/* Active Run Telemetry: Video + KPIs + SVG Charts + Exports */}
                {infActiveRun && (
                  <div className="space-y-6">
                    <div className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-slate-200 bg-white px-5 py-3 shadow-2xs">
                      <div className="text-xs font-semibold text-slate-800">
                        Active Run: <span className="font-mono text-indigo-700">{infActiveRun.run_name || infActiveRun.run_id}</span>
                      </div>
                      <div className="flex flex-wrap items-center gap-2">
                        <a
                          href={`/api/v1/inference/runs/${encodeURIComponent(infActiveRun.run_id)}/export?fmt=csv&project_id=${encodeURIComponent(activeProjectId)}`}
                          download
                          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100"
                        >
                          <Download className="h-3.5 w-3.5" /> Export CSV
                        </a>
                        <a
                          href={`/api/v1/inference/runs/${encodeURIComponent(infActiveRun.run_id)}/export?fmt=json&project_id=${encodeURIComponent(activeProjectId)}`}
                          download
                          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100"
                        >
                          <Download className="h-3.5 w-3.5" /> Export JSON
                        </a>
                        <a
                          href={`/api/v1/inference/runs/${encodeURIComponent(infActiveRun.run_id)}/export?fmt=html&project_id=${encodeURIComponent(activeProjectId)}`}
                          target="_blank"
                          rel="noreferrer"
                          className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700"
                        >
                          <Activity className="h-3.5 w-3.5" /> Open Interactive Plotly Dashboard
                        </a>
                      </div>
                    </div>
                    <div className="grid gap-4 sm:grid-cols-4">
                      {[
                        { label: 'Mean Latency', value: `${infActiveRun.metrics.mean_latency_ms} ms`, sub: `${infActiveRun.model_name} (${infActiveRun.model_task || 'detection'})` },
                        { label: 'P95 Latency', value: `${infActiveRun.metrics.p95_latency_ms} ms`, sub: `${infActiveRun.metrics.frames_evaluated} frames evaluated` },
                        { label: 'Mean Throughput', value: `${infActiveRun.metrics.mean_fps} FPS`, sub: infActiveRun.params?.auto_resized ? `Resized: ${String(infActiveRun.params.native_resolution)} → ${String(infActiveRun.params.effective_resolution)}` : `Native: ${String(infActiveRun.params?.native_resolution || 'auto')}` },
                        { label: 'Total Detections', value: String(infActiveRun.metrics.total_detections), sub: `Mean conf: ${infActiveRun.metrics.mean_confidence}` },
                      ].map((kpi) => (
                        <div key={kpi.label} className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                          <div className="text-xs font-semibold tracking-wide text-slate-500 uppercase">{kpi.label}</div>
                          <div className="mt-2 text-2xl font-bold text-slate-900 tabular-nums">{kpi.value}</div>
                          <div className="mt-1 truncate text-xs text-slate-500">{kpi.sub}</div>
                        </div>
                      ))}
                    </div>

                    <div className="grid gap-6 lg:grid-cols-2">
                      {/* Video Playback */}
                      <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                          <h3 className="text-xs font-semibold text-slate-900 uppercase">
                            {infActiveRun.annotated_video_relative_path ? 'Annotated Predictions (Boxes + Masks)' : 'Evaluated Video Playback'}
                          </h3>
                          <span className="rounded-full bg-indigo-50 px-2.5 py-0.5 font-mono text-[10px] font-semibold text-indigo-700">
                            {infActiveRun.runtime_backend || 'telemetry_probe'}
                          </span>
                        </div>
                        <video
                          key={`${activeProjectId}:${infActiveRun.annotated_video_relative_path || infActiveRun.video_relative_path}`}
                          src={
                            infActiveRun.annotated_video_relative_path
                              ? api.mediaPreviewUrl('output', infActiveRun.annotated_video_relative_path, activeProjectId)
                              : api.mediaPreviewUrl('input', infActiveRun.video_relative_path, activeProjectId)
                          }
                          controls
                          className="aspect-video w-full rounded-xl bg-black"
                        />
                        {infActiveRun.class_counts && Object.keys(infActiveRun.class_counts).length > 0 && (
                          <div className="mt-3 flex flex-wrap gap-1.5">
                            {Object.entries(infActiveRun.class_counts).map(([cls, cnt]) => (
                              <span key={cls} className="rounded-md bg-emerald-50 px-2 py-0.5 text-[11px] font-semibold text-emerald-700 ring-1 ring-emerald-600/20">
                                {cls}: {cnt}
                              </span>
                            ))}
                          </div>
                        )}
                      </section>

                      {/* Per-Frame SVG Charts */}
                      <section className="space-y-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                        <div>
                          <div className="mb-2 flex items-center justify-between">
                            <h3 className="text-xs font-semibold text-slate-900 uppercase">Per-Frame Latency (ms)</h3>
                            <span className="text-[11px] text-slate-500">Lower is faster</span>
                          </div>
                          {(() => {
                            const pts = infActiveRun.series || [];
                            const maxLat = Math.max(1, ...pts.map((p) => p.latency_ms));
                            const poly = pts
                              .map((p, i) => {
                                const x = pts.length > 1 ? (i / (pts.length - 1)) * 380 + 10 : 200;
                                const y = 90 - (p.latency_ms / maxLat) * 75;
                                return `${x.toFixed(1)},${y.toFixed(1)}`;
                              })
                              .join(' ');
                            return (
                              <svg viewBox="0 0 400 100" className="h-28 w-full rounded-xl bg-slate-950 p-2">
                                <polyline fill="none" stroke="#818cf8" strokeWidth="2.5" points={poly} />
                              </svg>
                            );
                          })()}
                        </div>

                        <div>
                          <div className="mb-2 flex items-center justify-between">
                            <h3 className="text-xs font-semibold text-slate-900 uppercase">Mean Confidence Over Time</h3>
                            <span className="text-[11px] text-slate-500">0.0 – 1.0</span>
                          </div>
                          {(() => {
                            const pts = infActiveRun.series || [];
                            const poly = pts
                              .map((p, i) => {
                                const x = pts.length > 1 ? (i / (pts.length - 1)) * 380 + 10 : 200;
                                const y = 90 - Math.min(1, Math.max(0, p.avg_confidence)) * 75;
                                return `${x.toFixed(1)},${y.toFixed(1)}`;
                              })
                              .join(' ');
                            return (
                              <svg viewBox="0 0 400 100" className="h-28 w-full rounded-xl bg-slate-950 p-2">
                                <polyline fill="none" stroke="#34d399" strokeWidth="2.5" points={poly} />
                              </svg>
                            );
                          })()}
                        </div>
                      </section>
                    </div>
                  </div>
                )}

                {/* MLflow-Style Tracked Runs Comparison Table & Run-vs-Run Diff */}
                <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h2 className="text-sm font-semibold text-slate-900">MLflow-Style Tracked Inference Runs ({infRuns.length})</h2>
                      <p className="text-xs text-slate-500">Click any logged run to inspect its video overlay, latency/confidence curves, and class breakdown. Select a baseline run to compare metrics side-by-side.</p>
                    </div>
                    {infRuns.length >= 2 && infActiveRun && (
                      <div className="flex items-center gap-2 text-xs">
                        <span className="font-semibold text-slate-600">Compare vs:</span>
                        <select
                          value={infCompareRunId}
                          onChange={(e) => setInfCompareRunId(e.target.value)}
                          className="rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-xs"
                        >
                          <option value="">None</option>
                          {infRuns
                            .filter((r) => r.run_id !== infActiveRun.run_id)
                            .map((r) => (
                              <option key={r.run_id} value={r.run_id}>
                                {r.run_name || r.run_id} ({r.model_name})
                              </option>
                            ))}
                        </select>
                      </div>
                    )}
                  </div>

                  {/* Side-by-Side Run Comparison Card */}
                  {infActiveRun && infCompareRunId && (() => {
                    const base = infRuns.find((r) => r.run_id === infCompareRunId);
                    if (!base) return null;
                    const latDelta = Number((infActiveRun.metrics.mean_latency_ms - base.metrics.mean_latency_ms).toFixed(2));
                    const fpsDelta = Number((infActiveRun.metrics.mean_fps - base.metrics.mean_fps).toFixed(1));
                    const confDelta = Number((infActiveRun.metrics.mean_confidence - base.metrics.mean_confidence).toFixed(3));
                    const detDelta = infActiveRun.metrics.total_detections - base.metrics.total_detections;
                    return (
                      <div className="grid gap-3 rounded-xl border border-indigo-200 bg-indigo-50/40 p-4 sm:grid-cols-4 text-xs">
                        <div>
                          <div className="text-[11px] font-semibold text-slate-500 uppercase">Δ Mean Latency</div>
                          <div className={`mt-1 text-base font-bold tabular-nums ${latDelta <= 0 ? 'text-emerald-700' : 'text-rose-700'}`}>
                            {latDelta > 0 ? `+${latDelta}` : latDelta} ms
                          </div>
                          <div className="text-[10px] text-slate-500">{infActiveRun.metrics.mean_latency_ms} vs {base.metrics.mean_latency_ms} ms</div>
                        </div>
                        <div>
                          <div className="text-[11px] font-semibold text-slate-500 uppercase">Δ Throughput</div>
                          <div className={`mt-1 text-base font-bold tabular-nums ${fpsDelta >= 0 ? 'text-emerald-700' : 'text-rose-700'}`}>
                            {fpsDelta > 0 ? `+${fpsDelta}` : fpsDelta} FPS
                          </div>
                          <div className="text-[10px] text-slate-500">{infActiveRun.metrics.mean_fps} vs {base.metrics.mean_fps} FPS</div>
                        </div>
                        <div>
                          <div className="text-[11px] font-semibold text-slate-500 uppercase">Δ Confidence</div>
                          <div className={`mt-1 text-base font-bold tabular-nums ${confDelta >= 0 ? 'text-emerald-700' : 'text-amber-700'}`}>
                            {confDelta > 0 ? `+${confDelta}` : confDelta}
                          </div>
                          <div className="text-[10px] text-slate-500">{infActiveRun.metrics.mean_confidence} vs {base.metrics.mean_confidence}</div>
                        </div>
                        <div>
                          <div className="text-[11px] font-semibold text-slate-500 uppercase">Δ Detections</div>
                          <div className="mt-1 text-base font-bold text-slate-900 tabular-nums">
                            {detDelta > 0 ? `+${detDelta}` : detDelta}
                          </div>
                          <div className="text-[10px] text-slate-500">{infActiveRun.metrics.total_detections} vs {base.metrics.total_detections}</div>
                        </div>
                      </div>
                    );
                  })()}
                  {infRuns.length === 0 ? (
                    <div className="rounded-xl border border-dashed border-slate-300 p-8 text-center text-xs text-slate-500">
                      No inference runs logged yet. Select a model and video above to log your first run.
                    </div>
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs">
                        <thead>
                          <tr className="border-b border-slate-200 text-[11px] font-semibold text-slate-500 uppercase">
                            <th className="py-2 pr-4">Run Name</th>
                            <th className="py-2 pr-4">Model</th>
                            <th className="py-2 pr-4">Task</th>
                            <th className="py-2 pr-4">Resolution</th>
                            <th className="py-2 pr-4">Mean ms</th>
                            <th className="py-2 pr-4">P95 ms</th>
                            <th className="py-2 pr-4">FPS</th>
                            <th className="py-2">Confidence</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100">
                          {infRuns.map((r) => (
                            <tr
                              key={r.run_id}
                              onClick={() => setInfActiveRun(r)}
                              className={`cursor-pointer transition hover:bg-indigo-50/60 ${infActiveRun?.run_id === r.run_id ? 'bg-indigo-50/80 font-semibold' : ''}`}
                            >
                              <td className="py-2.5 pr-4 text-slate-900">{r.run_name || r.run_id}</td>
                              <td className="py-2.5 pr-4 font-mono text-slate-700">{r.model_name}</td>
                              <td className="py-2.5 pr-4 uppercase text-slate-600">{r.model_task || 'detection'}</td>
                              <td className="py-2.5 pr-4 font-mono text-slate-600">
                                {String(r.params?.effective_resolution || r.params?.native_resolution || 'native')}
                                {r.params?.auto_resized ? ' (resized)' : ''}
                              </td>
                              <td className="py-2.5 pr-4 tabular-nums">{r.metrics.mean_latency_ms}</td>
                              <td className="py-2.5 pr-4 tabular-nums">{r.metrics.p95_latency_ms}</td>
                              <td className="py-2.5 pr-4 tabular-nums">{r.metrics.mean_fps}</td>
                              <td className="py-2.5 tabular-nums">{r.metrics.mean_confidence}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </section>
              </div>
            )}

            {/* AUTO DEPTH (VO-029) */}
            {tab === 'auto_depth' && (
              <div className="space-y-6">
                {/* Top Default Depth Model Cards */}
                <div className="grid gap-4 sm:grid-cols-3">
                  {depthModels.map((m) => (
                    <div key={m.model_id} className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                      <div className="mb-2 flex items-center justify-between">
                        <span className="text-sm font-bold text-slate-900">{m.display_name}</span>
                        <span className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${m.available ? 'bg-emerald-50 text-emerald-700' : 'bg-amber-50 text-amber-700'}`}>
                          {m.available ? 'Ready' : m.depth_type}
                        </span>
                      </div>
                      <div className="mb-2 text-xs text-slate-600">Type: {m.depth_type}</div>
                      {m.unavailable_reason && <p className="text-xs text-slate-500">{m.unavailable_reason}</p>}
                    </div>
                  ))}
                </div>

                {/* Automatic Depth Estimation Card */}
                <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h2 className="text-sm font-semibold text-slate-900">Automatic Depth Estimation</h2>
                      <p className="text-xs text-slate-500">
                        Generate 16-bit lossless depth maps &amp; colorized depth previews on <strong>{selectedImages.length}</strong> selected images from <code className="font-mono">{imgRoot}/</code>.
                      </p>
                    </div>
                    <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800">
                      {infUploadingModel ? 'Uploading...' : 'Upload Custom Depth Model (./models/)'}
                      <input
                        type="file"
                        accept=".pth,.pt,.safetensors,.onnx"
                        className="hidden"
                        onChange={async (e) => {
                          const file = e.target.files?.[0];
                          if (!file) return;
                          setInfUploadingModel(true);
                          setError(null);
                          try {
                            const up = await api.uploadInferenceModel(file);
                            api.depthModels().then((d) => setDepthModels(d.models)).catch(() => {});
                            api.inferenceModels().then((r) => setInfModels(r.models)).catch(() => {});
                            setDepthModelChoice(up.name);
                          } catch (err) {
                            setError(String(err));
                          } finally {
                            setInfUploadingModel(false);
                            e.target.value = '';
                          }
                        }}
                      />
                    </label>
                  </div>

                  {/* Input Mode Switcher: Videos vs. Images */}
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-xs">
                      <button
                        type="button"
                        onClick={() => { setDepthInputMode('videos'); setDepthSaveVideo(true); setDepthSaveFrames(false); }}
                        className={`rounded-md px-3 py-1 font-semibold ${depthInputMode === 'videos' ? 'bg-indigo-600 text-white shadow-2xs' : 'text-slate-600 hover:text-slate-900'}`}
                      >
                        Depth on Videos
                      </button>
                      <button
                        type="button"
                        onClick={() => { setDepthInputMode('images'); setDepthSaveFrames(true); setDepthSaveVideo(false); }}
                        className={`rounded-md px-3 py-1 font-semibold ${depthInputMode === 'images' ? 'bg-indigo-600 text-white shadow-2xs' : 'text-slate-600 hover:text-slate-900'}`}
                      >
                        Depth on Images
                      </button>
                    </div>
                    <span className="text-[11px] text-slate-500">
                      {depthInputMode === 'images'
                        ? 'Image mode saves 16-bit lossless PNG + colorized depth images by default.'
                        : 'Video mode saves a colorized depth MP4 video by default (optionally save frames too).'}
                    </span>
                  </div>

                  {depthInputMode === 'videos' ? (
                    <div className="grid gap-3 rounded-xl border border-slate-200 bg-slate-50/70 p-4 sm:grid-cols-4">
                      <div className="sm:col-span-2">
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">Select Video (from Video Studio / input/)</label>
                        <select value={samVideoPath || (sources[0]?.relative_path ?? '')} onChange={(e) => setSamVideoPath(e.target.value)} className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-900">
                          {sources.length === 0 && <option value="">No videos uploaded yet</option>}
                          {sources.map((s) => (
                            <option key={s.relative_path} value={s.relative_path}>{s.relative_path}</option>
                          ))}
                        </select>
                      </div>
                      <div>
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">Sample Every Nth Frame</label>
                        <input type="number" min={1} value={samVideoEveryNth} onChange={(e) => setSamVideoEveryNth(Math.max(1, Number(e.target.value)))} className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs tabular-nums" />
                      </div>
                      <div className="flex items-end gap-2">
                        <label className="inline-flex cursor-pointer items-center justify-center rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100">
                          {uploadingVideo ? 'Uploading...' : 'Upload Video'}
                          <input
                            type="file"
                            accept="video/*"
                            className="hidden"
                            onChange={async (e) => {
                              const file = e.target.files?.[0];
                              if (!file) return;
                              setUploadingVideo(true);
                              setError(null);
                              try {
                                const up = await api.uploadVideo(file);
                                const list = await api.sources(sourceSubdir);
                                setSources(list.items);
                                setSamVideoPath(up.relative_path);
                              } catch (err) {
                                setError(String(err));
                              } finally {
                                setUploadingVideo(false);
                                e.target.value = '';
                              }
                            }}
                          />
                        </label>
                        <button
                          disabled={samExtractingVideo || !(samVideoPath || sources[0]?.relative_path)}
                          onClick={() => {
                            const targetVid = samVideoPath || sources[0]?.relative_path;
                            if (targetVid) extractAndSelectFrames(targetVid, 'depth_frames', 'depth');
                          }}
                          className="flex-1 rounded-lg bg-indigo-600 px-2.5 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                        >
                          {samExtractingVideo ? 'Extracting...' : 'Load Frames'}
                        </button>
                      </div>
                    </div>
                  ) : (
                    <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-slate-50/70 p-4">
                      <div className="text-xs text-slate-700">
                        <strong>{selectedImages.length}</strong> image(s) queued from <code className="font-mono">{imgSourceLabel || `${imgRoot}/`}</code>. Upload images or browse a folder:
                      </div>
                      <div className="flex flex-wrap items-center gap-2">
                        <label className="inline-flex cursor-pointer items-center gap-1 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700">
                          {uploadingImages ? 'Uploading...' : '+ Upload Image(s)'}
                          <input
                            type="file"
                            accept="image/*"
                            multiple
                            className="hidden"
                            onChange={async (e) => {
                              const files = Array.from(e.target.files || []);
                              if (files.length === 0) return;
                              setUploadingImages(true);
                              setError(null);
                              try {
                                const uploaded: string[] = [];
                                for (const f of files) {
                                  const up = await api.uploadImage(f, 'depth_uploads');
                                  uploaded.push(up.relative_path);
                                }
                                setImgRoot('output');
                                setImgSourceLabel('depth_uploads');
                                setSelectedImages(uploaded);
                                api.images('output', 'depth_uploads', 2000, 0).then((r) => setImageEntries(r.items)).catch(() => {});
                              } catch (err) { setError(String(err)); }
                              finally { setUploadingImages(false); e.target.value = ''; }
                            }}
                          />
                        </label>
                        <button
                          type="button"
                          onClick={() => browseImagesWithDockerFallback('folder', 'Select Image Folder for Depth Estimation')}
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100"
                        >
                          <FolderOpen className="h-3.5 w-3.5" /> Browse Image Folder
                        </button>
                      </div>
                    </div>
                  )}

                  {/* Depth Controls (Focused on Depth Anything V2 Relative & Metric) */}
                  <div className="grid gap-3 sm:grid-cols-4">
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Depth Model (Depth Anything V2)</label>
                      <select value={depthModelChoice} onChange={(e) => setDepthModelChoice(e.target.value)} className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs">
                        <option value="depth-anything-v2-large">Depth Anything V2 — Relative</option>
                        <option value="depth-anything-v2-metric">Depth Anything V2 — Metric</option>
                        {infModels
                          .filter((m) => /depth|dpt|midas/i.test(m.name))
                          .map((m) => (
                            <option key={m.name} value={m.name}>{m.name} (Uploaded · {m.format})</option>
                          ))}
                      </select>
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Depth Map Colormap</label>
                      <select value={depthColormap} onChange={(e) => setDepthColormap(e.target.value as 'inferno' | 'viridis' | 'plasma' | 'magma' | 'grayscale')} className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs">
                        <option value="inferno">Inferno</option>
                        <option value="viridis">Viridis</option>
                        <option value="plasma">Plasma</option>
                        <option value="magma">Magma</option>
                        <option value="grayscale">Grayscale</option>
                      </select>
                    </div>
                    <div className="sm:col-span-2">
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Output Folder (project output/ or Browse)</label>
                      <FolderPickerInput value={depthOutDir} onChange={setDepthOutDir} placeholder="depth_maps" title="Select Auto Depth Output Folder" />
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-5">
                    {depthInputMode === 'videos' && (
                      <label className="inline-flex cursor-pointer items-center gap-2 text-xs font-medium text-slate-700">
                        <input
                          type="checkbox"
                          checked={depthSaveVideo}
                          onChange={(e) => setDepthSaveVideo(e.target.checked)}
                          className="h-4 w-4 rounded border-slate-300 text-indigo-600"
                        />
                        Save depth overlay video (.mp4)
                      </label>
                    )}
                    <label className="inline-flex cursor-pointer items-center gap-2 text-xs font-medium text-slate-700">
                      <input
                        type="checkbox"
                        checked={depthSaveFrames}
                        onChange={(e) => setDepthSaveFrames(e.target.checked)}
                        className="h-4 w-4 rounded border-slate-300 text-indigo-600"
                      />
                      {depthInputMode === 'images' ? 'Save 16-bit + colorized depth images (.png/.jpg)' : 'Also save individual depth frames'}
                    </label>
                  </div>
                  <button
                    disabled={depthRunning || selectedImages.length === 0}
                    onClick={async () => {
                      setDepthRunning(true);
                      setDepthStatus(null);
                      setDepthVideoRel(null);
                      setError(null);
                      try {
                        const res = await api.runDepthPredict({
                          model_id: depthModelChoice,
                          input_mode: depthInputMode,
                          input_root_alias: imgRoot,
                          relative_paths: selectedImages.slice(0, 25),
                          output_relative_dir: depthOutDir.trim() || 'depth_maps',
                          colormap: depthColormap,
                          save_frames: depthSaveFrames,
                          save_video: depthInputMode === 'videos' ? depthSaveVideo : false,
                        });
                        setDepthPreviews(res.preview_relative_paths || []);
                        setDepthVideoRel(res.overlay_video_relative_path || null);
                        const vidNote = res.overlay_video_file ? ` · Saved overlay video: ${res.overlay_video_file}` : '';
                        setDepthStatus(`Finished — processed ${res.images_processed} frame(s)${res.frames_saved ? ' + saved depth maps' : ''} in ${res.output_dir}${vidNote}`);
                      } catch (err) {
                        setError(String(err));
                      } finally {
                        setDepthRunning(false);
                      }
                    }}
                    className="rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                  >
                    {depthRunning ? 'Generating Depth Maps...' : 'Run Automatic Depth Estimation'}
                  </button>

                  {depthStatus && (
                    <div className="flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-xs font-semibold text-emerald-800">
                      <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                      <span>{depthStatus}</span>
                    </div>
                  )}
                  {depthVideoRel && (
                    <div>
                      <div className="mb-1.5 text-xs font-semibold text-slate-700">Saved Depth Overlay Video</div>
                      <video
                        controls
                        className="max-h-72 w-full rounded-xl border border-slate-200 bg-black"
                        src={api.mediaPreviewUrl('output', depthVideoRel, activeProjectId)}
                      />
                    </div>
                  )}

                  {depthPreviews.length > 0 && (
                    <div className="grid gap-3 sm:grid-cols-3 lg:grid-cols-4">
                      {depthPreviews.map((p) => (
                        <div key={p} className="overflow-hidden rounded-xl border border-slate-200 bg-slate-50">
                          <img src={api.mediaPreviewUrl('output', p, activeProjectId)} alt={p} className="aspect-video w-full object-cover" />
                          <div className="truncate px-2 py-1 font-mono text-[10px] text-slate-600">{p}</div>
                        </div>
                      ))}
                    </div>
                  )}
                </section>
              </div>
            )}

            {/* AUTO DETECT (VO-031) */}
            {tab === 'auto_detect' && (
              <div className="space-y-6">
                {/* Top Default Detection Model Cards */}
                <div className="grid gap-4 sm:grid-cols-3">
                  {detModels.map((m) => (
                    <div key={m.model_id} className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                      <div className="mb-2 flex items-center justify-between">
                        <span className="text-sm font-bold text-slate-900">{m.display_name}</span>
                        <span className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${m.available ? 'bg-emerald-50 text-emerald-700' : 'bg-amber-50 text-amber-700'}`}>
                          {m.available ? 'Ready' : 'Default'}
                        </span>
                      </div>
                      <div className="mb-2 text-xs text-slate-600">Modes: {m.supported_modes.join(', ')}</div>
                      {m.unavailable_reason && <p className="text-xs text-slate-500">{m.unavailable_reason}</p>}
                    </div>
                  ))}
                </div>

                {/* Automatic Object Detection & Box Control Card */}
                <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h2 className="text-sm font-semibold text-slate-900">Automatic Object Detection &amp; Box Control</h2>
                      <p className="text-xs text-slate-500">
                        Run Grounding DINO, RT-DETR-Large, or custom uploaded models on <strong>{selectedImages.length}</strong> selected images from <code className="font-mono">{imgRoot}/</code>.
                      </p>
                    </div>
                    <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800">
                      {infUploadingModel ? 'Uploading...' : 'Upload Detection Weight (./models/)'}
                      <input
                        type="file"
                        accept=".pt,.pth,.safetensors,.onnx"
                        className="hidden"
                        onChange={async (e) => {
                          const file = e.target.files?.[0];
                          if (!file) return;
                          setInfUploadingModel(true);
                          setError(null);
                          try {
                            const up = await api.uploadInferenceModel(file);
                            api.inferenceModels().then((r) => setInfModels(r.models)).catch(() => {});
                            setDetModelChoice(up.name);
                          } catch (err) {
                            setError(String(err));
                          } finally {
                            setInfUploadingModel(false);
                            e.target.value = '';
                          }
                        }}
                      />
                    </label>
                  </div>

                  {/* Input Mode Switcher: Videos vs. Images */}
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-xs">
                      <button
                        type="button"
                        onClick={() => { setDetInputMode('videos'); setDetSaveVideo(true); setDetSaveFrames(false); }}
                        className={`rounded-md px-3 py-1 font-semibold ${detInputMode === 'videos' ? 'bg-indigo-600 text-white shadow-2xs' : 'text-slate-600 hover:text-slate-900'}`}
                      >
                        Detect on Videos
                      </button>
                      <button
                        type="button"
                        onClick={() => { setDetInputMode('images'); setDetSaveFrames(true); setDetSaveVideo(false); }}
                        className={`rounded-md px-3 py-1 font-semibold ${detInputMode === 'images' ? 'bg-indigo-600 text-white shadow-2xs' : 'text-slate-600 hover:text-slate-900'}`}
                      >
                        Detect on Images
                      </button>
                    </div>
                    <span className="text-[11px] text-slate-500">
                      {detInputMode === 'images'
                        ? 'Image mode saves annotated bounding-box images + JSON labels by default.'
                        : 'Video mode saves a bounding-box overlay MP4 by default (optionally save frames too).'}
                    </span>
                  </div>

                  {detInputMode === 'videos' ? (
                    <div className="grid gap-3 rounded-xl border border-slate-200 bg-slate-50/70 p-4 sm:grid-cols-4">
                      <div className="sm:col-span-2">
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">Select Video (from Video Studio / input/)</label>
                        <select value={samVideoPath || (sources[0]?.relative_path ?? '')} onChange={(e) => setSamVideoPath(e.target.value)} className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-900">
                          {sources.length === 0 && <option value="">No videos uploaded yet</option>}
                          {sources.map((s) => (
                            <option key={s.relative_path} value={s.relative_path}>{s.relative_path}</option>
                          ))}
                        </select>
                      </div>
                      <div>
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">Sample Every Nth Frame</label>
                        <input type="number" min={1} value={samVideoEveryNth} onChange={(e) => setSamVideoEveryNth(Math.max(1, Number(e.target.value)))} className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs tabular-nums" />
                      </div>
                      <div className="flex items-end gap-2">
                        <label className="inline-flex cursor-pointer items-center justify-center rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100">
                          {uploadingVideo ? 'Uploading...' : 'Upload Video'}
                          <input
                            type="file"
                            accept="video/*"
                            className="hidden"
                            onChange={async (e) => {
                              const file = e.target.files?.[0];
                              if (!file) return;
                              setUploadingVideo(true);
                              setError(null);
                              try {
                                const up = await api.uploadVideo(file);
                                const list = await api.sources(sourceSubdir);
                                setSources(list.items);
                                setSamVideoPath(up.relative_path);
                              } catch (err) {
                                setError(String(err));
                              } finally {
                                setUploadingVideo(false);
                                e.target.value = '';
                              }
                            }}
                          />
                        </label>
                        <button
                          disabled={samExtractingVideo || !(samVideoPath || sources[0]?.relative_path)}
                          onClick={() => {
                            const targetVid = samVideoPath || sources[0]?.relative_path;
                            if (targetVid) extractAndSelectFrames(targetVid, 'detect_frames', 'det');
                          }}
                          className="flex-1 rounded-lg bg-indigo-600 px-2.5 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                        >
                          {samExtractingVideo ? 'Extracting...' : 'Load Frames'}
                        </button>
                      </div>
                    </div>
                  ) : (
                    <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-slate-50/70 p-4">
                      <div className="text-xs text-slate-700">
                        <strong>{selectedImages.length}</strong> image(s) queued from <code className="font-mono">{imgSourceLabel || `${imgRoot}/`}</code>. Upload images or browse a folder:
                      </div>
                      <div className="flex flex-wrap items-center gap-2">
                        <label className="inline-flex cursor-pointer items-center gap-1 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700">
                          {uploadingImages ? 'Uploading...' : '+ Upload Image(s)'}
                          <input
                            type="file"
                            accept="image/*"
                            multiple
                            className="hidden"
                            onChange={async (e) => {
                              const files = Array.from(e.target.files || []);
                              if (files.length === 0) return;
                              setUploadingImages(true);
                              setError(null);
                              try {
                                const uploaded: string[] = [];
                                for (const f of files) {
                                  const up = await api.uploadImage(f, 'detect_uploads');
                                  uploaded.push(up.relative_path);
                                }
                                setImgRoot('output');
                                setImgSourceLabel('detect_uploads');
                                setSelectedImages(uploaded);
                                api.images('output', 'detect_uploads', 2000, 0).then((r) => setImageEntries(r.items)).catch(() => {});
                              } catch (err) { setError(String(err)); }
                              finally { setUploadingImages(false); e.target.value = ''; }
                            }}
                          />
                        </label>
                        <button
                          type="button"
                          onClick={() => browseImagesWithDockerFallback('folder', 'Select Image Folder for Detection')}
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100"
                        >
                          <FolderOpen className="h-3.5 w-3.5" /> Browse Image Folder
                        </button>
                      </div>
                    </div>
                  )}

                  {/* Detection Controls */}
                  <div className="grid gap-3 sm:grid-cols-5">
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Detection Model</label>
                      <select value={detModelChoice} onChange={(e) => setDetModelChoice(e.target.value)} className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs">
                        <option value="grounding-dino-tiny">Grounding DINO Tiny (Open-Vocab)</option>
                        <option value="rtdetr-l">RT-DETR-Large (Fast COCO)</option>
                        {infModels
                          .filter((m) => /yolo|rtdetr|detr|dino|detect|ssd|rcnn|fcos/i.test(m.name) && !/depth|sam|seg/i.test(m.name))
                          .map((m) => (
                            <option key={m.name} value={m.name}>{m.name} (Uploaded · {m.format})</option>
                          ))}
                      </select>
                    </div>
                    <div className="sm:col-span-2">
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Class Labels (quoted, comma-separated)</label>
                      <input value={detPrompt} onChange={(e) => setDetPrompt(e.target.value)} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs" placeholder='"person", "car", "cup"' />
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Max Boxes / Conf</label>
                      <div className="flex gap-1.5">
                        <input type="number" min={1} max={200} value={detMaxBoxes} onChange={(e) => setDetMaxBoxes(Number(e.target.value))} className="w-1/2 rounded-lg border border-slate-300 px-2 py-1.5 text-xs tabular-nums" title="Max boxes per image" />
                        <input type="number" step={0.05} min={0.05} max={0.95} value={detThreshold} onChange={(e) => setDetThreshold(Number(e.target.value))} className="w-1/2 rounded-lg border border-slate-300 px-2 py-1.5 text-xs tabular-nums" title="Confidence threshold" />
                      </div>
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Output Folder (project output/ or Browse)</label>
                      <FolderPickerInput value={detOutDir} onChange={setDetOutDir} placeholder="grounding_dino_boxes" title="Select Auto Detect Output Folder" />
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-5">
                    {detInputMode === 'videos' && (
                      <label className="inline-flex cursor-pointer items-center gap-2 text-xs font-medium text-slate-700">
                        <input
                          type="checkbox"
                          checked={detSaveVideo}
                          onChange={(e) => setDetSaveVideo(e.target.checked)}
                          className="h-4 w-4 rounded border-slate-300 text-indigo-600"
                        />
                        Save detection overlay video (.mp4)
                      </label>
                    )}
                    <label className="inline-flex cursor-pointer items-center gap-2 text-xs font-medium text-slate-700">
                      <input
                        type="checkbox"
                        checked={detSaveFrames}
                        onChange={(e) => setDetSaveFrames(e.target.checked)}
                        className="h-4 w-4 rounded border-slate-300 text-indigo-600"
                      />
                      {detInputMode === 'images' ? 'Save annotated bounding-box images (.jpg)' : 'Also save individual detection frames (.jpg)'}
                    </label>
                  </div>
                  <button
                    disabled={detRunning || selectedImages.length === 0}
                    onClick={async () => {
                      setDetRunning(true);
                      setDetStatus(null);
                      setDetVideoRel(null);
                      setError(null);
                      try {
                        const res = await api.runDetectionPredict({
                          model_id: detModelChoice,
                          input_mode: detInputMode,
                          input_root_alias: imgRoot,
                          relative_paths: selectedImages.slice(0, 25),
                          text_prompt: detPrompt,
                          max_boxes: detMaxBoxes,
                          box_threshold: detThreshold,
                          output_relative_dir: detOutDir.trim() || 'grounding_dino_boxes',
                          save_frames: detSaveFrames,
                          save_video: detInputMode === 'videos' ? detSaveVideo : false,
                        });
                        setDetPreviews(res.preview_relative_paths || []);
                        setDetVideoRel(res.overlay_video_relative_path || null);
                        const vidNote = res.overlay_video_file ? ` · Saved overlay video: ${res.overlay_video_file}` : '';
                        setDetStatus(`Finished — detected ${res.total_boxes} box(es) across ${res.images_processed} frame(s)${res.frames_saved ? ' + saved images' : ''}${vidNote}`);
                      } catch (err) {
                        setError(String(err));
                      } finally {
                        setDetRunning(false);
                      }
                    }}
                    className="rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                  >
                    {detRunning ? 'Running Automatic Detection...' : 'Run Automatic Detection'}
                  </button>

                  {detStatus && (
                    <div className="flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-xs font-semibold text-emerald-800">
                      <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                      <span>{detStatus}</span>
                    </div>
                  )}
                  {detVideoRel && (
                    <div>
                      <div className="mb-1.5 text-xs font-semibold text-slate-700">Saved Detection Overlay Video</div>
                      <video
                        controls
                        className="max-h-72 w-full rounded-xl border border-slate-200 bg-black"
                        src={api.mediaPreviewUrl('output', detVideoRel, activeProjectId)}
                      />
                    </div>
                  )}

                  {detPreviews.length > 0 && (
                    <div className="grid gap-3 sm:grid-cols-3 lg:grid-cols-4">
                      {detPreviews.map((p) => (
                        <div key={p} className="overflow-hidden rounded-xl border border-slate-200 bg-slate-50">
                          <img src={api.mediaPreviewUrl('output', p, activeProjectId)} alt={p} className="aspect-video w-full object-cover" />
                          <div className="truncate px-2 py-1 font-mono text-[10px] text-slate-600">{p}</div>
                        </div>
                      ))}
                    </div>
                  )}
                </section>

                <div className="hidden">
                  <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                    <h2 className="mb-3 text-sm font-semibold text-slate-900">Depth Estimation Models</h2>
                    <div className="space-y-2.5">
                      {depthModels.map((m) => (
                        <div key={m.model_id} className="rounded-xl border border-slate-200 bg-slate-50 p-3.5">
                          <div className="flex items-center justify-between">
                            <span className="text-xs font-bold text-slate-900">{m.display_name}</span>
                            <span className="rounded-full bg-indigo-50 px-2 py-0.5 text-[10px] font-semibold text-indigo-700 uppercase">{m.depth_type}</span>
                          </div>
                          {m.unavailable_reason && <p className="mt-1 text-[11px] text-slate-500">{m.unavailable_reason}</p>}
                        </div>
                      ))}
                    </div>
                  </section>

                  <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                    <h2 className="mb-3 text-sm font-semibold text-slate-900">Object Detection Models</h2>
                    <div className="space-y-2.5">
                      {detModels.map((m) => (
                        <div key={m.model_id} className="rounded-xl border border-slate-200 bg-slate-50 p-3.5">
                          <div className="flex items-center justify-between">
                            <span className="text-xs font-bold text-slate-900">{m.display_name}</span>
                            <span className="rounded-full bg-amber-50 px-2 py-0.5 text-[10px] font-semibold text-amber-700">GPU Extra</span>
                          </div>
                          <div className="mt-1 text-[11px] text-slate-600">Modes: {m.supported_modes.join(', ')}</div>
                          {m.unavailable_reason && <p className="mt-1 text-[11px] text-slate-500">{m.unavailable_reason}</p>}
                        </div>
                      ))}
                    </div>
                  </section>
                </div>

                <div className="grid gap-6 sm:grid-cols-2">
                  <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                    <div className="mb-3 flex items-center justify-between">
                      <h2 className="text-sm font-semibold text-slate-900">Bounding-Box Export (COCO / YOLO / Label Studio)</h2>
                      <div className="flex gap-2">
                        <select value={boxExportFmt} onChange={(e) => setBoxExportFmt(e.target.value as 'coco' | 'yolo' | 'label_studio')} className="rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-xs">
                          <option value="coco">COCO JSON</option>
                          <option value="yolo">YOLO TXT</option>
                          <option value="label_studio">Label Studio</option>
                        </select>
                        <button
                          onClick={async () => {
                            setError(null);
                            try {
                              let r = await api.exportBoxes({
                                format: boxExportFmt,
                                output_relative_dir: detOutDir.trim() || 'grounding_dino_boxes',
                              });
                              const isEmpty = !r.data || (typeof r.data === 'object' && Object.keys(r.data as Record<string, unknown>).length === 0) || (Array.isArray(r.data) && r.data.length === 0);
                              if (isEmpty) {
                                r = await api.exportBoxes({
                                  format: boxExportFmt,
                                  tasks: [{ image_url: 'sample_01.jpg', original_width: 640, original_height: 360, detections: [{ label: 'Object', box_xyxy: [64, 36, 320, 180], score: 0.93 }] }],
                                });
                              }
                              const text = typeof r.data === 'string' ? r.data : JSON.stringify(r.data, null, 2);
                              setBoxExportOut(text);
                              const blob = new Blob([text], { type: 'application/json' });
                              const url = URL.createObjectURL(blob);
                              const a = document.createElement('a');
                              a.href = url;
                              a.download = `detections_${boxExportFmt}.json`;
                              a.click();
                              URL.revokeObjectURL(url);
                            } catch (err) {
                              setError(String(err));
                            }
                          }}
                          className="rounded-lg bg-indigo-600 px-3 py-1 text-xs font-semibold text-white hover:bg-indigo-700"
                        >
                          Export Labels
                        </button>
                      </div>
                    </div>
                    {boxExportOut && <pre className="max-h-56 overflow-auto rounded-xl bg-slate-950 p-3 text-[11px] text-emerald-300">{boxExportOut}</pre>}
                  </section>
                </div>
              </div>
            )}

            {/* MULTI-TASK MODEL EVALUATION SUITE (Detection TIDE + RSI, Segmentation, Depth, Classification) */}
            {tab === 'tide_eval' && (
              <div className="space-y-6">
                {/* Multi-Task Modality Sub-Tabs (Includes Post-Training Audits & Parity!) */}
                <div className="inline-flex flex-wrap gap-1 rounded-xl border border-slate-200 bg-white p-1 shadow-2xs">
                  {([
                    ['detection', 'Detection (TIDE + RSI)'],
                    ['segmentation', 'Segmentation (mIoU)'],
                    ['depth', 'Depth (AbsRel / δ)'],
                    ['classification', 'Classification (Top-1 / F1)'],
                    ['audits', 'Post-Training Audits & Parity'],
                  ] as const).map(([id, label]) => (
                    <button
                      key={id}
                      type="button"
                      onClick={() => setEvalSubTab(id)}
                      className={`rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
                        evalSubTab === id ? 'bg-indigo-600 text-white shadow-2xs' : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>

                {evalSubTab === 'detection' && (
                  <div className="space-y-6">
                {/* Plain-English TIDE Legend */}
                <div className="grid gap-3 sm:grid-cols-3 lg:grid-cols-6">
                  {[
                    { code: 'Cls', name: 'Classification', desc: 'Right box, wrong class label', color: 'bg-amber-50 text-amber-800 border-amber-200' },
                    { code: 'Loc', name: 'Localization', desc: 'Right class, loose box overlap', color: 'bg-orange-50 text-orange-800 border-orange-200' },
                    { code: 'Both', name: 'Cls + Loc', desc: 'Wrong class and loose box', color: 'bg-purple-50 text-purple-800 border-purple-200' },
                    { code: 'Dupe', name: 'Duplicate', desc: 'Extra box on same object (tune NMS)', color: 'bg-sky-50 text-sky-800 border-sky-200' },
                    { code: 'Bg', name: 'Background FP', desc: 'False detection on background', color: 'bg-rose-50 text-rose-800 border-rose-200' },
                    { code: 'Miss', name: 'Missed GT', desc: 'Object not detected at all', color: 'bg-slate-100 text-slate-800 border-slate-200' },
                  ].map((item) => (
                    <div key={item.code} className={`rounded-xl border p-3 ${item.color}`}>
                      <div className="text-xs font-bold">{item.code} · {item.name}</div>
                      <div className="mt-0.5 text-[11px] opacity-85">{item.desc}</div>
                    </div>
                  ))}
                </div>

                {/* Ground Truth & Predictions Input Card */}
                <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h2 className="text-sm font-semibold text-slate-900">Evaluate Detector Predictions vs. Ground Truth</h2>
                      <p className="text-xs text-slate-500">Upload JSON files or paste/edit boxes below, set your IoU threshold, and run TIDE error diagnostics.</p>
                    </div>
                    <div className="flex items-center gap-3">
                      <label className="flex items-center gap-2 text-xs font-semibold text-slate-700">
                        IoU Threshold
                        <input
                          type="number"
                          step={0.05}
                          min={0.1}
                          max={0.95}
                          value={tideIou}
                          onChange={(e) => setTideIou(Number(e.target.value))}
                          className="w-20 rounded-lg border border-slate-300 px-2 py-1 text-xs tabular-nums"
                        />
                      </label>
                      <button
                        onClick={async () => {
                          setError(null);
                          try {
                            const gt = JSON.parse(tideGtJson);
                            const preds = JSON.parse(tidePredJson);
                            const res = await api.evaluateTide({
                              ground_truth: gt,
                              predictions: preds,
                              pos_iou_threshold: tideIou,
                            });
                            setTideOut(res);
                          } catch (err) {
                            setError(`TIDE evaluation failed: ${String(err)}`);
                          }
                        }}
                        className="rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
                      >
                        Run TIDE Evaluation
                      </button>
                    </div>
                  </div>

                  <div className="grid gap-4 lg:grid-cols-2">
                    <div>
                      <div className="mb-1.5 flex items-center justify-between">
                        <label className="text-xs font-semibold text-slate-700">Ground Truth Boxes (JSON)</label>
                        <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50">
                          Upload Ground Truth (.json)
                          <input
                            type="file"
                            accept=".json"
                            className="hidden"
                            onChange={async (e) => {
                              const f = e.target.files?.[0];
                              if (f) setTideGtJson(await f.text());
                              e.target.value = '';
                            }}
                          />
                        </label>
                      </div>
                      <textarea
                        rows={8}
                        value={tideGtJson}
                        onChange={(e) => setTideGtJson(e.target.value)}
                        className="w-full rounded-xl border border-slate-200 bg-slate-50 p-3 font-mono text-xs text-slate-800"
                      />
                    </div>
                    <div>
                      <div className="mb-1.5 flex items-center justify-between">
                        <label className="text-xs font-semibold text-slate-700">Model Predictions (JSON)</label>
                        <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50">
                          Upload Predictions (.json)
                          <input
                            type="file"
                            accept=".json"
                            className="hidden"
                            onChange={async (e) => {
                              const f = e.target.files?.[0];
                              if (f) setTidePredJson(await f.text());
                              e.target.value = '';
                            }}
                          />
                        </label>
                      </div>
                      <textarea
                        rows={8}
                        value={tidePredJson}
                        onChange={(e) => setTidePredJson(e.target.value)}
                        className="w-full rounded-xl border border-slate-200 bg-slate-50 p-3 font-mono text-xs text-slate-800"
                      />
                    </div>
                  </div>
                </section>

                {/* Visual TIDE Results */}
                {tideOut && (
                  <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs space-y-5">
                    <div className="grid gap-4 sm:grid-cols-4">
                      <div className="rounded-xl bg-emerald-50 p-4">
                        <div className="text-[11px] font-semibold text-emerald-700 uppercase">Precision</div>
                        <div className="mt-1 text-2xl font-bold text-emerald-900 tabular-nums">{(tideOut.precision * 100).toFixed(1)}%</div>
                      </div>
                      <div className="rounded-xl bg-indigo-50 p-4">
                        <div className="text-[11px] font-semibold text-indigo-700 uppercase">Recall</div>
                        <div className="mt-1 text-2xl font-bold text-indigo-900 tabular-nums">{(tideOut.recall * 100).toFixed(1)}%</div>
                      </div>
                      <div className="rounded-xl bg-slate-50 p-4">
                        <div className="text-[11px] font-semibold text-slate-600 uppercase">True Positives (TP)</div>
                        <div className="mt-1 text-2xl font-bold text-slate-900 tabular-nums">{tideOut.counts.true_positive ?? 0}</div>
                      </div>
                      <div className="rounded-xl bg-rose-50 p-4">
                        <div className="text-[11px] font-semibold text-rose-700 uppercase">Total Errors</div>
                        <div className="mt-1 text-2xl font-bold text-rose-900 tabular-nums">
                          {(tideOut.counts.classification_error ?? 0) +
                            (tideOut.counts.localization_error ?? 0) +
                            (tideOut.counts.both_cls_and_loc ?? 0) +
                            (tideOut.counts.duplicate_error ?? 0) +
                            (tideOut.counts.background_error ?? 0) +
                            (tideOut.counts.missed_gt ?? 0)}
                        </div>
                      </div>
                    </div>

                    <div className="space-y-2.5">
                      <h3 className="text-xs font-semibold text-slate-900 uppercase">TIDE Error Breakdown</h3>
                      {[
                        { label: 'Classification Error (Cls)', key: 'classification_error', bar: 'bg-amber-500', tip: 'Add more labeled examples of confused classes.' },
                        { label: 'Localization Error (Loc)', key: 'localization_error', bar: 'bg-orange-500', tip: 'Tighten box annotations or increase input resolution.' },
                        { label: 'Duplicate Detection (Dupe)', key: 'duplicate_error', bar: 'bg-sky-500', tip: 'Lower NMS IoU threshold to merge duplicate boxes.' },
                        { label: 'Background False Positive (Bg)', key: 'background_error', bar: 'bg-rose-500', tip: 'Raise confidence threshold or add negative background frames.' },
                        { label: 'Missed Ground Truth (Miss)', key: 'missed_gt', bar: 'bg-slate-600', tip: 'Lower confidence threshold or extract hard frames for retraining.' },
                      ].map((row) => {
                        const val = tideOut.counts[row.key] ?? 0;
                        const maxVal = Math.max(1, ...Object.values(tideOut.counts));
                        return (
                          <div key={row.key} className="space-y-1">
                            <div className="flex items-center justify-between text-xs">
                              <span className="font-semibold text-slate-800">{row.label}</span>
                              <span className="text-slate-500">
                                <strong className="text-slate-900 tabular-nums">{val}</strong> · {row.tip}
                              </span>
                            </div>
                            <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
                              <div className={`h-full rounded-full ${row.bar}`} style={{ width: `${Math.min(100, (val / maxVal) * 100)}%` }} />
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </section>
                )}

                <section className="space-y-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <div className="flex items-center gap-1.5">
                        <h2 className="text-sm font-semibold text-slate-900">Deterministic Safe RSI — Auto-Labeling Self-Optimization Loop (TIDE)</h2>
                        <InfoTooltip
                          title="What is Deterministic Safe RSI?"
                          body="Inspects your dominant TIDE error (Background FP, Missed GT, Duplicates), deterministically tunes box threshold & max boxes, keeps only strictly F1-improving configs, and never mutates Python code or neural weights."
                          docSection="model-evaluation"
                        />
                      </div>
                      <p className="text-xs text-slate-500">
                        Automatically finds the highest-F1 confidence threshold and max-box settings using TIDE error counts.
                      </p>
                    </div>
                  </div>
                  <div className="grid gap-3 sm:grid-cols-3">
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Max Iterations (1–15)</label>
                      <input type="number" min={1} max={15} value={optIterations} onChange={(e) => setOptIterations(Number(e.target.value))} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs tabular-nums" />
                    </div>
                    <div className="sm:col-span-2">
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Optional: Save Winning Config as Preset</label>
                      <input type="text" value={optPresetName} onChange={(e) => setOptPresetName(e.target.value)} placeholder="e.g. auto_detect_tuned_v1 (leave blank to skip)" className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs" />
                    </div>
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      disabled={optRunning}
                      onClick={async () => {
                        setOptRunning(true);
                        setError(null);
                        try {
                          const gt = JSON.parse(tideGtJson);
                          const pred = JSON.parse(tidePredJson);
                          const res = await api.autoOptimizeTide({
                            ground_truth: gt,
                            predictions: pred,
                            initial_box_threshold: detThreshold,
                            initial_max_boxes: detMaxBoxes,
                            initial_text_prompt: detPrompt,
                            iou_pos: tideIou,
                            max_iterations: optIterations,
                            save_preset_name: optPresetName.trim() || undefined,
                          });
                          setOptResult(res);
                        } catch (err) {
                          setError(String(err));
                        } finally {
                          setOptRunning(false);
                        }
                      }}
                      className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                    >
                      <Sparkles className="h-3.5 w-3.5" />
                      {optRunning ? 'Optimizing...' : 'Run Self-Optimization Loop'}
                    </button>
                    {optResult && (
                      <button
                        onClick={() => {
                          setDetThreshold(optResult.best_config.box_threshold);
                          setDetMaxBoxes(optResult.best_config.max_boxes);
                          setTab('auto_detect');
                        }}
                        className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-300 bg-emerald-50 px-3.5 py-2 text-xs font-semibold text-emerald-800 hover:bg-emerald-100"
                      >
                        <CheckCircle2 className="h-3.5 w-3.5" />
                        Apply Winning Config to Auto Detect
                      </button>
                    )}
                  </div>

                  {optResult && (
                    <div className="space-y-4 pt-2">
                      <div className="grid gap-3 sm:grid-cols-4">
                        <div className="rounded-xl bg-slate-50 p-3">
                          <div className="text-[11px] font-semibold text-slate-500 uppercase">Baseline F1</div>
                          <div className="mt-1 text-xl font-bold text-slate-900 tabular-nums">{(optResult.baseline_metrics.f1 * 100).toFixed(1)}%</div>
                        </div>
                        <div className="rounded-xl bg-emerald-50 p-3">
                          <div className="text-[11px] font-semibold text-emerald-700 uppercase">Optimized F1</div>
                          <div className="mt-1 text-xl font-bold text-emerald-900 tabular-nums">
                            {(optResult.best_metrics.f1 * 100).toFixed(1)}% ({optResult.f1_gain >= 0 ? '+' : ''}{(optResult.f1_gain * 100).toFixed(1)}%)
                          </div>
                        </div>
                        <div className="rounded-xl bg-indigo-50 p-3">
                          <div className="text-[11px] font-semibold text-indigo-700 uppercase">Best Threshold</div>
                          <div className="mt-1 text-xl font-bold text-indigo-900 tabular-nums">{optResult.best_config.box_threshold}</div>
                        </div>
                        <div className="rounded-xl bg-indigo-50 p-3">
                          <div className="text-[11px] font-semibold text-indigo-700 uppercase">Best Max Boxes</div>
                          <div className="mt-1 text-xl font-bold text-indigo-900 tabular-nums">{optResult.best_config.max_boxes}</div>
                        </div>
                      </div>

                      {optResult.best_config.prompt_suggestions.length > 0 && (
                        <div className="rounded-xl border border-amber-200 bg-amber-50/70 p-3 text-xs text-amber-900">
                          <div className="font-semibold">Prompt &amp; Curation Guidance:</div>
                          <ul className="mt-1 list-disc pl-4 space-y-0.5">
                            {optResult.best_config.prompt_suggestions.map((s, idx) => (
                              <li key={idx}>{s}</li>
                            ))}
                          </ul>
                        </div>
                      )}

                      <div className="overflow-x-auto rounded-xl border border-slate-200">
                        <table className="w-full text-left text-xs">
                          <thead className="bg-slate-50 text-[11px] font-semibold text-slate-600 uppercase">
                            <tr>
                              <th className="px-3 py-2">Iter</th>
                              <th className="px-3 py-2">Threshold</th>
                              <th className="px-3 py-2">Max Boxes</th>
                              <th className="px-3 py-2">Dominant Error</th>
                              <th className="px-3 py-2">F1</th>
                              <th className="px-3 py-2">Status</th>
                              <th className="px-3 py-2">Action</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-100">
                            {optResult.history.map((h) => (
                              <tr key={h.iteration} className="bg-white">
                                <td className="px-3 py-2 font-mono">{h.iteration}</td>
                                <td className="px-3 py-2 font-mono">{h.box_threshold}</td>
                                <td className="px-3 py-2 font-mono">{h.max_boxes}</td>
                                <td className="px-3 py-2">{h.dominant_error}</td>
                                <td className="px-3 py-2 font-semibold tabular-nums">{(h.f1 * 100).toFixed(1)}%</td>
                                <td className="px-3 py-2">
                                  <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${h.kept ? 'bg-emerald-100 text-emerald-800' : 'bg-slate-100 text-slate-600'}`}>
                                    {h.kept ? 'Kept' : 'Rejected'}
                                  </span>
                                </td>
                                <td className="px-3 py-2 text-slate-600">{h.action}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}
                </section>
                  </div>
                )}

                {/* Modality 2: Segmentation Evaluation (mIoU, Dice, Pixel Acc) */}
                {evalSubTab === 'segmentation' && (
                  <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <h2 className="text-sm font-semibold text-slate-900">Segmentation Evaluation (mIoU · Dice/F1 · Pixel Accuracy)</h2>
                        <p className="text-xs text-slate-500">Provide per-sample class-index masks (<code className="font-mono">gt_mask</code> / <code className="font-mono">pred_mask</code>) OR polygon lists (<code className="font-mono">gt_polygons</code> / <code className="font-mono">pred_polygons</code>).</p>
                      </div>
                      <button
                        type="button"
                        onClick={async () => {
                          setError(null);
                          try {
                            const samples = JSON.parse(segEvalJson);
                            setSegEvalOut(await api.evaluateSegmentation({ samples, class_names: ['background', 'object', 'defect'] }));
                          } catch (err) { setError(`Segmentation evaluation failed: ${String(err)}`); }
                        }}
                        className="rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
                      >
                        Run Segmentation Evaluation
                      </button>
                    </div>
                    <textarea rows={7} value={segEvalJson} onChange={(e) => setSegEvalJson(e.target.value)} className="w-full rounded-xl border border-slate-200 bg-slate-50 p-3 font-mono text-xs text-slate-800" />
                    {segEvalOut && (
                      <div className="space-y-4">
                        <div className="grid gap-3 sm:grid-cols-4">
                          <div className="rounded-xl bg-indigo-50 p-3.5"><div className="text-[11px] font-semibold text-indigo-700 uppercase">mIoU</div><div className="mt-1 text-2xl font-bold text-indigo-900 tabular-nums">{(segEvalOut.summary.mIoU * 100).toFixed(1)}%</div></div>
                          <div className="rounded-xl bg-emerald-50 p-3.5"><div className="text-[11px] font-semibold text-emerald-700 uppercase">Mean Dice / F1</div><div className="mt-1 text-2xl font-bold text-emerald-900 tabular-nums">{(segEvalOut.summary.mean_dice * 100).toFixed(1)}%</div></div>
                          <div className="rounded-xl bg-slate-50 p-3.5"><div className="text-[11px] font-semibold text-slate-600 uppercase">Pixel Accuracy</div><div className="mt-1 text-2xl font-bold text-slate-900 tabular-nums">{(segEvalOut.summary.pixel_accuracy * 100).toFixed(1)}%</div></div>
                          <div className="rounded-xl bg-sky-50 p-3.5"><div className="text-[11px] font-semibold text-sky-700 uppercase">Freq-Weighted IoU</div><div className="mt-1 text-2xl font-bold text-sky-900 tabular-nums">{(segEvalOut.summary.frequency_weighted_iou * 100).toFixed(1)}%</div></div>
                        </div>
                        <div className="overflow-x-auto rounded-xl border border-slate-200">
                          <table className="w-full text-left text-xs">
                            <thead className="bg-slate-50 text-[11px] font-semibold text-slate-600 uppercase">
                              <tr><th className="px-3 py-2">Class</th><th className="px-3 py-2">IoU</th><th className="px-3 py-2">Dice</th><th className="px-3 py-2">Precision</th><th className="px-3 py-2">Recall</th><th className="px-3 py-2">Support px</th></tr>
                            </thead>
                            <tbody className="divide-y divide-slate-100">
                              {segEvalOut.per_class.map((c) => (
                                <tr key={c.class_id} className="bg-white">
                                  <td className="px-3 py-2 font-semibold">{c.class_name}</td>
                                  <td className="px-3 py-2 tabular-nums">{(c.iou * 100).toFixed(1)}%</td>
                                  <td className="px-3 py-2 tabular-nums">{(c.dice * 100).toFixed(1)}%</td>
                                  <td className="px-3 py-2 tabular-nums">{(c.precision * 100).toFixed(1)}%</td>
                                  <td className="px-3 py-2 tabular-nums">{(c.recall * 100).toFixed(1)}%</td>
                                  <td className="px-3 py-2 tabular-nums">{c.support_pixels}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                        {segEvalOut.recommendations.map((rec, i) => (
                          <div key={i} className="rounded-xl border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">{rec}</div>
                        ))}
                      </div>
                    )}
                  </section>
                )}

                {/* Modality 3: Depth Estimation Evaluation (AbsRel, RMSE, delta1-3) */}
                {evalSubTab === 'depth' && (
                  <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <h2 className="text-sm font-semibold text-slate-900">Depth Estimation Evaluation (KITTI / NYU Metrics)</h2>
                        <p className="text-xs text-slate-500">Computes AbsRel, SqRel, RMSE, RMSE_log, SILog, and δ1/δ2/δ3 threshold accuracies for both Relative and Metric depth models.</p>
                      </div>
                      <div className="flex items-center gap-3">
                        <label className="inline-flex cursor-pointer items-center gap-1.5 text-xs font-medium text-slate-700">
                          <input type="checkbox" checked={depthEvalAlign} onChange={(e) => setDepthEvalAlign(e.target.checked)} className="rounded" />
                          Median Scale Align (Relative Depth)
                        </label>
                        <button
                          type="button"
                          onClick={async () => {
                            setError(null);
                            try {
                              const samples = JSON.parse(depthEvalJson);
                              setDepthEvalOut(await api.evaluateDepth({ samples, align_scale: depthEvalAlign }));
                            } catch (err) { setError(`Depth evaluation failed: ${String(err)}`); }
                          }}
                          className="rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
                        >
                          Run Depth Evaluation
                        </button>
                      </div>
                    </div>
                    <textarea rows={7} value={depthEvalJson} onChange={(e) => setDepthEvalJson(e.target.value)} className="w-full rounded-xl border border-slate-200 bg-slate-50 p-3 font-mono text-xs text-slate-800" />
                    {depthEvalOut && (
                      <div className="space-y-4">
                        <div className="grid gap-3 sm:grid-cols-4">
                          <div className="rounded-xl bg-indigo-50 p-3.5"><div className="text-[11px] font-semibold text-indigo-700 uppercase">AbsRel (Lower Better)</div><div className="mt-1 text-2xl font-bold text-indigo-900 tabular-nums">{depthEvalOut.summary.abs_rel}</div></div>
                          <div className="rounded-xl bg-slate-50 p-3.5"><div className="text-[11px] font-semibold text-slate-600 uppercase">RMSE</div><div className="mt-1 text-2xl font-bold text-slate-900 tabular-nums">{depthEvalOut.summary.rmse}</div></div>
                          <div className="rounded-xl bg-emerald-50 p-3.5"><div className="text-[11px] font-semibold text-emerald-700 uppercase">δ1 (&lt; 1.25)</div><div className="mt-1 text-2xl font-bold text-emerald-900 tabular-nums">{(depthEvalOut.summary.delta1 * 100).toFixed(1)}%</div></div>
                          <div className="rounded-xl bg-sky-50 p-3.5"><div className="text-[11px] font-semibold text-sky-700 uppercase">SILog / δ2</div><div className="mt-1 text-xl font-bold text-sky-900 tabular-nums">{depthEvalOut.summary.silog} · {(depthEvalOut.summary.delta2 * 100).toFixed(1)}%</div></div>
                        </div>
                        {depthEvalOut.recommendations.map((rec, i) => (
                          <div key={i} className="rounded-xl border border-emerald-200 bg-emerald-50 p-3 text-xs text-emerald-900">{rec}</div>
                        ))}
                      </div>
                    )}
                  </section>
                )}

                {/* Modality 4: Classification Evaluation (Top-1, Top-5, Macro/Weighted F1 & Confusion Matrix) */}
                {evalSubTab === 'classification' && (
                  <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <h2 className="text-sm font-semibold text-slate-900">Classification Evaluation (Top-1 / Top-5 · F1 · Confusion Matrix)</h2>
                        <p className="text-xs text-slate-500">Evaluate single-label classifiers, defect graders, and VLM zero-shot classification outputs.</p>
                      </div>
                      <button
                        type="button"
                        onClick={async () => {
                          setError(null);
                          try {
                            const samples = JSON.parse(clsEvalJson);
                            setClsEvalOut(await api.evaluateClassification({ samples }));
                          } catch (err) { setError(`Classification evaluation failed: ${String(err)}`); }
                        }}
                        className="rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
                      >
                        Run Classification Evaluation
                      </button>
                    </div>
                    <textarea rows={7} value={clsEvalJson} onChange={(e) => setClsEvalJson(e.target.value)} className="w-full rounded-xl border border-slate-200 bg-slate-50 p-3 font-mono text-xs text-slate-800" />
                    {clsEvalOut && (
                      <div className="space-y-4">
                        <div className="grid gap-3 sm:grid-cols-4">
                          <div className="rounded-xl bg-emerald-50 p-3.5"><div className="text-[11px] font-semibold text-emerald-700 uppercase">Top-1 Accuracy</div><div className="mt-1 text-2xl font-bold text-emerald-900 tabular-nums">{(clsEvalOut.summary.top1_accuracy * 100).toFixed(1)}%</div></div>
                          <div className="rounded-xl bg-indigo-50 p-3.5"><div className="text-[11px] font-semibold text-indigo-700 uppercase">Top-5 Accuracy</div><div className="mt-1 text-2xl font-bold text-indigo-900 tabular-nums">{(clsEvalOut.summary.top5_accuracy * 100).toFixed(1)}%</div></div>
                          <div className="rounded-xl bg-sky-50 p-3.5"><div className="text-[11px] font-semibold text-sky-700 uppercase">Macro F1</div><div className="mt-1 text-2xl font-bold text-sky-900 tabular-nums">{(clsEvalOut.summary.macro_f1 * 100).toFixed(1)}%</div></div>
                          <div className="rounded-xl bg-slate-50 p-3.5"><div className="text-[11px] font-semibold text-slate-600 uppercase">Weighted F1</div><div className="mt-1 text-2xl font-bold text-slate-900 tabular-nums">{(clsEvalOut.summary.weighted_f1 * 100).toFixed(1)}%</div></div>
                        </div>
                        <div className="overflow-x-auto rounded-xl border border-slate-200">
                          <table className="w-full text-left text-xs">
                            <thead className="bg-slate-50 text-[11px] font-semibold text-slate-600 uppercase">
                              <tr><th className="px-3 py-2">GT \ Pred</th>{clsEvalOut.confusion_matrix.labels.map((l) => <th key={l} className="px-3 py-2">{l}</th>)}</tr>
                            </thead>
                            <tbody className="divide-y divide-slate-100">
                              {clsEvalOut.confusion_matrix.labels.map((gtL, rIdx) => (
                                <tr key={gtL} className="bg-white">
                                  <td className="px-3 py-2 font-semibold">{gtL}</td>
                                  {clsEvalOut.confusion_matrix.matrix[rIdx].map((cnt, cIdx) => (
                                    <td key={cIdx} className={`px-3 py-2 tabular-nums ${rIdx === cIdx ? 'font-bold text-emerald-700' : cnt > 0 ? 'font-semibold text-rose-700' : 'text-slate-400'}`}>{cnt}</td>
                                  ))}
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                        {clsEvalOut.recommendations.map((rec, i) => (
                          <div key={i} className="rounded-xl border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">{rec}</div>
                        ))}
                      </div>
                    )}
                  </section>
                )}

                {/* Modality 5: Post-Training Audits & Parity (Moved cleanly under Model Evaluation!) */}
                {evalSubTab === 'audits' && (
                  <PostTrainingAuditsPanel
                    projectId={activeProjectId}
                    onInspectSlice={(slice) => {
                      setCatalogDrilldown(slice);
                      setTab('scale_explorer');
                    }}
                    onError={(msg) => setError(msg)}
                  />
                )}
              </div>
            )}

            {/* CONVERSION STUDIO */}
            {tab === 'conversion' && (
              <div className="space-y-6">
                <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs space-y-4">
                  <h2 className="text-sm font-semibold text-slate-900">Runtime Capabilities &amp; Supported Conversion Compatibility Matrix</h2>
                  {convCaps && (
                    <div className="grid gap-3 sm:grid-cols-5">
                      {Object.entries(convCaps).map(([k, v]) => (
                        <div key={k} className={`rounded-xl border p-4 text-center ${v ? 'border-emerald-200 bg-emerald-50/50' : 'border-slate-200 bg-slate-50'}`}>
                          <div className="text-xs font-bold text-slate-700">{k.replace('_available', '').toUpperCase()}</div>
                          <div className={`mt-1 text-xs font-semibold ${v ? 'text-emerald-700' : 'text-slate-400'}`}>{v ? 'Installed' : 'Not Installed'}</div>
                        </div>
                      ))}
                    </div>
                  )}
                  {convMatrix.length > 0 && (
                    <div className="overflow-x-auto rounded-xl border border-slate-200">
                      <table className="w-full text-left text-xs">
                        <thead className="bg-slate-50 text-[11px] font-semibold text-slate-600 uppercase">
                          <tr>
                            <th className="px-3 py-2">Uploaded Format</th>
                            <th className="px-3 py-2">Model Family</th>
                            <th className="px-3 py-2">Valid Targets</th>
                            <th className="px-3 py-2">Precisions</th>
                            <th className="px-3 py-2">Notes</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100">
                          {convMatrix.map((row) => (
                            <tr key={row.source_ext} className="bg-white">
                              <td className="px-3 py-2 font-mono font-bold text-indigo-700">{row.source_ext}</td>
                              <td className="px-3 py-2 font-medium text-slate-800">{row.model_family}</td>
                              <td className="px-3 py-2 font-mono">
                                {row.supported_targets.length > 0 ? row.supported_targets.join(', ') : <span className="text-rose-600">Not convertible</span>}
                              </td>
                              <td className="px-3 py-2 font-mono">{row.supported_precisions.join(', ') || '—'}</td>
                              <td className="px-3 py-2 text-slate-600">{row.notes}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </section>

                <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h2 className="text-sm font-semibold text-slate-900">Convert Model (PyTorch → ONNX / TorchScript / CoreML)</h2>
                      <p className="text-xs text-slate-500">Upload or select any model in <code className="font-mono">./models/</code> and export with automatic ONNX Runtime verification.</p>
                    </div>
                    <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800">
                      {infUploadingModel ? 'Uploading...' : 'Upload Model Weight (./models/)'}
                      <input
                        type="file"
                        accept=".pt,.pth,.safetensors,.onnx"
                        className="hidden"
                        onChange={async (e) => {
                          const file = e.target.files?.[0];
                          if (!file) return;
                          setInfUploadingModel(true);
                          setError(null);
                          try {
                            const up = await api.uploadInferenceModel(file);
                            api.inferenceModels().then((r) => setInfModels(r.models)).catch(() => {});
                            setConvModel(up.name);
                          } catch (err) {
                            setError(String(err));
                          } finally {
                            setInfUploadingModel(false);
                            e.target.value = '';
                          }
                        }}
                      />
                    </label>
                  </div>

                  <div className="grid gap-3 sm:grid-cols-6">
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Source Model (./models/)</label>
                      <select value={convModel} onChange={(e) => setConvModel(e.target.value)} className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs">
                        {infModels.length === 0 && <option value="yolo11n-seg.pt">yolo11n-seg.pt</option>}
                        {infModels.map((m) => (
                          <option key={m.name} value={m.name}>{m.name} ({m.size_mb} MB)</option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Target Format</label>
                      <select value={convFormat} onChange={(e) => setConvFormat(e.target.value as 'onnx' | 'jit' | 'torchscript' | 'coreml')} className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs">
                        <option value="onnx">ONNX (.onnx)</option>
                        <option value="jit">PyTorch JIT (.jit.pt)</option>
                        <option value="torchscript">TorchScript (.torchscript)</option>
                        <option value="coreml">CoreML (.mlpackage)</option>
                      </select>
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Precision</label>
                      <select value={convPrecision} onChange={(e) => setConvPrecision(e.target.value as 'fp32' | 'fp16' | 'int8')} className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs">
                        <option value="fp32">FP32 (Full)</option>
                        <option value="fp16">FP16 (Half)</option>
                        <option value="int8">INT8 (Quantized)</option>
                      </select>
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Input Size (imgsz)</label>
                      <input type="number" min={64} step={32} value={convImgsz} onChange={(e) => setConvImgsz(Number(e.target.value))} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs tabular-nums" />
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">ONNX Opset</label>
                      <input type="number" min={11} max={21} value={convOpset} disabled={convFormat !== 'onnx'} onChange={(e) => setConvOpset(Number(e.target.value))} className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs tabular-nums disabled:opacity-50" />
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-semibold text-slate-600">Output Folder</label>
                      <FolderPickerInput value={convOutDir} onChange={setConvOutDir} placeholder="converted_models" title="Select Conversion Output Folder" />
                    </div>
                  </div>

                  {(() => {
                    const ext = convModel.includes('.') ? '.' + convModel.split('.').pop()!.toLowerCase() : '';
                    const isUnsupported =
                      (ext === '.onnx' && (convFormat !== 'onnx' || convPrecision !== 'int8')) ||
                      (ext !== '' && ext !== '.pt' && ext !== '.onnx');
                    return isUnsupported ? (
                      <div className="rounded-xl border border-amber-200 bg-amber-50 px-4 py-2.5 text-xs text-amber-900">
                        <strong>Incompatible conversion pair:</strong> <code className="font-mono">{convModel}</code> ({ext}) cannot be converted to <strong>{convFormat.toUpperCase()} ({convPrecision.toUpperCase()})</strong>. See the Compatibility Matrix above — upload a PyTorch TorchScript / <code className="font-mono">nn.Module</code> (<code className="font-mono">.pt</code> / <code className="font-mono">.torchscript</code>), or select <strong>ONNX + INT8</strong> for direct <code className="font-mono">.onnx</code> quantization.
                      </div>
                    ) : null;
                  })()}

                  <button
                    disabled={convRunning || !convModel}
                    onClick={async () => {
                      setConvRunning(true);
                      setConvResult(null);
                      setError(null);
                      try {
                        const res = await api.convertModel({
                          model_name: convModel,
                          target_format: convFormat,
                          precision: convPrecision,
                          imgsz: convImgsz,
                          opset: convOpset,
                          output_relative_dir: convOutDir.trim() || 'converted_models',
                        });
                        setConvResult(res);
                      } catch (err) {
                        setError(String(err));
                      } finally {
                        setConvRunning(false);
                      }
                    }}
                    className="rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                  >
                    {convRunning ? 'Converting Model...' : 'Run Conversion'}
                  </button>

                  {convResult && (
                    <div className="flex flex-wrap items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-3 text-xs font-semibold text-emerald-800">
                      <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                      <span>
                        Finished — exported <code className="font-mono">{convResult.output_path}</code> ({convResult.size_mb} MB)
                        {convResult.onnxruntime_verified ? ' · ONNX Runtime Verified ✓' : ''}
                      </span>
                    </div>
                  )}
                </section>
              </div>
            )}

            {/* COPILOT & MCP TAB (BYOM: OPEN-WEIGHT LOCAL OR CLOUD API) */}
            {tab === 'copilot' && (
              <div className="grid gap-6 lg:grid-cols-12">
                <div className="space-y-6 lg:col-span-8">
                  {/* BYOM Provider Config */}
                  <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                    <h2 className="mb-1 text-sm font-semibold text-slate-900">1. Model Provider (Open-Weight Local or Cloud API)</h2>
                    <p className="mb-4 text-xs text-slate-500">Bring your own local model (Ollama / vLLM / llama.cpp) or connect OpenAI / Gemini API. Datasets never leave your machine.</p>
                    <div className="grid gap-3 sm:grid-cols-2">
                      <div>
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">Provider</label>
                        <select
                          value={llmProvider}
                          onChange={(e) => {
                            const val = e.target.value as 'deterministic_local' | 'ollama' | 'vllm' | 'openai' | 'gemini';
                            setLlmProvider(val);
                            if (val === 'ollama') { setLlmEndpoint('http://127.0.0.1:11434/v1'); setLlmModel('qwen2.5:7b'); }
                            else if (val === 'vllm') { setLlmEndpoint('http://127.0.0.1:8000/v1'); setLlmModel('Qwen/Qwen2.5-7B-Instruct'); }
                            else if (val === 'openai') { setLlmEndpoint('https://api.openai.com/v1'); setLlmModel('gpt-4o-mini'); }
                            else if (val === 'gemini') { setLlmEndpoint('https://generativelanguage.googleapis.com/v1beta/openai/'); setLlmModel('gemini-2.5-flash'); }
                            else { setLlmEndpoint('local://builtin'); setLlmModel('rule-planner-v1'); }
                          }}
                          className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium"
                        >
                          <option value="ollama">Ollama (Local Open-Weight: Qwen / Llama / Mistral)</option>
                          <option value="vllm">vLLM / llama.cpp (Local OpenAI-Compatible)</option>
                          <option value="openai">OpenAI API (ChatGPT / GPT-4o)</option>
                          <option value="gemini">Google Gemini API</option>
                          <option value="deterministic_local">Built-in Offline Planner (No LLM Required)</option>
                        </select>
                      </div>
                      <div>
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">Model Identifier</label>
                        <input type="text" value={llmModel} onChange={(e) => setLlmModel(e.target.value)} className="w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-xs" />
                      </div>
                      <div>
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">Endpoint URL</label>
                        <input type="text" value={llmEndpoint} onChange={(e) => setLlmEndpoint(e.target.value)} className="w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-xs" />
                      </div>
                      <div>
                        <label className="mb-1 block text-[11px] font-semibold text-slate-600">API Key (Only for OpenAI / Gemini — never stored)</label>
                        <input type="password" value={llmApiKey} onChange={(e) => setLlmApiKey(e.target.value)} placeholder={llmProvider === 'openai' || llmProvider === 'gemini' ? 'sk-... / AIza...' : 'Not required for local models'} className="w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-xs" />
                      </div>
                    </div>
                    <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-4">
                      <div className="text-xs text-slate-500">
                        {llmProvider === 'ollama' && (
                          <span>To load an open-weight model locally: <code className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-slate-800">ollama pull {llmModel}</code></span>
                        )}
                      </div>
                      <button
                        onClick={async () => {
                          setError(null);
                          try {
                            setLlmStatus(await api.agentTestConnection({ provider: llmProvider, endpoint: llmEndpoint, model: llmModel, api_key: llmApiKey }));
                          } catch (e) { setError(e instanceof Error ? e.message : 'Connection test failed'); }
                        }}
                        className="rounded-lg bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800"
                      >
                        Test &amp; Load Model
                      </button>
                    </div>
                    {llmStatus && (
                      <div className={`mt-3 rounded-xl p-3 text-xs ${llmStatus.connected ? 'bg-emerald-50 text-emerald-900' : 'bg-amber-50 text-amber-900'}`}>
                        <strong>{llmStatus.connected ? 'Loaded & Connected:' : 'Not Connected:'}</strong> {llmStatus.message}
                        {llmStatus.available_models && llmStatus.available_models.length > 0 && (
                          <div className="mt-1.5 flex flex-wrap gap-1.5">
                            {llmStatus.available_models.map((m) => (
                              <button key={m} onClick={() => setLlmModel(m)} className="rounded bg-white px-2 py-0.5 font-mono text-[11px] ring-1 ring-emerald-200 hover:bg-emerald-100">
                                {m}
                              </button>
                            ))}
                          </div>
                        )}
                      </div>
                    )}
                  </section>

                  {/* Plain-English Prompt -> MCP Plan -> Approval Gate */}
                  <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                    <h2 className="mb-1 text-sm font-semibold text-slate-900">2. Plain-English Workflow Request</h2>
                    <p className="mb-3 text-xs text-slate-500">Describe what you want in plain English (V1–V3). Copilot generates a typed MCP plan for your approval before running.</p>
                    <div className="mb-2.5 flex flex-wrap gap-1.5">
                      {[
                        'List local projects',
                        'Scan catalog and find duplicate images',
                        'Audit cross-split leakage',
                        'List virtual S3 mounts',
                        'Create a project called defect-line-b',
                      ].map((sample) => (
                        <button
                          key={sample}
                          type="button"
                          onClick={() => setCopilotPrompt(sample)}
                          className="rounded-full border border-indigo-200 bg-indigo-50/70 px-2.5 py-1 text-[11px] font-medium text-indigo-700 hover:bg-indigo-100"
                        >
                          {sample}
                        </button>
                      ))}
                    </div>
                    <textarea
                      rows={3}
                      value={copilotPrompt}
                      onChange={(e) => setCopilotPrompt(e.target.value)}
                      className="w-full rounded-xl border border-slate-300 p-3 text-sm"
                    />
                    <div className="mt-3 flex justify-end">
                      <button
                        onClick={async () => {
                          setError(null);
                          setCopilotDispatched([]);
                          try {
                            setCopilotPlan(await api.agentPlan({ prompt: copilotPrompt, provider: llmProvider, model: llmModel, endpoint: llmEndpoint, selected_videos: selected }));
                          } catch (e) { setError(e instanceof Error ? e.message : 'Planning failed'); }
                        }}
                        className="rounded-xl bg-indigo-600 px-5 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
                      >
                        Generate MCP Execution Plan
                      </button>
                    </div>

                    {copilotPlan && (
                      <div className="mt-5 rounded-xl border border-indigo-200 bg-indigo-50/40 p-4">
                        <div className="mb-3 flex items-center justify-between">
                          <div>
                            <span className="text-xs font-bold text-indigo-950">Plan {copilotPlan.id}</span>
                            <span className="ml-2 rounded-full bg-amber-100 px-2 py-0.5 text-[10px] font-semibold text-amber-800">{copilotPlan.status}</span>
                          </div>
                          <button
                            onClick={async () => {
                              setError(null);
                              try {
                                const res = await api.agentExecute(copilotPlan.id, true);
                                setCopilotDispatched(res.dispatched);
                                setJobs((await api.jobs()).items);
                                api.v3Projects().then((pr) => setProjects(pr.items)).catch(() => {});
                              } catch (e) { setError(e instanceof Error ? e.message : 'Execution failed'); }
                            }}
                            className="rounded-lg bg-emerald-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-emerald-700"
                          >
                            Approve &amp; Run via MCP
                          </button>
                        </div>
                        <div className="space-y-2">
                          {copilotPlan.steps.map((s, idx) => (
                            <div key={idx} className="rounded-lg bg-white p-3 font-mono text-xs ring-1 ring-slate-200">
                              <div className="font-bold text-slate-900">{idx + 1}. {s.tool}</div>
                              <div className="mt-1 text-[11px] text-slate-600">{JSON.stringify(s.arguments)}</div>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}

                    {copilotDispatched.length > 0 && (
                      <div className="mt-4 rounded-xl bg-emerald-50 p-4 text-xs text-emerald-900">
                        <div className="mb-1.5 font-bold">MCP Dispatch Results:</div>
                        {copilotDispatched.map((d, i) => (
                          <div key={i} className="font-mono text-[11px]">
                            • {d.tool}: <strong>{d.status}</strong> {d.job_id ? `(Job ${d.job_id.slice(0, 8)} — check Jobs tab)` : d.reason || d.note || ''}
                          </div>
                        ))}
                      </div>
                    )}
                  </section>
                </div>

                {/* Right 4 cols: Live MCP Tool Discovery + Advisors & Active Learning */}
                <div className="space-y-5 lg:col-span-4">
                  <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs">
                    <h2 className="mb-1 text-sm font-semibold text-slate-900">MCP Tool Registry</h2>
                    <p className="mb-4 text-xs text-slate-500">
                      Server: <code className="font-mono">{mcpInfo?.server_name ?? 'ocucycle'}</code> ({mcpInfo?.transport ?? 'streamable-http'})
                    </p>
                    <div className="max-h-96 space-y-2.5 overflow-y-auto pr-1">
                      {(mcpInfo?.tools ?? []).map((t) => (
                        <div key={t.name} className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                          <div className="flex items-center justify-between gap-2">
                            <span className="truncate font-mono text-xs font-bold text-indigo-700">{t.name}</span>
                            <div className="flex shrink-0 items-center gap-1.5">
                              {!t.requires_approval && (
                                <button
                                  type="button"
                                  onClick={async () => {
                                    setError(null);
                                    try {
                                      const res = await api.mcpCall({ tool: t.name, arguments: { project_id: activeProjectId }, approve: false });
                                      setMcpLiveOut({ tool: t.name, result: res.result });
                                    } catch (e) {
                                      setError(e instanceof Error ? e.message : 'MCP call failed');
                                    }
                                  }}
                                  className="rounded-md bg-indigo-600 px-2 py-0.5 text-[10px] font-semibold text-white hover:bg-indigo-700"
                                >
                                  Run
                                </button>
                              )}
                              <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${t.requires_approval ? 'bg-amber-100 text-amber-800' : 'bg-emerald-100 text-emerald-800'}`}>
                                {t.requires_approval ? 'Approval Gate' : 'Read-Only'}
                              </span>
                            </div>
                          </div>
                          <p className="mt-1 text-[11px] text-slate-600">{t.description}</p>
                        </div>
                      ))}
                    </div>
                    {mcpLiveOut && (
                      <div className="mt-3 rounded-xl bg-slate-950 p-3 text-[11px] text-emerald-300">
                        <div className="mb-1 flex items-center justify-between font-mono text-[10px] text-slate-400">
                          <span>MCP Output: {mcpLiveOut.tool}</span>
                          <button type="button" onClick={() => setMcpLiveOut(null)} className="underline">Clear</button>
                        </div>
                        <pre className="max-h-40 overflow-auto">{JSON.stringify(mcpLiveOut.result, null, 2)}</pre>
                      </div>
                    )}
                  </section>

                  {/* Advisors & Active Learning (VO-035) */}
                  <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs space-y-4">
                    <h2 className="text-sm font-semibold text-slate-900">Advisors &amp; Active Learning</h2>

                    {/* Agent Eval Arena */}
                    <div className="rounded-xl bg-slate-50 p-3">
                      <div className="mb-2 flex items-center justify-between">
                        <span className="text-xs font-semibold text-slate-800">Agent Eval Arena</span>
                        <button
                          onClick={async () => setArenaRes(await api.runEvalArena())}
                          className="rounded-lg bg-slate-900 px-3 py-1 text-[11px] font-semibold text-white hover:bg-slate-800"
                        >
                          Run Suite
                        </button>
                      </div>
                      {arenaRes && (
                        <div className="text-[11px] text-emerald-800">
                          Passed <strong>{arenaRes.passed}/{arenaRes.total_tasks}</strong> · Unauthorized ops: <strong>{arenaRes.unauthorized_operations_executed}</strong>
                        </div>
                      )}
                    </div>

                    {/* Foundation Model Advisor */}
                    <div className="rounded-xl bg-slate-50 p-3 space-y-2">
                      <div className="text-xs font-semibold text-slate-800">Foundation Model Advisor</div>
                      <div className="grid grid-cols-2 gap-2">
                        <select value={modelObj} onChange={(e) => setModelObj(e.target.value as 'speed_first' | 'accuracy_first' | 'memory_constrained')} className="rounded-lg border border-slate-300 bg-white px-2 py-1 text-[11px]">
                          <option value="speed_first">Speed First</option>
                          <option value="accuracy_first">Accuracy First</option>
                          <option value="memory_constrained">Low VRAM</option>
                        </select>
                        <input type="number" value={modelVram} onChange={(e) => setModelVram(Number(e.target.value))} className="rounded-lg border border-slate-300 bg-white px-2 py-1 text-[11px]" title="VRAM GB" />
                      </div>
                      <button
                        onClick={async () => setModelRec(await api.recommendModel(modelObj, modelVram))}
                        className="w-full rounded-lg bg-indigo-600 py-1.5 text-[11px] font-semibold text-white hover:bg-indigo-700"
                      >
                        Recommend Model
                      </button>
                      {modelRec && (
                        <div className="text-[11px] text-slate-700">
                          Best fit: <strong className="text-indigo-700">{modelRec.recommended.model_id}</strong> (~{modelRec.recommended.est_vram_gb} GB VRAM)
                        </div>
                      )}
                    </div>

                    {/* Active Learning Queue */}
                    <div className="rounded-xl bg-slate-50 p-3 space-y-2">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-semibold text-slate-800">Active Learning Queue</span>
                        <button
                          onClick={async () => {
                            const sample = [
                              { image: 'frame_001.jpg', score: 0.94 },
                              { image: 'frame_002.jpg', score: 0.28 },
                              { image: 'frame_003.jpg', score: 0.51 },
                            ];
                            const res = await api.prioritizeActiveLearning(sample, 3);
                            setAlQueue(res.review_queue);
                          }}
                          className="rounded-lg bg-emerald-600 px-3 py-1 text-[11px] font-semibold text-white hover:bg-emerald-700"
                        >
                          Prioritize
                        </button>
                      </div>
                      {alQueue.length > 0 && (
                        <div className="space-y-1 font-mono text-[11px]">
                          {alQueue.map((q) => (
                            <div key={q.image} className="flex justify-between">
                              <span>{q.image}</span>
                              <span className="font-bold text-rose-600">unc: {q.uncertainty}</span>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  </section>
                </div>
              </div>
            )}

            {/* JOBS & ARTIFACT GALLERY */}
            {/* INTEGRATIONS HUB (MinIO/S3, Label Studio, MLflow, SQL) */}
            {tab === 'integrations' && (
              <div className="space-y-6">
                {intStatus && (
                  <div className="flex items-center justify-between rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-3 text-xs font-semibold text-emerald-800">
                    <span>{intStatus}</span>
                    <button onClick={() => setIntStatus(null)} className="underline">Dismiss</button>
                  </div>
                )}

                <div className="grid gap-6 lg:grid-cols-2">
                  {/* MinIO / S3 Object Storage */}
                  <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                    <h2 className="mb-1 text-sm font-semibold text-slate-900">MinIO / S3 Object Storage</h2>
                    <p className="mb-4 text-xs text-slate-500">Browse buckets, download videos/frames into <code className="font-mono">input/</code>, or upload results from <code className="font-mono">output/</code>.</p>
                    <div className="grid gap-3 sm:grid-cols-2">
                      <input value={s3Endpoint} onChange={(e) => setS3Endpoint(e.target.value)} placeholder="Endpoint URL (http://localhost:9000)" className="rounded-lg border border-slate-200 px-3 py-2 text-xs" />
                      <input value={s3Bucket} onChange={(e) => setS3Bucket(e.target.value)} placeholder="Bucket name" className="rounded-lg border border-slate-200 px-3 py-2 text-xs" />
                      <input value={s3AccessKey} onChange={(e) => setS3AccessKey(e.target.value)} placeholder="Access Key" className="rounded-lg border border-slate-200 px-3 py-2 text-xs" />
                      <input type="password" value={s3SecretKey} onChange={(e) => setS3SecretKey(e.target.value)} placeholder="Secret Key" className="rounded-lg border border-slate-200 px-3 py-2 text-xs" />
                    </div>
                    <div className="mt-3 flex gap-2">
                      <input value={s3Prefix} onChange={(e) => setS3Prefix(e.target.value)} placeholder="Prefix (optional, e.g., videos/)" className="flex-1 rounded-lg border border-slate-200 px-3 py-2 text-xs" />
                      <button
                        onClick={async () => {
                          setError(null);
                          try {
                            const r = await api.integrationsS3List({ endpoint_url: s3Endpoint, bucket: s3Bucket, access_key: s3AccessKey, secret_key: s3SecretKey, prefix: s3Prefix });
                            setS3Objects(r.objects);
                            setIntStatus(`Listed ${r.count} object(s) from s3://${r.bucket}`);
                          } catch (e) { setError(String(e)); }
                        }}
                        className="rounded-lg bg-indigo-600 px-3 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
                      >
                        List Objects
                      </button>
                    </div>
                    {s3Objects.length > 0 && (
                      <div className="mt-3 max-h-40 space-y-1.5 overflow-y-auto rounded-xl border border-slate-100 bg-slate-50 p-2">
                        {s3Objects.map((o) => (
                          <div key={o.key} className="flex items-center justify-between gap-2 rounded-lg bg-white px-2.5 py-1.5 text-xs">
                            <span className="truncate font-mono text-slate-700">{o.key}</span>
                            <button
                              onClick={async () => {
                                setError(null);
                                try {
                                  const r = await api.integrationsS3Download({ endpoint_url: s3Endpoint, bucket: s3Bucket, access_key: s3AccessKey, secret_key: s3SecretKey, key: o.key, target_root_alias: 'input' });
                                  setIntStatus(`Downloaded ${r.key} → input/${r.target_relative_path}`);
                                  api.sources(sourceSubdir).then((s) => setSources(s.items)).catch(() => {});
                                } catch (e) { setError(String(e)); }
                              }}
                              className="shrink-0 rounded bg-slate-900 px-2 py-1 text-[11px] font-semibold text-white hover:bg-indigo-600"
                            >
                              Download
                            </button>
                          </div>
                        ))}
                      </div>
                    )}
                    <div className="mt-3 flex gap-2">
                      <input value={s3UploadPath} onChange={(e) => setS3UploadPath(e.target.value)} placeholder="Upload file from output/ (e.g., sam2_polygons/label_studio_predictions.json)" className="flex-1 rounded-lg border border-slate-200 px-3 py-2 font-mono text-xs" />
                      <button
                        disabled={!s3UploadPath.trim()}
                        onClick={async () => {
                          setError(null);
                          try {
                            const r = await api.integrationsS3Upload({ endpoint_url: s3Endpoint, bucket: s3Bucket, access_key: s3AccessKey, secret_key: s3SecretKey, source_root_alias: 'output', source_relative_path: s3UploadPath.trim() });
                            setIntStatus(`Uploaded output/${s3UploadPath.trim()} → s3://${r.bucket}/${r.key}`);
                          } catch (e) { setError(String(e)); }
                        }}
                        className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-semibold text-slate-800 hover:bg-slate-50 disabled:opacity-50"
                      >
                        Upload
                      </button>
                    </div>
                  </section>

                  {/* Label Studio Direct Push */}
                  <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                    <h2 className="mb-1 text-sm font-semibold text-slate-900">Label Studio Direct Push</h2>
                    <p className="mb-4 text-xs text-slate-500">Push frames + SAM 2 / YOLO polygon &amp; box predictions directly into a Label Studio project.</p>
                    <div className="space-y-3">
                      <div className="grid gap-3 sm:grid-cols-3">
                        <input value={lsUrl} onChange={(e) => setLsUrl(e.target.value)} placeholder="http://localhost:8080" className="sm:col-span-2 rounded-lg border border-slate-200 px-3 py-2 text-xs" />
                        <input type="number" min={1} value={lsProjectId} onChange={(e) => setLsProjectId(Number(e.target.value))} placeholder="Project ID" className="rounded-lg border border-slate-200 px-3 py-2 text-xs" />
                      </div>
                      <input type="password" value={lsToken} onChange={(e) => setLsToken(e.target.value)} placeholder="Label Studio API Token" className="w-full rounded-lg border border-slate-200 px-3 py-2 text-xs" />
                      <input value={lsPredFile} onChange={(e) => setLsPredFile(e.target.value)} placeholder="Predictions JSON in output/ (e.g., sam2_polygons/label_studio_predictions.json)" className="w-full rounded-lg border border-slate-200 px-3 py-2 font-mono text-xs" />
                      <button
                        onClick={async () => {
                          setError(null);
                          try {
                            const r = await api.integrationsLabelStudioPush({ base_url: lsUrl, api_token: lsToken, project_id: lsProjectId, predictions_relative_path: lsPredFile.trim() });
                            setIntStatus(`Pushed ${r.pushed_tasks} task(s) to Label Studio Project #${r.project_id}`);
                          } catch (e) { setError(String(e)); }
                        }}
                        className="w-full rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
                      >
                        Push Tasks &amp; Polygons to Label Studio
                      </button>
                    </div>
                  </section>

                  {/* MLflow Tracking Server Sync */}
                  <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                    <h2 className="mb-1 text-sm font-semibold text-slate-900">MLflow Tracking Server</h2>
                    <p className="mb-4 text-xs text-slate-500">Sync any tracked Live Inference run (params + latency/FPS/confidence metrics) to an external MLflow server.</p>
                    <div className="space-y-3">
                      <input value={mlfUri} onChange={(e) => setMlfUri(e.target.value)} placeholder="MLflow Tracking URI (http://localhost:5000)" className="w-full rounded-lg border border-slate-200 px-3 py-2 text-xs" />
                      <input value={mlfExp} onChange={(e) => setMlfExp(e.target.value)} placeholder="Experiment Name" className="w-full rounded-lg border border-slate-200 px-3 py-2 text-xs" />
                      <div className="flex gap-2">
                        <select value={mlfRunId} onChange={(e) => setMlfRunId(e.target.value)} className="flex-1 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs">
                          <option value="">Select a tracked inference run...</option>
                          {infRuns.map((r) => (
                            <option key={r.run_id} value={r.run_id}>{r.run_name || r.run_id} ({r.model_name})</option>
                          ))}
                        </select>
                        <button onClick={() => api.inferenceRuns().then((r) => setInfRuns(r.runs)).catch(() => {})} className="rounded-lg border border-slate-200 px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50">
                          Load Runs
                        </button>
                      </div>
                      <button
                        disabled={!mlfRunId}
                        onClick={async () => {
                          setError(null);
                          try {
                            const r = await api.integrationsMlflowPush({ tracking_uri: mlfUri, experiment_name: mlfExp, run_id: mlfRunId });
                            setIntStatus(`Synced to MLflow run ${r.mlflow_run_id} (${r.metrics_logged} metrics, ${r.params_logged} params)`);
                          } catch (e) { setError(String(e)); }
                        }}
                        className="w-full rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                      >
                        Push Run to MLflow
                      </button>
                    </div>
                  </section>

                  {/* SQL Database Connector */}
                  <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
                    <h2 className="mb-1 text-sm font-semibold text-slate-900">SQL Database Connector</h2>
                    <p className="mb-4 text-xs text-slate-500">Export frame, QC, and prediction manifests to PostgreSQL, MySQL, or a portable SQLite database.</p>
                    <div className="space-y-3">
                      <input value={intSqlRun} onChange={(e) => setIntSqlRun(e.target.value)} placeholder="Run / Manifest Name" className="w-full rounded-lg border border-slate-200 px-3 py-2 text-xs" />
                      <input value={intSqlUrl} onChange={(e) => setIntSqlUrl(e.target.value)} placeholder="SQL URL (optional — leave blank for portable SQLite in output/sql_export)" className="w-full rounded-lg border border-slate-200 px-3 py-2 font-mono text-xs" />
                      <button
                        onClick={async () => {
                          setError(null);
                          try {
                            const r = await api.sqlExport({ run_name: intSqlRun.trim() || 'workspace_sync', output_relative_dir: 'sql_export', connection_url: intSqlUrl.trim() || undefined, frame_records: [], qc_findings: [], predictions: [] });
                            setIntStatus(`Exported SQL metadata to ${r.target}`);
                          } catch (e) { setError(String(e)); }
                        }}
                        className="w-full rounded-xl bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-600"
                      >
                        Connect &amp; Export to SQL
                      </button>
                    </div>
                  </section>
                </div>
              </div>
            )}

            {/* INTEGRATIONS HUB (MinIO/S3, Label Studio, MLflow, SQL) */}
            {tab === 'integrations' && (
              <div className="space-y-4">
                {intStatus && <div className="rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-xs font-semibold text-emerald-800">{intStatus}</div>}
                <div className="grid gap-6 lg:grid-cols-2">
                {/* 1. MinIO / S3 Object Storage */}
                <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs space-y-4">
                  <div>
                    <h2 className="text-sm font-semibold text-slate-900">MinIO / S3 Object Storage</h2>
                    <p className="text-xs text-slate-500">Browse buckets, download videos/frames into <code className="font-mono">input/</code>, or upload outputs back to S3.</p>
                  </div>
                  <div className="grid gap-3 sm:grid-cols-2">
                    <input value={s3Endpoint} onChange={(e) => setS3Endpoint(e.target.value)} placeholder="Endpoint URL (http://localhost:9000)" className="rounded-xl border border-slate-200 px-3 py-2 text-xs" />
                    <input value={s3Bucket} onChange={(e) => setS3Bucket(e.target.value)} placeholder="Bucket name" className="rounded-xl border border-slate-200 px-3 py-2 text-xs" />
                    <input value={s3AccessKey} onChange={(e) => setS3AccessKey(e.target.value)} placeholder="Access Key" className="rounded-xl border border-slate-200 px-3 py-2 text-xs" />
                    <input type="password" value={s3SecretKey} onChange={(e) => setS3SecretKey(e.target.value)} placeholder="Secret Key" className="rounded-xl border border-slate-200 px-3 py-2 text-xs" />
                  </div>
                  <div className="flex gap-2">
                    <input value={s3Prefix} onChange={(e) => setS3Prefix(e.target.value)} placeholder="Prefix filter (optional)" className="flex-1 rounded-xl border border-slate-200 px-3 py-2 text-xs" />
                    <button
                      onClick={async () => {
                        setError(null);
                        setIntStatus(null);
                        try {
                          const res = await api.integrationsS3List({ endpoint_url: s3Endpoint, bucket: s3Bucket, access_key: s3AccessKey, secret_key: s3SecretKey, prefix: s3Prefix });
                          setS3Objects(res.objects);
                          setIntStatus(`Listed ${res.count} object(s) from ${res.bucket}`);
                        } catch (err) {
                          setError(String(err));
                        }
                      }}
                      className="rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
                    >
                      List Objects
                    </button>
                  </div>
                  {s3Objects.length > 0 && (
                    <div className="max-h-44 overflow-auto rounded-xl border border-slate-200 divide-y divide-slate-100 text-xs">
                      {s3Objects.map((o) => (
                        <div key={o.key} className="flex items-center justify-between px-3 py-2">
                          <span className="truncate font-mono text-slate-700">{o.key}</span>
                          <button
                            onClick={async () => {
                              setError(null);
                              try {
                                const res = await api.integrationsS3Download({ endpoint_url: s3Endpoint, bucket: s3Bucket, access_key: s3AccessKey, secret_key: s3SecretKey, key: o.key, target_root_alias: 'input' });
                                setIntStatus(`Downloaded ${res.key} → input/${res.target_relative_path}`);
                              } catch (err) {
                                setError(String(err));
                              }
                            }}
                            className="ml-2 shrink-0 rounded-lg border border-slate-200 px-2.5 py-1 text-[11px] font-semibold text-indigo-700 hover:bg-indigo-50"
                          >
                            Download to input/
                          </button>
                        </div>
                      ))}
                    </div>
                  )}
                  <div className="flex gap-2 border-t border-slate-100 pt-3">
                    <input value={s3UploadPath} onChange={(e) => setS3UploadPath(e.target.value)} placeholder="Relative file in output/ to upload (e.g. sam2_polygons/label_studio_predictions.json)" className="flex-1 rounded-xl border border-slate-200 px-3 py-2 font-mono text-xs" />
                    <button
                      onClick={async () => {
                        if (!s3UploadPath.trim()) return;
                        setError(null);
                        try {
                          const res = await api.integrationsS3Upload({ endpoint_url: s3Endpoint, bucket: s3Bucket, access_key: s3AccessKey, secret_key: s3SecretKey, source_root_alias: 'output', source_relative_path: s3UploadPath.trim() });
                          setIntStatus(`Uploaded to s3://${res.bucket}/${res.key}`);
                        } catch (err) {
                          setError(String(err));
                        }
                      }}
                      className="rounded-xl border border-slate-200 bg-slate-900 px-3 py-2 text-xs font-semibold text-white hover:bg-slate-800"
                    >
                      Upload to S3
                    </button>
                  </div>
                </section>

                {/* 2. Label Studio Direct Push */}
                <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs space-y-4">
                  <div>
                    <h2 className="text-sm font-semibold text-slate-900">Label Studio Direct Push</h2>
                    <p className="text-xs text-slate-500">Push frames + SAM 2 polygon predictions straight into your Label Studio project.</p>
                  </div>
                  <div className="grid gap-3 sm:grid-cols-2">
                    <input value={lsUrl} onChange={(e) => setLsUrl(e.target.value)} placeholder="Label Studio URL (http://localhost:8080)" className="rounded-xl border border-slate-200 px-3 py-2 text-xs" />
                    <input type="number" min={1} value={lsProjectId} onChange={(e) => setLsProjectId(Number(e.target.value))} placeholder="Project ID" className="rounded-xl border border-slate-200 px-3 py-2 text-xs" />
                  </div>
                  <input type="password" value={lsToken} onChange={(e) => setLsToken(e.target.value)} placeholder="Label Studio API Token" className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs" />
                  <input value={lsPredFile} onChange={(e) => setLsPredFile(e.target.value)} placeholder="Predictions JSON in output/ (e.g. sam2_polygons/label_studio_predictions.json)" className="w-full rounded-xl border border-slate-200 px-3 py-2 font-mono text-xs" />
                  <button
                    onClick={async () => {
                      setError(null);
                      setIntStatus(null);
                      try {
                        const res = await api.integrationsLabelStudioPush({ base_url: lsUrl, api_token: lsToken, project_id: lsProjectId, predictions_relative_path: lsPredFile });
                        setIntStatus(`Pushed ${res.pushed_tasks} task(s) to Label Studio Project #${res.project_id}`);
                      } catch (err) {
                        setError(String(err));
                      }
                    }}
                    className="rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
                  >
                    Push Polygons &amp; Tasks to Label Studio
                  </button>
                </section>

                {/* 3. MLflow Tracking Server */}
                <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs space-y-4">
                  <div>
                    <h2 className="text-sm font-semibold text-slate-900">MLflow Tracking Server</h2>
                    <p className="text-xs text-slate-500">Sync any tracked Live Inference run (params, latency, FPS, confidence) to an external MLflow server.</p>
                  </div>
                  <div className="grid gap-3 sm:grid-cols-2">
                    <input value={mlfUri} onChange={(e) => setMlfUri(e.target.value)} placeholder="Tracking URI (http://localhost:5000)" className="rounded-xl border border-slate-200 px-3 py-2 text-xs" />
                    <input value={mlfExp} onChange={(e) => setMlfExp(e.target.value)} placeholder="Experiment Name" className="rounded-xl border border-slate-200 px-3 py-2 text-xs" />
                  </div>
                  <select value={mlfRunId || (infRuns[0]?.run_id ?? '')} onChange={(e) => setMlfRunId(e.target.value)} className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs">
                    {infRuns.length === 0 && <option value="">No inference runs logged yet</option>}
                    {infRuns.map((r) => (
                      <option key={r.run_id} value={r.run_id}>
                        {r.run_name || r.run_id} — {r.model_name} ({r.metrics.mean_fps} FPS)
                      </option>
                    ))}
                  </select>
                  <button
                    disabled={!(mlfRunId || infRuns[0]?.run_id)}
                    onClick={async () => {
                      const targetId = mlfRunId || infRuns[0]?.run_id;
                      if (!targetId) return;
                      setError(null);
                      setIntStatus(null);
                      try {
                        const res = await api.integrationsMlflowPush({ tracking_uri: mlfUri, experiment_name: mlfExp, run_id: targetId });
                        setIntStatus(`Synced to MLflow run ${res.mlflow_run_id} (${res.metrics_logged} metrics, ${res.params_logged} params)`);
                      } catch (err) {
                        setError(String(err));
                      }
                    }}
                    className="rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                  >
                    Push Run to MLflow
                  </button>
                </section>

                {/* 4. SQL Database Connector */}
                <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs space-y-4">
                  <div>
                    <h2 className="text-sm font-semibold text-slate-900">SQL Database Connector (PostgreSQL / MySQL / SQLite)</h2>
                    <p className="text-xs text-slate-500">Export frame manifests, QC findings, and inference predictions to a portable SQLite DB or external SQLAlchemy URL.</p>
                  </div>
                  <div className="grid gap-3 sm:grid-cols-2">
                    <input value={intSqlRun} onChange={(e) => setIntSqlRun(e.target.value)} placeholder="Run name" className="rounded-xl border border-slate-200 px-3 py-2 text-xs" />
                    <input value={intSqlUrl} onChange={(e) => setIntSqlUrl(e.target.value)} placeholder="SQL URL (blank = portable SQLite)" className="rounded-xl border border-slate-200 px-3 py-2 font-mono text-xs" />
                  </div>
                  <button onClick={() => setTab('dataset')} className="rounded-xl border border-slate-200 bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800">
                    Open SQL Export in Dataset &amp; QC
                  </button>
                </section>
                </div>
              </div>
            )}

            {tab === 'jobs' && (
              <div className="space-y-5">
                {/* Recent Durable Jobs Summary Table */}
                <section className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-2xs">
                  <div className="flex items-center justify-between border-b border-slate-100 px-6 py-4">
                    <h2 className="text-sm font-semibold text-slate-900">Recent Durable Jobs · {activeProjectName}</h2>
                    <span className="text-xs font-medium text-slate-500 tabular-nums">
                      {completedJobsCount} completed · {jobs.length} total
                    </span>
                  </div>
                  {jobs.length === 0 ? (
                    <div className="p-8 text-center text-sm text-slate-500">
                      No jobs recorded yet in <span className="font-semibold text-slate-700">{activeProjectName}</span>. Launch a workflow to get started.
                    </div>
                  ) : (
                    <table className="w-full text-left text-sm">
                      <thead className="bg-slate-50/80 text-xs font-semibold text-slate-500 uppercase">
                        <tr>
                          <th className="px-6 py-3">Operation</th>
                          <th className="px-6 py-3">Status</th>
                          <th className="px-6 py-3">Output</th>
                          <th className="px-6 py-3 text-right">Duration</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {jobs.slice(0, 10).map((j) => (
                          <tr key={j.id} className="hover:bg-slate-50/70">
                            <td className="px-6 py-3 font-medium text-slate-900">
                              {j.operation} <span className="ml-1.5 font-mono text-xs text-slate-400">{j.id.slice(0, 8)}</span>
                            </td>
                            <td className="px-6 py-3"><StatusBadge status={j.status} /></td>
                            <td className="px-6 py-3 font-mono text-xs text-slate-600">{j.result?.output_relative_dir ?? '—'}</td>
                            <td className="px-6 py-3 text-right text-xs text-slate-600 tabular-nums">
                              {j.result?.elapsed_seconds !== undefined ? `${j.result.elapsed_seconds}s` : '—'}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  )}
                </section>

                {/* Detailed Job Cards & Artifact Galleries */}
                <div className="space-y-4">
                {jobs.length === 0 ? null : (
                  jobs.map((job) => (
                    <div key={job.id} className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-2xs">
                      <div className="flex flex-wrap items-center justify-between gap-3 px-6 py-4">
                        <div className="flex items-center gap-3">
                          {job.status === 'completed' ? <CheckCircle2 className="h-5 w-5 text-emerald-500" /> : job.status === 'failed' ? <XCircle className="h-5 w-5 text-rose-500" /> : <Sparkles className="h-5 w-5 text-indigo-500" />}
                          <div>
                            <div className="flex items-center gap-2">
                              <span className="text-sm font-bold text-slate-900">{job.operation}</span>
                              <StatusBadge status={job.status} />
                              <span className="font-mono text-xs text-slate-400">{job.id.slice(0, 8)}</span>
                            </div>
                            {job.result && (
                              <div className="mt-1 flex flex-wrap gap-4 text-xs text-slate-500 tabular-nums">
                                {job.result.total_frames_extracted !== undefined && <span>Frames: <strong className="text-slate-800">{job.result.total_frames_extracted}</strong></span>}
                                {job.result.total_images_processed !== undefined && <span>Images: <strong className="text-slate-800">{job.result.total_images_processed}</strong></span>}
                                <span>Elapsed: <strong className="text-slate-800">{job.result.elapsed_seconds}s</strong></span>
                                <span>Output: <code className="font-mono text-slate-700">{job.result.output_relative_dir}</code></span>
                              </div>
                            )}
                          </div>
                        </div>

                        <div className="flex items-center gap-2">
                          {job.status === 'completed' && (
                            <button
                              onClick={async () => {
                                if (expandedJob?.id === job.id) setExpandedJob(null);
                                else {
                                  const art = await api.jobArtifacts(job.id);
                                  setExpandedJob({ id: job.id, images: art.images, manifests: art.manifests });
                                }
                              }}
                              className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-indigo-700 hover:bg-indigo-50"
                            >
                              {expandedJob?.id === job.id ? 'Hide Gallery' : 'Inspect Output'}
                            </button>
                          )}
                          {(job.status === 'queued' || job.status === 'running') && (
                            <button onClick={() => api.cancelJob(job.id).then(() => api.jobs().then((j) => setJobs(j.items)))} className="rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50">Cancel</button>
                          )}
                          {(job.status === 'failed' || job.status === 'cancelled' || job.status === 'interrupted') && (
                            <button onClick={() => api.retryJob(job.id).then(() => api.jobs().then((j) => setJobs(j.items)))} className="inline-flex items-center gap-1 rounded-lg bg-indigo-50 px-3 py-1.5 text-xs font-semibold text-indigo-700 hover:bg-indigo-100">
                              <RotateCcw className="h-3.5 w-3.5" /> Retry
                            </button>
                          )}
                        </div>
                      </div>

                      {expandedJob?.id === job.id && (
                        <div className="border-t border-slate-100 bg-slate-50/70 px-6 py-5">
                          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                            <span className="text-xs font-semibold text-slate-700">Output Artifacts ({expandedJob.images.length} images)</span>
                            <div className="flex flex-wrap gap-2">
                              {expandedJob.manifests.map((m) => (
                                <a key={m} href={`/api/v1/jobs/${job.id}/files/${m}`} download className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1 text-xs font-semibold text-slate-700 shadow-2xs hover:bg-slate-50">
                                  <Download className="h-3.5 w-3.5 text-indigo-600" /> {m}
                                </a>
                              ))}
                            </div>
                          </div>
                          <div className="grid grid-cols-3 gap-3 sm:grid-cols-6">
                            {expandedJob.images.slice(0, 12).map((img) => (
                              <a key={img} href={`/api/v1/jobs/${job.id}/files/${img}`} target="_blank" rel="noreferrer" className="group overflow-hidden rounded-xl border border-slate-200 bg-white shadow-2xs">
                                <img src={`/api/v1/jobs/${job.id}/files/${img}`} alt={img} loading="lazy" className="aspect-video w-full object-cover transition group-hover:scale-105" />
                                <div className="truncate px-2 py-1 text-[10px] font-medium text-slate-600">{img.split('/').pop()}</div>
                              </a>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>
                  ))
                )}
                </div>
              </div>
            )}
          </div>
        </main>
      </div>

      {/* Global Persistent Copilot Chat Drawer (Available on Every Tab) */}
      {chatDrawerOpen && (
        <aside className="flex w-96 shrink-0 flex-col border-l border-slate-200 bg-white shadow-xl">
          <div className="flex items-center justify-between border-b border-slate-100 px-5 py-4">
            <div>
              <div className="text-sm font-bold text-slate-900">OcuCycle Agent</div>
              <div className="text-[11px] text-slate-500">
                Active tab: <strong className="text-indigo-700">{tabTitles[tab].title}</strong> · {llmModel}
              </div>
            </div>
            <button onClick={() => setChatDrawerOpen(false)} className="rounded-lg px-2 py-1 text-xs font-semibold text-slate-500 hover:bg-slate-100">
              ✕
            </button>
          </div>

          <div className="flex-1 space-y-4 overflow-y-auto p-5">
            <div className="rounded-xl bg-slate-50 p-3 text-xs text-slate-600">
              Loaded context: <strong>{selected.length}</strong> video(s), <strong>{selectedImages.length}</strong> image(s). Type what you want to do in plain English.
            </div>

            {copilotPlan && (
              <div className="rounded-xl border border-indigo-200 bg-indigo-50/40 p-3.5 text-xs">
                <div className="mb-2 flex items-center justify-between">
                  <span className="font-bold text-indigo-950">Proposed MCP Plan</span>
                  <button
                    onClick={async () => {
                      const res = await api.agentExecute(copilotPlan.id, true);
                      setCopilotDispatched(res.dispatched);
                      setJobs((await api.jobs()).items);
                    }}
                    className="rounded-lg bg-emerald-600 px-3 py-1 text-[11px] font-semibold text-white hover:bg-emerald-700"
                  >
                    Approve &amp; Run
                  </button>
                </div>
                <div className="space-y-1.5 font-mono text-[11px]">
                  {copilotPlan.steps.map((s, idx) => (
                    <div key={idx} className="rounded bg-white p-2 ring-1 ring-slate-200">
                      <div className="font-bold text-slate-900">{idx + 1}. {s.tool}</div>
                      <div className="mt-0.5 break-all text-[10px] text-slate-500">{JSON.stringify(s.arguments)}</div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {copilotDispatched.length > 0 && (
              <div className="rounded-xl bg-emerald-50 p-3 text-xs text-emerald-900">
                <div className="mb-1 font-bold">Executed via MCP:</div>
                {copilotDispatched.map((d, i) => (
                  <div key={i} className="font-mono text-[11px]">
                    • {d.tool}: {d.status} {d.job_id ? `(${d.job_id.slice(0, 8)})` : ''}
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="border-t border-slate-100 p-4">
            <textarea
              rows={2}
              value={copilotPrompt}
              onChange={(e) => setCopilotPrompt(e.target.value)}
              placeholder="e.g. Extract frames at 2 fps and run dataset QC..."
              className="w-full rounded-xl border border-slate-300 p-2.5 text-xs"
            />
            <button
              onClick={async () => {
                setCopilotDispatched([]);
                setCopilotPlan(await api.agentPlan({ prompt: copilotPrompt, provider: llmProvider, model: llmModel, endpoint: llmEndpoint, selected_videos: selected }));
              }}
              className="mt-2 w-full rounded-xl bg-indigo-600 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
            >
              Plan with Agent
            </button>
          </div>
        </aside>
      )}

      {/* V3 Create Isolated Project Workspace Modal (Docker/Team-Aware Folder Path + 1-Click Visibility) */}
      {newProjectOpen && (() => {
        const isTeamServerMode = serverMode === 'team' || authMode !== 'off';
        const isSoloDockerMode = serverMode === 'docker' && authMode === 'off';
        const isServerWorkspaceMode = isTeamServerMode || isSoloDockerMode;
        const slugifyLocal = (raw: string) =>
          raw
            .trim()
            .toLowerCase()
            .replace(/[^a-z0-9]+/g, '_')
            .replace(/^_+|_+$/g, '');
        return (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/70 p-4 backdrop-blur-xs"
          onClick={() => {
            setNewProjectOpen(false);
            setNewProjectFolderManual(false);
          }}
        >
          <div
            className="w-full max-w-lg rounded-2xl border border-slate-200 bg-white p-6 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <h3 className="text-base font-bold text-slate-900">Create Isolated Project Workspace</h3>
            <p className="mt-1 text-xs text-slate-500">
              {isTeamServerMode ? (
                <>
                  Choose a folder inside the team server&apos;s mounted workspace or NAS (<code className="font-mono">/app/data/output/projects/…</code>). OcuCycle creates isolated <code className="font-mono">input/</code>, <code className="font-mono">output/</code>, and <code className="font-mono">artifacts/</code> directories inside it.
                </>
              ) : isSoloDockerMode ? (
                <>
                  Choose any mounted folder on your computer (<code className="font-mono">Downloads</code>, <code className="font-mono">Documents</code>, <code className="font-mono">Desktop</code>, <code className="font-mono">Local</code>) or workspace path. OcuCycle creates isolated <code className="font-mono">input/</code>, <code className="font-mono">output/</code>, and <code className="font-mono">artifacts/</code> directories inside it.
                </>
              ) : (
                <>
                  Choose a local folder on disk to anchor this project. OcuCycle creates isolated <code className="font-mono">input/</code>, <code className="font-mono">output/</code>, and <code className="font-mono">artifacts/</code> directories inside it — every studio defaults inside this folder unless overridden via Browse.
                </>
              )}
            </p>
            <div className="mt-4 space-y-3">
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">Project Name <span className="text-rose-500">*</span></label>
                <input
                  type="text"
                  value={newProjectName}
                  onChange={(e) => {
                    const nextName = e.target.value;
                    setNewProjectName(nextName);
                    if (isServerWorkspaceMode && !newProjectFolderManual) {
                      const slug = slugifyLocal(nextName);
                      setNewProjectRootDir(slug ? `/app/data/output/projects/${slug}` : '');
                    }
                  }}
                  placeholder="e.g. Factory Defect Inspection v2"
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs text-slate-900"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">
                  {isTeamServerMode ? 'Server Workspace Folder' : isSoloDockerMode ? 'Local / Mounted Project Folder' : 'Local Project Folder'}{' '}
                  <span className="text-rose-500">*</span>
                </label>
                <FolderPickerInput
                  value={newProjectRootDir}
                  onChange={(val) => {
                    setNewProjectFolderManual(true);
                    setNewProjectRootDir(val);
                  }}
                  preferHostRoot={isSoloDockerMode}
                  placeholder={
                    isTeamServerMode
                      ? '/app/data/output/projects/my_project (or click Browse)'
                      : isSoloDockerMode
                        ? 'Click Browse to pick from Downloads / Documents / Desktop / Local'
                        : 'Click Browse to select a local folder for this project'
                  }
                  title={isTeamServerMode ? 'Select Server Workspace Folder' : 'Select Local Root Folder for Project'}
                />
                {!newProjectRootDir.trim() ? (
                  <p className="mt-1 text-[11px] text-amber-700">
                    {isServerWorkspaceMode
                      ? 'Type a Project Name to auto-fill /app/data/output/projects/<name>, or click Browse.'
                      : 'Required: select or enter a local directory path before creating the project.'}
                  </p>
                ) : isTeamServerMode ? (
                  <p className="mt-1 text-[11px] text-slate-500">
                    Stored on the Team server&apos;s mounted workspace or NAS volume.
                  </p>
                ) : isSoloDockerMode ? (
                  <p className="mt-1 text-[11px] text-slate-500">
                    Click <strong>Browse</strong> to pick any folder on your computer zero-copy, or upload a folder via your OS picker.
                  </p>
                ) : null}
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">Description (optional)</label>
                <input
                  type="text"
                  value={newProjectDesc}
                  onChange={(e) => setNewProjectDesc(e.target.value)}
                  placeholder="1.2M camera frames from Line B"
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs text-slate-900"
                />
              </div>
              {authMode !== 'off' && (
                <div>
                  <label className="mb-1.5 block text-xs font-medium text-slate-700">Team Visibility</label>
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
                    {(
                      [
                        {
                          id: 'private' as const,
                          title: 'Private',
                          desc: 'Only you & invited members',
                        },
                        {
                          id: 'team_editor' as const,
                          title: 'Shared (Editor)',
                          desc: 'All team members can edit',
                        },
                        {
                          id: 'team_viewer' as const,
                          title: 'Shared (Viewer)',
                          desc: 'All team members read-only',
                        },
                      ] as const
                    ).map((opt) => {
                      const active = newProjectVisibility === opt.id;
                      return (
                        <button
                          key={opt.id}
                          type="button"
                          onClick={() => setNewProjectVisibility(opt.id)}
                          className={`rounded-xl border px-3 py-2 text-left transition ${
                            active
                              ? 'border-indigo-500 bg-indigo-50/70 ring-1 ring-indigo-400/50'
                              : 'border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50'
                          }`}
                        >
                          <div className={`text-xs font-semibold ${active ? 'text-indigo-800' : 'text-slate-800'}`}>
                            {opt.title}
                          </div>
                          <div className="mt-0.5 text-[10.5px] leading-snug text-slate-500">{opt.desc}</div>
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>
            <div className="mt-5 flex justify-end gap-2">
              <button
                type="button"
                onClick={() => {
                  setNewProjectOpen(false);
                  setNewProjectFolderManual(false);
                }}
                className="rounded-lg border border-slate-200 px-3.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={creatingProject || !newProjectName.trim() || !newProjectRootDir.trim()}
                onClick={async () => {
                  setCreatingProject(true);
                  try {
                    const res = await api.v3CreateProject({
                      name: newProjectName.trim(),
                      description: newProjectDesc.trim(),
                      root_dir: newProjectRootDir.trim(),
                      visibility: authMode !== 'off' ? newProjectVisibility : 'private',
                    });
                    const pr = await api.v3Projects();
                    setProjects(pr.items);
                    setNewProjectName('');
                    setNewProjectDesc('');
                    setNewProjectRootDir('');
                    setNewProjectFolderManual(false);
                    setNewProjectVisibility('private');
                    setNewProjectOpen(false);
                    switchProject(res.project.id, 'dashboard');
                    setOverviewProjectOpened(true);
                  } catch (err) {
                    setError(err instanceof Error ? err.message : 'Failed to create project');
                  } finally {
                    setCreatingProject(false);
                  }
                }}
                className="rounded-lg bg-indigo-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
              >
                {creatingProject ? 'Creating...' : 'Create Project'}
              </button>
            </div>
          </div>
        </div>
        );
      })()}

      {/* Change Project Root Folder Modal (Switch Only / Move Everything / Keep Copy & Switch) */}
      {relocateProject && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/70 p-4 backdrop-blur-xs"
          onClick={() => !relocatingProject && setRelocateProject(null)}
        >
          <div
            className="w-full max-w-xl rounded-2xl border border-slate-200 bg-white p-6 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-start justify-between gap-3">
              <div>
                <h3 className="text-base font-bold text-slate-900">Change Root Folder — {relocateProject.name}</h3>
                <p className="mt-1 text-xs text-slate-500">
                  Update where this project stores its <code className="font-mono">input/</code>, <code className="font-mono">output/</code>, and <code className="font-mono">artifacts/</code> folders.
                </p>
              </div>
              <button
                type="button"
                disabled={relocatingProject}
                onClick={() => setRelocateProject(null)}
                className="rounded-lg p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="mt-4 space-y-4">
              <div className="rounded-xl border border-slate-200 bg-slate-50/70 px-3.5 py-2.5">
                <div className="text-[10px] font-semibold tracking-wider text-slate-400 uppercase">Current Root Folder</div>
                <div className="mt-0.5 truncate font-mono text-xs text-slate-700" title={relocateProject.root_dir || relocateProject.output_root_path}>
                  {relocateProject.root_dir || relocateProject.output_root_path}
                </div>
              </div>

              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">
                  New Root Folder <span className="text-rose-500">*</span>
                </label>
                <FolderPickerInput
                  value={relocateRootDir}
                  onChange={setRelocateRootDir}
                  preferHostRoot={serverMode === 'docker' && authMode === 'off'}
                  placeholder="Click Browse to choose a new local root folder"
                  title={`Select New Root Folder for ${relocateProject.name}`}
                />
              </div>

              <div className="space-y-2">
                <div className="text-xs font-semibold text-slate-700">What should happen to existing files in the current folder?</div>

                <label
                  className={`flex cursor-pointer items-start gap-3 rounded-xl border p-3 transition ${
                    relocateMode === 'point_only'
                      ? 'border-indigo-400 bg-indigo-50/60'
                      : 'border-slate-200 bg-white hover:border-slate-300'
                  }`}
                >
                  <input
                    type="radio"
                    name="relocate_mode"
                    checked={relocateMode === 'point_only'}
                    onChange={() => setRelocateMode('point_only')}
                    className="mt-0.5 accent-indigo-600"
                  />
                  <div>
                    <div className="text-xs font-semibold text-slate-900">Start fresh in the new folder (do not move existing files)</div>
                    <div className="mt-0.5 text-[11px] text-slate-500">
                      Points this project to the new folder without moving anything. Existing files stay untouched in the old path, and the new folder starts empty (or indexes any media already there).
                    </div>
                  </div>
                </label>

                <label
                  className={`flex cursor-pointer items-start gap-3 rounded-xl border p-3 transition ${
                    relocateMode === 'move'
                      ? 'border-indigo-400 bg-indigo-50/60'
                      : 'border-slate-200 bg-white hover:border-slate-300'
                  }`}
                >
                  <input
                    type="radio"
                    name="relocate_mode"
                    checked={relocateMode === 'move'}
                    onChange={() => setRelocateMode('move')}
                    className="mt-0.5 accent-indigo-600"
                  />
                  <div>
                    <div className="text-xs font-semibold text-slate-900">Move everything to the new root folder</div>
                    <div className="mt-0.5 text-[11px] text-slate-500">
                      Moves all <code className="font-mono">input/</code>, <code className="font-mono">output/</code>, and <code className="font-mono">artifacts/</code> files into the new root folder and re-indexes the catalog automatically.
                    </div>
                  </div>
                </label>

                <label
                  className={`flex cursor-pointer items-start gap-3 rounded-xl border p-3 transition ${
                    relocateMode === 'copy_and_switch'
                      ? 'border-indigo-400 bg-indigo-50/60'
                      : 'border-slate-200 bg-white hover:border-slate-300'
                  }`}
                >
                  <input
                    type="radio"
                    name="relocate_mode"
                    checked={relocateMode === 'copy_and_switch'}
                    onChange={() => setRelocateMode('copy_and_switch')}
                    className="mt-0.5 accent-indigo-600"
                  />
                  <div>
                    <div className="text-xs font-semibold text-slate-900">Keep a copy here &amp; move new work to the new folder</div>
                    <div className="mt-0.5 text-[11px] text-slate-500">
                      Preserves a complete backup copy in the current folder, copies existing data into the new folder, and routes all future runs &amp; datasets to the new root folder.
                    </div>
                  </div>
                </label>
              </div>
            </div>

            <div className="mt-5 flex justify-end gap-2">
              <button
                type="button"
                disabled={relocatingProject}
                onClick={() => setRelocateProject(null)}
                className="rounded-lg border border-slate-200 px-3.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={relocatingProject || !relocateRootDir.trim()}
                onClick={async () => {
                  setRelocatingProject(true);
                  setError(null);
                  try {
                    const res = await api.v3RelocateProjectRoot(relocateProject.id, {
                      root_dir: relocateRootDir.trim(),
                      mode: relocateMode,
                    });
                    const pr = await api.v3Projects();
                    setProjects(pr.items);
                    setProjectRelocateTick((t) => t + 1);
                    if (relocateProject.id === activeProjectId) {
                      loadAll(true);
                    }
                    const modeMsg =
                      res.mode === 'move'
                        ? `Moved ${res.files_migrated.toLocaleString()} file(s) to ${res.new_root_dir}.`
                        : res.mode === 'copy_and_switch'
                        ? `Kept backup at ${res.old_root_dir} and copied ${res.files_migrated.toLocaleString()} file(s) to ${res.new_root_dir}.`
                        : `Switched ${relocateProject.name} to new root folder ${res.new_root_dir} (old folder left untouched).`;
                    setRelocateNotice(modeMsg);
                    setRelocateProject(null);
                  } catch (err) {
                    setError(err instanceof Error ? err.message : 'Failed to change project root folder');
                  } finally {
                    setRelocatingProject(false);
                  }
                }}
                className="rounded-lg bg-indigo-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
              >
                {relocatingProject
                  ? relocateMode === 'point_only'
                    ? 'Switching folder...'
                    : relocateMode === 'move'
                    ? 'Moving files...'
                    : 'Copying files...'
                  : 'Apply New Root Folder'}
              </button>
            </div>
          </div>
        </div>
      )}

      <TeamWorkspaceModal
        open={teamModalOpen}
        onClose={() => setTeamModalOpen(false)}
        authMode={authMode}
        currentUser={currentUser}
        projectId={activeProjectId}
        projectName={activeProjectName}
        onSignedOut={refreshAuthStatus}
      />

      {globalBrowseModal && (
        <ServerBrowseModal
          open={globalBrowseModal.open}
          mode={globalBrowseModal.mode}
          title={globalBrowseModal.title}
          initialRoot={globalBrowseModal.initialRoot}
          returnAbsolute
          onSelect={(p) => {
            globalBrowseModal.onSelect(p);
            setGlobalBrowseModal(null);
          }}
          onClose={() => setGlobalBrowseModal(null)}
        />
      )}
    </div>
  );
}
