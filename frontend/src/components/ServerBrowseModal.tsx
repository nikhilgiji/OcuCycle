import { useEffect, useRef, useState } from 'react';
import { ChevronRight, ChevronUp, FileImage, Folder, FolderPlus, HardDrive, Laptop, Server, Upload, X } from 'lucide-react';
import { api } from '../api';

interface BrowseRootItem {
  id: string;
  label?: string;
  path: string;
  kind?: 'workspace' | 'host';
}

interface ServerBrowseModalProps {
  open: boolean;
  mode: 'folder' | 'file';
  title?: string;
  initialRoot?: string;
  preferHostRoot?: boolean;
  returnAbsolute?: boolean;
  onSelect: (selectedPath: string) => void;
  onClose: () => void;
}

const IMAGE_EXTS = new Set(['.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff']);
const VIDEO_EXTS = new Set(['.mp4', '.mov', '.mkv', '.avi', '.webm', '.m4v']);

function fileExt(name: string): string {
  const idx = name.lastIndexOf('.');
  return idx >= 0 ? name.slice(idx).toLowerCase() : '';
}

function sanitizeRelSubdir(parts: string[]): string {
  return parts
    .map((p) => p.replace(/[^A-Za-z0-9._-]+/g, '_').replace(/^\.+/, '').trim())
    .filter((p) => p && p !== '.' && p !== '..')
    .join('/');
}

/**
 * Docker- and remote-team-safe directory/file picker modal backed by
 * GET /api/v1/system/browse-fs and POST /api/v1/system/mkdir.
 *
 * In Solo Docker (compose.solo.yml), displays mounted host folders (Downloads, Documents,
 * Desktop, Local) zero-copy right alongside workspace roots, and offers a native browser
 * "Upload Folder" (webkitdirectory) fallback when users run bare Docker without mounts.
 */
export function ServerBrowseModal({
  open,
  mode,
  title,
  initialRoot = 'output',
  preferHostRoot = false,
  returnAbsolute = false,
  onSelect,
  onClose,
}: ServerBrowseModalProps) {
  const [root, setRoot] = useState<string>(initialRoot);
  const [rel, setRel] = useState<string>('');
  const [currentAbs, setCurrentAbs] = useState<string>('');
  const [parentRel, setParentRel] = useState<string | null>(null);
  const [nativeAvailable, setNativeAvailable] = useState<boolean>(false);
  const [serverMode, setServerMode] = useState<string>('local');
  const [roots, setRoots] = useState<BrowseRootItem[]>([]);
  const [dirs, setDirs] = useState<{ name: string; rel_path: string; abs_path: string }[]>([]);
  const [files, setFiles] = useState<{ name: string; rel_path: string; abs_path: string; size_bytes: number }[]>([]);
  const [loading, setLoading] = useState<boolean>(false);
  const [err, setErr] = useState<string | null>(null);
  const [infoMsg, setInfoMsg] = useState<string | null>(null);
  const [newFolderName, setNewFolderName] = useState<string>('');
  const [creating, setCreating] = useState<boolean>(false);
  const [uploading, setUploading] = useState<boolean>(false);
  const [uploadProgress, setUploadProgress] = useState<string>('');
  const [showMountHelp, setShowMountHelp] = useState<boolean>(false);
  const folderUploadRef = useRef<HTMLInputElement | null>(null);

  const loadDir = async (targetRoot: string, targetRel: string, autoSwitchToHost = false) => {
    setLoading(true);
    setErr(null);
    try {
      let res = await api.browseServerFs(targetRoot, targetRel, mode === 'file');
      if (autoSwitchToHost && res.roots?.length) {
        const firstHost = res.roots.find((r) => r.kind === 'host');
        if (firstHost && firstHost.id !== res.root) {
          try {
            res = await api.browseServerFs(firstHost.id, '', mode === 'file');
          } catch {
            // Keep initial workspace root if the host mount isn't readable (e.g. Linux UID mismatch)
          }
        }
      }
      setRoot(res.root);
      setRel(res.current_rel);
      setCurrentAbs(res.current_abs);
      setParentRel(res.parent_rel);
      setNativeAvailable(res.native_picker_available);
      setServerMode(res.server_mode || 'local');
      setRoots(res.roots);
      setDirs(res.dirs);
      setFiles(res.files);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (open) {
      setInfoMsg(null);
      loadDir(initialRoot, '', preferHostRoot);
    }
  }, [open, initialRoot, mode, preferHostRoot]);

  if (!open) return null;

  const workspaceRoots = roots.length
    ? roots.filter((r) => r.kind !== 'host')
    : [
        { id: 'output', label: 'Output', path: '', kind: 'workspace' as const },
        { id: 'input', label: 'Input', path: '', kind: 'workspace' as const },
        { id: 'project', label: 'Project', path: '', kind: 'workspace' as const },
        { id: 'models', label: 'Models', path: '', kind: 'workspace' as const },
      ];
  const hostRoots = roots.filter((r) => r.kind === 'host');
  const activeRootMeta = roots.find((r) => r.id === root);
  const breadcrumbs = rel ? rel.split('/').filter(Boolean) : [];

  const handleCreateSubfolder = async () => {
    if (!newFolderName.trim()) return;
    setCreating(true);
    setErr(null);
    try {
      await api.mkdirServerFs(root, rel, newFolderName.trim());
      setNewFolderName('');
      await loadDir(root, rel);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setCreating(false);
    }
  };

  const handleNativeFallback = async () => {
    try {
      const res = mode === 'file' ? await api.pickFile(title) : await api.pickFolder(title);
      if (!res.cancelled && res.path) {
        onSelect(res.path);
        onClose();
      }
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    }
  };

  const handleUploadLocalFolder = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    const allFiles = Array.from(fileList);
    const supported = allFiles.filter((f) => {
      const ext = fileExt(f.name);
      return IMAGE_EXTS.has(ext) || VIDEO_EXTS.has(ext);
    });
    if (supported.length === 0) {
      setErr('No supported image (.jpg/.png/.webp/.bmp/.tif) or video (.mp4/.mov/.mkv/.avi/.webm) files found in that folder.');
      return;
    }

    setUploading(true);
    setErr(null);
    setInfoMsg(null);
    let uploadedImages = 0;
    let uploadedVideos = 0;
    let failedCount = 0;
    let lastErr = '';

    const firstRelPath = ((supported[0] as File & { webkitRelativePath?: string }).webkitRelativePath || '').replace(/\\/g, '/');
    const topFolder = sanitizeRelSubdir([firstRelPath.split('/')[0] || 'uploaded_folder']) || 'uploaded_folder';
    const baseOutPrefix = root === 'output' && rel ? `${rel}/${topFolder}` : topFolder;

    try {
      for (let i = 0; i < supported.length; i += 1) {
        const file = supported[i];
        setUploadProgress(`Uploading ${i + 1} / ${supported.length}: ${file.name}`);
        const rawRel = ((file as File & { webkitRelativePath?: string }).webkitRelativePath || file.name).replace(/\\/g, '/');
        const parts = rawRel.split('/').filter(Boolean);
        const nestedDirs = parts.length > 2 ? parts.slice(1, -1) : [];
        const ext = fileExt(file.name);
        try {
          if (IMAGE_EXTS.has(ext)) {
            const subDir = sanitizeRelSubdir([...baseOutPrefix.split('/'), ...nestedDirs]) || 'uploads_images';
            await api.uploadImage(file, subDir, true);
            uploadedImages += 1;
          } else if (VIDEO_EXTS.has(ext)) {
            const subDir = sanitizeRelSubdir(['uploads', topFolder, ...nestedDirs]) || 'uploads';
            await api.uploadVideo(file, subDir, true);
            uploadedVideos += 1;
          }
        } catch (e) {
          failedCount += 1;
          lastErr = e instanceof Error ? e.message : String(e);
        }
      }

      const skipped = allFiles.length - supported.length;
      if (uploadedImages > 0) {
        await loadDir('output', baseOutPrefix);
      } else if (uploadedVideos > 0) {
        await loadDir('input', `uploads/${topFolder}`);
      }
      const partsMsg = [
        uploadedImages ? `${uploadedImages} image${uploadedImages === 1 ? '' : 's'} → output/${baseOutPrefix}` : '',
        uploadedVideos ? `${uploadedVideos} video${uploadedVideos === 1 ? '' : 's'} → input/uploads/${topFolder}` : '',
        skipped ? `${skipped} non-media skipped` : '',
        failedCount ? `${failedCount} failed (${lastErr})` : '',
      ].filter(Boolean);
      setInfoMsg(`Folder upload complete: ${partsMsg.join(' · ')}`);
    } finally {
      setUploading(false);
      setUploadProgress('');
      if (folderUploadRef.current) {
        folderUploadRef.current.value = '';
      }
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/60 p-4 backdrop-blur-xs">
      <div className="flex max-h-[85vh] w-full max-w-2xl flex-col overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-2xl">
        <div className="flex items-center justify-between border-b border-slate-200 px-5 py-3.5">
          <div className="min-w-0 flex-1 pr-3">
            <h3 className="text-sm font-bold text-slate-900">
              {title || (mode === 'file' ? 'Browse Files' : 'Browse Folders')}
            </h3>
            <p className="mt-0.5 truncate font-mono text-[11px] text-slate-500" title={currentAbs || '/'}>
              {currentAbs || '/'}
            </p>
          </div>
          <div className="flex items-center gap-2">
            {nativeAvailable && (
              <button
                type="button"
                onClick={handleNativeFallback}
                className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-[11px] font-medium text-slate-700 hover:bg-slate-100"
              >
                OS Dialog
              </button>
            )}
            {(serverMode === 'docker' || serverMode === 'team') && (
              <button
                type="button"
                onClick={() => setShowMountHelp((v) => !v)}
                className="rounded-lg border border-indigo-200 bg-indigo-50/70 px-2.5 py-1.5 text-[11px] font-medium text-indigo-700 hover:bg-indigo-100"
              >
                {showMountHelp ? 'Hide Drive Setup' : '+ Mount Drives / NFS'}
              </button>
            )}
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Mounted Local Computer / NAS Tabs (when configured via compose.solo.yml or OCUCYCLE_BROWSE_ROOTS) */}
        {hostRoots.length > 0 && (
          <div className="flex flex-wrap items-center gap-1.5 border-b border-indigo-100 bg-indigo-50/50 px-5 py-2">
            <span className="mr-1 inline-flex items-center gap-1 text-[10px] font-semibold tracking-wider text-indigo-700 uppercase">
              {serverMode === 'team' ? <Server className="h-3.5 w-3.5" /> : <Laptop className="h-3.5 w-3.5" />}
              {serverMode === 'team' ? 'Mounted Storage' : 'My Computer'}
            </span>
            {hostRoots.map((r) => (
              <button
                key={r.id}
                type="button"
                onClick={() => loadDir(r.id, '')}
                title={r.path}
                className={`rounded-md px-2.5 py-1 text-xs font-semibold transition ${
                  root === r.id
                    ? 'bg-indigo-600 text-white shadow-2xs'
                    : 'bg-white text-indigo-800 ring-1 ring-indigo-200 hover:bg-indigo-100/70'
                }`}
              >
                {r.label || r.id}
              </button>
            ))}
          </div>
        )}

        {/* Workspace Root Tabs + Up button */}
        <div className="flex flex-wrap items-center gap-1.5 border-b border-slate-100 bg-slate-50/70 px-5 py-2">
          <span className="mr-1 inline-flex items-center gap-1 text-[10px] font-semibold tracking-wider text-slate-500 uppercase">
            <HardDrive className="h-3.5 w-3.5" />
            Workspace
          </span>
          {workspaceRoots.map((r) => (
            <button
              key={r.id}
              type="button"
              onClick={() => loadDir(r.id, '')}
              title={r.path}
              className={`rounded-md px-2.5 py-1 text-xs font-semibold capitalize transition ${
                root === r.id ? 'bg-indigo-600 text-white shadow-2xs' : 'bg-white text-slate-600 ring-1 ring-slate-200 hover:bg-slate-100'
              }`}
            >
              {r.label || r.id}
            </button>
          ))}
          {parentRel !== null && (
            <button
              type="button"
              onClick={() => loadDir(root, parentRel)}
              className="ml-auto inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100"
            >
              <ChevronUp className="h-3.5 w-3.5" /> Up
            </button>
          )}
        </div>

        {/* Clickable Breadcrumbs */}
        {breadcrumbs.length > 0 && (
          <div className="flex flex-wrap items-center gap-1 border-b border-slate-100 bg-white px-5 py-1.5 text-[11px] text-slate-500">
            <button
              type="button"
              onClick={() => loadDir(root, '')}
              className="font-semibold text-indigo-600 hover:underline"
            >
              {activeRootMeta?.label || root}
            </button>
            {breadcrumbs.map((seg, idx) => {
              const targetRel = breadcrumbs.slice(0, idx + 1).join('/');
              const isLast = idx === breadcrumbs.length - 1;
              return (
                <span key={targetRel} className="inline-flex items-center gap-1">
                  <ChevronRight className="h-3 w-3 text-slate-300" />
                  {isLast ? (
                    <span className="font-semibold text-slate-800">{seg}</span>
                  ) : (
                    <button
                      type="button"
                      onClick={() => loadDir(root, targetRel)}
                      className="text-slate-600 hover:text-indigo-600 hover:underline"
                    >
                      {seg}
                    </button>
                  )}
                </span>
              );
            })}
          </div>
        )}

        {/* Helpful Docker / Team Drive Mounting Drawer (Zero container privilege escalation) */}
        {showMountHelp && (serverMode === 'docker' || serverMode === 'team') && (
          <div className="mx-5 mt-3 rounded-lg border border-indigo-200 bg-indigo-50/70 px-3.5 py-2.5 text-[11px] text-slate-800 space-y-1.5">
            <div className="font-semibold text-indigo-950">
              {serverMode === 'team'
                ? 'Mount Company NFS / SMB / NAS / RAID Drives (Team Server)'
                : 'Mount Additional Local SSDs & Network (NFS / SMB) Drives (Solo Docker)'}
            </div>
            <p className="text-slate-600">
              For hardened container security (<code className="font-mono">cap_drop: [ALL]</code>, non-root), OS &amp; NFS mounts are attached cleanly by Docker Compose — never via privileged container syscalls.
            </p>
            {serverMode === 'team' ? (
              <pre className="overflow-x-auto rounded bg-slate-900 px-2.5 py-1.5 font-mono text-[10px] text-slate-100">{`cp docker/compose.drives.example.yml docker/compose.drives.yml
# Add host paths or native Docker NFS/CIFS volumes + OCUCYCLE_BROWSE_ROOTS labels
docker compose -f docker/docker-compose.yml -f docker/compose.drives.yml --profile team-gpu up -d`}</pre>
            ) : (
              <pre className="overflow-x-auto rounded bg-slate-900 px-2.5 py-1.5 font-mono text-[10px] text-slate-100">{`# Quick single SSD + NFS mount:
OCUCYCLE_EXTRA_HOST=/Volumes/MySSD OCUCYCLE_NFS_HOST=/Volumes/LabNAS \\
  docker compose -f docker/compose.solo.yml up -d
# Or unlimited drives / native Docker NFS volumes:
cp docker/compose.drives.example.yml docker/compose.drives.yml
docker compose -f docker/compose.solo.yml -f docker/compose.drives.yml up -d`}</pre>
            )}
            <p className="text-slate-600">
              Need zero-restart cloud object storage (<strong>AWS S3 / MinIO / Cloudflare R2 / GCS</strong>)? Use <strong>Dataset Catalog → Cloud &amp; NAS Mounts</strong> directly in the browser.
            </p>
          </div>
        )}

        {/* Helpful Docker Solo Tip when running bare container with no host mounts */}
        {serverMode === 'docker' && hostRoots.length === 0 && (
          <div className="mx-5 mt-3 rounded-lg border border-sky-200 bg-sky-50 px-3 py-2 text-[11px] text-sky-900">
            Running in Docker without host folder mounts? Click <strong>Upload Folder</strong> below to pick any folder via your OS dialog, or start with{' '}
            <code className="font-mono">docker compose -f docker/compose.solo.yml up</code> to browse your Desktop, Documents &amp; Downloads zero-copy.
          </div>
        )}

        {infoMsg && (
          <div className="mx-5 mt-3 rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs text-emerald-800">
            {infoMsg}
          </div>
        )}

        {err && (
          <div className="mx-5 mt-3 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">{err}</div>
        )}

        {/* Directory & File Listing */}
        <div className="flex-1 overflow-y-auto px-5 py-3">
          {loading ? (
            <div className="py-10 text-center text-xs text-slate-400">Loading directories...</div>
          ) : uploading ? (
            <div className="py-10 text-center text-xs font-medium text-indigo-700">{uploadProgress || 'Uploading folder...'}</div>
          ) : (
            <div className="space-y-1">
              {dirs.map((d) => (
                <div
                  key={d.rel_path}
                  className="flex items-center justify-between gap-2 rounded-lg border border-transparent px-3 py-2 transition hover:border-slate-200 hover:bg-slate-50"
                >
                  <button
                    type="button"
                    onClick={() => loadDir(root, d.rel_path)}
                    className="flex min-w-0 flex-1 items-center gap-2.5 text-left"
                  >
                    <Folder className="h-4 w-4 shrink-0 text-indigo-500" />
                    <span className="truncate text-xs font-medium text-slate-800">{d.name}</span>
                  </button>
                  {mode === 'folder' && (
                    <button
                      type="button"
                      onClick={() => {
                        onSelect(returnAbsolute ? d.abs_path : d.rel_path);
                        onClose();
                      }}
                      className="rounded-md bg-indigo-50 px-2.5 py-1 text-[11px] font-semibold text-indigo-700 hover:bg-indigo-100"
                    >
                      Select
                    </button>
                  )}
                </div>
              ))}

              {mode === 'file' &&
                files.map((f) => (
                  <button
                    key={f.rel_path}
                    type="button"
                    onClick={() => {
                      onSelect(returnAbsolute ? f.abs_path : f.rel_path);
                      onClose();
                    }}
                    className="flex w-full items-center justify-between gap-2 rounded-lg border border-transparent px-3 py-2 text-left transition hover:border-indigo-200 hover:bg-indigo-50/40"
                  >
                    <span className="flex min-w-0 items-center gap-2.5">
                      <FileImage className="h-4 w-4 shrink-0 text-emerald-600" />
                      <span className="truncate text-xs font-medium text-slate-800">{f.name}</span>
                    </span>
                    <span className="shrink-0 font-mono text-[11px] text-slate-400">
                      {(f.size_bytes / 1024).toFixed(1)} KB
                    </span>
                  </button>
                ))}

              {dirs.length === 0 && (mode === 'folder' || files.length === 0) && (
                <div className="py-8 text-center text-xs text-slate-400">
                  {mode === 'folder'
                    ? 'No subfolders here yet — create one below, upload a folder from your computer, or select this folder.'
                    : 'No files in this folder.'}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Footer: New Subfolder + Native OS Upload Folder + Select Current Folder */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-200 bg-slate-50/80 px-5 py-3">
          <div className="flex flex-wrap items-center gap-1.5">
            <input
              type="text"
              value={newFolderName}
              onChange={(e) => setNewFolderName(e.target.value)}
              placeholder="New subfolder..."
              className="w-36 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800"
            />
            <button
              type="button"
              disabled={creating || !newFolderName.trim()}
              onClick={handleCreateSubfolder}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100 disabled:opacity-50"
            >
              <FolderPlus className="h-3.5 w-3.5" /> Create
            </button>
            {mode === 'folder' && (
              <>
                <input
                  ref={folderUploadRef}
                  type="file"
                  className="hidden"
                  multiple
                  {...({ webkitdirectory: '', directory: '' } as Record<string, string>)}
                  onChange={(e) => handleUploadLocalFolder(e.target.files)}
                />
                <button
                  type="button"
                  disabled={uploading}
                  onClick={() => folderUploadRef.current?.click()}
                  title="Pick any folder from your computer using your native OS dialog and stream its images/videos into this workspace"
                  className="inline-flex items-center gap-1 rounded-lg border border-indigo-200 bg-indigo-50/70 px-2.5 py-1.5 text-xs font-semibold text-indigo-700 hover:bg-indigo-100 disabled:opacity-50"
                >
                  <Upload className="h-3.5 w-3.5" /> {uploading ? 'Uploading...' : 'Upload Folder'}
                </button>
              </>
            )}
          </div>
          {mode === 'folder' && (
            <button
              type="button"
              disabled={uploading}
              onClick={() => {
                onSelect(returnAbsolute ? currentAbs : rel);
                onClose();
              }}
              className="rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
            >
              Select Current Folder
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
