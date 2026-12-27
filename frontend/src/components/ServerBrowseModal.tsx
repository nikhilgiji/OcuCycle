import { useEffect, useState } from 'react';
import { ChevronUp, FileImage, Folder, FolderPlus, HardDrive, X } from 'lucide-react';
import { api } from '../api';

interface ServerBrowseModalProps {
  open: boolean;
  mode: 'folder' | 'file';
  title?: string;
  initialRoot?: 'output' | 'input' | 'project' | 'data' | 'models';
  returnAbsolute?: boolean;
  onSelect: (selectedPath: string) => void;
  onClose: () => void;
}

/**
 * Docker- and remote-team-safe directory/file picker modal backed by
 * GET /api/v1/system/browse-fs and POST /api/v1/system/mkdir.
 */
export function ServerBrowseModal({
  open,
  mode,
  title,
  initialRoot = 'output',
  returnAbsolute = false,
  onSelect,
  onClose,
}: ServerBrowseModalProps) {
  const [root, setRoot] = useState<string>(initialRoot);
  const [rel, setRel] = useState<string>('');
  const [currentAbs, setCurrentAbs] = useState<string>('');
  const [parentRel, setParentRel] = useState<string | null>(null);
  const [nativeAvailable, setNativeAvailable] = useState<boolean>(false);
  const [roots, setRoots] = useState<{ id: string; path: string }[]>([]);
  const [dirs, setDirs] = useState<{ name: string; rel_path: string; abs_path: string }[]>([]);
  const [files, setFiles] = useState<{ name: string; rel_path: string; abs_path: string; size_bytes: number }[]>([]);
  const [loading, setLoading] = useState<boolean>(false);
  const [err, setErr] = useState<string | null>(null);
  const [newFolderName, setNewFolderName] = useState<string>('');
  const [creating, setCreating] = useState<boolean>(false);

  const loadDir = async (targetRoot: string, targetRel: string) => {
    setLoading(true);
    setErr(null);
    try {
      const res = await api.browseServerFs(targetRoot, targetRel, mode === 'file');
      setRoot(res.root);
      setRel(res.current_rel);
      setCurrentAbs(res.current_abs);
      setParentRel(res.parent_rel);
      setNativeAvailable(res.native_picker_available);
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
      loadDir(initialRoot, '');
    }
  }, [open, initialRoot, mode]);

  if (!open) return null;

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

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/60 p-4 backdrop-blur-xs">
      <div className="flex max-h-[82vh] w-full max-w-2xl flex-col overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-2xl">
        <div className="flex items-center justify-between border-b border-slate-200 px-5 py-3.5">
          <div>
            <h3 className="text-sm font-bold text-slate-900">
              {title || (mode === 'file' ? 'Browse Server Files' : 'Browse Server Folders')}
            </h3>
            <p className="mt-0.5 truncate font-mono text-[11px] text-slate-500">{currentAbs || '/'}</p>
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
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Root Tabs */}
        <div className="flex flex-wrap items-center gap-1.5 border-b border-slate-100 bg-slate-50/70 px-5 py-2.5">
          <HardDrive className="mr-1 h-3.5 w-3.5 text-slate-400" />
          {(roots.length ? roots : [{ id: 'output', path: '' }, { id: 'input', path: '' }, { id: 'project', path: '' }, { id: 'models', path: '' }]).map((r) => (
            <button
              key={r.id}
              type="button"
              onClick={() => loadDir(r.id, '')}
              className={`rounded-md px-2.5 py-1 text-xs font-semibold capitalize transition ${
                root === r.id ? 'bg-indigo-600 text-white shadow-2xs' : 'bg-white text-slate-600 ring-1 ring-slate-200 hover:bg-slate-100'
              }`}
            >
              {r.id}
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

        {err && (
          <div className="mx-5 mt-3 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">{err}</div>
        )}

        {/* Directory & File Listing */}
        <div className="flex-1 overflow-y-auto px-5 py-3">
          {loading ? (
            <div className="py-10 text-center text-xs text-slate-400">Loading workspace directories...</div>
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
                  {mode === 'folder' ? 'No subfolders here yet — create one below or select this folder.' : 'No files in this folder.'}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Footer: New Subfolder + Select Current Folder */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-200 bg-slate-50/80 px-5 py-3">
          <div className="flex items-center gap-1.5">
            <input
              type="text"
              value={newFolderName}
              onChange={(e) => setNewFolderName(e.target.value)}
              placeholder="New subfolder..."
              className="w-40 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800"
            />
            <button
              type="button"
              disabled={creating || !newFolderName.trim()}
              onClick={handleCreateSubfolder}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100 disabled:opacity-50"
            >
              <FolderPlus className="h-3.5 w-3.5" /> Create
            </button>
          </div>
          {mode === 'folder' && (
            <button
              type="button"
              onClick={() => {
                onSelect(returnAbsolute ? currentAbs : rel);
                onClose();
              }}
              className="rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700"
            >
              Select Current Folder
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
