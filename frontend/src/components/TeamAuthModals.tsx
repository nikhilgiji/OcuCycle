import { useEffect, useState } from 'react';
import { Check, Copy, KeyRound, LogOut, Shield, Trash2, UserPlus, Users, X } from 'lucide-react';
import { api } from '../api';
import { OcuCycleLogo } from './OcuCycleLogo';

export interface AuthUser {
  id: string;
  username: string;
  email: string;
  display_name: string;
  global_role: 'admin' | 'member';
  is_active: boolean;
}

interface TeamLoginScreenProps {
  initialized: boolean;
  onAuthenticated: () => void;
}

export function TeamLoginScreen({ initialized, onAuthenticated }: TeamLoginScreenProps) {
  const [identifier, setIdentifier] = useState('');
  const [username, setUsername] = useState('admin');
  const [email, setEmail] = useState('');
  const [displayName, setDisplayName] = useState('');
  const [bootstrapToken, setBootstrapToken] = useState('');
  const [password, setPassword] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitting(true);
    setError(null);
    try {
      if (!initialized) {
        await api.authBootstrap({
          username: username.trim(),
          email: email.trim(),
          display_name: displayName.trim() || username.trim(),
          password,
          bootstrap_token: bootstrapToken.trim(),
        });
      } else {
        await api.authLogin({ identifier: identifier.trim(), password });
      }
      onAuthenticated();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="flex min-h-screen items-center justify-center bg-[#0B0F19] px-4 py-10">
      <div className="w-full max-w-md rounded-2xl border border-slate-800 bg-slate-900/95 p-7 text-slate-100 shadow-2xl">
        <div className="flex items-center gap-3">
          <OcuCycleLogo className="h-10 w-10" />
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-lg font-bold tracking-tight text-white">OcuCycle</h1>
              <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-cyan-300">Team Server</span>
            </div>
            <p className="text-xs text-slate-400">
              {initialized ? 'Sign in to access your shared OcuCycle workspace' : 'Initialize the first Global Admin account'}
            </p>
          </div>
        </div>

        {error && (
          <div className="mt-4 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
            {error}
          </div>
        )}

        <form onSubmit={handleSubmit} className="mt-6 space-y-4">
          {!initialized ? (
            <>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-300">Admin Username</label>
                <input
                  required
                  value={username}
                  onChange={(e) => setUsername(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
                  placeholder="admin"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-300">Work Email</label>
                <input
                  required
                  type="email"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
                  placeholder="lead@company.com"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-300">Display Name (optional)</label>
                <input
                  value={displayName}
                  onChange={(e) => setDisplayName(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
                  placeholder="Alex Chen"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-300">One-Time Bootstrap Token</label>
                <input
                  required
                  type="password"
                  value={bootstrapToken}
                  onChange={(e) => setBootstrapToken(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-sm text-white focus:border-indigo-500 focus:outline-none"
                  placeholder="From var/state/.bootstrap_token or OCUCYCLE_BOOTSTRAP_TOKEN"
                />
                <p className="mt-1 text-[11px] text-slate-400">
                  Delivered out of band on the server host, or initialize locally with <code className="text-cyan-300">ocucycle auth bootstrap</code>.
                </p>
              </div>
            </>
          ) : (
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-300">Username or Email</label>
              <input
                required
                value={identifier}
                onChange={(e) => setIdentifier(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
                placeholder="alex@company.com"
              />
            </div>
          )}

          <div>
            <label className="mb-1 block text-xs font-medium text-slate-300">Password</label>
            <input
              required
              type="password"
              minLength={initialized ? 1 : 12}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
              placeholder={initialized ? 'Enter your password' : 'Min 12 chars (3+ of upper/lower/digit/symbol)'}
            />
          </div>

          <button
            type="submit"
            disabled={submitting}
            className="w-full rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-indigo-500 disabled:opacity-50"
          >
            {submitting ? 'Authenticating...' : initialized ? 'Sign In' : 'Create Admin & Launch Team Server'}
          </button>
        </form>

        <p className="mt-5 text-center text-[11px] text-slate-500">
          Self-hosted authentication · Zero cloud dependency · Apache-2.0
        </p>
      </div>
    </div>
  );
}

interface TeamWorkspaceModalProps {
  open: boolean;
  onClose: () => void;
  authMode: 'off' | 'local' | 'proxy';
  currentUser: AuthUser | null;
  projectId: string;
  projectName: string;
  onSignedOut: () => void;
}

export function TeamWorkspaceModal({
  open,
  onClose,
  authMode,
  currentUser,
  projectId,
  projectName,
  onSignedOut,
}: TeamWorkspaceModalProps) {
  const [subTab, setSubTab] = useState<'members' | 'users' | 'keys'>('members');
  const [users, setUsers] = useState<
    { id: string; username: string; email: string; display_name: string; global_role: 'admin' | 'member'; is_active: boolean }[]
  >([]);
  const [members, setMembers] = useState<
    { user_id: string; username: string; email: string; display_name: string; role: 'admin' | 'editor' | 'viewer' }[]
  >([]);
  const [apiKeys, setApiKeys] = useState<
    { id: string; name: string; key_prefix: string; scopes: string; created_at: string | null; active: boolean }[]
  >([]);
  const [err, setErr] = useState<string | null>(null);
  const [info, setInfo] = useState<string | null>(null);

  // Assign member form
  const [selUserId, setSelUserId] = useState('');
  const [selRole, setSelRole] = useState<'admin' | 'editor' | 'viewer'>('editor');

  // New user form
  const [newUsername, setNewUsername] = useState('');
  const [newEmail, setNewEmail] = useState('');
  const [newDisplay, setNewDisplay] = useState('');
  const [newPassword, setNewPassword] = useState('');
  const [newGlobalRole, setNewGlobalRole] = useState<'admin' | 'member'>('member');

  // New API Key form
  const [keyName, setKeyName] = useState('CLI & SDK Workstation');
  const [keyScope, setKeyScope] = useState<'all' | 'read'>('all');
  const [createdSecret, setCreatedSecret] = useState<string | null>(null);
  const [copiedSecret, setCopiedSecret] = useState(false);

  const isGlobalAdmin = authMode === 'off' || currentUser?.global_role === 'admin';

  const refreshAll = async () => {
    setErr(null);
    try {
      const [uRes, mRes] = await Promise.all([api.authListUsers(), api.listProjectMembers(projectId)]);
      setUsers(uRes.items);
      setMembers(mRes.items);
      if (uRes.items.length > 0 && !selUserId) setSelUserId(uRes.items[0].id);
      if (currentUser) {
        const kRes = await api.authListApiKeys();
        setApiKeys(kRes.items);
      }
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    }
  };

  useEffect(() => {
    if (open) {
      setCreatedSecret(null);
      setInfo(null);
      refreshAll();
    }
  }, [open, projectId]);

  if (!open) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/60 p-4 backdrop-blur-xs">
      <div className="flex max-h-[85vh] w-full max-w-2xl flex-col overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-2xl">
        <div className="flex items-center justify-between border-b border-slate-200 px-5 py-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-50 text-indigo-600">
              <Users className="h-4.5 w-4.5" />
            </div>
            <div>
              <h2 className="text-sm font-bold text-slate-900">Team Collaboration &amp; Access Control</h2>
              <p className="text-xs text-slate-500">
                Mode: <span className="font-mono font-semibold text-indigo-600">{authMode}</span> · Project:{' '}
                <span className="font-semibold text-slate-700">{projectName}</span>
                {currentUser ? ` · Signed in as ${currentUser.email}` : ' · Local single-user mode'}
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            {authMode === 'local' && currentUser && (
              <button
                type="button"
                onClick={async () => {
                  await api.authLogout();
                  onClose();
                  onSignedOut();
                }}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-rose-50 hover:text-rose-700"
              >
                <LogOut className="h-3.5 w-3.5" /> Sign Out
              </button>
            )}
            <button type="button" onClick={onClose} className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700">
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Sub-Tabs */}
        <div className="flex items-center gap-1 border-b border-slate-100 bg-slate-50/70 px-5 py-2">
          <button
            type="button"
            onClick={() => setSubTab('members')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold ${
              subTab === 'members' ? 'bg-indigo-600 text-white' : 'text-slate-600 hover:bg-white'
            }`}
          >
            <Shield className="h-3.5 w-3.5" /> Project Roles (RBAC)
          </button>
          <button
            type="button"
            onClick={() => setSubTab('users')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold ${
              subTab === 'users' ? 'bg-indigo-600 text-white' : 'text-slate-600 hover:bg-white'
            }`}
          >
            <UserPlus className="h-3.5 w-3.5" /> Team Accounts ({users.length})
          </button>
          {currentUser && (
            <button
              type="button"
              onClick={() => setSubTab('keys')}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold ${
                subTab === 'keys' ? 'bg-indigo-600 text-white' : 'text-slate-600 hover:bg-white'
              }`}
            >
              <KeyRound className="h-3.5 w-3.5" /> Personal API Keys
            </button>
          )}
        </div>

        <div className="flex-1 space-y-4 overflow-y-auto p-5">
          {authMode === 'off' && (
            <div className="rounded-xl border border-indigo-200 bg-indigo-50/60 p-3.5 text-xs text-slate-700">
              <strong>Single-User Local Mode Active.</strong> To enable multi-engineer logins, RBAC enforcement, and shared PostgreSQL, launch with{' '}
              <code className="rounded bg-white px-1.5 py-0.5 font-mono text-[11px]">docker compose -f docker/docker-compose.yml --profile team-gpu up</code>{' '}
              or set <code className="rounded bg-white px-1.5 py-0.5 font-mono text-[11px]">OCUCYCLE_AUTH_MODE=local</code>.
            </div>
          )}

          {err && <div className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">{err}</div>}
          {info && <div className="rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs text-emerald-700">{info}</div>}

          {subTab === 'members' && (
            <div className="space-y-4">
              <div className="rounded-xl border border-slate-200 bg-slate-50/60 p-4">
                <div className="mb-2 text-xs font-semibold text-slate-800">Assign Teammate to {projectName}</div>
                <div className="flex flex-wrap items-center gap-2">
                  <select
                    value={selUserId}
                    onChange={(e) => setSelUserId(e.target.value)}
                    className="min-w-[180px] flex-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800"
                  >
                    {users.length === 0 ? (
                      <option value="">No team accounts created yet</option>
                    ) : (
                      users.map((u) => (
                        <option key={u.id} value={u.id}>
                          {u.display_name} ({u.email})
                        </option>
                      ))
                    )}
                  </select>
                  <select
                    value={selRole}
                    onChange={(e) => setSelRole(e.target.value as 'admin' | 'editor' | 'viewer')}
                    className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-800"
                  >
                    <option value="admin">Admin (Full + Members)</option>
                    <option value="editor">Editor (Upload, Label, VCS)</option>
                    <option value="viewer">Viewer (Read-Only)</option>
                  </select>
                  <button
                    type="button"
                    disabled={!selUserId}
                    onClick={async () => {
                      try {
                        await api.assignProjectMember(projectId, selUserId, selRole);
                        setInfo('Updated project membership.');
                        await refreshAll();
                      } catch (e) {
                        setErr(e instanceof Error ? e.message : String(e));
                      }
                    }}
                    className="rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                  >
                    Assign Role
                  </button>
                </div>
              </div>

              <div className="space-y-2">
                {members.length === 0 ? (
                  <p className="py-4 text-center text-xs text-slate-400">No explicit project members assigned yet (Global Admins always have full access).</p>
                ) : (
                  members.map((m) => (
                    <div key={m.user_id} className="flex items-center justify-between rounded-xl border border-slate-200 px-3.5 py-2.5">
                      <div>
                        <div className="text-xs font-semibold text-slate-900">{m.display_name}</div>
                        <div className="text-[11px] text-slate-500">{m.email}</div>
                      </div>
                      <div className="flex items-center gap-2">
                        <span className="rounded-full bg-indigo-50 px-2.5 py-0.5 text-[11px] font-semibold capitalize text-indigo-700">
                          {m.role}
                        </span>
                        <button
                          type="button"
                          onClick={async () => {
                            try {
                              await api.removeProjectMember(projectId, m.user_id);
                              await refreshAll();
                            } catch (e) {
                              setErr(e instanceof Error ? e.message : String(e));
                            }
                          }}
                          className="rounded-md p-1 text-slate-400 hover:bg-rose-50 hover:text-rose-600"
                          title="Remove from project"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </div>
                  ))
                )}
              </div>
            </div>
          )}

          {subTab === 'users' && (
            <div className="space-y-4">
              {isGlobalAdmin && (
                <form
                  onSubmit={async (e) => {
                    e.preventDefault();
                    try {
                      await api.authCreateUser({
                        username: newUsername.trim(),
                        email: newEmail.trim(),
                        display_name: newDisplay.trim() || newUsername.trim(),
                        password: newPassword,
                        global_role: newGlobalRole,
                      });
                      setNewUsername('');
                      setNewEmail('');
                      setNewDisplay('');
                      setNewPassword('');
                      setInfo('Created teammate account.');
                      await refreshAll();
                    } catch (ex) {
                      setErr(ex instanceof Error ? ex.message : String(ex));
                    }
                  }}
                  className="grid gap-2.5 rounded-xl border border-slate-200 bg-slate-50/60 p-4 sm:grid-cols-2"
                >
                  <input
                    required
                    value={newUsername}
                    onChange={(e) => setNewUsername(e.target.value)}
                    placeholder="Username (e.g. priya)"
                    className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                  />
                  <input
                    required
                    type="email"
                    value={newEmail}
                    onChange={(e) => setNewEmail(e.target.value)}
                    placeholder="Email (priya@lab.ai)"
                    className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                  />
                  <input
                    value={newDisplay}
                    onChange={(e) => setNewDisplay(e.target.value)}
                    placeholder="Display Name"
                    className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                  />
                  <input
                    required
                    type="password"
                    minLength={12}
                    value={newPassword}
                    onChange={(e) => setNewPassword(e.target.value)}
                    placeholder="Initial Password (12+ chars, 3+ classes)"
                    className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                  />
                  <select
                    value={newGlobalRole}
                    onChange={(e) => setNewGlobalRole(e.target.value as 'admin' | 'member')}
                    className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                  >
                    <option value="member">Member (Project-Scoped RBAC)</option>
                    <option value="admin">Global Admin</option>
                  </select>
                  <button
                    type="submit"
                    className="rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700"
                  >
                    Add Teammate
                  </button>
                </form>
              )}

              <div className="space-y-2">
                {users.map((u) => (
                  <div key={u.id} className="flex items-center justify-between rounded-xl border border-slate-200 px-3.5 py-2.5">
                    <div>
                      <div className="text-xs font-semibold text-slate-900">
                        {u.display_name} <span className="font-mono text-[11px] font-normal text-slate-400">@{u.username}</span>
                      </div>
                      <div className="text-[11px] text-slate-500">{u.email}</div>
                    </div>
                    <span
                      className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold capitalize ${
                        u.global_role === 'admin' ? 'bg-violet-50 text-violet-700' : 'bg-slate-100 text-slate-600'
                      }`}
                    >
                      {u.global_role}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {subTab === 'keys' && currentUser && (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center gap-2 rounded-xl border border-slate-200 bg-slate-50/60 p-4">
                <input
                  value={keyName}
                  onChange={(e) => setKeyName(e.target.value)}
                  placeholder="Key label (e.g. CI Runner)"
                  className="min-w-[160px] flex-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                />
                <select
                  value={keyScope}
                  onChange={(e) => setKeyScope(e.target.value as 'all' | 'read')}
                  className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                >
                  <option value="all">Full Access (Matches Role)</option>
                  <option value="read">Read-Only Key</option>
                </select>
                <button
                  type="button"
                  onClick={async () => {
                    try {
                      const res = await api.authCreateApiKey(keyName, keyScope);
                      setCreatedSecret(res.api_key.secret);
                      await refreshAll();
                    } catch (e) {
                      setErr(e instanceof Error ? e.message : String(e));
                    }
                  }}
                  className="rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700"
                >
                  Generate Key
                </button>
              </div>

              {createdSecret && (
                <div className="rounded-xl border border-emerald-200 bg-emerald-50 p-3.5">
                  <div className="text-xs font-semibold text-emerald-900">Copy your new Personal API Key now (shown once):</div>
                  <div className="mt-2 flex items-center gap-2">
                    <code className="flex-1 truncate rounded bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900">
                      {createdSecret}
                    </code>
                    <button
                      type="button"
                      onClick={() => {
                        navigator.clipboard.writeText(createdSecret);
                        setCopiedSecret(true);
                        setTimeout(() => setCopiedSecret(false), 1800);
                      }}
                      className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-2.5 py-1.5 text-xs font-semibold text-white"
                    >
                      {copiedSecret ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
                      {copiedSecret ? 'Copied' : 'Copy'}
                    </button>
                  </div>
                </div>
              )}

              <div className="space-y-2">
                {apiKeys.map((k) => (
                  <div key={k.id} className="flex items-center justify-between rounded-xl border border-slate-200 px-3.5 py-2.5">
                    <div>
                      <div className="text-xs font-semibold text-slate-900">{k.name}</div>
                      <div className="font-mono text-[11px] text-slate-500">
                        {k.key_prefix}... · scope: {k.scopes} {k.active ? '' : '(Revoked)'}
                      </div>
                    </div>
                    {k.active && (
                      <button
                        type="button"
                        onClick={async () => {
                          await api.authRevokeApiKey(k.id);
                          await refreshAll();
                        }}
                        className="rounded-md px-2 py-1 text-xs font-medium text-rose-600 hover:bg-rose-50"
                      >
                        Revoke
                      </button>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
