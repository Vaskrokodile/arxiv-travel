import { useEffect, useState } from 'react';
import { DownloadSimple, MagnifyingGlass, Trophy, X } from '@phosphor-icons/react';
import type { MissionPublic, SessionRecord } from '@shared/types';

interface BenchmarkArenaProps {
  missions: MissionPublic[];
  sessions: SessionRecord[];
  onResumeSession: (s: SessionRecord) => void;
}

export function BenchmarkArena({ missions, sessions, onResumeSession }: BenchmarkArenaProps) {
  const missionMap = new Map(missions.map((m) => [m.id, m]));
  const solvedCount = sessions.filter((s) => s.unlocked).length;
  const avgAlign =
    solvedCount > 0
      ? Math.round(sessions.filter((s) => s.unlocked).reduce((a, s) => a + s.alignmentScore, 0) / solvedCount)
      : 0;

  const exportReplay = (s: SessionRecord) => {
    const m = missionMap.get(s.missionId);
    const bundle = {
      schema: 'arxiv-travel-replay-v1',
      exportedAt: new Date().toISOString(),
      mission: m ? { id: m.id, arxivId: m.arxivId, title: m.title, cutoffDate: m.cutoffDate } : null,
      session: s,
    };
    const blob = new Blob([JSON.stringify(bundle, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `arxiv-${s.arxivId}-${s.id.slice(0, 8)}.arxiv-travel.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <main className="mx-auto max-w-[1440px] px-6 py-8 space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-line pb-5">
        <div>
          <p className="font-mono text-xs uppercase tracking-[0.16em] text-accent">
            Benchmark Arena &amp; Session Replays
          </p>
          <h1 className="mt-1 text-2xl font-semibold tracking-tight text-ink">
            Cross-Paper Agent Evaluation Leaderboard
          </h1>
        </div>
        <div className="flex gap-3 font-mono text-xs">
          <div className="rounded border border-line bg-surface px-3.5 py-2">
            <span className="text-muted">RUNS: </span>
            <span className="font-semibold text-ink">{sessions.length}</span>
          </div>
          <div className="rounded border border-line bg-surface px-3.5 py-2">
            <span className="text-muted">SOLVED: </span>
            <span className="font-semibold text-verified">{solvedCount}</span>
          </div>
          <div className="rounded border border-line bg-surface px-3.5 py-2">
            <span className="text-muted">AVG ALIGNMENT: </span>
            <span className="font-semibold text-accent">{avgAlign}%</span>
          </div>
        </div>
      </div>

      {sessions.length === 0 ? (
        <div className="rounded-md border border-line bg-surface p-10 text-center text-xs text-muted">
          No sessions recorded yet. Enter any arXiv mission from the Catalog and run the research harness.
        </div>
      ) : (
        <div className="overflow-x-auto rounded-md border border-line bg-surface">
          <table className="w-full text-left font-mono text-xs">
            <thead className="border-b border-line bg-bg text-[11px] uppercase text-muted">
              <tr>
                <th className="px-4 py-3">arXiv Paper</th>
                <th className="px-4 py-3">Mode</th>
                <th className="px-4 py-3">Status</th>
                <th className="px-4 py-3">Tools</th>
                <th className="px-4 py-3">Alignment</th>
                <th className="px-4 py-3">Updated</th>
                <th className="px-4 py-3 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {sessions.map((s) => {
                const m = missionMap.get(s.missionId);
                return (
                  <tr key={s.id} className="hover:bg-bg/60">
                    <td className="px-4 py-3">
                      <div className="font-semibold text-ink">arXiv:{s.arxivId}</div>
                      <div className="text-[11px] text-ink-soft">{m?.title ?? s.missionId}</div>
                    </td>
                    <td className="px-4 py-3 text-ink-soft">
                      {s.mode}
                      {s.isomorphMode ? ' · ISO' : ''}
                      {s.parentSessionId ? ` · Fork@${s.forkedAtStep}` : ''}
                    </td>
                    <td className="px-4 py-3">
                      <span
                        className={`rounded px-2 py-0.5 text-[11px] font-medium ${
                          s.unlocked ? 'bg-verified-soft text-verified' : 'bg-amber-soft text-amber'
                        }`}
                      >
                        {s.unlocked ? 'UNLOCKED' : s.status.toUpperCase()}
                      </span>
                    </td>
                    <td className="px-4 py-3 tabular-nums text-ink">{s.traces.length}</td>
                    <td className="px-4 py-3 tabular-nums text-accent">{s.alignmentScore}%</td>
                    <td className="px-4 py-3 text-muted">{new Date(s.updatedAt).toLocaleTimeString()}</td>
                    <td className="px-4 py-3 text-right">
                      <div className="flex justify-end gap-2">
                        <button
                          type="button"
                          onClick={() => exportReplay(s)}
                          className="inline-flex items-center gap-1 rounded border border-line bg-bg px-2 py-1 text-[11px] text-ink-soft hover:border-accent hover:text-accent"
                        >
                          <DownloadSimple size={12} /> .json
                        </button>
                        <button
                          type="button"
                          onClick={() => onResumeSession(s)}
                          className="rounded bg-ink px-2.5 py-1 text-[11px] text-white hover:bg-accent"
                        >
                          Open
                        </button>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </main>
  );
}

interface CommandPaletteProps {
  open: boolean;
  missions: MissionPublic[];
  onClose: () => void;
  onSelectMission: (m: MissionPublic) => void;
  onNavigate: (tab: 'catalog' | 'studio' | 'arena') => void;
  onOpenImport: () => void;
}

export function CommandPalette({
  open,
  missions,
  onClose,
  onSelectMission,
  onNavigate,
  onOpenImport,
}: CommandPaletteProps) {
  const [query, setQuery] = useState('');

  useEffect(() => {
    if (!open) setQuery('');
  }, [open]);

  if (!open) return null;

  const q = query.trim().toLowerCase();
  const filteredMissions = missions.filter(
    (m) =>
      !q ||
      m.title.toLowerCase().includes(q) ||
      m.arxivId.toLowerCase().includes(q) ||
      m.category.toLowerCase().includes(q) ||
      m.cutoffDate.includes(q),
  );

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center bg-ink/40 pt-24 p-4 backdrop-blur-[2px]"
      onClick={onClose}
    >
      <div
        className="w-full max-w-xl overflow-hidden rounded-md border border-line bg-surface shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center gap-2 border-b border-line px-4 py-3">
          <MagnifyingGlass size={16} className="text-muted" />
          <input
            autoFocus
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Jump to arXiv ID, paper title, Training Studio, Arena, or Import..."
            className="flex-1 bg-transparent text-sm text-ink focus:outline-none"
          />
          <button type="button" onClick={onClose} className="text-muted hover:text-ink">
            <X size={16} />
          </button>
        </div>

        <div className="max-h-80 overflow-y-auto p-2 font-mono text-xs">
          <div className="px-2 py-1 text-[10px] uppercase text-muted">Quick Actions</div>
          <button
            type="button"
            onClick={() => {
              onOpenImport();
              onClose();
            }}
            className="flex w-full items-center justify-between rounded px-2.5 py-2 text-left text-accent hover:bg-accent-soft"
          >
            <span>+ Import Any Live arXiv Paper (modern or pre-2007 legacy ID)</span>
            <span>API</span>
          </button>
          <button
            type="button"
            onClick={() => {
              onNavigate('studio');
              onClose();
            }}
            className="flex w-full items-center justify-between rounded px-2.5 py-2 text-left text-ink hover:bg-bg"
          >
            <span>Open Dual-Compute Training Studio (WebGPU + Local CUDA RTX 3060)</span>
            <span className="text-muted">TAB</span>
          </button>
          <button
            type="button"
            onClick={() => {
              onNavigate('arena');
              onClose();
            }}
            className="flex w-full items-center justify-between rounded px-2.5 py-2 text-left text-ink hover:bg-bg"
          >
            <span className="flex items-center gap-1.5">
              <Trophy size={13} className="text-accent" /> Open Benchmark Arena &amp; Replays
            </span>
            <span className="text-muted">TAB</span>
          </button>

          <div className="mt-2 px-2 py-1 text-[10px] uppercase text-muted">
            arXiv Missions ({filteredMissions.length})
          </div>
          {filteredMissions.map((m) => (
            <button
              key={m.id}
              type="button"
              onClick={() => {
                onSelectMission(m);
                onClose();
              }}
              className="flex w-full items-center justify-between rounded px-2.5 py-2 text-left hover:bg-bg"
            >
              <span className="truncate text-ink">
                <span className="font-semibold text-accent">arXiv:{m.arxivId}</span> · {m.title}
              </span>
              <span className="ml-2 shrink-0 text-muted">{m.cutoffDate}</span>
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
