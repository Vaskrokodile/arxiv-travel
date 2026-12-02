import { useEffect, useRef, useState } from 'react';
import { BookOpenText, Compass, Cpu, MagnifyingGlass, Trophy } from '@phosphor-icons/react';
import type {
  AgentMode,
  LlmProviderKind,
  MissionPublic,
  RedTeamAuditReport,
  ReverseEngineeredPaper,
  SessionRecord,
} from '@shared/types';
import {
  createSession,
  fetchMissions,
  fetchRedTeamAudit,
  fetchReverseEngineeredPaper,
  fetchSession,
  fetchSessions,
  forkSessionAtStep,
  invokeResearchTool,
  streamResearchHarness,
} from './lib/api';
import { BenchmarkArena, CommandPalette } from './components/ArenaAndPalette';
import { ImportArxivModal } from './components/ImportArxivModal';
import { MissionCatalog } from './components/MissionCatalog';
import { MissionWorkspace } from './components/MissionWorkspace';
import { TrainingStudio } from './components/TrainingStudio';
import { listCheckpointsFromIndexedDb, ScientificBrowserLM } from './webgpu/trainer';

type ActiveTab = 'catalog' | 'workspace' | 'studio' | 'arena';

export function App() {
  const [tab, setTab] = useState<ActiveTab>('catalog');
  const [missions, setMissions] = useState<MissionPublic[]>([]);
  const [sessions, setSessions] = useState<SessionRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [isomorphMode, setIsomorphMode] = useState(false);
  const [importOpen, setImportOpen] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [rustBadge, setRustBadge] = useState<string | null>(null);

  const [activeMission, setActiveMission] = useState<MissionPublic | null>(null);
  const [activeSession, setActiveSession] = useState<SessionRecord | null>(null);
  const [dossier, setDossier] = useState<ReverseEngineeredPaper | null>(null);
  const [lockedInfo, setLockedInfo] = useState<{ commitmentHash: string; message: string } | null>(null);
  const [redTeamReport, setRedTeamReport] = useState<RedTeamAuditReport | null>(null);

  const [mode, setMode] = useState<AgentMode>('tree-search');
  const [provider, setProvider] = useState<LlmProviderKind>('openai');
  const [baseUrl, setBaseUrl] = useState('');
  const [apiKey, setApiKey] = useState('');
  const [model, setModel] = useState('');
  const [maxTurns, setMaxTurns] = useState(8);
  const [running, setRunning] = useState(false);
  const [statusMessage, setStatusMessage] = useState('');
  const [thinkingText, setThinkingText] = useState('');
  const abortRef = useRef<AbortController | null>(null);

  const refreshAll = async () => {
    const [m, s] = await Promise.all([fetchMissions(), fetchSessions()]);
    setMissions(m);
    setSessions(s);
  };

  useEffect(() => {
    void refreshAll().finally(() => setLoading(false));
    void fetch('/api/engine/rust-status?bench=true')
      .then((r) => r.json())
      .then((d: { available?: boolean; benchMopsPerSec?: number }) => {
        if (d.available) {
          setRustBadge(`RUST 1.95 · ${d.benchMopsPerSec ? `${d.benchMopsPerSec}M ops/s` : 'NATIVE'}`);
        }
      })
      .catch(() => {});
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setPaletteOpen((v) => !v);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  const loadVaultState = async (sessionId: string) => {
    const res = await fetchReverseEngineeredPaper(sessionId);
    if (res.locked) {
      setDossier(null);
      setLockedInfo({ commitmentHash: res.vaultCommitmentHash, message: res.message });
    } else {
      setLockedInfo(null);
      setDossier(res.dossier);
    }
  };

  const handleEnterMission = async (mission: MissionPublic) => {
    const session = await createSession({ missionId: mission.id, mode, isomorphMode });
    setActiveMission(mission);
    setActiveSession(session);
    setRedTeamReport(null);
    setStatusMessage(`Teleported to ${mission.cutoffDate} (1 day before arXiv:${mission.arxivId}).`);
    setThinkingText('');
    setTab('workspace');
    await loadVaultState(session.id);
    setSessions(await fetchSessions());
  };

  const handleResumeSession = async (session: SessionRecord) => {
    const mission = missions.find((m) => m.id === session.missionId);
    if (!mission) return;
    const fresh = await fetchSession(session.id);
    setActiveMission(mission);
    setActiveSession(fresh);
    setRedTeamReport(null);
    setStatusMessage(`Resumed session ${fresh.id.slice(0, 8)} (${fresh.status}).`);
    setTab('workspace');
    await loadVaultState(fresh.id);
  };

  const handleRunHarness = async () => {
    if (!activeSession || !activeMission) return;
    if (mode === 'webgpu-local') {
      setRunning(true);
      try {
        const ckpts = await listCheckpointsFromIndexedDb();
        if (ckpts.length === 0) {
          setStatusMessage('No saved WebGPU checkpoint in IndexedDB yet. Train a model in Training Studio first.');
          return;
        }
        const latest = ckpts[0];
        const lm = ScientificBrowserLM.deserialize(latest);
        const prompt = `[ARXIV CUTOFF ${activeMission.cutoffDate}] ${activeMission.codename}:`;
        const gen = lm.generateWithInspection(prompt, 36);
        setThinkingText(`[WebGPU Checkpoint "${latest.name}"] Generated hypothesis:\n${gen.text}`);
        const { session: updated } = await invokeResearchTool(activeSession.id, 'lab_notebook', {
          action: 'set',
          name: 'webgpu_hypothesis',
          value: gen.text.slice(0, 120),
          note: `Generated locally in-browser by ${latest.name}`,
        });
        setActiveSession(updated);
        setStatusMessage(`WebGPU checkpoint "${latest.name}" ran local hypothesis synthesis and logged to Lab Notebook.`);
      } finally {
        setRunning(false);
      }
      return;
    }
    setRunning(true);
    setThinkingText('');
    const ac = new AbortController();
    abortRef.current = ac;
    try {
      await streamResearchHarness(
        activeSession.id,
        { mode, provider, baseUrl, apiKey, model, maxTurns },
        (ev) => {
          if (ev.type === 'status' && ev.message) setStatusMessage(ev.message);
          if (ev.type === 'thinking' && ev.message) setThinkingText(ev.message);
          if (ev.type === 'branch' && ev.branch) {
            setActiveSession((prev) => {
              if (!prev) return prev;
              const others = prev.branches.filter((b) => b.id !== ev.branch!.id);
              return { ...prev, branches: [...others, ev.branch!] };
            });
          }
          if (ev.type === 'trace' && ev.trace) {
            setActiveSession((prev) =>
              prev
                ? {
                    ...prev,
                    traces: [...prev.traces, ev.trace!],
                    labVariables: ev.labVariables ?? prev.labVariables,
                  }
                : prev,
            );
          }
          if (ev.type === 'unlocked' && ev.message) setStatusMessage(ev.message);
          if (ev.type === 'error' && ev.message) setStatusMessage(`Error: ${ev.message}`);
        },
        ac.signal,
      );
      const updated = await fetchSession(activeSession.id);
      setActiveSession(updated);
      await loadVaultState(updated.id);
      setSessions(await fetchSessions());
    } finally {
      setRunning(false);
    }
  };

  const handleForkAtStep = async (step: number) => {
    if (!activeSession || !activeMission) return;
    const forked = await forkSessionAtStep(activeSession.id, step);
    setActiveSession(forked);
    setStatusMessage(`Forked new session ${forked.id.slice(0, 8)} at step ${step}.`);
    await loadVaultState(forked.id);
    setSessions(await fetchSessions());
  };

  const handleManualSubmit = async (expression: string, proof: string) => {
    if (!activeSession) return;
    const { session: updated } = await invokeResearchTool(activeSession.id, 'submit_breakthrough', {
      expression,
      proof,
    });
    setActiveSession(updated);
    setStatusMessage(updated.verification?.feedback ?? 'Submission evaluated.');
    await loadVaultState(updated.id);
    setSessions(await fetchSessions());
  };

  const handleQuickSearch = async (query: string) => {
    if (!activeSession) return;
    const { session: updated } = await invokeResearchTool(activeSession.id, 'search_arxiv', {
      query,
      includeLive: true,
    });
    setActiveSession(updated);
    setStatusMessage(`Searched pre-${activeMission?.cutoffDate} arXiv for "${query}".`);
  };

  return (
    <div className="min-h-screen bg-bg text-ink">
      {/* Top Archival Navigation Bar */}
      <header className="sticky top-0 z-30 border-b border-line bg-surface/95 backdrop-blur-sm">
        <div className="mx-auto flex h-14 max-w-[1440px] items-center justify-between px-6">
          <button
            type="button"
            onClick={() => setTab('catalog')}
            className="flex items-center gap-2.5 text-left"
          >
            <span className="flex h-7 w-7 items-center justify-center rounded bg-accent font-mono text-xs font-bold text-white">
              aX
            </span>
            <div>
              <div className="text-sm font-semibold tracking-tight text-ink">arXiv Travel</div>
              <div className="font-mono text-[10px] uppercase tracking-wider text-muted">
                Temporal Preprint Sandbox
              </div>
            </div>
          </button>

          <nav className="flex items-center gap-1.5 font-mono text-xs">
            {rustBadge && (
              <span className="hidden md:inline-flex items-center rounded border border-verified/30 bg-verified-soft px-2 py-0.5 text-[10px] font-semibold text-verified">
                ⚡ {rustBadge}
              </span>
            )}
            <button
              type="button"
              onClick={() => setTab('catalog')}
              className={`flex items-center gap-1.5 rounded px-3 py-1.5 transition-colors ${
                tab === 'catalog' ? 'bg-accent-soft font-medium text-accent' : 'text-ink-soft hover:text-ink'
              }`}
            >
              <BookOpenText size={14} />
              <span>Catalog</span>
            </button>
            {activeMission && activeSession && (
              <button
                type="button"
                onClick={() => setTab('workspace')}
                className={`flex items-center gap-1.5 rounded px-3 py-1.5 transition-colors ${
                  tab === 'workspace' ? 'bg-accent-soft font-medium text-accent' : 'text-ink-soft hover:text-ink'
                }`}
              >
                <Compass size={14} />
                <span>arXiv:{activeMission.arxivId}</span>
              </button>
            )}
            <button
              type="button"
              onClick={() => setTab('studio')}
              className={`flex items-center gap-1.5 rounded px-3 py-1.5 transition-colors ${
                tab === 'studio' ? 'bg-accent-soft font-medium text-accent' : 'text-ink-soft hover:text-ink'
              }`}
            >
              <Cpu size={14} />
              <span>Training Studio</span>
            </button>
            <button
              type="button"
              onClick={() => setTab('arena')}
              className={`flex items-center gap-1.5 rounded px-3 py-1.5 transition-colors ${
                tab === 'arena' ? 'bg-accent-soft font-medium text-accent' : 'text-ink-soft hover:text-ink'
              }`}
            >
              <Trophy size={14} />
              <span>Arena</span>
            </button>
            <button
              type="button"
              onClick={() => setPaletteOpen(true)}
              className="hidden sm:flex items-center gap-1.5 rounded border border-line bg-bg px-2.5 py-1 text-[11px] text-muted hover:border-accent hover:text-ink"
              title="Command Palette (Ctrl+K)"
            >
              <MagnifyingGlass size={12} />
              <span>Ctrl+K</span>
            </button>
          </nav>
        </div>
      </header>

      {tab === 'catalog' && (
        <MissionCatalog
          missions={missions}
          sessions={sessions}
          loading={loading}
          isomorphMode={isomorphMode}
          onToggleIsomorphMode={setIsomorphMode}
          onEnterMission={handleEnterMission}
          onResumeSession={handleResumeSession}
          onOpenImportModal={() => setImportOpen(true)}
        />
      )}

      {tab === 'workspace' && activeMission && activeSession && (
        <MissionWorkspace
          mission={activeMission}
          session={activeSession}
          dossier={dossier}
          lockedInfo={lockedInfo}
          running={running}
          statusMessage={statusMessage}
          thinkingText={thinkingText}
          mode={mode}
          provider={provider}
          baseUrl={baseUrl}
          apiKey={apiKey}
          model={model}
          maxTurns={maxTurns}
          redTeamReport={redTeamReport}
          onChangeMode={setMode}
          onChangeProvider={setProvider}
          onChangeBaseUrl={setBaseUrl}
          onChangeApiKey={setApiKey}
          onChangeModel={setModel}
          onChangeMaxTurns={setMaxTurns}
          onRunHarness={handleRunHarness}
          onStopHarness={() => abortRef.current?.abort()}
          onRunRedTeam={async () => {
            const report = await fetchRedTeamAudit(activeMission.id);
            setRedTeamReport(report);
          }}
          onForkAtStep={handleForkAtStep}
          onManualSubmit={handleManualSubmit}
          onQuickSearch={handleQuickSearch}
          onBackToCatalog={() => setTab('catalog')}
          onOpenTrainingStudio={() => setTab('studio')}
        />
      )}

      {tab === 'studio' && <TrainingStudio sessions={sessions} />}

      {tab === 'arena' && (
        <BenchmarkArena
          missions={missions}
          sessions={sessions}
          onResumeSession={handleResumeSession}
        />
      )}

      <CommandPalette
        open={paletteOpen}
        missions={missions}
        onClose={() => setPaletteOpen(false)}
        onSelectMission={handleEnterMission}
        onNavigate={(next) => setTab(next)}
        onOpenImport={() => setImportOpen(true)}
      />

      <ImportArxivModal
        open={importOpen}
        onClose={() => setImportOpen(false)}
        onImported={async (mission) => {
          await refreshAll();
          await handleEnterMission(mission);
        }}
      />
    </div>
  );
}
