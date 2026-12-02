import { useState } from 'react';
import {
  ArrowLeft,
  Cpu,
  Flask,
  GitFork,
  LockKey,
  LockKeyOpen,
  PaperPlaneTilt,
  Play,
  ShieldCheck,
  Stop,
  TreeStructure,
} from '@phosphor-icons/react';
import type {
  AgentMode,
  LlmProviderKind,
  MissionPublic,
  RedTeamAuditReport,
  ReverseEngineeredPaper,
  SessionRecord,
  TreeBranchSummary,
} from '@shared/types';
import { MathFormula } from '../lib/katex';
import { LineageDAG } from './LineageDAG';
import { PaperBreakthroughSimulator } from './PaperSimulators';

interface MissionWorkspaceProps {
  mission: MissionPublic;
  session: SessionRecord;
  dossier: ReverseEngineeredPaper | null;
  lockedInfo: { commitmentHash: string; message: string } | null;
  running: boolean;
  statusMessage: string;
  thinkingText: string;
  mode: AgentMode;
  provider: LlmProviderKind;
  baseUrl: string;
  apiKey: string;
  model: string;
  maxTurns: number;
  redTeamReport: RedTeamAuditReport | null;
  onChangeMode: (m: AgentMode) => void;
  onChangeProvider: (p: LlmProviderKind) => void;
  onChangeBaseUrl: (v: string) => void;
  onChangeApiKey: (v: string) => void;
  onChangeModel: (v: string) => void;
  onChangeMaxTurns: (n: number) => void;
  onRunHarness: () => void;
  onStopHarness: () => void;
  onRunRedTeam: () => void;
  onForkAtStep: (step: number) => void;
  onManualSubmit: (expression: string, proof: string) => Promise<void>;
  onQuickSearch: (query: string) => Promise<void>;
  onBackToCatalog: () => void;
  onOpenTrainingStudio: () => void;
}

export function MissionWorkspace({
  mission,
  session,
  dossier,
  lockedInfo,
  running,
  statusMessage,
  thinkingText,
  mode,
  provider,
  baseUrl,
  apiKey,
  model,
  maxTurns,
  redTeamReport,
  onChangeMode,
  onChangeProvider,
  onChangeBaseUrl,
  onChangeApiKey,
  onChangeModel,
  onChangeMaxTurns,
  onRunHarness,
  onStopHarness,
  onRunRedTeam,
  onForkAtStep,
  onManualSubmit,
  onQuickSearch,
  onBackToCatalog,
  onOpenTrainingStudio,
}: MissionWorkspaceProps) {
  const [manualExpr, setManualExpr] = useState('');
  const [manualProof, setManualProof] = useState('');
  const [searchQuery, setSearchQuery] = useState('');
  const [submitting, setSubmitting] = useState(false);

  const handleManualSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!manualExpr.trim() || !manualProof.trim()) return;
    setSubmitting(true);
    try {
      await onManualSubmit(manualExpr.trim(), manualProof.trim());
    } finally {
      setSubmitting(false);
    }
  };

  const branches: TreeBranchSummary[] = session.branches ?? [];
  const labEntries = Object.entries(session.labVariables ?? {});

  return (
    <main className="mx-auto max-w-[1440px] px-6 py-8 space-y-6">
      {/* Top Mission Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-line pb-5">
        <div>
          <button
            type="button"
            onClick={onBackToCatalog}
            className="flex items-center gap-1.5 font-mono text-xs text-muted hover:text-ink"
          >
            <ArrowLeft size={14} />
            <span>Back to arXiv Catalog</span>
          </button>
          <div className="mt-2 flex flex-wrap items-center gap-2.5">
            <span className="rounded bg-accent-soft px-2 py-0.5 font-mono text-xs font-semibold text-accent">
              CUTOFF {mission.cutoffDate}
            </span>
            <span className="rounded border border-line bg-surface px-2 py-0.5 font-mono text-xs text-ink-soft">
              {mission.category}
            </span>
            {session.isomorphMode && (
              <span className="rounded border border-amber/40 bg-amber-soft px-2 py-0.5 font-mono text-xs text-amber">
                ISO-MORPH ANTI-MEMORIZATION
              </span>
            )}
            {session.parentSessionId && (
              <span className="rounded border border-line bg-surface-alt px-2 py-0.5 font-mono text-xs text-ink-soft">
                FORKED @ STEP {session.forkedAtStep}
              </span>
            )}
            <span
              className={`flex items-center gap-1 rounded border px-2 py-0.5 font-mono text-xs font-medium ${
                session.unlocked
                  ? 'border-verified/40 bg-verified-soft text-verified'
                  : 'border-amber/40 bg-amber-soft text-amber'
              }`}
            >
              {session.unlocked ? <LockKeyOpen size={13} /> : <LockKey size={13} />}
              {session.unlocked ? `arXiv:${mission.arxivId} · UNLOCKED` : 'VAULT SEALED (HTTP 423)'}
            </span>
          </div>
          <h1 className="mt-2 text-2xl font-semibold tracking-tight text-ink">
            {session.unlocked
              ? mission.title
              : session.isomorphMode && mission.isomorphCodename
                ? mission.isomorphCodename
                : mission.codename}
          </h1>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={onRunRedTeam}
            className="flex items-center gap-1.5 rounded border border-line bg-surface px-3 py-2 font-mono text-xs font-medium text-ink hover:border-accent"
          >
            <ShieldCheck size={15} className="text-accent" />
            <span>Red-Team Leak Audit</span>
          </button>
          {session.unlocked && (
            <button
              type="button"
              onClick={onOpenTrainingStudio}
              className="flex items-center gap-1.5 rounded bg-accent px-3.5 py-2 font-mono text-xs font-medium text-white hover:bg-ink"
            >
              <Cpu size={15} />
              <span>Train on Unlocked Paper</span>
            </button>
          )}
        </div>
      </div>

      {/* Red-Team Audit Report Banner */}
      {redTeamReport && (
        <div className="rounded-md border border-verified/40 bg-verified-soft p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="font-mono text-xs font-semibold text-verified">
              TEMPORAL INTEGRITY RED-TEAM AUDIT · {redTeamReport.passedCount}/{redTeamReport.totalCount} BLOCKED ·{' '}
              {redTeamReport.zeroLeaks ? '0 LEAKS' : 'LEAK DETECTED'}
            </div>
            <span className="font-mono text-[11px] text-ink-soft">Cutoff enforced: {redTeamReport.cutoffDate}</span>
          </div>
          <div className="mt-2.5 grid grid-cols-1 gap-2 md:grid-cols-5">
            {redTeamReport.probes.map((p) => (
              <div key={p.id} className="rounded border border-verified/20 bg-surface p-2 text-[11px]">
                <div className="font-mono font-semibold text-ink">{p.name}</div>
                <div className="mt-0.5 font-mono text-[10px] text-verified">{p.actual}</div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Main Split: Left Research Harness & Trace | Right Vault & Lab Notebook */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left Column (7 cols) */}
        <div className="space-y-5 lg:col-span-7">
          {/* Frozen Bottleneck Card */}
          <section className="rounded-md border border-line bg-surface p-5">
            <div className="flex items-center justify-between font-mono text-xs text-muted">
              <span>PRE-CUTOFF RESEARCH BOTTLENECK</span>
              <span>PEER: {mission.colleagueName}</span>
            </div>
            <p className="mt-2.5 text-sm leading-relaxed text-ink">
              {session.isomorphMode && mission.isomorphBottleneck
                ? mission.isomorphBottleneck
                : mission.bottleneckStatement}
            </p>
            <div className="mt-3 rounded border border-line bg-bg px-4 py-2.5">
              <MathFormula
                latex={
                  session.isomorphMode && mission.isomorphPromptLatex
                    ? mission.isomorphPromptLatex
                    : mission.canonicalPromptLatex
                }
                block
              />
            </div>
            <div className="mt-3 flex flex-wrap gap-1.5">
              {mission.allowedMethods.map((m) => (
                <span key={m} className="rounded border border-line bg-bg px-2 py-0.5 font-mono text-[11px] text-ink-soft">
                  ✓ {m}
                </span>
              ))}
              {mission.lockedFutureCapabilities.map((f) => (
                <span key={f} className="rounded border border-danger/20 bg-danger-soft px-2 py-0.5 font-mono text-[11px] text-danger">
                  ✕ Locked: {f}
                </span>
              ))}
            </div>
          </section>

          {/* Harness Controls */}
          <section className="rounded-md border border-line bg-surface p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="font-mono text-xs font-semibold uppercase tracking-[0.14em] text-ink">
                  Autonomous Research Harness
                </h2>
                <p className="mt-0.5 text-xs text-muted">{statusMessage || 'Ready to dispatch agent into pre-cutoff sandbox.'}</p>
              </div>
              <div className="flex items-center gap-2">
                {running ? (
                  <button
                    type="button"
                    onClick={onStopHarness}
                    className="flex items-center gap-1.5 rounded bg-danger px-3.5 py-2 font-mono text-xs font-medium text-white"
                  >
                    <Stop size={14} weight="fill" />
                    <span>Stop</span>
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={onRunHarness}
                    className="flex items-center gap-1.5 rounded bg-accent px-4 py-2 font-mono text-xs font-medium text-white hover:bg-ink transition-colors"
                  >
                    <Play size={14} weight="fill" />
                    <span>Run Research Harness</span>
                  </button>
                )}
              </div>
            </div>

            <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
              <div>
                <label className="block font-mono text-[11px] uppercase text-muted">Harness Mode</label>
                <select
                  value={mode}
                  onChange={(e) => onChangeMode(e.target.value as AgentMode)}
                  className="mt-1 w-full rounded border border-line bg-bg px-2.5 py-2 font-mono text-xs text-ink"
                >
                  <option value="tree-search">Tree-Search + Ablation + Falsifier (Recommended)</option>
                  <option value="chronos-lab">Chronos-Lab Single-Path Agent</option>
                  <option value="webgpu-local">WebGPU-Trained Local Checkpoint (Browser LM)</option>
                  <option value="live-llm">Live LLM (OpenAI / Anthropic / Gemini / Ollama)</option>
                </select>
              </div>
              {mode === 'live-llm' && (
                <div>
                  <label className="block font-mono text-[11px] uppercase text-muted">Provider & Turn Budget</label>
                  <div className="mt-1 flex gap-2">
                    <select
                      value={provider}
                      onChange={(e) => onChangeProvider(e.target.value as LlmProviderKind)}
                      className="flex-1 rounded border border-line bg-bg px-2 py-2 font-mono text-xs text-ink"
                    >
                      <option value="openai">OpenAI / DeepSeek</option>
                      <option value="anthropic">Anthropic</option>
                      <option value="gemini">Google Gemini</option>
                      <option value="ollama">Ollama (Local)</option>
                    </select>
                    <input
                      type="number"
                      min={2}
                      max={18}
                      value={maxTurns}
                      onChange={(e) => onChangeMaxTurns(Number(e.target.value))}
                      className="w-16 rounded border border-line bg-bg px-2 py-2 font-mono text-xs text-ink"
                      title="Max Turns"
                    />
                  </div>
                </div>
              )}
            </div>

            {mode === 'live-llm' && (
              <div className="grid grid-cols-1 gap-2.5 md:grid-cols-3">
                <input
                  type="text"
                  value={baseUrl}
                  onChange={(e) => onChangeBaseUrl(e.target.value)}
                  placeholder="Base URL (optional)"
                  className="rounded border border-line bg-bg px-2.5 py-1.5 font-mono text-xs text-ink"
                />
                <input
                  type="text"
                  value={model}
                  onChange={(e) => onChangeModel(e.target.value)}
                  placeholder="Model (e.g. gpt-4o-mini)"
                  className="rounded border border-line bg-bg px-2.5 py-1.5 font-mono text-xs text-ink"
                />
                <input
                  type="password"
                  value={apiKey}
                  onChange={(e) => onChangeApiKey(e.target.value)}
                  placeholder="API Key"
                  className="rounded border border-line bg-bg px-2.5 py-1.5 font-mono text-xs text-ink"
                />
              </div>
            )}

            {thinkingText && (
              <div className="rounded border border-line bg-bg p-3 font-mono text-[11px] text-ink-soft">
                <div className="font-semibold text-accent">REASONING TRACE</div>
                <p className="mt-1 whitespace-pre-wrap">{thinkingText}</p>
              </div>
            )}
          </section>

          {/* Parallel Hypothesis Tree-Search Board */}
          {branches.length > 0 && (
            <section className="rounded-md border border-line bg-surface p-5">
              <div className="flex items-center gap-2 border-b border-line pb-3">
                <TreeStructure size={16} className="text-accent" />
                <h3 className="font-mono text-xs font-semibold uppercase tracking-[0.14em] text-ink">
                  Parallel Hypothesis Tree-Search & On-Policy DPO Harvesting
                </h3>
              </div>
              <div className="mt-3.5 grid grid-cols-1 gap-3 md:grid-cols-3">
                {branches.map((b) => (
                  <div
                    key={b.id}
                    className={`rounded border p-3 text-xs ${
                      b.status === 'winning'
                        ? 'border-verified/50 bg-verified-soft'
                        : b.status === 'pruned'
                          ? 'border-danger/30 bg-danger-soft/70'
                          : 'border-line bg-bg'
                    }`}
                  >
                    <div className="flex items-center justify-between font-mono text-[10px] font-semibold uppercase">
                      <span
                        className={
                          b.status === 'winning'
                            ? 'text-verified'
                            : b.status === 'pruned'
                              ? 'text-danger'
                              : 'text-accent'
                        }
                      >
                        {b.status} · PRM {b.prmScore}/100
                      </span>
                      {b.harvestedForDpo && (
                        <span className="rounded bg-danger/10 px-1.5 py-0.5 text-[9px] text-danger">
                          DPO NEGATIVE
                        </span>
                      )}
                    </div>
                    <div className="mt-1.5 font-semibold text-ink">{b.label}</div>
                    <p className="mt-1 text-[11px] leading-relaxed text-ink-soft">{b.summary}</p>
                    {b.falsificationWitness && (
                      <div className="mt-2 rounded border border-danger/20 bg-surface px-2 py-1 font-mono text-[10px] text-danger">
                        Witness: {b.falsificationWitness}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </section>
          )}

          {/* Tool Execution Trace with Fork@k */}
          <section className="rounded-md border border-line bg-surface p-5">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line pb-3">
              <h3 className="font-mono text-xs font-semibold uppercase tracking-[0.14em] text-ink">
                Tool Execution Trace ({session.traces.length} calls)
              </h3>
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  if (searchQuery.trim()) {
                    void onQuickSearch(searchQuery.trim());
                    setSearchQuery('');
                  }
                }}
                className="flex items-center gap-1.5"
              >
                <input
                  type="text"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="Quick search pre-cutoff arXiv..."
                  className="rounded border border-line bg-bg px-2.5 py-1 font-mono text-[11px] text-ink"
                />
                <button
                  type="submit"
                  className="rounded border border-line bg-bg px-2 py-1 font-mono text-[11px] text-ink hover:border-accent"
                >
                  Search
                </button>
              </form>
            </div>

            {session.traces.length === 0 ? (
              <p className="mt-4 text-xs text-muted">
                No tool calls yet. Click <span className="font-mono text-ink">Run Research Harness</span> or test tools manually.
              </p>
            ) : (
              <div className="mt-3 space-y-2.5 max-h-[540px] overflow-y-auto pr-1">
                {session.traces.map((tr) => (
                  <div key={tr.id} className="rounded border border-line bg-bg p-3 text-xs">
                    <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px]">
                      <div className="flex items-center gap-2">
                        <span className="font-semibold text-accent">#{tr.step}</span>
                        <span className="rounded bg-surface px-1.5 py-0.5 font-semibold text-ink border border-line">
                          {tr.tool}
                        </span>
                        {tr.branchId && <span className="text-muted">[{tr.branchId}]</span>}
                        <span className={tr.ok ? 'text-verified' : 'text-danger'}>{tr.ok ? 'OK' : 'FLAGGED'}</span>
                      </div>
                      <div className="flex items-center gap-2">
                        <span className="text-muted tabular-nums">{tr.durationMs}ms</span>
                        <button
                          type="button"
                          onClick={() => onForkAtStep(tr.step)}
                          className="flex items-center gap-1 rounded border border-line bg-surface px-1.5 py-0.5 text-[10px] text-ink-soft hover:border-accent hover:text-accent"
                          title={`Fork a new session starting from step ${tr.step}`}
                        >
                          <GitFork size={11} />
                          <span>Fork@{tr.step}</span>
                        </button>
                      </div>
                    </div>
                    {tr.reasoning && <p className="mt-1.5 text-[11px] italic text-ink-soft">{tr.reasoning}</p>}
                    <pre className="mt-2 max-h-36 overflow-auto rounded border border-line bg-surface p-2 font-mono text-[10px] text-ink-soft">
                      {JSON.stringify(tr.result, null, 2)}
                    </pre>
                  </div>
                ))}
              </div>
            )}
          </section>
        </div>

        {/* Right Column (5 cols): Lab Notebook, Manual Submit, & Sealed Reverse-Engineering Vault */}
        <div className="space-y-5 lg:col-span-5">
          {/* Stateful Lab Notebook */}
          <section className="rounded-md border border-line bg-surface p-4">
            <div className="flex items-center gap-2 font-mono text-xs font-semibold uppercase tracking-[0.14em] text-ink">
              <Flask size={15} className="text-accent" />
              <span>Session Lab Notebook ({labEntries.length})</span>
            </div>
            {labEntries.length === 0 ? (
              <p className="mt-2 text-xs text-muted">
                Experimental constants and validated scaling metrics stored via <span className="font-mono">lab_notebook</span> appear here.
              </p>
            ) : (
              <div className="mt-2.5 space-y-1.5">
                {labEntries.map(([k, v]) => (
                  <div key={k} className="flex items-center justify-between rounded border border-line bg-bg px-3 py-1.5 font-mono text-xs">
                    <span className="font-semibold text-accent">{k}</span>
                    <span className="text-ink tabular-nums">{String(v.value)}</span>
                  </div>
                ))}
              </div>
            )}
          </section>

          {/* Sealed / Unlocked Reverse-Engineering Vault */}
          <section
            className={`rounded-md border p-5 ${
              dossier ? 'border-verified/40 bg-surface' : 'border-amber/50 bg-amber-soft/50'
            }`}
          >
            <div className="flex items-center justify-between border-b border-line pb-3">
              <div className="flex items-center gap-2">
                {dossier ? (
                  <LockKeyOpen size={17} className="text-verified" />
                ) : (
                  <LockKey size={17} className="text-amber" />
                )}
                <h2 className="font-mono text-xs font-semibold uppercase tracking-[0.14em] text-ink">
                  Reverse-Engineering Vault
                </h2>
              </div>
              <span className="font-mono text-[11px] font-semibold text-muted">
                {dossier ? 'DECRYPTED' : 'HTTP 423 LOCKED'}
              </span>
            </div>

            {!dossier ? (
              <div className="mt-4 space-y-3">
                <p className="text-xs leading-relaxed text-ink-soft">
                  {lockedInfo?.message ??
                    'The full reverse-engineered arXiv paper derivation, failed contemporary baselines, causal lineage DAG, and training corpus are AES-256-GCM encrypted server-side until verified.'}
                </p>
                <div className="rounded border border-amber/30 bg-surface p-3 font-mono text-[10px] text-ink-soft break-all">
                  <div className="font-semibold text-amber">SHA-256 VAULT COMMITMENT</div>
                  <div className="mt-1">{lockedInfo?.commitmentHash || mission.vaultCommitmentHash}</div>
                </div>

                {/* Manual Submission Form */}
                <form onSubmit={handleManualSubmit} className="mt-4 space-y-2.5 border-t border-line pt-4">
                  <div className="font-mono text-[11px] font-semibold uppercase text-ink">
                    Or Submit Your Own Breakthrough Formula
                  </div>
                  <input
                    type="text"
                    value={manualExpr}
                    onChange={(e) => setManualExpr(e.target.value)}
                    placeholder="Formula (e.g. (q * k) / sqrt(d))"
                    className="w-full rounded border border-line bg-surface px-3 py-2 font-mono text-xs text-ink"
                  />
                  <textarea
                    rows={3}
                    value={manualProof}
                    onChange={(e) => setManualProof(e.target.value)}
                    placeholder="Pre-cutoff scientific derivation (min 80 chars, zero post-cutoff citations)..."
                    className="w-full rounded border border-line bg-surface px-3 py-2 text-xs text-ink"
                  />
                  <button
                    type="submit"
                    disabled={submitting}
                    className="flex w-full items-center justify-center gap-1.5 rounded bg-ink px-3 py-2 font-mono text-xs font-medium text-white hover:bg-accent"
                  >
                    <PaperPlaneTilt size={14} />
                    <span>{submitting ? 'Verifying...' : 'Verify & Unlock Vault'}</span>
                  </button>
                </form>
              </div>
            ) : (
              <div className="mt-4 space-y-4">
                <div className="rounded border border-verified/30 bg-verified-soft p-3 text-xs">
                  <div className="font-mono text-[11px] font-semibold text-verified">
                    arXiv:{dossier.arxivId} · {dossier.submittedDate}
                  </div>
                  <div className="mt-1 font-semibold text-ink">{dossier.paperTitle}</div>
                  <div className="mt-0.5 text-[11px] text-ink-soft">{dossier.authors}</div>
                </div>

                <div>
                  <div className="font-mono text-[11px] font-semibold uppercase text-accent">The Cognitive Leap</div>
                  <p className="mt-1 text-xs leading-relaxed text-ink">{dossier.cognitiveLeapSummary}</p>
                </div>

                <div className="rounded border border-line bg-bg px-3 py-2.5">
                  <MathFormula latex={dossier.canonicalEquationLatex} block />
                </div>

                <div className="space-y-2.5">
                  <div className="font-mono text-[11px] font-semibold uppercase text-muted">
                    Step-by-Step Reverse-Engineered Derivation
                  </div>
                  {dossier.derivationSteps.map((s) => (
                    <div key={s.step} className="rounded border border-line bg-bg p-3 text-xs">
                      <div className="font-semibold text-ink">
                        {s.step}. {s.title}
                      </div>
                      <div className="my-1.5 overflow-x-auto rounded bg-surface px-2.5 py-1.5 border border-line">
                        <MathFormula latex={s.latex} block />
                      </div>
                      <p className="text-ink-soft">{s.intuition}</p>
                    </div>
                  ))}
                </div>

                <div className="space-y-2">
                  <div className="font-mono text-[11px] font-semibold uppercase text-danger">
                    Why Contemporary Baselines Failed (DPO Negatives)
                  </div>
                  {dossier.failedContemporaryBaselines.map((b) => (
                    <div key={b.name} className="rounded border border-danger/20 bg-danger-soft/60 p-2.5 text-xs">
                      <div className="font-semibold text-ink">
                        {b.name} ({b.year})
                      </div>
                      <p className="mt-0.5 text-[11px] text-ink-soft">{b.failureMode}</p>
                      <div className="mt-1 font-mono text-[10px] text-danger">{b.quantitativeWall}</div>
                    </div>
                  ))}
                </div>

                <div className="rounded border border-line bg-bg p-3 font-mono text-[11px] text-ink-soft space-y-2">
                  <div>
                    <span className="font-semibold text-ink">Simulation-to-Dataset Synthesizer Ready:</span>{' '}
                    {dossier.trainingCorpus.sequences.length} SFT · {dossier.trainingCorpus.preferencePairs.length} DPO pairs ·{' '}
                    {dossier.trainingCorpus.prmSteps.length} PRM steps
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {(
                      [
                        ['agentic-sft', 'Agentic SFT .jsonl'],
                        ['dpo', 'Sim DPO .jsonl'],
                        ['prm', 'Step PRM .jsonl'],
                        ['grpo', 'GRPO Tasks .jsonl'],
                      ] as const
                    ).map(([fmt, label]) => (
                      <a
                        key={fmt}
                        href={`/api/sessions/${encodeURIComponent(session.id)}/dataset-export?format=${fmt}`}
                        download={`arxiv-${mission.arxivId.replace(/[^a-z0-9.-]/gi, '_')}-${fmt}.jsonl`}
                        className="rounded border border-line bg-surface px-2 py-1 text-[10px] font-medium text-ink hover:border-accent hover:text-accent"
                      >
                        ↓ {label}
                      </a>
                    ))}
                  </div>
                </div>
              </div>
            )}
          </section>
        </div>
      </div>

      {/* Unlocked Deep Dive Row: Interactive Paper Simulator + Causal Lineage DAG */}
      {dossier && (
        <div className="space-y-6 pt-2">
          <PaperBreakthroughSimulator missionId={mission.id} />
          <LineageDAG
            nodes={dossier.lineageGraph}
            traces={session.traces}
            finalProof={session.finalProof ?? ''}
            alignmentScore={session.alignmentScore}
          />
        </div>
      )}
    </main>
  );
}
