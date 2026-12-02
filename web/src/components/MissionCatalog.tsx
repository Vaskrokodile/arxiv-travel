import { ArrowRight, BookOpenText, CloudArrowDown, LockKey, LockKeyOpen, Shuffle } from '@phosphor-icons/react';
import { motion } from 'motion/react';
import type { MissionPublic, SessionRecord } from '@shared/types';
import { MathFormula } from '../lib/katex';

interface MissionCatalogProps {
  missions: MissionPublic[];
  sessions: SessionRecord[];
  loading: boolean;
  isomorphMode: boolean;
  onToggleIsomorphMode: (v: boolean) => void;
  onEnterMission: (mission: MissionPublic) => void;
  onResumeSession: (session: SessionRecord) => void;
  onOpenImportModal: () => void;
}

export function MissionCatalog({
  missions,
  sessions,
  loading,
  isomorphMode,
  onToggleIsomorphMode,
  onEnterMission,
  onResumeSession,
  onOpenImportModal,
}: MissionCatalogProps) {
  const sorted = [...missions].sort((a, b) => a.cutoffDate.localeCompare(b.cutoffDate));
  const unlockedIds = new Set(sessions.filter((s) => s.unlocked).map((s) => s.missionId));

  return (
    <main className="mx-auto max-w-[1440px] px-6 py-10">
      <section className="grid grid-cols-1 gap-8 border-b border-line pb-8 lg:grid-cols-12 lg:items-end">
        <div className="lg:col-span-7">
          <p className="font-mono text-xs uppercase tracking-[0.18em] text-accent">
            Temporal arXiv Preprint Sandbox · v1.0
          </p>
          <h1 className="mt-3 text-4xl font-medium tracking-tight text-ink md:text-5xl">
            Send AI agents to the day before the paper dropped.
          </h1>
          <p className="mt-3 max-w-[64ch] text-base leading-relaxed text-ink-soft">
            Freeze the arXiv literature strictly to <span className="font-mono text-sm text-ink">submittedDate - 1 day</span>.
            Run parallel Tree-Search + empirical ablations, decrypt sealed reverse-engineered derivations only after verification, and train on Browser WebGPU or Local CUDA PyTorch.
          </p>
        </div>

        <div className="space-y-3 lg:col-span-5">
          <div className="grid grid-cols-3 gap-3">
            <div className="rounded-md border border-line bg-surface p-3.5">
              <div className="font-mono text-xs text-muted">ARXIV MISSIONS</div>
              <div className="mt-1 font-mono text-2xl font-medium text-ink tabular-nums">{missions.length}</div>
            </div>
            <div className="rounded-md border border-line bg-surface p-3.5">
              <div className="font-mono text-xs text-muted">VAULTS UNLOCKED</div>
              <div className="mt-1 font-mono text-2xl font-medium text-verified tabular-nums">{unlockedIds.size}</div>
            </div>
            <div className="rounded-md border border-line bg-surface p-3.5">
              <div className="font-mono text-xs text-muted">ERA SPAN</div>
              <div className="mt-1 font-mono text-2xl font-medium text-ink tabular-nums">1995–24</div>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-line bg-surface px-3.5 py-2.5">
            <label className="flex cursor-pointer items-center gap-2 text-xs text-ink">
              <input
                type="checkbox"
                checked={isomorphMode}
                onChange={(e) => onToggleIsomorphMode(e.target.checked)}
                className="accent-accent"
              />
              <Shuffle size={14} className="text-accent" />
              <span className="font-medium">Anti-Memorization Iso-Morph Mode</span>
            </label>
            <button
              type="button"
              onClick={onOpenImportModal}
              className="flex h-8 items-center gap-1.5 rounded border border-accent bg-accent-soft px-2.5 font-mono text-xs font-medium text-accent hover:bg-accent hover:text-white transition-colors"
            >
              <CloudArrowDown size={14} />
              <span>Import Any arXiv ID</span>
            </button>
          </div>
        </div>
      </section>

      <section className="mt-6 flex flex-wrap items-center gap-2 border-b border-line pb-6">
        <span className="mr-2 font-mono text-xs uppercase tracking-[0.14em] text-muted">Preprint Timeline</span>
        {sorted.map((m) => {
          const isUnlocked = unlockedIds.has(m.id);
          return (
            <button
              key={m.id}
              type="button"
              onClick={() => onEnterMission(m)}
              className="flex items-center gap-2 rounded-md border border-line bg-surface px-2.5 py-1.5 font-mono text-xs text-ink-soft transition-colors hover:border-accent hover:text-ink tabular-nums"
            >
              <span className={`h-1.5 w-1.5 rounded-full ${isUnlocked ? 'bg-verified' : 'bg-accent'}`} />
              <span className="font-medium text-ink">{m.cutoffDate}</span>
              <span className="text-muted">arXiv:{m.arxivId}</span>
            </button>
          );
        })}
      </section>

      {loading ? (
        <div className="mt-8 grid grid-cols-1 gap-6 md:grid-cols-2 lg:grid-cols-3">
          {[0, 1, 2, 3, 4, 5].map((i) => (
            <div key={i} className="h-72 animate-pulse rounded-md border border-line bg-surface p-6" />
          ))}
        </div>
      ) : (
        <section className="mt-8 grid grid-cols-1 gap-6 md:grid-cols-2 lg:grid-cols-3">
          {sorted.map((m, idx) => {
            const isUnlocked = unlockedIds.has(m.id);
            const latestSession = sessions.find((s) => s.missionId === m.id);
            return (
              <motion.article
                key={m.id}
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.2, delay: idx * 0.03 }}
                className="flex flex-col justify-between rounded-md border border-line bg-surface p-5 transition-colors hover:border-accent/60"
              >
                <div>
                  <div className="flex items-center justify-between gap-2 font-mono text-xs">
                    <span className="rounded bg-accent-soft px-2 py-0.5 font-medium text-accent tabular-nums">
                      arXiv:{m.arxivId} · {m.category}
                    </span>
                    <span
                      className={`flex items-center gap-1 rounded border px-2 py-0.5 text-[11px] font-medium ${
                        isUnlocked
                          ? 'border-verified/40 bg-verified-soft text-verified'
                          : 'border-amber/40 bg-amber-soft text-amber'
                      }`}
                    >
                      {isUnlocked ? <LockKeyOpen size={12} /> : <LockKey size={12} />}
                      {isUnlocked ? 'UNLOCKED' : 'SEALED'}
                    </span>
                  </div>

                  <div className="mt-3 flex items-center justify-between font-mono text-[11px] text-muted">
                    <span>CUTOFF: {m.cutoffDate}</span>
                    <span>{m.difficulty.toUpperCase()}</span>
                  </div>

                  <h2 className="mt-1.5 text-lg font-semibold leading-snug text-ink">
                    {isomorphMode && m.isomorphCodename ? m.isomorphCodename : m.title}
                  </h2>
                  <p className="mt-0.5 font-mono text-[11px] text-muted">
                    Agent view: &ldquo;{m.codename}&rdquo;
                  </p>

                  <div className="mt-3 rounded border border-line bg-bg px-3 py-2 text-xs">
                    <MathFormula
                      latex={isomorphMode && m.isomorphPromptLatex ? m.isomorphPromptLatex : m.canonicalPromptLatex}
                      block
                    />
                  </div>

                  <p className="mt-3 line-clamp-3 text-xs leading-relaxed text-ink-soft">
                    {isomorphMode && m.isomorphBottleneck ? m.isomorphBottleneck : m.bottleneckStatement}
                  </p>
                </div>

                <div className="mt-5 flex items-center justify-between border-t border-line pt-3.5">
                  <div className="flex items-center gap-1.5 font-mono text-[11px] text-muted">
                    <BookOpenText size={13} />
                    <span>{m.preprintCount} pre-cutoff papers</span>
                  </div>
                  <div className="flex items-center gap-2">
                    {latestSession && (
                      <button
                        type="button"
                        onClick={() => onResumeSession(latestSession)}
                        className="rounded border border-line bg-bg px-2.5 py-1.5 font-mono text-xs text-ink-soft hover:border-ink hover:text-ink"
                      >
                        Resume
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => onEnterMission(m)}
                      className="flex items-center gap-1.5 rounded bg-ink px-3 py-1.5 font-mono text-xs font-medium text-white hover:bg-accent transition-colors"
                    >
                      <span>Travel</span>
                      <ArrowRight size={13} />
                    </button>
                  </div>
                </div>
              </motion.article>
            );
          })}
        </section>
      )}
    </main>
  );
}
