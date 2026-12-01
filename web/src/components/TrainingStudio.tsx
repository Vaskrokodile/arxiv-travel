import { useEffect, useRef, useState } from 'react';
import { Cpu, DownloadSimple, Eye, Lightning, Play, Stop } from '@phosphor-icons/react';
import type { CudaEnvironmentStatus, CudaInferResult, CudaJobStatus, ReverseEngineeredPaper, SessionRecord } from '@shared/types';
import {
  fetchCudaJob,
  fetchCudaJobs,
  fetchCudaStatus,
  fetchReverseEngineeredPaper,
  inferCudaJob,
  startCudaJob,
} from '../lib/api';
import { probeWebGpuHardware, runWebGpuGemmBenchmark, type WebGpuHardwareInfo } from '../webgpu/gpu';
import {
  listCheckpointsFromIndexedDb,
  runBrowserTrainingSession,
  saveCheckpointToIndexedDb,
  type ScientificBrowserLM,
  type SerializedCheckpoint,
  type TokenInspection,
  type TrainingStepMetric,
  type TransferEvalReport,
} from '../webgpu/trainer';

interface TrainingStudioProps {
  sessions: SessionRecord[];
}

export function TrainingStudio({ sessions }: TrainingStudioProps) {
  // Deduplicate solved sessions by missionId so each unlocked paper appears cleanly once
  const unlockedByMission = new Map<string, SessionRecord>();
  for (const s of sessions) {
    if (s.unlocked && !unlockedByMission.has(s.missionId)) {
      unlockedByMission.set(s.missionId, s);
    }
  }
  const unlockedSessions = [...unlockedByMission.values()];

  const [computeEngine, setComputeEngine] = useState<'webgpu' | 'cuda'>('webgpu');
  const [selectedSessionIds, setSelectedSessionIds] = useState<string[]>(() =>
    unlockedSessions.map((s) => s.id),
  );
  const [dossiers, setDossiers] = useState<Record<string, ReverseEngineeredPaper>>({});

  // WebGPU state
  const [gpuInfo, setGpuInfo] = useState<WebGpuHardwareInfo | null>(null);
  const [benchRes, setBenchRes] = useState<{ gflops: number; elapsedMs: number; backend: string } | null>(null);
  const [steps, setSteps] = useState(25);
  const [lr, setLr] = useState(0.035);
  const [loraRank, setLoraRank] = useState(8);
  const [useDpo, setUseDpo] = useState(true);
  const [training, setTraining] = useState(false);
  const [metrics, setMetrics] = useState<TrainingStepMetric[]>([]);
  const [transferEval, setTransferEval] = useState<TransferEvalReport | null>(null);
  const [trainedModel, setTrainedModel] = useState<ScientificBrowserLM | null>(null);
  const [checkpoints, setCheckpoints] = useState<SerializedCheckpoint[]>([]);
  const [probePrompt, setProbePrompt] = useState('[ARXIV CUTOFF] Derive the core breakthrough formula:');
  const [inspections, setInspections] = useState<TokenInspection[]>([]);
  const [selectedTokIdx, setSelectedTokIdx] = useState(0);
  const abortRef = useRef<AbortController | null>(null);

  // Local CUDA PyTorch state
  const [cudaStatus, setCudaStatus] = useState<CudaEnvironmentStatus | null>(null);
  const [cudaMethod, setCudaMethod] = useState<'sft' | 'dpo' | 'grpo'>('dpo');
  const [cudaModel, setCudaModel] = useState('arxiv-local-cuda');
  const [cudaSteps, setCudaSteps] = useState(20);
  const [cudaRank, setCudaRank] = useState(8);
  const [activeCudaJob, setActiveCudaJob] = useState<CudaJobStatus | null>(null);
  const [cudaJobs, setCudaJobs] = useState<CudaJobStatus[]>([]);
  const [cudaError, setCudaError] = useState<string | null>(null);
  const [cudaInferPrompt, setCudaInferPrompt] = useState('[ARXIV CUTOFF] Derive the core breakthrough formula:');
  const [cudaInferring, setCudaInferring] = useState(false);
  const [cudaInferResult, setCudaInferResult] = useState<CudaInferResult | null>(null);
  const [cudaInferError, setCudaInferError] = useState<string | null>(null);

  useEffect(() => {
    void probeWebGpuHardware().then(setGpuInfo);
    void listCheckpointsFromIndexedDb().then(setCheckpoints);
    void fetchCudaStatus().then(setCudaStatus).catch(() => {});
    void fetchCudaJobs().then(setCudaJobs).catch(() => {});
  }, []);

  useEffect(() => {
    const ids = unlockedSessions.map((s) => s.id);
    setSelectedSessionIds((prev) => (prev.length === 0 ? ids : prev.filter((id) => ids.includes(id))));
    for (const s of unlockedSessions) {
      if (!dossiers[s.id]) {
        void fetchReverseEngineeredPaper(s.id).then((res) => {
          if (!res.locked) {
            setDossiers((prev) => ({ ...prev, [s.id]: res.dossier }));
          }
        });
      }
    }
  }, [sessions]);

  // Poll active CUDA job while running
  useEffect(() => {
    if (!activeCudaJob || activeCudaJob.status !== 'running') return;
    const timer = setInterval(() => {
      void fetchCudaJob(activeCudaJob.id).then((job) => {
        setActiveCudaJob(job);
        if (job.status !== 'running') {
          void fetchCudaJobs().then(setCudaJobs);
        }
      });
    }, 900);
    return () => clearInterval(timer);
  }, [activeCudaJob]);

  const activeCorpora = selectedSessionIds
    .map((id) => dossiers[id]?.trainingCorpus)
    .filter((c): c is NonNullable<typeof c> => Boolean(c));

  const totalSft = activeCorpora.reduce((a, c) => a + c.sequences.length, 0);
  const totalDpo = activeCorpora.reduce((a, c) => a + c.preferencePairs.length, 0);

  const toggleSession = (id: string) => {
    setSelectedSessionIds((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  };

  const handleWebGpuTrain = async () => {
    if (activeCorpora.length === 0) return;
    setTraining(true);
    setMetrics([]);
    setTransferEval(null);
    const ac = new AbortController();
    abortRef.current = ac;
    try {
      const { model, metrics: runMetrics, transferEval: te } = await runBrowserTrainingSession({
        corpora: activeCorpora,
        config: { steps, learningRate: lr, dModel: 48, loraRank, useDpo, dpoBeta: 0.3 },
        onStep: (m) => setMetrics((prev) => [...prev, m]),
        signal: ac.signal,
      });
      setTrainedModel(model);
      setTransferEval(te);
      const gen = model.generateWithInspection(probePrompt, 24);
      setInspections(gen.inspections);
      setSelectedTokIdx(0);
      const lastLoss = runMetrics[runMetrics.length - 1]?.trainLoss ?? 0;
      const ckpt = model.serialize(
        `arXiv ${activeCorpora.map((c) => c.arxivId).join('+')} (${useDpo ? 'LoRA+DPO' : 'LoRA SFT'})`,
        activeCorpora.map((c) => c.missionId),
        lastLoss,
      );
      await saveCheckpointToIndexedDb(ckpt);
      setCheckpoints(await listCheckpointsFromIndexedDb());
    } finally {
      setTraining(false);
    }
  };

  const handleLaunchCuda = async () => {
    if (selectedSessionIds.length === 0) return;
    setCudaError(null);
    try {
      const job = await startCudaJob({
        sessionIds: selectedSessionIds,
        method: cudaMethod,
        baseModel: cudaModel,
        steps: cudaSteps,
        loraRank: cudaRank,
        lr: 0.003,
      });
      setActiveCudaJob(job);
      setCudaJobs(await fetchCudaJobs());
    } catch (err) {
      setCudaError(err instanceof Error ? err.message : 'Failed to start CUDA job');
    }
  };

  const exportJsonl = (kind: 'sft' | 'dpo') => {
    const lines =
      kind === 'sft'
        ? activeCorpora.flatMap((c) =>
            c.sequences.map((s) => JSON.stringify({ prompt: s.prompt, completion: s.completion, arxivId: c.arxivId })),
          )
        : activeCorpora.flatMap((c) =>
            c.preferencePairs.map((p) =>
              JSON.stringify({ prompt: p.prompt, chosen: p.chosen, rejected: p.rejected, source: p.source }),
            ),
          );
    const blob = new Blob([lines.join('\n')], { type: 'application/jsonl' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `arxiv-travel-${kind}-corpus.jsonl`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const lastMetric = metrics[metrics.length - 1];

  return (
    <main className="mx-auto max-w-[1440px] px-6 py-8 space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-line pb-5">
        <div>
          <p className="font-mono text-xs uppercase tracking-[0.16em] text-accent">
            Dual-Compute Post-Discovery Training Studio
          </p>
          <h1 className="mt-1 text-2xl font-semibold tracking-tight text-ink">
            Train on Unlocked arXiv Reverse-Engineered Derivations
          </h1>
          <p className="mt-1 text-xs text-ink-soft">
            Prompt-Masked SFT + Exact Bradley-Terry DPO (frozen π_ref) + GRPO over historical failed baselines &amp; harvested on-policy negatives.
          </p>
        </div>

        {/* Compute Engine Switcher */}
        <div className="flex rounded-md border border-line bg-surface p-1 font-mono text-xs">
          <button
            type="button"
            onClick={() => setComputeEngine('webgpu')}
            className={`rounded px-3.5 py-1.5 font-medium transition-colors ${
              computeEngine === 'webgpu' ? 'bg-ink text-white' : 'text-ink-soft hover:text-ink'
            }`}
          >
            Browser WebGPU
          </button>
          <button
            type="button"
            onClick={() => setComputeEngine('cuda')}
            className={`rounded px-3.5 py-1.5 font-medium transition-colors ${
              computeEngine === 'cuda' ? 'bg-accent text-white' : 'text-ink-soft hover:text-ink'
            }`}
          >
            Local CUDA PyTorch
          </button>
        </div>
      </div>

      {/* Curriculum Selector */}
      <section className="rounded-md border border-line bg-surface p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="font-mono text-xs font-semibold uppercase tracking-[0.14em] text-ink">
            Unlocked arXiv Training Curriculum ({activeCorpora.length} papers · {totalSft} SFT · {totalDpo} DPO pairs)
          </div>
          <div className="flex gap-2">
            <button
              type="button"
              disabled={totalSft === 0}
              onClick={() => exportJsonl('sft')}
              className="flex items-center gap-1 rounded border border-line bg-bg px-2.5 py-1 font-mono text-[11px] text-ink hover:border-accent disabled:opacity-40"
            >
              <DownloadSimple size={13} /> SFT .jsonl
            </button>
            <button
              type="button"
              disabled={totalDpo === 0}
              onClick={() => exportJsonl('dpo')}
              className="flex items-center gap-1 rounded border border-line bg-bg px-2.5 py-1 font-mono text-[11px] text-ink hover:border-accent disabled:opacity-40"
            >
              <DownloadSimple size={13} /> DPO .jsonl
            </button>
          </div>
        </div>

        {unlockedSessions.length === 0 ? (
          <p className="mt-3 text-xs text-amber">
            No unlocked arXiv vaults yet. Solve at least one arXiv mission in the Time Portal to decrypt its reverse-engineered training corpus.
          </p>
        ) : (
          <div className="mt-3 flex flex-wrap gap-2">
            {unlockedSessions.map((s) => {
              const checked = selectedSessionIds.includes(s.id);
              const d = dossiers[s.id];
              return (
                <button
                  key={s.id}
                  type="button"
                  onClick={() => toggleSession(s.id)}
                  className={`rounded border px-3 py-1.5 font-mono text-xs transition-colors ${
                    checked
                      ? 'border-accent bg-accent-soft text-accent font-medium'
                      : 'border-line bg-bg text-ink-soft hover:border-ink'
                  }`}
                >
                  {checked ? '✓ ' : ''}arXiv:{s.arxivId}
                  {d ? ` (${d.trainingCorpus.sequences.length} SFT / ${d.trainingCorpus.preferencePairs.length} DPO)` : ''}
                </button>
              );
            })}
          </div>
        )}
      </section>

      {computeEngine === 'webgpu' ? (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* WebGPU Left Config & Hardware */}
          <div className="space-y-5 lg:col-span-5">
            <section className="rounded-md border border-line bg-surface p-5 space-y-4">
              <div className="flex items-center justify-between border-b border-line pb-3">
                <div className="flex items-center gap-2 font-mono text-xs font-semibold uppercase text-ink">
                  <Lightning size={15} className="text-accent" />
                  <span>WebGPU WGSL Hardware</span>
                </div>
                <span className="rounded bg-verified-soft px-2 py-0.5 font-mono text-[11px] text-verified">
                  {gpuInfo?.backendLabel ?? 'Probing...'}
                </span>
              </div>
              <div className="flex items-center justify-between text-xs text-ink-soft">
                <span>Adapter: {gpuInfo?.adapterName ?? '...'}</span>
                <button
                  type="button"
                  onClick={() => void runWebGpuGemmBenchmark(512).then(setBenchRes)}
                  className="rounded border border-line bg-bg px-2.5 py-1 font-mono text-[11px] text-ink hover:border-accent"
                >
                  Run 512³ GEMM Bench
                </button>
              </div>
              {benchRes && (
                <div className="rounded border border-line bg-bg px-3 py-2 font-mono text-xs text-ink">
                  {benchRes.backend}: <span className="font-semibold text-accent">{benchRes.gflops} GFLOP/s</span> ({benchRes.elapsedMs} ms)
                </div>
              )}

              <div className="grid grid-cols-3 gap-3 pt-1">
                <label className="font-mono text-[11px] text-muted">
                  STEPS
                  <input
                    type="number"
                    min={5}
                    max={120}
                    value={steps}
                    onChange={(e) => setSteps(Number(e.target.value))}
                    className="mt-1 w-full rounded border border-line bg-bg px-2 py-1.5 text-xs text-ink"
                  />
                </label>
                <label className="font-mono text-[11px] text-muted">
                  PEAK LR
                  <input
                    type="number"
                    step={0.005}
                    min={0.001}
                    max={0.2}
                    value={lr}
                    onChange={(e) => setLr(Number(e.target.value))}
                    className="mt-1 w-full rounded border border-line bg-bg px-2 py-1.5 text-xs text-ink"
                  />
                </label>
                <label className="font-mono text-[11px] text-muted">
                  LORA RANK r
                  <input
                    type="number"
                    min={0}
                    max={16}
                    value={loraRank}
                    onChange={(e) => setLoraRank(Number(e.target.value))}
                    className="mt-1 w-full rounded border border-line bg-bg px-2 py-1.5 text-xs text-ink"
                  />
                </label>
              </div>

              <label className="flex items-center gap-2 text-xs text-ink">
                <input
                  type="checkbox"
                  checked={useDpo}
                  onChange={(e) => setUseDpo(e.target.checked)}
                  className="accent-accent"
                />
                <span>Enable Exact Bradley-Terry DPO (frozen π_ref + on-policy negatives)</span>
              </label>

              <div className="flex gap-2">
                {training ? (
                  <button
                    type="button"
                    onClick={() => abortRef.current?.abort()}
                    className="flex flex-1 items-center justify-center gap-1.5 rounded bg-danger px-4 py-2 font-mono text-xs font-medium text-white"
                  >
                    <Stop size={14} weight="fill" /> Stop Training
                  </button>
                ) : (
                  <button
                    type="button"
                    disabled={activeCorpora.length === 0}
                    onClick={handleWebGpuTrain}
                    className="flex flex-1 items-center justify-center gap-1.5 rounded bg-accent px-4 py-2 font-mono text-xs font-medium text-white hover:bg-ink disabled:opacity-40"
                  >
                    <Play size={14} weight="fill" /> Train Browser Model
                  </button>
                )}
              </div>
            </section>

            {/* IndexedDB Checkpoints */}
            <section className="rounded-md border border-line bg-surface p-5">
              <div className="font-mono text-xs font-semibold uppercase text-ink">
                Saved IndexedDB Checkpoints ({checkpoints.length})
              </div>
              {checkpoints.length === 0 ? (
                <p className="mt-2 text-xs text-muted">Train a run to persist LoRA weights in browser IndexedDB.</p>
              ) : (
                <div className="mt-3 space-y-2">
                  {checkpoints.slice(0, 5).map((c) => (
                    <div key={c.id} className="flex items-center justify-between rounded border border-line bg-bg px-3 py-2 font-mono text-[11px]">
                      <span className="truncate font-medium text-ink">{c.name}</span>
                      <span className="text-verified tabular-nums">Loss {c.finalLoss.toFixed(3)} · PPL {c.finalPpl}</span>
                    </div>
                  ))}
                </div>
              )}
            </section>
          </div>

          {/* WebGPU Right Live Metrics + Attention Inspector */}
          <div className="space-y-5 lg:col-span-7">
            <section className="rounded-md border border-line bg-surface p-5 space-y-4">
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 font-mono text-xs">
                <div className="rounded border border-line bg-bg p-3">
                  <div className="text-muted">MASKED LOSS</div>
                  <div className="mt-1 text-lg font-semibold text-ink tabular-nums">
                    {lastMetric ? lastMetric.trainLoss.toFixed(4) : '—'}
                  </div>
                </div>
                <div className="rounded border border-line bg-bg p-3">
                  <div className="text-muted">VAL LOSS</div>
                  <div className="mt-1 text-lg font-semibold text-ink tabular-nums">
                    {lastMetric ? lastMetric.valLoss.toFixed(4) : '—'}
                  </div>
                </div>
                <div className="rounded border border-line bg-bg p-3">
                  <div className="text-muted">DPO WIN RATE</div>
                  <div className="mt-1 text-lg font-semibold text-verified tabular-nums">
                    {lastMetric ? `${lastMetric.dpoWinRate}%` : '—'}
                  </div>
                </div>
                <div className="rounded border border-line bg-bg p-3">
                  <div className="text-muted">DPO MARGIN</div>
                  <div className="mt-1 text-lg font-semibold text-accent tabular-nums">
                    {lastMetric ? `${lastMetric.dpoMargin >= 0 ? '+' : ''}${lastMetric.dpoMargin}` : '—'}
                  </div>
                </div>
              </div>

              {/* SVG Loss Curve */}
              {metrics.length > 1 && (() => {
                const maxL = Math.max(...metrics.map((m) => m.trainLoss), 1);
                const pts = metrics
                  .map((m, i) => {
                    const x = (i / Math.max(1, metrics.length - 1)) * 560;
                    const y = 120 - (m.trainLoss / maxL) * 105;
                    return `${x.toFixed(1)},${y.toFixed(1)}`;
                  })
                  .join(' ');
                return (
                  <div className="rounded border border-line bg-bg p-3">
                    <div className="flex justify-between font-mono text-[10px] text-muted">
                      <span>PROMPT-MASKED SFT + EXACT DPO CONVERGENCE</span>
                      <span>
                        Step {lastMetric?.step}/{lastMetric?.totalSteps} · {lastMetric?.tokensPerSec} tok/s
                      </span>
                    </div>
                    <svg viewBox="0 0 560 130" className="mt-2 h-32 w-full">
                      <polyline fill="none" stroke="#B31B1B" strokeWidth="2.2" points={pts} />
                    </svg>
                  </div>
                );
              })()}

              {transferEval && (
                <div className="rounded border border-line bg-bg p-3 font-mono text-xs">
                  <div className="font-semibold text-ink">CHRONOLOGICAL / HELD-OUT TRANSFER EVAL</div>
                  <div className="mt-1 text-ink-soft">
                    Train: {transferEval.trainLabel} → Eval: {transferEval.evalLabel}
                  </div>
                  <div className="mt-1 text-accent">
                    Val PPL: {transferEval.beforeValPpl} → {transferEval.afterValPpl} ({transferEval.pplDeltaPct >= 0 ? '+' : ''}
                    {transferEval.pplDeltaPct}%)
                  </div>
                </div>
              )}
            </section>

            {/* Token-Probability & Attention Inspector */}
            <section className="rounded-md border border-line bg-surface p-5 space-y-3">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2 font-mono text-xs font-semibold uppercase text-ink">
                  <Eye size={15} className="text-accent" />
                  <span>Token-Probability &amp; Attention Inspector</span>
                </div>
                {trainedModel && (
                  <button
                    type="button"
                    onClick={() => {
                      const gen = trainedModel.generateWithInspection(probePrompt, 24);
                      setInspections(gen.inspections);
                      setSelectedTokIdx(0);
                    }}
                    className="rounded border border-line bg-bg px-2.5 py-1 font-mono text-[11px] text-ink hover:border-accent"
                  >
                    Regenerate
                  </button>
                )}
              </div>
              <input
                type="text"
                value={probePrompt}
                onChange={(e) => setProbePrompt(e.target.value)}
                className="w-full rounded border border-line bg-bg px-3 py-1.5 font-mono text-xs text-ink"
              />
              {inspections.length > 0 && (
                <div className="space-y-3">
                  <div className="flex flex-wrap gap-1 rounded border border-line bg-bg p-2.5 font-mono text-xs">
                    {inspections.map((tok, i) => (
                      <button
                        key={i}
                        type="button"
                        onClick={() => setSelectedTokIdx(i)}
                        className={`rounded px-1.5 py-0.5 ${
                          selectedTokIdx === i
                            ? 'bg-accent text-white'
                            : 'bg-surface border border-line text-ink hover:border-accent'
                        }`}
                      >
                        {tok.token}
                      </button>
                    ))}
                  </div>
                  {inspections[selectedTokIdx] && (
                    <div className="grid grid-cols-1 gap-3 md:grid-cols-2 font-mono text-[11px]">
                      <div className="rounded border border-line bg-bg p-3">
                        <div className="font-semibold text-muted">TOP-5 NEXT-TOKEN PROBABILITIES</div>
                        <div className="mt-2 space-y-1">
                          {inspections[selectedTokIdx].topCandidates.map((c, idx) => (
                            <div key={idx} className="flex justify-between">
                              <span className="text-ink">{c.token}</span>
                              <span className="text-accent tabular-nums">{(c.prob * 100).toFixed(1)}%</span>
                            </div>
                          ))}
                        </div>
                      </div>
                      <div className="rounded border border-line bg-bg p-3">
                        <div className="font-semibold text-muted">CAUSAL ATTENTION WEIGHTS</div>
                        <div className="mt-2 space-y-1">
                          {inspections[selectedTokIdx].attentionWeights.slice(-5).map((a, idx) => (
                            <div key={idx} className="flex items-center gap-2">
                              <span className="w-20 truncate text-ink">{a.contextToken}</span>
                              <div className="h-1.5 flex-1 rounded bg-surface-alt overflow-hidden">
                                <div className="h-full bg-accent" style={{ width: `${Math.min(100, a.weight * 100)}%` }} />
                              </div>
                              <span className="w-10 text-right tabular-nums text-muted">{(a.weight * 100).toFixed(0)}%</span>
                            </div>
                          ))}
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </section>
          </div>
        </div>
      ) : (
        /* Local NVIDIA CUDA PyTorch Panel */
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="space-y-5 lg:col-span-5">
            <section className="rounded-md border border-line bg-surface p-5 space-y-4">
              <div className="flex items-center justify-between border-b border-line pb-3">
                <div className="flex items-center gap-2 font-mono text-xs font-semibold uppercase text-ink">
                  <Cpu size={16} className="text-accent" />
                  <span>Local NVIDIA CUDA Hardware</span>
                </div>
                <span
                  className={`rounded px-2 py-0.5 font-mono text-[11px] font-semibold ${
                    cudaStatus?.cudaAvailable
                      ? 'bg-verified-soft text-verified'
                      : 'bg-amber-soft text-amber'
                  }`}
                >
                  {cudaStatus?.cudaAvailable ? 'CUDA READY' : 'PROBING / CPU'}
                </span>
              </div>

              <div className="rounded border border-line bg-bg p-3 font-mono text-xs space-y-1">
                <div className="font-semibold text-ink">{cudaStatus?.gpuName ?? 'Detecting GPU...'}</div>
                <div className="text-[11px] text-ink-soft">
                  Python {cudaStatus?.pythonVersion ?? '...'} · PEFT {cudaStatus?.peftAvailable ? '✓' : '✗'} · TRL{' '}
                  {cudaStatus?.trlAvailable ? '✓' : '✗'} · SymPy {cudaStatus?.sympyAvailable ? '✓' : '✗'}
                </div>
              </div>

              <div className="space-y-3">
                <label className="block font-mono text-[11px] uppercase text-muted">
                  Base Model
                  <select
                    value={cudaModel}
                    onChange={(e) => setCudaModel(e.target.value)}
                    className="mt-1 w-full rounded border border-line bg-bg px-2.5 py-2 text-xs text-ink"
                  >
                    <option value="arxiv-local-cuda">arxiv-local-cuda (2M CUDA Transformer · Instant)</option>
                    <option value="HuggingFaceTB/SmolLM2-135M-Instruct">HuggingFaceTB/SmolLM2-135M-Instruct (PEFT LoRA)</option>
                    <option value="Qwen/Qwen2.5-0.5B-Instruct">Qwen/Qwen2.5-0.5B-Instruct (PEFT LoRA)</option>
                    <option value="Qwen/Qwen2.5-Math-1.5B-Instruct">Qwen/Qwen2.5-Math-1.5B-Instruct (PEFT LoRA)</option>
                    <option value="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B">DeepSeek-R1-Distill-Qwen-1.5B (PEFT LoRA)</option>
                  </select>
                </label>

                <div className="grid grid-cols-3 gap-2.5">
                  <label className="font-mono text-[11px] text-muted">
                    OBJECTIVE
                    <select
                      value={cudaMethod}
                      onChange={(e) => setCudaMethod(e.target.value as 'sft' | 'dpo' | 'grpo')}
                      className="mt-1 w-full rounded border border-line bg-bg px-2 py-1.5 text-xs text-ink"
                    >
                      <option value="dpo">Exact DPO</option>
                      <option value="sft">Masked SFT</option>
                      <option value="grpo">GRPO</option>
                    </select>
                  </label>
                  <label className="font-mono text-[11px] text-muted">
                    STEPS
                    <input
                      type="number"
                      min={5}
                      max={200}
                      value={cudaSteps}
                      onChange={(e) => setCudaSteps(Number(e.target.value))}
                      className="mt-1 w-full rounded border border-line bg-bg px-2 py-1.5 text-xs text-ink"
                    />
                  </label>
                  <label className="font-mono text-[11px] text-muted">
                    LORA r
                    <input
                      type="number"
                      min={0}
                      max={32}
                      value={cudaRank}
                      onChange={(e) => setCudaRank(Number(e.target.value))}
                      className="mt-1 w-full rounded border border-line bg-bg px-2 py-1.5 text-xs text-ink"
                    />
                  </label>
                </div>

                {cudaError && (
                  <div className="rounded border border-danger/30 bg-danger-soft px-3 py-2 font-mono text-xs text-danger">
                    {cudaError}
                  </div>
                )}

                <button
                  type="button"
                  disabled={selectedSessionIds.length === 0 || activeCudaJob?.status === 'running'}
                  onClick={handleLaunchCuda}
                  className="flex w-full items-center justify-center gap-2 rounded bg-accent px-4 py-2.5 font-mono text-xs font-medium text-white hover:bg-ink disabled:opacity-40"
                >
                  <Play size={14} weight="fill" />
                  <span>
                    {activeCudaJob?.status === 'running'
                      ? 'Training on CUDA...'
                      : `Launch ${cudaMethod.toUpperCase()} on ${cudaStatus?.gpuName ?? 'Local CUDA'}`}
                  </span>
                </button>
              </div>
            </section>
          </div>

          <div className="space-y-5 lg:col-span-7">
            <section className="rounded-md border border-line bg-surface p-5 space-y-4">
              <div className="flex items-center justify-between border-b border-line pb-3">
                <div className="font-mono text-xs font-semibold uppercase text-ink">
                  Live PyTorch CUDA Telemetry {activeCudaJob ? `· ${activeCudaJob.id}` : ''}
                </div>
                {activeCudaJob && (
                  <span
                    className={`rounded px-2 py-0.5 font-mono text-[11px] font-semibold uppercase ${
                      activeCudaJob.status === 'completed'
                        ? 'bg-verified-soft text-verified'
                        : activeCudaJob.status === 'running'
                          ? 'bg-accent-soft text-accent'
                          : 'bg-amber-soft text-amber'
                    }`}
                  >
                    {activeCudaJob.status}
                  </span>
                )}
              </div>

              {activeCudaJob ? (
                <>
                  <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 font-mono text-xs">
                    <div className="rounded border border-line bg-bg p-3">
                      <div className="text-muted">STEP</div>
                      <div className="mt-1 text-lg font-semibold text-ink tabular-nums">
                        {activeCudaJob.metrics.step ?? 0} / {activeCudaJob.metrics.totalSteps ?? cudaSteps}
                      </div>
                    </div>
                    <div className="rounded border border-line bg-bg p-3">
                      <div className="text-muted">CUDA LOSS</div>
                      <div className="mt-1 text-lg font-semibold text-accent tabular-nums">
                        {activeCudaJob.metrics.loss !== undefined ? activeCudaJob.metrics.loss.toFixed(4) : '—'}
                      </div>
                      {activeCudaJob.metrics.valLoss !== undefined && (
                        <div className="text-[10px] text-muted">Val: {activeCudaJob.metrics.valLoss.toFixed(3)}</div>
                      )}
                    </div>
                    <div className="rounded border border-line bg-bg p-3">
                      <div className="text-muted">WIN RATE</div>
                      <div className="mt-1 text-lg font-semibold text-verified tabular-nums">
                        {activeCudaJob.metrics.dpoWinRate !== undefined
                          ? `${activeCudaJob.metrics.dpoWinRate}%`
                          : activeCudaJob.metrics.rewardMean !== undefined
                            ? `${(activeCudaJob.metrics.rewardMean * 100).toFixed(1)}%`
                            : '—'}
                      </div>
                    </div>
                    <div className="rounded border border-line bg-bg p-3">
                      <div className="text-muted">MARGIN / REWARD</div>
                      <div className="mt-1 text-lg font-semibold text-ink tabular-nums">
                        {activeCudaJob.metrics.dpoMargin !== undefined
                          ? `${activeCudaJob.metrics.dpoMargin >= 0 ? '+' : ''}${activeCudaJob.metrics.dpoMargin}`
                          : activeCudaJob.metrics.rewardMean !== undefined
                            ? `${(activeCudaJob.metrics.rewardMean * 100).toFixed(1)}%`
                            : '—'}
                      </div>
                    </div>
                  </div>

                  {activeCudaJob.status === 'completed' && activeCudaJob.baseModel === 'arxiv-local-cuda' && (
                    <div className="rounded border border-accent/30 bg-bg p-3.5 space-y-2.5">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="font-mono text-[11px] font-semibold uppercase text-accent">
                          Live GPU A/B Inference · Base Untrained vs Trained CUDA LoRA
                        </div>
                        <button
                          type="button"
                          disabled={cudaInferring}
                          onClick={async () => {
                            setCudaInferring(true);
                            setCudaInferError(null);
                            try {
                              const res = await inferCudaJob({
                                jobId: activeCudaJob.id,
                                prompt: cudaInferPrompt,
                                maxTokens: 40,
                              });
                              setCudaInferResult(res);
                            } catch (err) {
                              setCudaInferError(err instanceof Error ? err.message : 'CUDA inference failed');
                            } finally {
                              setCudaInferring(false);
                            }
                          }}
                          className="rounded bg-accent px-3 py-1 font-mono text-[11px] font-medium text-white hover:bg-ink disabled:opacity-50"
                        >
                          {cudaInferring ? 'Running on GPU...' : 'Run A/B Eval on RTX 3060'}
                        </button>
                      </div>
                      <input
                        type="text"
                        value={cudaInferPrompt}
                        onChange={(e) => setCudaInferPrompt(e.target.value)}
                        className="w-full rounded border border-line bg-surface px-2.5 py-1.5 font-mono text-xs text-ink"
                      />
                      {cudaInferError && <div className="font-mono text-xs text-danger">{cudaInferError}</div>}
                      {cudaInferResult && (
                        <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2 font-mono text-[11px]">
                          <div className="rounded border border-line bg-surface p-2.5">
                            <div className="flex justify-between text-[10px] text-muted">
                              <span>BASE UNTRAINED (BEFORE)</span>
                              <span>Conf {(cudaInferResult.baseAvgProb * 100).toFixed(1)}%</span>
                            </div>
                            <div className="mt-1 whitespace-pre-wrap break-words text-ink-soft">
                              {cudaInferResult.baseOutput}
                            </div>
                          </div>
                          <div className="rounded border border-verified/40 bg-verified-soft p-2.5">
                            <div className="flex justify-between text-[10px] text-verified">
                              <span>TRAINED CUDA LORA ({cudaInferResult.method.toUpperCase()})</span>
                              <span>Conf {(cudaInferResult.tunedAvgProb * 100).toFixed(1)}% · {cudaInferResult.elapsedMs}ms</span>
                            </div>
                            <div className="mt-1 whitespace-pre-wrap break-words text-ink">
                              {cudaInferResult.tunedOutput}
                            </div>
                          </div>
                        </div>
                      )}
                    </div>
                  )}
                  <div className="rounded border border-line bg-bg px-3 py-2 font-mono text-[11px] text-ink-soft break-all">
                    Output Checkpoint: {activeCudaJob.outputDir}
                  </div>
                  <pre className="max-h-64 overflow-auto rounded border border-line bg-ink p-3 font-mono text-[11px] text-white/90">
                    {activeCudaJob.logs.join('\n')}
                  </pre>
                </>
              ) : (
                <p className="text-xs text-muted">
                  Select unlocked arXiv papers above and launch SFT, Exact DPO, or GRPO directly on your local NVIDIA GPU.
                </p>
              )}

              {cudaJobs.length > 0 && (
                <div className="border-t border-line pt-3">
                  <div className="font-mono text-[11px] font-semibold uppercase text-muted">Recent CUDA Runs</div>
                  <div className="mt-2 space-y-1.5">
                    {cudaJobs.slice(0, 5).map((j) => (
                      <button
                        key={j.id}
                        type="button"
                        onClick={() => setActiveCudaJob(j)}
                        className="flex w-full items-center justify-between rounded border border-line bg-bg px-3 py-1.5 font-mono text-[11px] hover:border-accent"
                      >
                        <span className="text-ink">
                          {j.id} · {j.method.toUpperCase()} · {j.baseModel}
                        </span>
                        <span className="text-verified">
                          {j.status.toUpperCase()} {j.metrics.loss !== undefined ? `· loss ${j.metrics.loss}` : ''}
                        </span>
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </section>
          </div>
        </div>
      )}
    </main>
  );
}
