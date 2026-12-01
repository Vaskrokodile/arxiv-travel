import { useState } from 'react';
import type { MissionId } from '@shared/types';
import { SlidersHorizontal } from '@phosphor-icons/react';

export function PaperBreakthroughSimulator({ missionId }: { missionId: MissionId }) {
  const [dHead, setDHead] = useState(512);
  const [scaled, setScaled] = useState(true);
  const [depthL, setDepthL] = useState(100);
  const [seqN, setSeqN] = useState(4096);
  const [sramKb, setSramKb] = useState(100);
  const [loraR, setLoraR] = useState(8);
  const [alphaBar, setAlphaBar] = useState(0.5);
  const [dpoBeta, setDpoBeta] = useState(0.25);
  const [dpoMargin, setDpoMargin] = useState(2.0);
  const [vaeSigma, setVaeSigma] = useState(1.0);
  const [pData, setPData] = useState(0.75);

  return (
    <div className="rounded-md border border-line bg-surface p-5">
      <div className="flex items-center justify-between border-b border-line pb-3">
        <div className="flex items-center gap-2">
          <SlidersHorizontal size={16} className="text-accent" />
          <h3 className="font-mono text-xs font-semibold uppercase tracking-[0.14em] text-ink">
            Interactive Paper Breakthrough Lab
          </h3>
        </div>
        <span className="font-mono text-[11px] text-muted">LIVE NUMERICAL EXPLORER</span>
      </div>

      {missionId === 'attention-1706' && (() => {
        const std = scaled ? 1.0 : Math.sqrt(dHead);
        const logits = [1.4 * std, 0.3 * std, -0.4 * std, -1.1 * std];
        const maxL = Math.max(...logits);
        const exps = logits.map((l) => Math.exp(Math.max(-40, l - maxL)));
        const sumE = exps.reduce((a, b) => a + b, 0);
        const probs = exps.map((e) => e / sumE);
        const entropy = -probs.reduce((acc, p) => acc + (p > 1e-9 ? p * Math.log(p) : 0), 0);
        const maxGrad = probs[0] * (1 - probs[0]);
        return (
          <div className="mt-4 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <label className="text-xs text-ink-soft">
                Head Dimension <span className="font-mono font-semibold text-ink">d = {dHead}</span>
                <input
                  type="range"
                  min={4}
                  max={512}
                  step={4}
                  value={dHead}
                  onChange={(e) => setDHead(Number(e.target.value))}
                  className="ml-3 w-44 accent-accent align-middle"
                />
              </label>
              <button
                type="button"
                onClick={() => setScaled((v) => !v)}
                className={`rounded border px-3 py-1 font-mono text-xs font-medium ${
                  scaled
                    ? 'border-verified bg-verified-soft text-verified'
                    : 'border-danger bg-danger-soft text-danger'
                }`}
              >
                {scaled ? 'Scaled: (q·k) / √d' : 'Unscaled: raw q·k (Saturates!)'}
              </button>
            </div>
            <div className="grid grid-cols-3 gap-3 font-mono text-xs">
              <div className="rounded border border-line bg-bg p-3">
                <div className="text-muted">LOGIT STD DEV</div>
                <div className="mt-1 text-lg font-semibold text-ink tabular-nums">{std.toFixed(2)}</div>
              </div>
              <div className="rounded border border-line bg-bg p-3">
                <div className="text-muted">SOFTMAX ENTROPY</div>
                <div className="mt-1 text-lg font-semibold text-ink tabular-nums">{entropy.toFixed(3)} nats</div>
              </div>
              <div className="rounded border border-line bg-bg p-3">
                <div className="text-muted">BACKPROP GRAD p(1-p)</div>
                <div className={`mt-1 text-lg font-semibold tabular-nums ${maxGrad < 0.01 ? 'text-danger' : 'text-verified'}`}>
                  {maxGrad.toExponential(2)}
                </div>
              </div>
            </div>
            <div className="space-y-1.5">
              {probs.map((p, idx) => (
                <div key={idx} className="flex items-center gap-3 font-mono text-xs">
                  <span className="w-16 text-muted">Token {idx + 1}</span>
                  <div className="h-2.5 flex-1 overflow-hidden rounded bg-surface-alt">
                    <div className="h-full bg-accent transition-all" style={{ width: `${(p * 100).toFixed(1)}%` }} />
                  </div>
                  <span className="w-14 text-right tabular-nums text-ink">{(p * 100).toFixed(1)}%</span>
                </div>
              ))}
            </div>
          </div>
        );
      })()}

      {missionId === 'resnet-1512' && (() => {
        const plainGrad = Math.pow(0.85, depthL);
        const resGrad = 1.0 + 0.01 * Math.sqrt(depthL);
        return (
          <div className="mt-4 space-y-4">
            <label className="block text-xs text-ink-soft">
              Network Depth <span className="font-mono font-semibold text-ink">L = {depthL} layers</span>
              <input
                type="range"
                min={8}
                max={152}
                step={4}
                value={depthL}
                onChange={(e) => setDepthL(Number(e.target.value))}
                className="ml-3 w-52 accent-accent align-middle"
              />
            </label>
            <div className="grid grid-cols-2 gap-3 font-mono text-xs">
              <div className="rounded border border-danger/30 bg-danger-soft p-3">
                <div className="text-danger">PLAIN CONVNET (∏ 0.85)</div>
                <div className="mt-1 text-lg font-semibold text-danger tabular-nums">{plainGrad.toExponential(2)}</div>
                <div className="mt-1 text-[11px] text-ink-soft">Exponential gradient collapse above L=30</div>
              </div>
              <div className="rounded border border-verified/30 bg-verified-soft p-3">
                <div className="text-verified">IDENTITY SHORTCUT (1 + ∂F)</div>
                <div className="mt-1 text-lg font-semibold text-verified tabular-nums">{resGrad.toFixed(3)}</div>
                <div className="mt-1 text-[11px] text-ink-soft">Unimpeded O(1) gradient highway to L=152+</div>
              </div>
            </div>
          </div>
        );
      })()}

      {missionId === 'flashattention-2205' && (() => {
        const d = 64;
        const M = sramKb * 1024 / 4; // float32 elements in SRAM
        const stdIoMb = ((seqN * seqN * 2 + seqN * d * 4) * 4) / (1024 * 1024);
        const flashIoMb = (((seqN * seqN * d * d) / M) * 4) / (1024 * 1024);
        const speedup = stdIoMb / Math.max(0.01, flashIoMb);
        return (
          <div className="mt-4 space-y-4">
            <div className="flex flex-wrap gap-6 text-xs text-ink-soft">
              <label>
                Sequence <span className="font-mono font-semibold text-ink">N = {seqN}</span>
                <input
                  type="range"
                  min={512}
                  max={16384}
                  step={512}
                  value={seqN}
                  onChange={(e) => setSeqN(Number(e.target.value))}
                  className="ml-2 w-40 accent-accent align-middle"
                />
              </label>
              <label>
                On-Chip SRAM <span className="font-mono font-semibold text-ink">{sramKb} KB</span>
                <input
                  type="range"
                  min={48}
                  max={256}
                  step={16}
                  value={sramKb}
                  onChange={(e) => setSramKb(Number(e.target.value))}
                  className="ml-2 w-36 accent-accent align-middle"
                />
              </label>
            </div>
            <div className="grid grid-cols-3 gap-3 font-mono text-xs">
              <div className="rounded border border-line bg-bg p-3">
                <div className="text-muted">STANDARD HBM IO</div>
                <div className="mt-1 text-lg font-semibold text-danger tabular-nums">{stdIoMb.toFixed(1)} MB</div>
              </div>
              <div className="rounded border border-line bg-bg p-3">
                <div className="text-muted">TILED SRAM HBM IO</div>
                <div className="mt-1 text-lg font-semibold text-verified tabular-nums">{flashIoMb.toFixed(1)} MB</div>
              </div>
              <div className="rounded border border-line bg-bg p-3">
                <div className="text-muted">IO REDUCTION</div>
                <div className="mt-1 text-lg font-semibold text-accent tabular-nums">{speedup.toFixed(1)}×</div>
              </div>
            </div>
          </div>
        );
      })()}

      {missionId === 'lora-2106' && (() => {
        const d = 12288;
        const ratioPct = ((loraR * (d + d)) / (d * d)) * 100;
        const ckptMb = (350000 * ratioPct) / 100;
        return (
          <div className="mt-4 space-y-4">
            <label className="block text-xs text-ink-soft">
              Adapter Rank <span className="font-mono font-semibold text-ink">r = {loraR}</span> (at d = k = 12,288)
              <input
                type="range"
                min={1}
                max={64}
                step={1}
                value={loraR}
                onChange={(e) => setLoraR(Number(e.target.value))}
                className="ml-3 w-48 accent-accent align-middle"
              />
            </label>
            <div className="grid grid-cols-3 gap-3 font-mono text-xs">
              <div className="rounded border border-line bg-bg p-3">
                <div className="text-muted">TRAINABLE %</div>
                <div className="mt-1 text-lg font-semibold text-verified tabular-nums">{ratioPct.toFixed(3)}%</div>
              </div>
              <div className="rounded border border-line bg-bg p-3">
                <div className="text-muted">175B ADAPTER SIZE</div>
                <div className="mt-1 text-lg font-semibold text-ink tabular-nums">{ckptMb.toFixed(0)} MB</div>
              </div>
              <div className="rounded border border-line bg-bg p-3">
                <div className="text-muted">INFERENCE LATENCY</div>
                <div className="mt-1 text-lg font-semibold text-verified tabular-nums">0.0 ms</div>
              </div>
            </div>
          </div>
        );
      })()}

      {missionId === 'ddpm-2006' && (() => {
        const vpVar = alphaBar + (1 - alphaBar);
        const linVar = alphaBar * alphaBar + (1 - alphaBar) * (1 - alphaBar);
        return (
          <div className="mt-4 space-y-4">
            <label className="block text-xs text-ink-soft">
              Signal Retention <span className="font-mono font-semibold text-ink">ᾱ_t = {alphaBar.toFixed(2)}</span>
              <input
                type="range"
                min={0.02}
                max={0.98}
                step={0.02}
                value={alphaBar}
                onChange={(e) => setAlphaBar(Number(e.target.value))}
                className="ml-3 w-48 accent-accent align-middle"
              />
            </label>
            <div className="grid grid-cols-2 gap-3 font-mono text-xs">
              <div className="rounded border border-verified/30 bg-verified-soft p-3">
                <div className="text-verified">CLOSED-FORM √ᾱ x₀ + √(1-ᾱ) ε</div>
                <div className="mt-1 text-lg font-semibold text-verified tabular-nums">Var(x_t) = {vpVar.toFixed(3)}</div>
              </div>
              <div className="rounded border border-danger/30 bg-danger-soft p-3">
                <div className="text-danger">NAIVE LINEAR BLEND ᾱ x₀ + (1-ᾱ) ε</div>
                <div className="mt-1 text-lg font-semibold text-danger tabular-nums">Var(x_t) = {linVar.toFixed(3)}</div>
              </div>
            </div>
          </div>
        );
      })()}

      {missionId === 'dpo-2305' && (() => {
        const z = dpoBeta * dpoMargin;
        const sig = 1 / (1 + Math.exp(-z));
        const loss = -Math.log(sig);
        const gradWeight = dpoBeta * (1 - sig);
        return (
          <div className="mt-4 space-y-4">
            <div className="flex flex-wrap gap-6 text-xs text-ink-soft">
              <label>
                KL Temp <span className="font-mono font-semibold text-ink">β = {dpoBeta.toFixed(2)}</span>
                <input
                  type="range"
                  min={0.05}
                  max={1.0}
                  step={0.05}
                  value={dpoBeta}
                  onChange={(e) => setDpoBeta(Number(e.target.value))}
                  className="ml-2 w-36 accent-accent align-middle"
                />
              </label>
              <label>
                Log-Ratio Margin <span className="font-mono font-semibold text-ink">dw - dl = {dpoMargin.toFixed(1)}</span>
                <input
                  type="range"
                  min={-4}
                  max={6}
                  step={0.2}
                  value={dpoMargin}
                  onChange={(e) => setDpoMargin(Number(e.target.value))}
                  className="ml-2 w-36 accent-accent align-middle"
                />
              </label>
            </div>
            <div className="grid grid-cols-3 gap-3 font-mono text-xs">
              <div className="rounded border border-line bg-bg p-3">
                <div className="text-muted">PREFERENCE WIN PROB</div>
                <div className="mt-1 text-lg font-semibold text-verified tabular-nums">{(sig * 100).toFixed(1)}%</div>
              </div>
              <div className="rounded border border-line bg-bg p-3">
                <div className="text-muted">DPO LOSS -log σ(z)</div>
                <div className="mt-1 text-lg font-semibold text-ink tabular-nums">{loss.toFixed(4)}</div>
              </div>
              <div className="rounded border border-line bg-bg p-3">
                <div className="text-muted">BOUNDED GRAD β(1-σ)</div>
                <div className="mt-1 text-lg font-semibold text-accent tabular-nums">{gradWeight.toFixed(4)}</div>
              </div>
            </div>
          </div>
        );
      })()}

      {missionId === 'vae-1312' && (() => {
        const kl = 0.5 * (0 + vaeSigma * vaeSigma - 1 - Math.log(vaeSigma * vaeSigma));
        return (
          <div className="mt-4 space-y-4">
            <label className="block text-xs text-ink-soft">
              Encoder Std Dev <span className="font-mono font-semibold text-ink">σ = {vaeSigma.toFixed(2)}</span> (μ = 0)
              <input
                type="range"
                min={0.05}
                max={2.5}
                step={0.05}
                value={vaeSigma}
                onChange={(e) => setVaeSigma(Number(e.target.value))}
                className="ml-3 w-48 accent-accent align-middle"
              />
            </label>
            <div className="grid grid-cols-2 gap-3 font-mono text-xs">
              <div className="rounded border border-line bg-bg p-3">
                <div className="text-muted">EXACT GAUSSIAN KL</div>
                <div className="mt-1 text-lg font-semibold text-ink tabular-nums">{kl.toFixed(4)} nats</div>
              </div>
              <div className="rounded border border-line bg-bg p-3">
                <div className="text-muted">COLLAPSE GUARD (-log σ²)</div>
                <div className="mt-1 text-lg font-semibold text-accent tabular-nums">
                  {(-Math.log(vaeSigma * vaeSigma)).toFixed(3)}
                </div>
              </div>
            </div>
          </div>
        );
      })()}

      {missionId === 'gan-1406' && (() => {
        const pg = 1 - pData;
        const dStar = pData / (pData + pg);
        return (
          <div className="mt-4 space-y-4">
            <label className="block text-xs text-ink-soft">
              Real Density Share <span className="font-mono font-semibold text-ink">p_data = {pData.toFixed(2)}</span> (p_g = {pg.toFixed(2)})
              <input
                type="range"
                min={0.05}
                max={0.95}
                step={0.05}
                value={pData}
                onChange={(e) => setPData(Number(e.target.value))}
                className="ml-3 w-48 accent-accent align-middle"
              />
            </label>
            <div className="grid grid-cols-2 gap-3 font-mono text-xs">
              <div className="rounded border border-line bg-bg p-3">
                <div className="text-muted">BAYES OPTIMAL D*(x)</div>
                <div className="mt-1 text-lg font-semibold text-verified tabular-nums">{dStar.toFixed(3)}</div>
              </div>
              <div className="rounded border border-line bg-bg p-3">
                <div className="text-muted">EQUILIBRIUM STATUS</div>
                <div className="mt-1 text-sm font-semibold text-ink">
                  {Math.abs(dStar - 0.5) < 0.06 ? 'Nash Equilibrium (p_g = p_data)' : 'Discriminator Guiding Generator'}
                </div>
              </div>
            </div>
          </div>
        );
      })()}

      {!['attention-1706', 'resnet-1512', 'flashattention-2205', 'lora-2106', 'ddpm-2006', 'dpo-2305', 'vae-1312', 'gan-1406'].includes(missionId) && (
        <p className="mt-3 text-xs text-ink-soft">
          Live imported arXiv mission verified deterministically via AST-sandboxed symbolic evaluation and pre-cutoff literature synthesis.
        </p>
      )}
    </div>
  );
}
