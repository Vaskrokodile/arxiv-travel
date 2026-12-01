import type { TrainingCorpusBundle } from '@shared/types';

export interface ScientificTokenizer {
  vocab: string[];
  stoi: Record<string, number>;
  padId: number;
  bosId: number;
  eosId: number;
  sepId: number;
  unkId: number;
}

export function buildTokenizer(texts: string[]): ScientificTokenizer {
  const vocab = ['<pad>', '<bos>', '<eos>', '<sep>', '<unk>'];
  const stoi: Record<string, number> = {
    '<pad>': 0,
    '<bos>': 1,
    '<eos>': 2,
    '<sep>': 3,
    '<unk>': 4,
  };
  for (const text of texts) {
    const tokens = tokenizeRaw(text);
    for (const tok of tokens) {
      if (!(tok in stoi)) {
        stoi[tok] = vocab.length;
        vocab.push(tok);
      }
    }
  }
  return { vocab, stoi, padId: 0, bosId: 1, eosId: 2, sepId: 3, unkId: 4 };
}

export function tokenizeRaw(text: string): string[] {
  return text.match(/[A-Za-z_]+|\d+|\S/g) ?? [];
}

export function encodePromptCompletion(
  tok: ScientificTokenizer,
  prompt: string,
  completion: string,
  maxLen = 72,
): { ids: number[]; promptLen: number } {
  const pIds = tokenizeRaw(prompt)
    .slice(0, Math.floor(maxLen * 0.45))
    .map((t) => tok.stoi[t] ?? tok.unkId);
  const cIds = tokenizeRaw(completion)
    .slice(0, maxLen - pIds.length - 3)
    .map((t) => tok.stoi[t] ?? tok.unkId);
  const ids = [tok.bosId, ...pIds, tok.sepId, ...cIds, tok.eosId];
  return { ids, promptLen: pIds.length + 2 };
}

export interface TrainerConfig {
  steps: number;
  learningRate: number;
  dModel: number;
  loraRank: number;
  useDpo: boolean;
  dpoBeta: number;
}

export interface TrainingStepMetric {
  step: number;
  totalSteps: number;
  trainLoss: number;
  valLoss: number;
  dpoLoss: number;
  dpoWinRate: number;
  dpoMargin: number;
  lr: number;
  gradNorm: number;
  tokensPerSec: number;
}

export interface TokenInspection {
  token: string;
  prob: number;
  topCandidates: Array<{ token: string; prob: number }>;
  attentionWeights: Array<{ contextToken: string; weight: number }>;
}

export interface TransferEvalReport {
  trainLabel: string;
  evalLabel: string;
  beforeValPpl: number;
  afterValPpl: number;
  pplDeltaPct: number;
}

export interface SerializedCheckpoint {
  id: string;
  name: string;
  createdAt: string;
  missionIds: string[];
  dModel: number;
  loraRank: number;
  finalLoss: number;
  finalPpl: number;
  vocab: string[];
  emb: number[];
  wOut: number[];
  loraA: number[];
  loraB: number[];
  wQ: number[];
  wK: number[];
  wV: number[];
}

function seededRand(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function softmaxVec(logits: Float32Array): Float32Array {
  let maxV = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > maxV) maxV = logits[i];
  const probs = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(Math.max(-30, logits[i] - maxV));
    probs[i] = e;
    sum += e;
  }
  const inv = 1 / Math.max(1e-12, sum);
  for (let i = 0; i < probs.length; i++) probs[i] *= inv;
  return probs;
}

/**
 * Compact causal self-attention LM with LoRA adapters + frozen reference policy pi_ref
 * for Prompt-Masked SFT and Exact Bradley-Terry DPO in the browser.
 */
export class ScientificBrowserLM {
  readonly vocabSize: number;
  readonly dModel: number;
  readonly loraRank: number;
  readonly tok: ScientificTokenizer;

  emb: Float32Array;
  wQ: Float32Array;
  wK: Float32Array;
  wV: Float32Array;
  wOut: Float32Array;
  loraA: Float32Array;
  loraB: Float32Array;

  // Frozen reference policy weights for Exact Bradley-Terry DPO
  refEmb: Float32Array;
  refWOut: Float32Array;

  // AdamW moments
  private mEmb: Float32Array;
  private vEmb: Float32Array;
  private mOut: Float32Array;
  private vOut: Float32Array;
  private mA: Float32Array;
  private vA: Float32Array;
  private mB: Float32Array;
  private vB: Float32Array;
  private adamStep = 0;

  constructor(tok: ScientificTokenizer, dModel = 48, loraRank = 8, seed = 1337) {
    this.tok = tok;
    this.vocabSize = tok.vocab.length;
    this.dModel = dModel;
    this.loraRank = Math.max(0, loraRank);
    const rand = seededRand(seed);
    const scale = 1 / Math.sqrt(dModel);

    this.emb = new Float32Array(this.vocabSize * dModel);
    this.wQ = new Float32Array(dModel * dModel);
    this.wK = new Float32Array(dModel * dModel);
    this.wV = new Float32Array(dModel * dModel);
    this.wOut = new Float32Array(dModel * this.vocabSize);
    this.loraA = new Float32Array(dModel * Math.max(1, this.loraRank));
    this.loraB = new Float32Array(Math.max(1, this.loraRank) * this.vocabSize);

    for (let i = 0; i < this.emb.length; i++) this.emb[i] = (rand() * 2 - 1) * scale;
    for (let i = 0; i < this.wQ.length; i++) {
      this.wQ[i] = (rand() * 2 - 1) * scale;
      this.wK[i] = (rand() * 2 - 1) * scale;
      this.wV[i] = (rand() * 2 - 1) * scale;
    }
    for (let i = 0; i < this.wOut.length; i++) this.wOut[i] = (rand() * 2 - 1) * scale;
    for (let i = 0; i < this.loraA.length; i++) this.loraA[i] = (rand() * 2 - 1) * 0.08;
    // B initialized to 0 (Hu et al. 2021 LoRA zero-init!)
    this.loraB.fill(0);

    this.refEmb = new Float32Array(this.emb);
    this.refWOut = new Float32Array(this.wOut);

    this.mEmb = new Float32Array(this.emb.length);
    this.vEmb = new Float32Array(this.emb.length);
    this.mOut = new Float32Array(this.wOut.length);
    this.vOut = new Float32Array(this.wOut.length);
    this.mA = new Float32Array(this.loraA.length);
    this.vA = new Float32Array(this.loraA.length);
    this.mB = new Float32Array(this.loraB.length);
    this.vB = new Float32Array(this.loraB.length);
  }

  freezeReferencePolicy(): void {
    this.refEmb = new Float32Array(this.emb);
    this.refWOut = new Float32Array(this.wOut);
  }

  private forwardHidden(ids: number[], useRef = false): { hidden: Float32Array[]; lastAttn: Float32Array } {
    const T = ids.length;
    const D = this.dModel;
    const embSrc = useRef ? this.refEmb : this.emb;
    const xs: Float32Array[] = [];
    for (let t = 0; t < T; t++) {
      const vec = new Float32Array(D);
      const off = ids[t] * D;
      for (let d = 0; d < D; d++) vec[d] = embSrc[off + d];
      xs.push(vec);
    }

    // Single-head scaled dot-product causal self-attention + residual highway (1 + dF)
    const invSqrtD = 1 / Math.sqrt(D);
    const hidden: Float32Array[] = [];
    let lastAttn: Float32Array<ArrayBufferLike> = new Float32Array(Math.max(1, T));

    for (let t = 0; t < T; t++) {
      const scores = new Float32Array(t + 1);
      for (let s = 0; s <= t; s++) {
        let dot = 0;
        for (let d = 0; d < D; d++) dot += xs[t][d] * xs[s][d];
        scores[s] = dot * invSqrtD;
      }
      const attn = softmaxVec(scores);
      if (t === T - 1) lastAttn = attn;

      const h = new Float32Array(D);
      for (let d = 0; d < D; d++) {
        let ctx = 0;
        for (let s = 0; s <= t; s++) ctx += attn[s] * xs[s][d];
        // Residual shortcut h = x + 0.5 * ctx
        h[d] = xs[t][d] + 0.5 * ctx;
      }
      hidden.push(h);
    }
    return { hidden, lastAttn };
  }

  private computeLogits(h: Float32Array, useRef = false): Float32Array {
    const D = this.dModel;
    const V = this.vocabSize;
    const W = useRef ? this.refWOut : this.wOut;
    const logits = new Float32Array(V);
    for (let v = 0; v < V; v++) {
      let sum = 0;
      for (let d = 0; d < D; d++) sum += h[d] * W[d * V + v];
      logits[v] = sum;
    }
    if (!useRef && this.loraRank > 0) {
      const R = this.loraRank;
      const mid = new Float32Array(R);
      for (let r = 0; r < R; r++) {
        let s = 0;
        for (let d = 0; d < D; d++) s += h[d] * this.loraA[d * R + r];
        mid[r] = s;
      }
      const loraScale = 2.0 / R;
      for (let v = 0; v < V; v++) {
        let s = 0;
        for (let r = 0; r < R; r++) s += mid[r] * this.loraB[r * V + v];
        logits[v] += s * loraScale;
      }
    }
    return logits;
  }

  sequenceAvgLogProb(ids: number[], promptLen: number, useRef = false): number {
    if (ids.length < 2) return 0;
    const { hidden } = this.forwardHidden(ids.slice(0, -1), useRef);
    const start = Math.max(0, Math.min(hidden.length - 1, promptLen - 1));
    let sumLp = 0;
    let count = 0;
    for (let t = start; t < hidden.length; t++) {
      const probs = softmaxVec(this.computeLogits(hidden[t], useRef));
      const target = ids[t + 1];
      sumLp += Math.log(Math.max(1e-9, probs[target]));
      count++;
    }
    return sumLp / Math.max(1, count);
  }

  private accumulateMaskedGrad(
    ids: number[],
    promptLen: number,
    weightScale: number,
    gEmb: Float32Array,
    gOut: Float32Array,
    gA: Float32Array,
    gB: Float32Array,
  ): { loss: number; tokens: number } {
    const D = this.dModel;
    const V = this.vocabSize;
    const R = this.loraRank;
    const { hidden } = this.forwardHidden(ids.slice(0, -1), false);
    const start = Math.max(0, Math.min(hidden.length - 1, promptLen - 1));
    const count = Math.max(1, hidden.length - start);
    const invCount = weightScale / count;
    let totalLoss = 0;

    for (let t = start; t < hidden.length; t++) {
      const h = hidden[t];
      const target = ids[t + 1];
      const probs = softmaxVec(this.computeLogits(h, false));
      totalLoss += -Math.log(Math.max(1e-9, probs[target]));

      const dLogits = new Float32Array(V);
      for (let v = 0; v < V; v++) {
        dLogits[v] = (probs[v] - (v === target ? 1 : 0)) * invCount;
      }

      if (R > 0) {
        const loraScale = 2.0 / R;
        const mid = new Float32Array(R);
        for (let r = 0; r < R; r++) {
          let s = 0;
          for (let d = 0; d < D; d++) s += h[d] * this.loraA[d * R + r];
          mid[r] = s;
        }
        for (let r = 0; r < R; r++) {
          let dMid = 0;
          for (let v = 0; v < V; v++) {
            const dl = dLogits[v] * loraScale;
            gB[r * V + v] += mid[r] * dl;
            dMid += this.loraB[r * V + v] * dl;
          }
          for (let d = 0; d < D; d++) {
            gA[d * R + r] += h[d] * dMid;
          }
        }
      }

      // Full-rank output head + input embedding updates
      const tokOff = ids[t] * D;
      for (let d = 0; d < D; d++) {
        const hd = h[d];
        let dH = 0;
        for (let v = 0; v < V; v++) {
          gOut[d * V + v] += hd * dLogits[v];
          dH += this.wOut[d * V + v] * dLogits[v];
        }
        gEmb[tokOff + d] += dH;
      }
    }

    return { loss: totalLoss / count, tokens: count };
  }

  private applyAdamW(param: Float32Array, grad: Float32Array, m: Float32Array, v: Float32Array, lr: number): number {
    const b1 = 0.9;
    const b2 = 0.999;
    const eps = 1e-8;
    const wd = 0.01;
    const bc1 = 1 - Math.pow(b1, this.adamStep);
    const bc2 = 1 - Math.pow(b2, this.adamStep);
    let normSq = 0;
    for (let i = 0; i < param.length; i++) {
      const g = Math.max(-5, Math.min(5, grad[i]));
      normSq += g * g;
      m[i] = b1 * m[i] + (1 - b1) * g;
      v[i] = b2 * v[i] + (1 - b2) * g * g;
      const mHat = m[i] / bc1;
      const vHat = v[i] / bc2;
      param[i] = param[i] * (1 - lr * wd) - lr * (mHat / (Math.sqrt(vHat) + eps));
    }
    return normSq;
  }

  trainStep(params: {
    sftBatch: Array<{ ids: number[]; promptLen: number }>;
    dpoPair?: { chosen: { ids: number[]; promptLen: number }; rejected: { ids: number[]; promptLen: number } };
    lr: number;
    useDpo: boolean;
    dpoBeta: number;
  }): { trainLoss: number; dpoLoss: number; dpoWin: number; dpoMargin: number; gradNorm: number; tokens: number } {
    const gEmb = new Float32Array(this.emb.length);
    const gOut = new Float32Array(this.wOut.length);
    const gA = new Float32Array(this.loraA.length);
    const gB = new Float32Array(this.loraB.length);

    let sftLossSum = 0;
    let tokens = 0;
    const invBatch = 1 / Math.max(1, params.sftBatch.length);
    for (const ex of params.sftBatch) {
      const res = this.accumulateMaskedGrad(ex.ids, ex.promptLen, invBatch, gEmb, gOut, gA, gB);
      sftLossSum += res.loss;
      tokens += res.tokens;
    }
    const trainLoss = sftLossSum * invBatch;

    let dpoLoss = 0;
    let dpoWin = 0;
    let dpoMargin = 0;

    // Exact Bradley-Terry DPO with frozen reference policy pi_ref:
    // L_DPO = -log sigma(beta * ((log pi(yw) - log ref(yw)) - (log pi(yl) - log ref(yl))))
    // Exact bounded gradient weight: w = beta * (1 - sigma(z))
    if (params.useDpo && params.dpoPair) {
      const { chosen, rejected } = params.dpoPair;
      const piW = this.sequenceAvgLogProb(chosen.ids, chosen.promptLen, false);
      const piL = this.sequenceAvgLogProb(rejected.ids, rejected.promptLen, false);
      const refW = this.sequenceAvgLogProb(chosen.ids, chosen.promptLen, true);
      const refL = this.sequenceAvgLogProb(rejected.ids, rejected.promptLen, true);
      const rawMargin = (piW - refW) - (piL - refL);
      const z = params.dpoBeta * rawMargin;
      const sig = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
      dpoLoss = -Math.log(Math.max(1e-9, sig));
      dpoMargin = rawMargin;
      dpoWin = rawMargin > 0 ? 1 : 0;

      const gradWeight = params.dpoBeta * (1 - sig);
      const r1 = this.accumulateMaskedGrad(chosen.ids, chosen.promptLen, gradWeight, gEmb, gOut, gA, gB);
      const r2 = this.accumulateMaskedGrad(rejected.ids, rejected.promptLen, -gradWeight, gEmb, gOut, gA, gB);
      tokens += r1.tokens + r2.tokens;
    }

    this.adamStep++;
    let normSq = 0;
    normSq += this.applyAdamW(this.emb, gEmb, this.mEmb, this.vEmb, params.lr);
    normSq += this.applyAdamW(this.wOut, gOut, this.mOut, this.vOut, params.lr);
    if (this.loraRank > 0) {
      normSq += this.applyAdamW(this.loraA, gA, this.mA, this.vA, params.lr * 1.5);
      normSq += this.applyAdamW(this.loraB, gB, this.mB, this.vB, params.lr * 1.5);
    }

    return {
      trainLoss,
      dpoLoss,
      dpoWin,
      dpoMargin,
      gradNorm: Math.sqrt(normSq),
      tokens,
    };
  }

  evaluateLoss(examples: Array<{ ids: number[]; promptLen: number }>): number {
    if (examples.length === 0) return 0;
    let sum = 0;
    for (const ex of examples) {
      sum += -this.sequenceAvgLogProb(ex.ids, ex.promptLen, false);
    }
    return sum / examples.length;
  }

  generateWithInspection(prompt: string, maxNewTokens = 28): { text: string; inspections: TokenInspection[] } {
    const pIds = [this.tok.bosId, ...tokenizeRaw(prompt).slice(0, 32).map((t) => this.tok.stoi[t] ?? this.tok.unkId), this.tok.sepId];
    const seq = [...pIds];
    const inspections: TokenInspection[] = [];

    for (let i = 0; i < maxNewTokens; i++) {
      const { hidden, lastAttn } = this.forwardHidden(seq, false);
      const probs = softmaxVec(this.computeLogits(hidden[hidden.length - 1], false));
      const ranked = Array.from(probs, (p, idx) => ({ idx, p })).sort((a, b) => b.p - a.p);
      const best = ranked[0];
      if (!best || best.idx === this.tok.eosId) break;

      const contextTokens = seq.slice(-10);
      const attnSlice = Array.from(lastAttn.slice(-contextTokens.length));
      inspections.push({
        token: this.tok.vocab[best.idx] ?? '<unk>',
        prob: Number(best.p.toFixed(4)),
        topCandidates: ranked.slice(0, 5).map((r) => ({
          token: this.tok.vocab[r.idx] ?? '<unk>',
          prob: Number(r.p.toFixed(4)),
        })),
        attentionWeights: contextTokens.map((id, idx) => ({
          contextToken: this.tok.vocab[id] ?? '<unk>',
          weight: Number((attnSlice[idx] ?? 0).toFixed(3)),
        })),
      });
      seq.push(best.idx);
    }
    return {
      text: inspections.map((x) => x.token).join(' '),
      inspections,
    };
  }

  serialize(name: string, missionIds: string[], finalLoss: number): SerializedCheckpoint {
    return {
      id: `ckpt-${Date.now().toString(36)}`,
      name,
      createdAt: new Date().toISOString(),
      missionIds,
      dModel: this.dModel,
      loraRank: this.loraRank,
      finalLoss,
      finalPpl: Number(Math.exp(Math.min(12, finalLoss)).toFixed(2)),
      vocab: this.tok.vocab,
      emb: Array.from(this.emb),
      wOut: Array.from(this.wOut),
      loraA: Array.from(this.loraA),
      loraB: Array.from(this.loraB),
      wQ: Array.from(this.wQ),
      wK: Array.from(this.wK),
      wV: Array.from(this.wV),
    };
  }

  static deserialize(ckpt: SerializedCheckpoint): ScientificBrowserLM {
    const stoi: Record<string, number> = {};
    ckpt.vocab.forEach((t, i) => {
      stoi[t] = i;
    });
    const tok: ScientificTokenizer = {
      vocab: ckpt.vocab,
      stoi,
      padId: 0,
      bosId: 1,
      eosId: 2,
      sepId: 3,
      unkId: 4,
    };
    const model = new ScientificBrowserLM(tok, ckpt.dModel, ckpt.loraRank);
    model.emb = new Float32Array(ckpt.emb);
    model.wOut = new Float32Array(ckpt.wOut);
    model.loraA = new Float32Array(ckpt.loraA);
    model.loraB = new Float32Array(ckpt.loraB);
    model.wQ = new Float32Array(ckpt.wQ);
    model.wK = new Float32Array(ckpt.wK);
    model.wV = new Float32Array(ckpt.wV);
    model.freezeReferencePolicy();
    return model;
  }
}

export async function runBrowserTrainingSession(params: {
  corpora: TrainingCorpusBundle[];
  config: TrainerConfig;
  onStep: (metric: TrainingStepMetric) => void;
  signal?: AbortSignal;
}): Promise<{ model: ScientificBrowserLM; metrics: TrainingStepMetric[]; transferEval: TransferEvalReport }> {
  const sorted = [...params.corpora].sort((a, b) => a.cutoffYear - b.cutoffYear);
  const allTexts: string[] = [];
  for (const c of sorted) {
    for (const s of c.sequences) allTexts.push(s.fullText);
    for (const p of c.preferencePairs) allTexts.push(`${p.prompt} ${p.chosen} ${p.rejected}`);
  }

  const tok = buildTokenizer(allTexts);
  const model = new ScientificBrowserLM(tok, params.config.dModel, params.config.loraRank);

  // Chronological Train-on-Past -> Eval-on-Future split when >=2 papers unlocked
  const trainCorpora = sorted.length >= 2 ? sorted.slice(0, -1) : sorted;
  const evalCorpora = sorted.length >= 2 ? sorted.slice(-1) : sorted;

  const trainExamples = trainCorpora.flatMap((c) =>
    c.sequences.map((s) => encodePromptCompletion(tok, s.prompt, s.completion)),
  );
  const valExamples =
    sorted.length >= 2
      ? evalCorpora.flatMap((c) => c.sequences.map((s) => encodePromptCompletion(tok, s.prompt, s.completion)))
      : trainExamples.slice(-Math.max(1, Math.floor(trainExamples.length * 0.25)));

  const dpoPairs = sorted.flatMap((c) =>
    c.preferencePairs.map((p) => ({
      chosen: encodePromptCompletion(tok, p.prompt, p.chosen),
      rejected: encodePromptCompletion(tok, p.prompt, p.rejected),
    })),
  );

  const beforeValLoss = model.evaluateLoss(valExamples);
  const beforeValPpl = Number(Math.exp(Math.min(12, beforeValLoss)).toFixed(2));
  model.freezeReferencePolicy();

  const metrics: TrainingStepMetric[] = [];
  let winHits = 0;
  let dpoCount = 0;

  for (let step = 1; step <= params.config.steps; step++) {
    if (params.signal?.aborted) break;
    const t0 = performance.now();
    // Cosine LR schedule
    const progress = (step - 1) / Math.max(1, params.config.steps - 1);
    const lr = params.config.learningRate * (0.1 + 0.9 * 0.5 * (1 + Math.cos(Math.PI * progress)));

    const batchSize = Math.min(3, trainExamples.length);
    const batch = [];
    for (let b = 0; b < batchSize; b++) {
      batch.push(trainExamples[(step * batchSize + b) % trainExamples.length]);
    }
    const dpoPair = dpoPairs.length > 0 ? dpoPairs[(step - 1) % dpoPairs.length] : undefined;

    const res = model.trainStep({
      sftBatch: batch,
      dpoPair,
      lr,
      useDpo: params.config.useDpo && Boolean(dpoPair),
      dpoBeta: params.config.dpoBeta,
    });

    if (params.config.useDpo && dpoPair) {
      dpoCount++;
      winHits += res.dpoWin;
    }

    const valLoss = model.evaluateLoss(valExamples);
    const elapsedSec = Math.max(0.001, (performance.now() - t0) / 1000);
    const metric: TrainingStepMetric = {
      step,
      totalSteps: params.config.steps,
      trainLoss: Number(res.trainLoss.toFixed(4)),
      valLoss: Number(valLoss.toFixed(4)),
      dpoLoss: Number(res.dpoLoss.toFixed(4)),
      dpoWinRate: dpoCount > 0 ? Math.round((winHits / dpoCount) * 100) : 100,
      dpoMargin: Number(res.dpoMargin.toFixed(3)),
      lr: Number(lr.toFixed(5)),
      gradNorm: Number(res.gradNorm.toFixed(3)),
      tokensPerSec: Math.round(res.tokens / elapsedSec),
    };
    metrics.push(metric);
    params.onStep(metric);

    if (step % 2 === 0) {
      await new Promise((r) => setTimeout(r, 0));
    }
  }

  const afterValLoss = model.evaluateLoss(valExamples);
  const afterValPpl = Number(Math.exp(Math.min(12, afterValLoss)).toFixed(2));
  const pplDeltaPct = Number((((beforeValPpl - afterValPpl) / Math.max(1e-6, beforeValPpl)) * 100).toFixed(1));

  return {
    model,
    metrics,
    transferEval: {
      trainLabel: trainCorpora.map((c) => `${c.arxivId} (${c.cutoffYear})`).join(', '),
      evalLabel: evalCorpora.map((c) => `${c.arxivId} (${c.cutoffYear})`).join(', '),
      beforeValPpl,
      afterValPpl,
      pplDeltaPct,
    },
  };
}

// IndexedDB checkpoint storage
const DB_NAME = 'arxiv-travel-checkpoints-v1';
const STORE = 'checkpoints';

function openCheckpointDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      if (!req.result.objectStoreNames.contains(STORE)) {
        req.result.createObjectStore(STORE, { keyPath: 'id' });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export async function saveCheckpointToIndexedDb(ckpt: SerializedCheckpoint): Promise<void> {
  if (typeof indexedDB === 'undefined') return;
  const db = await openCheckpointDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE, 'readwrite');
    tx.objectStore(STORE).put(ckpt);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

export async function listCheckpointsFromIndexedDb(): Promise<SerializedCheckpoint[]> {
  if (typeof indexedDB === 'undefined') return [];
  const db = await openCheckpointDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE, 'readonly');
    const req = tx.objectStore(STORE).getAll();
    req.onsuccess = () =>
      resolve(((req.result as SerializedCheckpoint[]) ?? []).sort((a, b) => b.createdAt.localeCompare(a.createdAt)));
    req.onerror = () => reject(req.error);
  });
}
