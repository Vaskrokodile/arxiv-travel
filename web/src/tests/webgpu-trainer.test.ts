import { describe, expect, it } from 'vitest';
import type { TrainingCorpusBundle } from '@shared/types';
import {
  buildTokenizer,
  encodePromptCompletion,
  runBrowserTrainingSession,
  ScientificBrowserLM,
} from '../webgpu/trainer';

const SAMPLE_CORPUS: TrainingCorpusBundle = {
  missionId: 'attention-1706',
  arxivId: '1706.03762',
  cutoffYear: 2017,
  sequences: [
    {
      id: 's1',
      missionId: 'attention-1706',
      prompt: '[ARXIV 2017-06-11] Stabilize dot-product attention at large head dimension d:',
      completion: 'Divide dot product by sqrt(d): (q * k) / sqrt(d) restores unit variance and prevents softmax saturation.',
      fullText: '[ARXIV 2017-06-11] Stabilize dot-product attention at large head dimension d: Divide dot product by sqrt(d): (q * k) / sqrt(d) restores unit variance and prevents softmax saturation.',
      kind: 'breakthrough-synthesis',
    },
    {
      id: 's2',
      missionId: 'attention-1706',
      prompt: '[ARXIV 2017-06-11] Eliminate RNN sequential bottleneck:',
      completion: 'Pure parallel pairwise self-attention achieves O(1) path length in a single BLAS matrix multiply.',
      fullText: '[ARXIV 2017-06-11] Eliminate RNN sequential bottleneck: Pure parallel pairwise self-attention achieves O(1) path length in a single BLAS matrix multiply.',
      kind: 'derivation',
    },
  ],
  preferencePairs: [
    {
      id: 'p1',
      missionId: 'attention-1706',
      prompt: '[ARXIV 2017-06-11] Stabilize dot-product attention:',
      chosen: 'Formula: (q * k) / sqrt(d). Restores exact unit variance before softmax.',
      rejected: 'Formula: q * k. Unscaled dot products saturate softmax at large d.',
      source: 'on-policy-pruned',
      reason: 'Softmax saturates at d=512',
    },
  ],
  prmSteps: [],
  grpoPrompts: [],
};

describe('arXiv Travel WebGPU Prompt-Masked SFT + Exact Bradley-Terry DPO Engine', () => {
  it('tokenizes scientific expressions and tracks prompt completion boundaries', () => {
    const tok = buildTokenizer([SAMPLE_CORPUS.sequences[0].fullText]);
    const enc = encodePromptCompletion(tok, SAMPLE_CORPUS.sequences[0].prompt, SAMPLE_CORPUS.sequences[0].completion);
    expect(enc.ids[0]).toBe(tok.bosId);
    expect(enc.ids[enc.promptLen - 1]).toBe(tok.sepId);
    expect(enc.ids[enc.ids.length - 1]).toBe(tok.eosId);
  });

  it('decreases Prompt-Masked SFT + Exact DPO loss, generates inspected tokens, and round-trips checkpoints', async () => {
    const { model, metrics, transferEval } = await runBrowserTrainingSession({
      corpora: [SAMPLE_CORPUS],
      config: { steps: 18, learningRate: 0.04, dModel: 32, loraRank: 4, useDpo: true, dpoBeta: 0.3 },
      onStep: () => {},
    });

    expect(metrics).toHaveLength(18);
    expect(metrics[metrics.length - 1].trainLoss).toBeLessThan(metrics[0].trainLoss);
    expect(transferEval.beforeValPpl).toBeGreaterThan(0);

    const gen = model.generateWithInspection('[ARXIV 2017-06-11] Stabilize dot-product attention:', 10);
    expect(gen.inspections.length).toBeGreaterThan(0);
    expect(gen.inspections[0].topCandidates.length).toBeGreaterThan(0);

    const ckpt = model.serialize('arXiv-1706 LoRA', ['attention-1706'], metrics[metrics.length - 1].trainLoss);
    const reloaded = ScientificBrowserLM.deserialize(ckpt);
    const gen2 = reloaded.generateWithInspection('[ARXIV 2017-06-11] Stabilize dot-product attention:', 10);
    expect(gen2.text).toBe(gen.text);
  });
});
