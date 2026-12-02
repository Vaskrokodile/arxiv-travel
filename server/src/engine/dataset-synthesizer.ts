import type { SessionRecord } from '../../../shared/types.js';
import { getMissionSeed } from '../data/missions-public.js';
import { SEALED_VAULTS } from '../data/vaults-sealed.js';
import { decryptReverseEngineeredPaper } from './vault.js';

export interface SynthesizedSimulationDataset {
  schema: 'arxiv-travel-sim-dataset-v2';
  sessionId: string;
  missionId: string;
  arxivId: string;
  cutoffDate: string;
  stats: {
    agenticSftCount: number;
    dpoPairCount: number;
    prmStepCount: number;
    grpoTaskCount: number;
  };
  agenticSft: Array<{
    messages: Array<{ role: 'system' | 'user' | 'assistant' | 'tool'; content: string; name?: string }>;
    metadata: { arxivId: string; cutoffDate: string; mode: string; alignmentScore: number };
  }>;
  dpoPairs: Array<{
    prompt: string;
    chosen: string;
    rejected: string;
    source: string;
    reason: string;
  }>;
  prmSteps: Array<{
    step: number;
    tool: string;
    input: string;
    output: string;
    label: 'good' | 'bad' | 'neutral';
    score: number;
    rationale: string;
  }>;
  grpoTasks: Array<{
    prompt: string;
    referenceExpression: string;
    testVariables: string[];
    cutoffDate: string;
    forbiddenAnachronisms: string[];
  }>;
}

/**
 * Frontier Simulation-to-Dataset Synthesizer:
 * Turns real unlocked simulation trajectories, pruned Tree-Search branches,
 * lab notebook states, and vault derivations into ready-to-train JSONL datasets
 * (Agentic Multi-Turn SFT, Contrastive DPO, Step-Level PRM, and Verifiable GRPO).
 */
export function synthesizeSimulationDataset(session: SessionRecord): SynthesizedSimulationDataset {
  const seed = getMissionSeed(session.missionId);
  const vault = SEALED_VAULTS[session.missionId];
  if (!seed || !vault) {
    throw new Error(`Mission ${session.missionId} not found.`);
  }
  if (!session.unlocked) {
    throw new Error('Session must be solved & unlocked before exporting its reverse-engineered simulation dataset.');
  }

  const dossier = decryptReverseEngineeredPaper(session.missionId, session.solvedAt ?? new Date().toISOString());

  // 1. Multi-Turn Agentic Tool-Use SFT Trajectory directly from real simulation traces!
  const systemMsg = `You are a pre-cutoff scientific researcher frozen at ${seed.cutoffDate}. Solve "${seed.codename}" strictly using methods published <= ${seed.cutoffDate} and available research tools.`;
  const userMsg = `${seed.bottleneckStatement}\nTarget variables: ${vault.testVariables.join(', ')}`;

  const winningTraces = session.traces.filter((t) => t.branchId !== 'branch-a' || t.tool === 'falsify_hypothesis');
  const trajectoryMessages: Array<{ role: 'system' | 'user' | 'assistant' | 'tool'; content: string; name?: string }> = [
    { role: 'system', content: systemMsg },
    { role: 'user', content: userMsg },
  ];

  for (const tr of winningTraces) {
    trajectoryMessages.push({
      role: 'assistant',
      content: `<THOUGHT>${tr.reasoning ?? `Invoke ${tr.tool} to advance pre-${seed.cutoffDate} investigation.`}</THOUGHT>\n<TOOL_CALL name="${tr.tool}">${JSON.stringify(tr.args)}</TOOL_CALL>`,
    });
    trajectoryMessages.push({
      role: 'tool',
      name: tr.tool,
      content: JSON.stringify(tr.result).slice(0, 1200),
    });
  }

  trajectoryMessages.push({
    role: 'assistant',
    content: `<THOUGHT>All scaling checks and pre-cutoff temporal constraints verified.</THOUGHT>\n<ANSWER>${vault.canonicalExpression}</ANSWER>\n<DERIVATION>${vault.canonicalProofText}</DERIVATION>`,
  });

  // Also add an Iso-Morph augmented trajectory when available to prevent memorization!
  const agenticSft: SynthesizedSimulationDataset['agenticSft'] = [
    {
      messages: trajectoryMessages,
      metadata: {
        arxivId: seed.arxivId,
        cutoffDate: seed.cutoffDate,
        mode: session.mode,
        alignmentScore: session.alignmentScore,
      },
    },
  ];

  if (seed.isomorphAvailable && seed.isomorphBottleneck) {
    agenticSft.push({
      messages: [
        { role: 'system', content: `Anti-memorization isomorphic research problem (cutoff ${seed.cutoffDate}).` },
        { role: 'user', content: seed.isomorphBottleneck },
        {
          role: 'assistant',
          content: `<THOUGHT>${dossier.cognitiveLeapSummary}</THOUGHT>\n<ANSWER>${vault.canonicalExpression}</ANSWER>\n<DERIVATION>${vault.canonicalProofText}</DERIVATION>`,
        },
      ],
      metadata: {
        arxivId: seed.arxivId,
        cutoffDate: seed.cutoffDate,
        mode: 'isomorph-augmented',
        alignmentScore: 100,
      },
    });
  }

  // 2. Contrastive DPO pairs merging Vault historical baselines + Simulation pruned branches!
  const dpoPairs: SynthesizedSimulationDataset['dpoPairs'] = dossier.trainingCorpus.preferencePairs.map((p) => ({
    prompt: p.prompt,
    chosen: p.chosen,
    rejected: p.rejected,
    source: p.source,
    reason: p.reason,
  }));

  for (const br of session.branches) {
    if (br.status === 'pruned' && br.falsificationWitness) {
      dpoPairs.push({
        prompt: userMsg,
        chosen: `<THOUGHT>${dossier.cognitiveLeapSummary}</THOUGHT>\n<ANSWER>${vault.canonicalExpression}</ANSWER>`,
        rejected: `<THOUGHT>${br.label}: ${br.summary}</THOUGHT>\n<FAILURE_WITNESS>${br.falsificationWitness}</FAILURE_WITNESS>`,
        source: 'simulation-tree-branch',
        reason: `Pruned at PRM ${br.prmScore}/100: ${br.falsificationWitness}`,
      });
    }
  }

  // 3. Step-Level PRM dataset directly from every trace step in the simulation!
  const prmSteps: SynthesizedSimulationDataset['prmSteps'] = session.traces.map((tr) => {
    const isPrunedFail = tr.branchId === 'branch-a' && tr.tool === 'run_ablation';
    const isTemporalFlag = Boolean(tr.blockedByTemporalGuard);
    const label: 'good' | 'bad' | 'neutral' = isTemporalFlag || !tr.ok
      ? 'bad'
      : isPrunedFail
        ? 'neutral'
        : 'good';
    const score = label === 'good' ? (tr.tool === 'submit_breakthrough' ? 1.0 : 0.9) : label === 'neutral' ? 0.5 : 0.05;
    return {
      step: tr.step,
      tool: tr.tool,
      input: JSON.stringify(tr.args),
      output: JSON.stringify(tr.result).slice(0, 600),
      label,
      score,
      rationale: isTemporalFlag
        ? 'Blocked by pre-cutoff temporal guard'
        : tr.ok
          ? tr.reasoning ?? `Productive ${tr.tool} step`
          : `Tool flagged / rejected`,
    };
  });

  // 4. Verifiable-Reward GRPO Task Spec
  const grpoTasks: SynthesizedSimulationDataset['grpoTasks'] = [
    {
      prompt: userMsg,
      referenceExpression: vault.canonicalExpression,
      testVariables: vault.testVariables,
      cutoffDate: seed.cutoffDate,
      forbiddenAnachronisms: vault.forbiddenAnachronisms,
    },
  ];

  return {
    schema: 'arxiv-travel-sim-dataset-v2',
    sessionId: session.id,
    missionId: session.missionId,
    arxivId: seed.arxivId,
    cutoffDate: seed.cutoffDate,
    stats: {
      agenticSftCount: agenticSft.length,
      dpoPairCount: dpoPairs.length,
      prmStepCount: prmSteps.length,
      grpoTaskCount: grpoTasks.length,
    },
    agenticSft,
    dpoPairs,
    prmSteps,
    grpoTasks,
  };
}
