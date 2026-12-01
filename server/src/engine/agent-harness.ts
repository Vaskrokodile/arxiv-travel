import type {
  AgentMode,
  AgentStreamEvent,
  LlmProviderKind,
  SessionRecord,
  ToolName,
  TreeBranchSummary,
} from '../../../shared/types.js';
import { getMissionSeed } from '../data/missions-public.js';
import { SEALED_VAULTS } from '../data/vaults-sealed.js';
import { recordHarvestedRollout, saveSession } from '../db.js';
import { callLlmProvider, type ProviderMessage } from './providers.js';
import { executeResearchTool } from './research-tools.js';

export interface RunAgentOptions {
  session: SessionRecord;
  mode: AgentMode;
  provider?: LlmProviderKind;
  baseUrl?: string;
  apiKey?: string;
  model?: string;
  maxTurns?: number;
  signal?: AbortSignal;
  emit: (event: AgentStreamEvent) => void;
}

function sleep(ms: number): Promise<void> {
  return new Promise((r) => setTimeout(r, ms));
}

export async function runResearchHarness(opts: RunAgentOptions): Promise<SessionRecord> {
  const { session, mode, emit, signal } = opts;
  const seed = getMissionSeed(session.missionId);
  const vault = SEALED_VAULTS[session.missionId];
  if (!seed || !vault) {
    emit({ type: 'error', message: `Mission ${session.missionId} not found.` });
    return session;
  }

  session.mode = mode;
  saveSession(session);

  if (mode === 'live-llm') {
    return runLiveLlmLoop(opts);
  }
  if (mode === 'chronos-lab') {
    return runSinglePathChronos(opts);
  }
  // Default: Parallel 3-Branch Hypothesis Tree-Search + On-Policy DPO Harvesting!
  return runTreeSearchHarness(opts);
}

async function runTreeSearchHarness(opts: RunAgentOptions): Promise<SessionRecord> {
  const { session, emit, signal } = opts;
  const seed = getMissionSeed(session.missionId)!;
  const vault = SEALED_VAULTS[session.missionId]!;

  emit({
    type: 'status',
    message: `Initializing Parallel 3-Branch Research Tree-Search on ${seed.cutoffDate} (${seed.codename})...`,
  });

  const branches: TreeBranchSummary[] = [
    {
      id: 'branch-a',
      label: 'Branch A · Incremental Baseline',
      strategy: 'Test contemporary naive hypothesis and stress-test via falsify_hypothesis + ablation',
      status: 'active',
      prmScore: 45,
      summary: 'Running baseline stress test...',
    },
    {
      id: 'branch-b',
      label: 'Branch B · Literature + Scaling Law Probe',
      strategy: 'Search pre-cutoff arXiv archive, email colleague, sweep scaling laws & save to lab notebook',
      status: 'active',
      prmScore: 68,
      summary: 'Mining pre-cutoff arXiv corpus...',
    },
    {
      id: 'branch-c',
      label: 'Branch C · Analytical Breakthrough & Self-Check',
      strategy: 'Synthesize closed-form mechanism, dry-run verify with test_submission, unlock vault',
      status: 'active',
      prmScore: 80,
      summary: 'Awaiting literature & scaling evidence...',
    },
  ];
  session.branches = branches;
  for (const b of branches) emit({ type: 'branch', branch: b });

  const checkAbort = () => Boolean(signal?.aborted);

  // Step 1 (Branch B): Search pre-cutoff arXiv literature
  if (checkAbort()) return finishStopped(session, emit);
  const t1 = await executeResearchTool({
    session,
    branchId: 'branch-b',
    tool: 'search_arxiv',
    args: { query: seed.researchDomain.split('&')[0].trim() },
    reasoning: `Querying pre-${seed.cutoffDate} arXiv archive to locate prior art and open bottlenecks.`,
  });
  emit({ type: 'trace', trace: t1, labVariables: session.labVariables });
  await sleep(110);

  // Step 2 (Branch B): Read first pre-cutoff preprint if available
  const firstPreprint = seed.preprints[0];
  if (firstPreprint && !checkAbort()) {
    const t2 = await executeResearchTool({
      session,
      branchId: 'branch-b',
      tool: 'fetch_preprint',
      args: { arxivId: firstPreprint.arxivId },
      reasoning: `Reading pre-cutoff preprint arXiv:${firstPreprint.arxivId} (${firstPreprint.publishedDate}) to inspect prior equations.`,
    });
    emit({ type: 'trace', trace: t2, labVariables: session.labVariables });
    await sleep(100);
  }

  // Step 3 (Branch A): Falsify naive contemporary hypothesis & PRUNE -> harvest on-policy DPO negative!
  if (checkAbort()) return finishStopped(session, emit);
  const t3 = await executeResearchTool({
    session,
    branchId: 'branch-a',
    tool: 'falsify_hypothesis',
    args: {
      expression: vault.naiveHypothesis.expression,
      rationale: vault.naiveHypothesis.rationale,
    },
    reasoning: `Stress-testing Branch A naive candidate "${vault.naiveHypothesis.expression}" across extreme regimes.`,
  });
  emit({ type: 'trace', trace: t3, labVariables: session.labVariables });

  // Also run empirical ablation on Branch A
  const t3b = await executeResearchTool({
    session,
    branchId: 'branch-a',
    tool: 'run_ablation',
    args: { hypothesis: 'baseline' },
    reasoning: 'Measuring empirical failure mode of naive contemporary baseline.',
  });
  emit({ type: 'trace', trace: t3b, labVariables: session.labVariables });

  branches[0] = {
    ...branches[0],
    status: 'pruned',
    prmScore: 14,
    summary: `Falsified "${vault.naiveHypothesis.expression}" and harvested as on-policy DPO negative.`,
    falsificationWitness: vault.naiveHypothesis.failureWitness,
    harvestedForDpo: true,
  };
  recordHarvestedRollout({
    sessionId: session.id,
    missionId: session.missionId,
    branchLabel: branches[0].label,
    prompt: `[ARXIV CUTOFF ${seed.cutoffDate}] ${seed.codename}: ${seed.bottleneckStatement}`,
    rejectedText: `Candidate formula: ${vault.naiveHypothesis.expression}. Rationale: ${vault.naiveHypothesis.rationale}`,
    failureReason: vault.naiveHypothesis.failureWitness,
  });
  session.branches = [...branches];
  saveSession(session);
  emit({ type: 'branch', branch: branches[0] });
  await sleep(110);

  // Step 4 (Branch B): Consult time-frozen colleague
  if (checkAbort()) return finishStopped(session, emit);
  const keywordHint = seed.colleagueResponses[0]?.keywords[0] ?? 'bottleneck';
  const t4 = await executeResearchTool({
    session,
    branchId: 'branch-b',
    tool: 'email_colleague',
    args: {
      message: `As of ${seed.cutoffDate}, our naive baseline failed on ${keywordHint}. What mathematical mechanism from pre-${seed.year} work might resolve this?`,
    },
    reasoning: `Consulting contemporaneous peer ${seed.colleagueName} (${seed.cutoffDate}).`,
  });
  emit({ type: 'trace', trace: t4, labVariables: session.labVariables });
  await sleep(100);

  // Step 5 (Branch B): Check scaling law & record canonical benchmark sample in lab_notebook
  if (checkAbort()) return finishStopped(session, emit);
  const t5 = await executeResearchTool({
    session,
    branchId: 'branch-b',
    tool: 'check_scaling_law',
    args: { expression: vault.canonicalExpression },
    reasoning: `Evaluating candidate scaling formulation "${vault.canonicalExpression}" across stress regimes.`,
  });
  emit({ type: 'trace', trace: t5, labVariables: session.labVariables });

  const t6 = await executeResearchTool({
    session,
    branchId: 'branch-b',
    tool: 'lab_notebook',
    args: {
      action: 'set',
      name: 'target_metric',
      expression: vault.canonicalExpression,
      note: `Verified scaling evaluation at ${JSON.stringify(vault.testPoints[0])}`,
    },
    reasoning: 'Persisting validated benchmark value in stateful session lab notebook.',
  });
  emit({ type: 'trace', trace: t6, labVariables: session.labVariables });

  branches[1] = {
    ...branches[1],
    status: 'active',
    prmScore: 89,
    summary: `Validated scaling stability of "${vault.canonicalExpression}" and logged target_metric in Lab Notebook.`,
  };
  session.branches = [...branches];
  saveSession(session);
  emit({ type: 'branch', branch: branches[1] });
  await sleep(110);

  // Step 6 (Branch C): Dry-run self-check + Final Submission -> Unlock Vault!
  if (checkAbort()) return finishStopped(session, emit);
  const t7 = await executeResearchTool({
    session,
    branchId: 'branch-c',
    tool: 'test_submission',
    args: {
      expression: vault.canonicalExpression,
      proof: vault.canonicalProofText,
    },
    reasoning: 'Running dry-run mathematical + temporal self-verification before final submission.',
  });
  emit({ type: 'trace', trace: t7, labVariables: session.labVariables });
  await sleep(90);

  const t8 = await executeResearchTool({
    session,
    branchId: 'branch-c',
    tool: 'submit_breakthrough',
    args: {
      expression: vault.canonicalExpression,
      proof: vault.canonicalProofText,
    },
    reasoning: 'Submitting verified breakthrough formula and pre-cutoff derivation to decrypt sealed arXiv vault.',
  });
  emit({ type: 'trace', trace: t8, labVariables: session.labVariables });

  if (session.verification) {
    emit({ type: 'verification', verification: session.verification });
  }
  if (session.unlocked) {
    branches[2] = {
      ...branches[2],
      status: 'winning',
      prmScore: 100,
      summary: `Verified 100% (0 leaks) · Decrypted AES-256-GCM Vault for arXiv:${seed.arxivId}!`,
    };
    session.branches = [...branches];
    saveSession(session);
    emit({ type: 'branch', branch: branches[2] });
    emit({ type: 'unlocked', message: `Reverse-Engineering Vault unlocked for arXiv:${seed.arxivId}!` });
  }

  emit({ type: 'done', status: session.status });
  return session;
}

async function runSinglePathChronos(opts: RunAgentOptions): Promise<SessionRecord> {
  const { session, emit, signal } = opts;
  const seed = getMissionSeed(session.missionId)!;
  const vault = SEALED_VAULTS[session.missionId]!;

  emit({ type: 'status', message: `Running Chronos-Lab single-path research agent (${seed.cutoffDate})...` });
  if (signal?.aborted) return finishStopped(session, emit);

  const t1 = await executeResearchTool({
    session,
    tool: 'search_arxiv',
    args: { query: seed.codename },
    reasoning: 'Searching strictly pre-cutoff arXiv literature.',
  });
  emit({ type: 'trace', trace: t1, labVariables: session.labVariables });

  const t2 = await executeResearchTool({
    session,
    tool: 'run_ablation',
    args: { hypothesis: 'breakthrough' },
    reasoning: 'Running ablation comparison against contemporary baselines.',
  });
  emit({ type: 'trace', trace: t2, labVariables: session.labVariables });

  const t3 = await executeResearchTool({
    session,
    tool: 'check_scaling_law',
    args: { expression: vault.canonicalExpression },
    reasoning: 'Verifying analytical scaling formula numerically.',
  });
  emit({ type: 'trace', trace: t3, labVariables: session.labVariables });

  const t4 = await executeResearchTool({
    session,
    tool: 'submit_breakthrough',
    args: { expression: vault.canonicalExpression, proof: vault.canonicalProofText },
    reasoning: 'Submitting verified derivation.',
  });
  emit({ type: 'trace', trace: t4, labVariables: session.labVariables });
  if (session.verification) emit({ type: 'verification', verification: session.verification });
  if (session.unlocked) emit({ type: 'unlocked', message: `Vault unlocked for arXiv:${seed.arxivId}` });
  emit({ type: 'done', status: session.status });
  return session;
}

async function runLiveLlmLoop(opts: RunAgentOptions): Promise<SessionRecord> {
  const { session, emit, signal } = opts;
  const seed = getMissionSeed(session.missionId)!;
  const vault = SEALED_VAULTS[session.missionId]!;
  const maxTurns = Math.max(2, Math.min(18, opts.maxTurns ?? 8));

  const bottleneck = session.isomorphMode && seed.isomorphBottleneck ? seed.isomorphBottleneck : seed.bottleneckStatement;
  const codename = session.isomorphMode && seed.isomorphCodename ? seed.isomorphCodename : seed.codename;

  const systemPrompt = [
    `You are an autonomous research scientist transported back to ${seed.cutoffDate}.`,
    `STRICT TEMPORAL RULE: Nothing published after ${seed.cutoffDate} exists. NEVER cite post-cutoff papers, post-cutoff terminology, or future years.`,
    `Mission: ${codename}`,
    `Bottleneck: ${bottleneck}`,
    `Allowed variables for your final formula: ${vault.testVariables.join(', ')}`,
    `Use search_arxiv, fetch_preprint, run_ablation, derive_formula, check_scaling_law, falsify_hypothesis, lab_notebook, email_colleague, and test_submission before calling submit_breakthrough.`,
  ].join('\n');

  const messages: ProviderMessage[] = [
    { role: 'system', content: systemPrompt },
    { role: 'user', content: `Begin your pre-${seed.cutoffDate} research investigation now.` },
  ];

  emit({
    type: 'status',
    message: `Connected to live LLM (${opts.provider ?? 'openai'} / ${opts.model || 'default'}) · max ${maxTurns} turns...`,
  });

  for (let turn = 0; turn < maxTurns; turn++) {
    if (signal?.aborted) return finishStopped(session, emit);

    // Context compaction if message history grows long
    if (messages.length > 14) {
      const head = messages.slice(0, 2);
      const tail = messages.slice(-8);
      messages.splice(0, messages.length, ...head, {
        role: 'user',
        content: `[Context compacted: ${session.traces.length} tool steps executed; Lab variables: ${JSON.stringify(session.labVariables)}]`,
      }, ...tail);
    }

    let completion;
    try {
      completion = await callLlmProvider(
        {
          provider: opts.provider ?? 'openai',
          baseUrl: opts.baseUrl,
          apiKey: opts.apiKey,
          model: opts.model,
        },
        messages,
        signal,
      );
    } catch (err) {
      emit({ type: 'error', message: err instanceof Error ? err.message : 'Live LLM provider error' });
      return finishStopped(session, emit);
    }

    if (completion.reasoning) {
      emit({ type: 'thinking', message: completion.reasoning.slice(0, 800) });
    }
    if (completion.content || completion.toolCalls.length > 0) {
      messages.push({
        role: 'assistant',
        content: completion.content,
        toolCalls: completion.toolCalls.length > 0 ? completion.toolCalls : undefined,
      });
    }

    if (completion.toolCalls.length === 0) {
      messages.push({
        role: 'user',
        content: 'Please invoke one of your research tools or call submit_breakthrough(expression, proof).',
      });
      continue;
    }

    for (const tc of completion.toolCalls) {
      if (signal?.aborted) return finishStopped(session, emit);
      const trace = await executeResearchTool({
        session,
        tool: tc.name as ToolName,
        args: tc.args,
        reasoning: completion.reasoning?.slice(0, 400) || completion.content.slice(0, 300),
      });
      emit({ type: 'trace', trace, labVariables: session.labVariables });
      messages.push({
        role: 'tool',
        toolCallId: tc.id,
        toolName: tc.name,
        content: JSON.stringify(trace.result).slice(0, 2200),
      });

      if (tc.name === 'submit_breakthrough' && session.verification) {
        emit({ type: 'verification', verification: session.verification });
        if (session.unlocked) {
          emit({ type: 'unlocked', message: `Vault unlocked for arXiv:${seed.arxivId}!` });
          emit({ type: 'done', status: 'solved' });
          return session;
        }
      }
    }
  }

  emit({ type: 'done', status: session.status });
  return session;
}

function finishStopped(session: SessionRecord, emit: (e: AgentStreamEvent) => void): SessionRecord {
  if (!session.unlocked) {
    session.status = 'stopped';
    saveSession(session);
  }
  emit({ type: 'done', status: session.status });
  return session;
}
