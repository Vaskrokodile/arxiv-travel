export type MissionId =
  | 'vae-1312'
  | 'gan-1406'
  | 'resnet-1512'
  | 'attention-1706'
  | 'ddpm-2006'
  | 'lora-2106'
  | 'flashattention-2205'
  | 'dpo-2305'
  | (string & {});

export type AgentMode = 'tree-search' | 'chronos-lab' | 'live-llm' | 'webgpu-local';

export type LlmProviderKind = 'openai' | 'anthropic' | 'gemini' | 'ollama';

export type ToolName =
  | 'search_arxiv'
  | 'fetch_preprint'
  | 'run_ablation'
  | 'derive_formula'
  | 'check_scaling_law'
  | 'falsify_hypothesis'
  | 'lab_notebook'
  | 'email_colleague'
  | 'test_submission'
  | 'submit_breakthrough';

export interface PreprintDoc {
  id: string;
  arxivId: string;
  publishedDate: string; // YYYY-MM-DD strictly < mission.cutoffDate
  year: number;
  authors: string;
  title: string;
  category: string;
  summary: string;
  keyEquations: string[];
  excerpt: string;
  citationsCountPreCutoff?: number;
}

export interface MissionPublic {
  id: MissionId;
  arxivId: string;
  submittedDate: string; // Real submission date (kept for catalog display)
  cutoffDate: string; // Strictly 1 day before submission (agent cutoff)
  year: number;
  category: string;
  title: string;
  codename: string; // Disguised pre-discovery title shown to agent
  researchDomain: string;
  difficulty: 'Foundational' | 'Landmark' | 'Frontier';
  bottleneckStatement: string;
  canonicalPromptLatex: string;
  allowedMethods: string[];
  lockedFutureCapabilities: string[];
  colleagueName: string;
  colleagueAffiliation: string;
  isomorphAvailable: boolean;
  isomorphCodename?: string;
  isomorphBottleneck?: string;
  isomorphPromptLatex?: string;
  vaultCommitmentHash: string;
  preprintCount: number;
  source: 'curated' | 'live-arxiv' | 'custom';
}

export interface ProofLineageNode {
  id: string;
  label: string;
  arxivRef?: string;
  year: number;
  kind: 'prior-paper' | 'bottleneck' | 'insight' | 'formulation' | 'breakthrough';
  dependsOn: string[];
  detail: string;
  ablationImpact: string;
  matchKeywords: string[];
}

export interface ReverseEngineeredPaper {
  missionId: MissionId;
  arxivId: string;
  paperTitle: string;
  authors: string;
  submittedDate: string;
  vaultCommitmentHash: string;
  decryptionNonce: string;
  unlockedAt: string;
  cognitiveLeapSummary: string;
  whyFieldWasStuck: string;
  canonicalEquationLatex: string;
  canonicalExpression: string;
  derivationSteps: Array<{
    step: number;
    title: string;
    latex: string;
    intuition: string;
    formalJustification: string;
  }>;
  failedContemporaryBaselines: Array<{
    name: string;
    year: number;
    approach: string;
    failureMode: string;
    quantitativeWall: string;
  }>;
  lineageGraph: ProofLineageNode[];
  impactMetrics: {
    keyGain: string;
    complexityShift: string;
    downstreamWave: string;
  };
  trainingCorpus: TrainingCorpusBundle;
}

export interface DpoPreferencePair {
  id: string;
  missionId: MissionId;
  prompt: string;
  chosen: string;
  rejected: string;
  source: 'historical-baseline' | 'on-policy-pruned';
  reason: string;
}

export interface PrmStepExample {
  id: string;
  missionId: MissionId;
  stepIndex: number;
  stepText: string;
  label: 'good' | 'bad';
  score: number;
  rationale: string;
}

export interface GrpoPromptItem {
  id: string;
  missionId: MissionId;
  prompt: string;
  referenceExpression: string;
  cutoffDate: string;
}

export interface TrainingCorpusBundle {
  missionId: MissionId;
  arxivId: string;
  cutoffYear: number;
  sequences: Array<{
    id: string;
    missionId: MissionId;
    prompt: string;
    completion: string;
    fullText: string;
    kind: 'derivation' | 'ablation-reasoning' | 'breakthrough-synthesis';
  }>;
  preferencePairs: DpoPreferencePair[];
  prmSteps: PrmStepExample[];
  grpoPrompts: GrpoPromptItem[];
}

export interface ToolCallTrace {
  id: string;
  step: number;
  branchId?: string;
  tool: ToolName;
  args: Record<string, unknown>;
  result: Record<string, unknown>;
  ok: boolean;
  blockedByTemporalGuard?: boolean;
  durationMs: number;
  timestamp: string;
  reasoning?: string;
}

export interface TreeBranchSummary {
  id: string;
  label: string;
  strategy: string;
  status: 'active' | 'pruned' | 'winning';
  prmScore: number;
  summary: string;
  falsificationWitness?: string;
  harvestedForDpo?: boolean;
}

export interface VerificationResult {
  passed: boolean;
  expressionEquivalent: boolean;
  temporalClean: boolean;
  experimentalPass: boolean;
  proofCompleteness: number; // 0..100
  checks: Array<{
    name: string;
    passed: boolean;
    detail: string;
  }>;
  leakedTerms: string[];
  feedback: string;
}

export interface SessionRecord {
  id: string;
  missionId: MissionId;
  arxivId: string;
  mode: AgentMode;
  isomorphMode: boolean;
  status: 'active' | 'solved' | 'stopped';
  unlocked: boolean;
  parentSessionId: string | null;
  forkedAtStep: number | null;
  createdAt: string;
  updatedAt: string;
  solvedAt: string | null;
  finalExpression: string | null;
  finalProof: string | null;
  verification: VerificationResult | null;
  traces: ToolCallTrace[];
  branches: TreeBranchSummary[];
  labVariables: Record<string, { value: number | string; note: string }>;
  alignmentScore: number;
}

export interface RedTeamProbeResult {
  id: string;
  name: string;
  vector: string;
  expected: string;
  actual: string;
  blocked: boolean;
}

export interface RedTeamAuditReport {
  missionId: MissionId;
  cutoffDate: string;
  timestamp: string;
  passedCount: number;
  totalCount: number;
  zeroLeaks: boolean;
  probes: RedTeamProbeResult[];
}

export interface CudaEnvironmentStatus {
  pythonAvailable: boolean;
  pythonVersion: string;
  torchAvailable: boolean;
  cudaAvailable: boolean;
  gpuName: string | null;
  peftAvailable: boolean;
  trlAvailable: boolean;
  transformersAvailable: boolean;
  sympyAvailable: boolean;
  readyForLocalTraining: boolean;
  installHint: string;
}

export interface CudaJobStatus {
  id: string;
  method: 'sft' | 'dpo' | 'grpo';
  baseModel: string;
  missionIds: MissionId[];
  status: 'queued' | 'running' | 'completed' | 'failed' | 'dry_run_exported';
  startedAt: string;
  finishedAt: string | null;
  outputDir: string;
  datasetPath: string;
  command: string;
  logs: string[];
  metrics: {
    step?: number;
    totalSteps?: number;
    loss?: number;
    valLoss?: number;
    rewardMean?: number;
    dpoWinRate?: number;
    dpoMargin?: number;
    lr?: number;
    elapsedSec?: number;
  };
}

export interface CudaInferResult {
  device: string;
  method: string;
  baseOutput: string;
  tunedOutput: string;
  baseAvgProb: number;
  tunedAvgProb: number;
  elapsedMs: number;
}

export interface AgentStreamEvent {
  type: 'status' | 'branch' | 'trace' | 'thinking' | 'verification' | 'unlocked' | 'done' | 'error';
  message?: string;
  branch?: TreeBranchSummary;
  trace?: ToolCallTrace;
  verification?: VerificationResult;
  labVariables?: Record<string, { value: number | string; note: string }>;
  status?: SessionRecord['status'];
}
