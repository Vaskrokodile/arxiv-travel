import { createCipheriv, createDecipheriv, createHash, randomBytes } from 'node:crypto';
import type {
  DpoPreferencePair,
  GrpoPromptItem,
  MissionId,
  PrmStepExample,
  ReverseEngineeredPaper,
  TrainingCorpusBundle,
} from '../../../shared/types.js';
import { getMissionSeed } from '../data/missions-public.js';
import { SEALED_VAULTS, type SealedMissionVault } from '../data/vaults-sealed.js';
import { listHarvestedRollouts } from '../db.js';

interface EncryptedEnvelope {
  commitmentHash: string;
  ivHex: string;
  authTagHex: string;
  ciphertextHex: string;
}

const EPHEMERAL_DEV_KEY = randomBytes(32);
const sealedEnvelopes = new Map<string, EncryptedEnvelope>();

function getMasterKey(): Buffer {
  const envHex = process.env.VAULT_MASTER_SECRET?.trim();
  if (envHex && /^[0-9a-fA-F]{64}$/.test(envHex)) {
    return Buffer.from(envHex, 'hex');
  }
  return EPHEMERAL_DEV_KEY;
}

function encryptVault(vault: SealedMissionVault): EncryptedEnvelope {
  const plaintext = JSON.stringify(vault);
  const commitmentHash = createHash('sha256').update(plaintext).digest('hex');
  const iv = randomBytes(12);
  const cipher = createCipheriv('aes-256-gcm', getMasterKey(), iv);
  const encrypted = Buffer.concat([cipher.update(plaintext, 'utf8'), cipher.final()]);
  const authTag = cipher.getAuthTag();
  return {
    commitmentHash,
    ivHex: iv.toString('hex'),
    authTagHex: authTag.toString('hex'),
    ciphertextHex: encrypted.toString('hex'),
  };
}

export function getVaultCommitmentHash(missionId: MissionId): string {
  const existing = sealedEnvelopes.get(missionId);
  if (existing) return existing.commitmentHash;
  const vault = SEALED_VAULTS[missionId];
  if (!vault) return '0'.repeat(64);
  const env = encryptVault(vault);
  sealedEnvelopes.set(missionId, env);
  return env.commitmentHash;
}

function buildTrainingCorpus(vault: SealedMissionVault): TrainingCorpusBundle {
  const seed = getMissionSeed(vault.missionId);
  const cutoffYear = Number(vault.cutoffDate.slice(0, 4));
  const problemPrompt = `[ARXIV CUTOFF ${vault.cutoffDate}] ${seed?.codename ?? vault.paperTitle}: ${seed?.bottleneckStatement ?? vault.whyFieldWasStuck}`;

  const sequences: TrainingCorpusBundle['sequences'] = [
    {
      id: `${vault.missionId}-seq-leap`,
      missionId: vault.missionId,
      prompt: `${problemPrompt}\nDerive the core breakthrough formula and intuition:`,
      completion: `${vault.cognitiveLeapSummary}\nFormula: ${vault.canonicalExpression}\nDerivation: ${vault.canonicalProofText}`,
      fullText: `${problemPrompt}\nDerive the core breakthrough formula and intuition:\n${vault.cognitiveLeapSummary}\nFormula: ${vault.canonicalExpression}\nDerivation: ${vault.canonicalProofText}`,
      kind: 'breakthrough-synthesis',
    },
    ...vault.derivationSteps.map((s) => ({
      id: `${vault.missionId}-seq-step-${s.step}`,
      missionId: vault.missionId,
      prompt: `[ARXIV ${vault.cutoffDate}] Step ${s.step} — ${s.title}:`,
      completion: `${s.intuition} Formal justification: ${s.formalJustification} Equation: ${s.latex}`,
      fullText: `[ARXIV ${vault.cutoffDate}] Step ${s.step} — ${s.title}:\n${s.intuition} Formal justification: ${s.formalJustification} Equation: ${s.latex}`,
      kind: 'derivation' as const,
    })),
    {
      id: `${vault.missionId}-seq-ablation`,
      missionId: vault.missionId,
      prompt: `[ARXIV ${vault.cutoffDate}] Diagnose why contemporary baselines failed before ${vault.submittedDate}:`,
      completion: `${vault.whyFieldWasStuck} Resolved via ${vault.canonicalExpression} (${vault.impactMetrics.keyGain}).`,
      fullText: `[ARXIV ${vault.cutoffDate}] Diagnose why contemporary baselines failed before ${vault.submittedDate}:\n${vault.whyFieldWasStuck} Resolved via ${vault.canonicalExpression} (${vault.impactMetrics.keyGain}).`,
      kind: 'ablation-reasoning',
    },
  ];

  // Historical failed baselines -> DPO negatives
  const historicalPairs: DpoPreferencePair[] = vault.failedContemporaryBaselines.map((b, idx) => ({
    id: `${vault.missionId}-dpo-hist-${idx + 1}`,
    missionId: vault.missionId,
    prompt: problemPrompt,
    chosen: `Formula: ${vault.canonicalExpression}. ${vault.cognitiveLeapSummary}`,
    rejected: `Baseline (${b.name}, ${b.year}): ${b.rejectedExpression}. ${b.approach} Failure: ${b.failureMode}`,
    source: 'historical-baseline',
    reason: `${b.name} hit wall: ${b.quantitativeWall}`,
  }));

  // Harvested on-policy pruned tree-search branches -> Real On-Policy DPO negatives!
  const harvested = listHarvestedRollouts(vault.missionId, 6);
  const onPolicyPairs: DpoPreferencePair[] = harvested.map((h) => ({
    id: `${vault.missionId}-dpo-onpolicy-${h.id.slice(0, 8)}`,
    missionId: vault.missionId,
    prompt: h.prompt,
    chosen: `Formula: ${vault.canonicalExpression}. ${vault.canonicalProofText}`,
    rejected: h.rejectedText,
    source: 'on-policy-pruned',
    reason: `Pruned on-policy branch (${h.branchLabel}): ${h.failureReason}`,
  }));

  const prmSteps: PrmStepExample[] = [
    ...vault.derivationSteps.map((s) => ({
      id: `${vault.missionId}-prm-pos-${s.step}`,
      missionId: vault.missionId,
      stepIndex: s.step,
      stepText: `${s.title}: ${s.intuition} [${s.latex}]`,
      label: 'good' as const,
      score: 1.0,
      rationale: s.formalJustification,
    })),
    ...vault.failedContemporaryBaselines.map((b, idx) => ({
      id: `${vault.missionId}-prm-neg-${idx + 1}`,
      missionId: vault.missionId,
      stepIndex: idx + 1,
      stepText: `${b.name}: ${b.rejectedExpression} (${b.approach})`,
      label: 'bad' as const,
      score: 0.1,
      rationale: `${b.failureMode} (${b.quantitativeWall})`,
    })),
  ];

  const grpoPrompts: GrpoPromptItem[] = [
    {
      id: `${vault.missionId}-grpo-1`,
      missionId: vault.missionId,
      prompt: problemPrompt,
      referenceExpression: vault.canonicalExpression,
      cutoffDate: vault.cutoffDate,
    },
  ];

  return {
    missionId: vault.missionId,
    arxivId: vault.arxivId,
    cutoffYear,
    sequences,
    preferencePairs: [...historicalPairs, ...onPolicyPairs],
    prmSteps,
    grpoPrompts,
  };
}

/**
 * Decrypts the AES-256-GCM Reverse-Engineering Vault ONLY when the session is verified & unlocked.
 */
export function decryptReverseEngineeredPaper(missionId: MissionId, unlockedAt: string): ReverseEngineeredPaper {
  getVaultCommitmentHash(missionId);
  const env = sealedEnvelopes.get(missionId);
  if (!env) throw new Error(`No sealed vault for ${missionId}`);

  const decipher = createDecipheriv('aes-256-gcm', getMasterKey(), Buffer.from(env.ivHex, 'hex'));
  decipher.setAuthTag(Buffer.from(env.authTagHex, 'hex'));
  const plaintext = Buffer.concat([
    decipher.update(Buffer.from(env.ciphertextHex, 'hex')),
    decipher.final(),
  ]).toString('utf8');
  const vault = JSON.parse(plaintext) as SealedMissionVault;

  return {
    missionId: vault.missionId,
    arxivId: vault.arxivId,
    paperTitle: vault.paperTitle,
    authors: vault.authors,
    submittedDate: vault.submittedDate,
    vaultCommitmentHash: env.commitmentHash,
    decryptionNonce: env.ivHex,
    unlockedAt,
    cognitiveLeapSummary: vault.cognitiveLeapSummary,
    whyFieldWasStuck: vault.whyFieldWasStuck,
    canonicalEquationLatex: vault.canonicalEquationLatex,
    canonicalExpression: vault.canonicalExpression,
    derivationSteps: vault.derivationSteps,
    failedContemporaryBaselines: vault.failedContemporaryBaselines.map(({ rejectedExpression: _r, ...rest }) => rest),
    lineageGraph: vault.lineageGraph,
    impactMetrics: vault.impactMetrics,
    trainingCorpus: buildTrainingCorpus(vault),
  };
}
