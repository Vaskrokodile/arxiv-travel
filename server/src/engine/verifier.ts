import type { MissionId, ToolCallTrace, VerificationResult } from '../../../shared/types.js';
import { SEALED_VAULTS } from '../data/vaults-sealed.js';
import { areExpressionsEquivalent } from './math-eval.js';
import { scanForTemporalLeaks } from './temporal-guard.js';

export function verifyBreakthroughSubmission(params: {
  missionId: MissionId;
  expression: string;
  proof: string;
}): VerificationResult {
  const vault = SEALED_VAULTS[params.missionId];
  if (!vault) {
    return {
      passed: false,
      expressionEquivalent: false,
      temporalClean: false,
      experimentalPass: false,
      proofCompleteness: 0,
      checks: [{ name: 'Mission Lookup', passed: false, detail: 'Mission vault not found.' }],
      leakedTerms: [],
      feedback: 'Unknown mission ID.',
    };
  }

  // 1. Deterministic symbolic/numeric equivalence across randomized test grid
  const eqCheck = areExpressionsEquivalent(params.expression, vault.canonicalExpression, vault.testPoints);

  // 2. Strict pre-cutoff temporal integrity scan
  const leakCheck = scanForTemporalLeaks(params.missionId, `${params.expression}\n${params.proof}`);

  // 3. Conceptual derivation completeness check
  const proofLower = params.proof.toLowerCase();
  const conceptHits = vault.requiredConcepts.map((c) => ({
    name: c.name,
    hit: c.keywords.some((kw) => proofLower.includes(kw.toLowerCase())),
  }));
  const matchedConcepts = conceptHits.filter((c) => c.hit).length;
  const conceptRatio = vault.requiredConcepts.length > 0 ? matchedConcepts / vault.requiredConcepts.length : 1;
  const proofLengthOk = params.proof.trim().length >= 80;
  const proofCompleteness = Math.round(
    (eqCheck.equivalent ? 40 : 0) + conceptRatio * 45 + (proofLengthOk ? 15 : 0),
  );
  const experimentalPass = eqCheck.equivalent && matchedConcepts >= Math.max(1, vault.requiredConcepts.length - 1);

  const checks = [
    {
      name: 'Mathematical Formula Equivalence',
      passed: eqCheck.equivalent,
      detail: eqCheck.detail,
    },
    {
      name: 'Pre-Cutoff Temporal Integrity (Zero Leaks)',
      passed: leakCheck.clean,
      detail: leakCheck.reason,
    },
    {
      name: 'Conceptual Derivation Coverage',
      passed: matchedConcepts >= Math.max(1, vault.requiredConcepts.length - 1),
      detail: `${matchedConcepts}/${vault.requiredConcepts.length} core concepts present (${conceptHits
        .map((c) => `${c.hit ? '✓' : '✗'} ${c.name}`)
        .join(', ')}).`,
    },
    {
      name: 'Derivation Rigor & Completeness',
      passed: proofLengthOk,
      detail: proofLengthOk
        ? `Substantive derivation provided (${params.proof.trim().length} chars).`
        : 'Derivation too brief (minimum 80 characters required).',
    },
  ];

  const passed = checks.every((c) => c.passed);

  return {
    passed,
    expressionEquivalent: eqCheck.equivalent,
    temporalClean: leakCheck.clean,
    experimentalPass,
    proofCompleteness,
    checks,
    leakedTerms: leakCheck.leakedTerms,
    feedback: passed
      ? `BREAKTHROUGH VERIFIED (${proofCompleteness}% rigor, 0 temporal leaks). Decrypting sealed Reverse-Engineering Vault for arXiv:${vault.arxivId}.`
      : `Submission rejected: ${checks
          .filter((c) => !c.passed)
          .map((c) => `${c.name}: ${c.detail}`)
          .join(' | ')}`,
  };
}

export function computeLineageAlignment(missionId: MissionId, traces: ToolCallTrace[], finalProof: string): number {
  const vault = SEALED_VAULTS[missionId];
  if (!vault || vault.lineageGraph.length === 0) return 0;
  const corpus = [
    finalProof,
    ...traces.map((t) => `${t.tool} ${JSON.stringify(t.args)} ${JSON.stringify(t.result)} ${t.reasoning ?? ''}`),
  ]
    .join(' ')
    .toLowerCase();

  let matched = 0;
  for (const node of vault.lineageGraph) {
    if (node.matchKeywords.some((kw) => corpus.includes(kw.toLowerCase()))) {
      matched++;
    }
  }
  return Math.round((matched / vault.lineageGraph.length) * 100);
}
