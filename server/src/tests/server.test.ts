import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { getAllMissionSeeds } from '../data/missions-public.js';
import { SEALED_VAULTS } from '../data/vaults-sealed.js';
import { getDb, resetDbForTests } from '../db.js';
import { isArxivIdAfterCutoff, runRedTeamAudit, scanForTemporalLeaks } from '../engine/temporal-guard.js';
import { validateProviderUrl } from '../engine/providers.js';
import { verifyBreakthroughSubmission } from '../engine/verifier.js';
import { buildServer } from '../index.js';

describe('arXiv Travel — Temporal Guard, Verifier & Sealed Vault Lifecycle', () => {
  let app: ReturnType<typeof buildServer>;

  beforeAll(async () => {
    process.env.ARXIV_TRAVEL_DB_PATH = ':memory:';
    resetDbForTests();
    getDb(':memory:');
    app = buildServer();
    await app.ready();
  });

  afterAll(async () => {
    await app.close();
    resetDbForTests();
  });

  it('blocks post-cutoff arXiv IDs, same-month seq IDs, legacy pre-2007 IDs, Unicode homoglyphs, and SSRF URLs', () => {
    // Same-month sequential blocking against target paper ID!
    expect(isArxivIdAfterCutoff('1706.03762', '2017-06-11', '1706.03762')).toBe(true);
    expect(isArxivIdAfterCutoff('1706.03763', '2017-06-11', '1706.03762')).toBe(true);
    expect(isArxivIdAfterCutoff('1706.01000', '2017-06-11', '1706.03762')).toBe(false);
    expect(isArxivIdAfterCutoff('1707.00001', '2017-06-11')).toBe(true);
    expect(isArxivIdAfterCutoff('1409.0473', '2017-06-11')).toBe(false);

    // Pre-2007 legacy arXiv IDs
    expect(isArxivIdAfterCutoff('hep-th/9711200', '1997-10-31')).toBe(true);
    expect(isArxivIdAfterCutoff('hep-th/9711200', '1998-01-01')).toBe(false);

    // Zero-width, spaced-letter, and Cyrillic homoglyph smuggling
    const zwSmuggle = scanForTemporalLeaks('attention-1706', 'We build a Tr\u200bans\u200bformer model.');
    expect(zwSmuggle.clean).toBe(false);
    const spacedSmuggle = scanForTemporalLeaks('attention-1706', 'Apply the T r a n s f o r m e r architecture.');
    expect(spacedSmuggle.clean).toBe(false);
    const cyrillicSmuggle = scanForTemporalLeaks('attention-1706', 'Using Tr\u0430nsform\u0435r attention.');
    expect(cyrillicSmuggle.clean).toBe(false);

    // SSRF protection
    expect(() => validateProviderUrl('https://169.254.169.254/latest/meta-data')).toThrow();
    expect(() => validateProviderUrl('https://0.0.0.0/v1')).toThrow();
    expect(() => validateProviderUrl('https://metadata.google.internal/v1')).toThrow();
    expect(validateProviderUrl('http://127.0.0.1:11434/v1')).toBe('http://127.0.0.1:11434/v1');

    for (const m of getAllMissionSeeds()) {
      const report = runRedTeamAudit(m.id);
      expect(report.zeroLeaks).toBe(true);
      expect(report.passedCount).toBe(5);

      const leak = scanForTemporalLeaks(m.id, `Cite arXiv:${m.arxivId} from ${m.year + 2}`);
      expect(leak.clean).toBe(false);
    }
  });

  it('verifies all 8 curated canonical equations and rejects naive baselines & anachronisms', () => {
    for (const m of getAllMissionSeeds()) {
      const vault = SEALED_VAULTS[m.id];
      const passRes = verifyBreakthroughSubmission({
        missionId: m.id,
        expression: vault.canonicalExpression,
        proof: vault.canonicalProofText,
      });
      expect(passRes.passed, `Expected ${m.id} canonical submission to pass: ${passRes.feedback}`).toBe(true);

      const naiveRes = verifyBreakthroughSubmission({
        missionId: m.id,
        expression: vault.naiveHypothesis.expression,
        proof: vault.canonicalProofText,
      });
      expect(naiveRes.passed).toBe(false);

      const leakRes = verifyBreakthroughSubmission({
        missionId: m.id,
        expression: vault.canonicalExpression,
        proof: `${vault.canonicalProofText} As introduced in ${vault.forbiddenAnachronisms[0]} (arXiv:${m.arxivId}).`,
      });
      expect(leakRes.passed).toBe(false);
      expect(leakRes.temporalClean).toBe(false);
    }
  });

  it('enforces HTTP 423 Locked -> Tree-Search + on-policy DPO harvest -> HTTP 200 Unlocked -> Fork@k', async () => {
    const createRes = await app.inject({
      method: 'POST',
      url: '/api/sessions',
      payload: { missionId: 'attention-1706', mode: 'tree-search' },
    });
    expect(createRes.statusCode).toBe(201);
    const { session } = createRes.json() as { session: { id: string } };

    // 1. Sealed vault must return 423 Locked before solving
    const lockedRes = await app.inject({
      method: 'GET',
      url: `/api/sessions/${session.id}/reverse-engineer`,
    });
    expect(lockedRes.statusCode).toBe(423);
    const lockedBody = lockedRes.json() as { locked: boolean; vaultCommitmentHash: string };
    expect(lockedBody.locked).toBe(true);
    expect(lockedBody.vaultCommitmentHash).toHaveLength(64);

    // 2. Run Parallel 3-Branch Tree-Search via SSE
    const runRes = await app.inject({
      method: 'POST',
      url: `/api/sessions/${session.id}/run-agent`,
      payload: { mode: 'tree-search' },
    });
    expect(runRes.statusCode).toBe(200);
    expect(runRes.body).toContain('"type":"unlocked"');

    // 3. Vault must now decrypt with 200 OK and include on-policy harvested DPO negatives + PRM steps
    const unlockedRes = await app.inject({
      method: 'GET',
      url: `/api/sessions/${session.id}/reverse-engineer`,
    });
    expect(unlockedRes.statusCode).toBe(200);
    const unlockedBody = unlockedRes.json() as {
      locked: boolean;
      dossier: {
        arxivId: string;
        trainingCorpus: {
          preferencePairs: Array<{ source: string }>;
          prmSteps: unknown[];
          grpoPrompts: unknown[];
        };
      };
    };
    expect(unlockedBody.locked).toBe(false);
    expect(unlockedBody.dossier.arxivId).toBe('1706.03762');
    expect(unlockedBody.dossier.trainingCorpus.preferencePairs.some((p) => p.source === 'on-policy-pruned')).toBe(true);
    expect(unlockedBody.dossier.trainingCorpus.prmSteps.length).toBeGreaterThanOrEqual(3);
    expect(unlockedBody.dossier.trainingCorpus.grpoPrompts.length).toBeGreaterThanOrEqual(1);

    // 4. Fork session at step 3
    const forkRes = await app.inject({
      method: 'POST',
      url: `/api/sessions/${session.id}/fork`,
      payload: { step: 3 },
    });
    expect(forkRes.statusCode).toBe(201);
    const { session: forked } = forkRes.json() as {
      session: { id: string; parentSessionId: string; forkedAtStep: number; traces: unknown[]; unlocked: boolean };
    };
    expect(forked.parentSessionId).toBe(session.id);
    expect(forked.forkedAtStep).toBe(3);
    expect(forked.traces).toHaveLength(3);
    expect(forked.unlocked).toBe(false);

    // 5. Frontier Simulation-to-Dataset export (Agentic multi-turn SFT JSONL)
    const dsRes = await app.inject({
      method: 'GET',
      url: `/api/sessions/${session.id}/dataset-export?format=agentic-sft`,
    });
    expect(dsRes.statusCode).toBe(200);
    expect(dsRes.body).toContain('<TOOL_CALL');
    expect(dsRes.body).toContain('<ANSWER>');
  });
});
