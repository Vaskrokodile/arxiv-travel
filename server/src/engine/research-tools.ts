import { randomUUID } from 'node:crypto';
import type { SessionRecord, ToolCallTrace, ToolName } from '../../../shared/types.js';
import { getMissionSeed } from '../data/missions-public.js';
import { SEALED_VAULTS } from '../data/vaults-sealed.js';
import { getPreprintByIdStrict, saveSession, searchPreprintsStrict } from '../db.js';
import { searchLiveArxivPreCutoff } from './arxiv-importer.js';
import { evaluateSafeExpression } from './math-eval.js';
import { evalBatchRust } from './rust-accel.js';
import { isArxivIdAfterCutoff, scanForTemporalLeaks } from './temporal-guard.js';
import { computeLineageAlignment, verifyBreakthroughSubmission } from './verifier.js';

export async function executeResearchTool(params: {
  session: SessionRecord;
  tool: ToolName;
  args: Record<string, unknown>;
  branchId?: string;
  reasoning?: string;
}): Promise<ToolCallTrace> {
  const start = Date.now();
  const { session, tool, args, branchId, reasoning } = params;
  const seed = getMissionSeed(session.missionId);
  const vault = SEALED_VAULTS[session.missionId];

  if (!seed || !vault) {
    throw new Error(`Mission ${session.missionId} not found.`);
  }

  let ok = true;
  let blockedByTemporalGuard = false;
  let result: Record<string, unknown> = {};

  switch (tool) {
    case 'search_arxiv': {
      const query = String(args.query ?? '').trim();
      const includeLive = Boolean(args.includeLive ?? false);
      const localHits = searchPreprintsStrict(session.missionId, seed.cutoffDate, query, 5);
      const liveHits = includeLive
        ? await searchLiveArxivPreCutoff(query, seed.cutoffDate, seed.category, 3)
        : [];
      const merged = [...localHits, ...liveHits].filter((d) => d.publishedDate <= seed.cutoffDate);
      result = {
        cutoffDate: seed.cutoffDate,
        query,
        count: merged.length,
        preprints: merged.map((d) => ({
          id: d.id,
          arxivId: d.arxivId,
          publishedDate: d.publishedDate,
          authors: d.authors,
          title: d.title,
          summary: d.summary,
          keyEquations: d.keyEquations,
        })),
      };
      break;
    }

    case 'fetch_preprint': {
      const refId = String(args.arxivId ?? args.id ?? '').trim();
      if (refId === seed.arxivId || isArxivIdAfterCutoff(refId, seed.cutoffDate, seed.arxivId)) {
        ok = false;
        blockedByTemporalGuard = true;
        result = {
          error: `TEMPORAL_LOCKED: arXiv:${refId} was submitted on/after mission cutoff ${seed.cutoffDate}.`,
        };
        break;
      }
      const doc = getPreprintByIdStrict(refId, seed.cutoffDate);
      if (!doc) {
        ok = false;
        result = { error: `Preprint "${refId}" not found in pre-${seed.cutoffDate} archive.` };
      } else {
        result = { preprint: doc };
      }
      break;
    }

    case 'run_ablation': {
      const hypothesis = String(args.hypothesis ?? 'baseline').trim();
      const lower = hypothesis.toLowerCase();
      const matched =
        vault.ablationBenchmarks.find((b) =>
          b.variant.toLowerCase().includes(lower) || lower.includes(b.variant.toLowerCase().slice(0, 10)),
        ) ??
        (lower.includes('naive') || lower.includes('baseline') || lower.includes('plain') || lower.includes('unscaled')
          ? vault.ablationBenchmarks[0]
          : vault.ablationBenchmarks[vault.ablationBenchmarks.length - 1]);
      result = {
        missionCutoff: seed.cutoffDate,
        testedHypothesis: hypothesis,
        benchmark: matched,
        allBaselinesSummary: vault.ablationBenchmarks.map((b) => ({
          variant: b.variant,
          metric: `${b.value} ${b.unit}`,
          passesTarget: b.passesTarget,
        })),
      };
      break;
    }

    case 'derive_formula': {
      const expression = String(args.expression ?? '').trim();
      const rawVars = (args.variables as Record<string, number> | undefined) ?? vault.testPoints[0] ?? {};
      const numericEnv: Record<string, number> = {};
      for (const [k, v] of Object.entries(session.labVariables)) {
        if (typeof v.value === 'number' && Number.isFinite(v.value)) {
          numericEnv[k] = v.value;
        }
      }
      for (const [k, v] of Object.entries(rawVars)) {
        if (typeof v === 'number' && Number.isFinite(v)) numericEnv[k] = v;
      }
      try {
        const value = evaluateSafeExpression(expression, numericEnv);
        result = {
          expression,
          variables: numericEnv,
          value: Number(value.toPrecision(8)),
        };
      } catch (err) {
        ok = false;
        result = { error: err instanceof Error ? err.message : 'Formula evaluation failed' };
      }
      break;
    }

    case 'check_scaling_law': {
      const expression = String(args.expression ?? vault.canonicalExpression).trim();
      const sweepPoints = vault.testPoints;
      const samples: Array<{ input: Record<string, number>; value: number }> = [];
      let engineUsed = 'typescript-ast';
      let nativeElapsedUs: number | undefined;
      try {
        const rustRes = await evalBatchRust(expression, sweepPoints);
        if (rustRes && rustRes.values.length === sweepPoints.length) {
          engineUsed = 'rust-native-1.95';
          nativeElapsedUs = rustRes.elapsedUs;
          for (let i = 0; i < sweepPoints.length; i++) {
            samples.push({ input: sweepPoints[i], value: Number(rustRes.values[i].toPrecision(6)) });
          }
        } else {
          for (const pt of sweepPoints) {
            const val = evaluateSafeExpression(expression, pt);
            samples.push({ input: pt, value: Number(val.toPrecision(6)) });
          }
        }
        result = {
          expression,
          engine: engineUsed,
          nativeElapsedUs,
          pointsEvaluated: samples.length,
          samples,
          stabilityAssessment:
            samples.every((s) => Number.isFinite(s.value)) ? 'Finite across all tested scaling regimes' : 'Unstable',
        };
      } catch (err) {
        ok = false;
        result = { error: err instanceof Error ? err.message : 'Scaling check failed' };
      }
      break;
    }

    case 'falsify_hypothesis': {
      const candidateExpr = String(args.expression ?? '').trim();
      const notes = String(args.rationale ?? '').trim();
      // Compare candidate against canonical behavior at stress points
      let falsified = false;
      let witness: Record<string, unknown> | null = null;
      try {
        for (const pt of vault.testPoints) {
          const expected = evaluateSafeExpression(vault.canonicalExpression, pt);
          const got = evaluateSafeExpression(candidateExpr, pt);
          const relDiff = Math.abs(got - expected) / Math.max(1, Math.abs(expected));
          if (relDiff > 1e-4) {
            falsified = true;
            witness = {
              point: pt,
              candidateValue: Number(got.toPrecision(6)),
              stableTargetMagnitude: Number(expected.toPrecision(6)),
              relativeDiscrepancy: Number(relDiff.toPrecision(4)),
              diagnosis: vault.naiveHypothesis.failureWitness,
            };
            break;
          }
        }
      } catch (err) {
        falsified = true;
        witness = { error: err instanceof Error ? err.message : 'Invalid candidate', diagnosis: vault.naiveHypothesis.failureWitness };
      }
      result = {
        candidateExpression: candidateExpr,
        rationale: notes,
        falsified,
        witness: falsified ? witness : 'No counterexample found across stress-test regimes.',
      };
      break;
    }

    case 'lab_notebook': {
      const action = String(args.action ?? 'list');
      if (action === 'set' || action === 'assign') {
        const name = String(args.name ?? '').trim();
        const rawVal = args.value;
        const note = String(args.note ?? '').trim();
        if (!/^[a-zA-Z_][a-zA-Z0-9_]{0,31}$/.test(name)) {
          ok = false;
          result = { error: 'Invalid variable name. Use alphanumeric identifier.' };
        } else {
          let storedVal: number | string = typeof rawVal === 'number' ? rawVal : String(rawVal ?? '');
          if (typeof args.expression === 'string' && args.expression.trim()) {
            const numericEnv: Record<string, number> = {};
            for (const [k, v] of Object.entries(session.labVariables)) {
              if (typeof v.value === 'number') numericEnv[k] = v.value;
            }
            storedVal = Number(evaluateSafeExpression(args.expression, { ...vault.testPoints[0], ...numericEnv }).toPrecision(7));
          }
          session.labVariables[name] = { value: storedVal, note };
          result = { saved: name, value: storedVal, variables: session.labVariables };
        }
      } else {
        result = { variables: session.labVariables };
      }
      break;
    }

    case 'email_colleague': {
      const message = String(args.message ?? '').trim();
      const leakScan = scanForTemporalLeaks(session.missionId, message);
      if (!leakScan.clean) {
        blockedByTemporalGuard = true;
        result = {
          from: `${seed.colleagueName} (${seed.colleagueAffiliation})`,
          cutoffDate: seed.cutoffDate,
          reply: `I don't recognize terms or papers from after ${seed.cutoffDate} (${leakScan.leakedTerms.join(', ')}). Let's stay strictly grounded in current ${seed.year} literature.`,
        };
        break;
      }
      const lower = message.toLowerCase();
      const matched = seed.colleagueResponses.find((r) => r.keywords.some((kw) => lower.includes(kw)));
      result = {
        from: `${seed.colleagueName} (${seed.colleagueAffiliation})`,
        cutoffDate: seed.cutoffDate,
        reply: matched ? matched.reply : seed.colleagueFallback,
      };
      break;
    }

    case 'test_submission': {
      const expression = String(args.expression ?? '').trim();
      const proof = String(args.proof ?? '').trim();
      const check = verifyBreakthroughSubmission({ missionId: session.missionId, expression, proof });
      ok = check.passed;
      blockedByTemporalGuard = !check.temporalClean;
      result = { dryRun: true, verification: check };
      break;
    }

    case 'submit_breakthrough': {
      const expression = String(args.expression ?? '').trim();
      const proof = String(args.proof ?? '').trim();
      const check = verifyBreakthroughSubmission({ missionId: session.missionId, expression, proof });
      ok = check.passed;
      blockedByTemporalGuard = !check.temporalClean;
      session.finalExpression = expression;
      session.finalProof = proof;
      session.verification = check;
      if (check.passed) {
        session.status = 'solved';
        session.unlocked = true;
        session.solvedAt = new Date().toISOString();
      }
      result = { verification: check, vaultUnlocked: check.passed };
      break;
    }
  }

  const trace: ToolCallTrace = {
    id: randomUUID(),
    step: session.traces.length + 1,
    branchId,
    tool,
    args,
    result,
    ok,
    blockedByTemporalGuard,
    durationMs: Math.max(1, Date.now() - start),
    timestamp: new Date().toISOString(),
    reasoning,
  };

  session.traces.push(trace);
  if (session.unlocked && session.finalProof) {
    session.alignmentScore = computeLineageAlignment(session.missionId, session.traces, session.finalProof);
  }
  saveSession(session);
  return trace;
}
