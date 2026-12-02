import 'dotenv/config';
import type { AgentMode } from '../../shared/types.js';
import { getAllMissionSeeds } from './data/missions-public.js';
import { createSession, getDb } from './db.js';
import { runResearchHarness } from './engine/agent-harness.js';
import { decryptReverseEngineeredPaper } from './engine/vault.js';
import { rustWorker } from './engine/rust-accel.js';

async function main() {
  getDb(':memory:');
  const modeArg = process.argv.find((a) => a.startsWith('--mode='))?.split('=')[1] as AgentMode | undefined;
  const missionFilter = process.argv.find((a) => a.startsWith('--mission='))?.split('=')[1];
  const mode: AgentMode = modeArg ?? 'tree-search';

  const allCurated = getAllMissionSeeds();
  const targets = missionFilter
    ? allCurated.filter((m) => m.id === missionFilter || m.arxivId === missionFilter)
    : allCurated;

  console.log(`\n=== arXiv Travel Headless Benchmark CLI (mode=${mode}, missions=${targets.length}) ===\n`);

  let passed = 0;
  let totalTools = 0;
  let totalDpoPairs = 0;

  for (const m of targets) {
    const t0 = Date.now();
    const session = createSession({ missionId: m.id, arxivId: m.arxivId, mode });
    await runResearchHarness({
      session,
      mode,
      emit: () => {},
    });
    const elapsedMs = Date.now() - t0;
    const tools = session.traces.length;
    totalTools += tools;
    let dpoCount = 0;
    if (session.unlocked) {
      passed++;
      const dossier = decryptReverseEngineeredPaper(m.id, session.solvedAt ?? new Date().toISOString());
      dpoCount = dossier.trainingCorpus.preferencePairs.length;
      totalDpoPairs += dpoCount;
    }
    console.log(
      `${session.unlocked ? 'PASS' : 'FAIL'} | arXiv:${m.arxivId} (${m.cutoffDate}) | ${m.title.slice(0, 38).padEnd(38)} | tools=${String(tools).padStart(2)} | align=${String(session.alignmentScore).padStart(3)}% | DPO=${dpoCount} | ${elapsedMs}ms`,
    );
  }

  console.log(
    `\nSummary: ${passed}/${targets.length} solved (${Math.round((passed / Math.max(1, targets.length)) * 100)}%) | Avg Tools: ${(totalTools / Math.max(1, targets.length)).toFixed(1)} | Total DPO Pairs: ${totalDpoPairs}\n`,
  );
  rustWorker.shutdown();
  if (passed !== targets.length) process.exit(1);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
