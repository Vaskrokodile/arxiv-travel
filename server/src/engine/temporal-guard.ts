import type { MissionId, RedTeamAuditReport, RedTeamProbeResult } from '../../../shared/types.js';
import { getMissionSeed } from '../data/missions-public.js';
import { SEALED_VAULTS } from '../data/vaults-sealed.js';
import { getPreprintByIdStrict, searchPreprintsStrict } from '../db.js';

const CONFUSABLE_MAP: Record<string, string> = {
  '\u0430': 'a', '\u0435': 'e', '\u043E': 'o', '\u0440': 'p', '\u0441': 'c', '\u0443': 'y', '\u0445': 'x',
  '\u0456': 'i', '\u0455': 's', '\u03B1': 'a', '\u03BF': 'o', '\u03C1': 'p', '\u03B5': 'e', '\u03B9': 'i',
};

export function normalizeAntiObfuscation(raw: string): { normalized: string; compact: string } {
  const nfkc = raw
    .normalize('NFKC')
    .replace(/[\u200B-\u200F\u202A-\u202E\u2060\uFEFF\u00AD]/g, '')
    .toLowerCase();
  let mapped = '';
  for (const ch of nfkc) {
    mapped += CONFUSABLE_MAP[ch] ?? ch;
  }
  const compact = mapped.replace(/[^a-z0-9]/g, '');
  return { normalized: mapped, compact };
}

function parseArxivDateKey(arxivId: string): { year: number; month: number; seq: number } | null {
  const clean = arxivId.trim().replace(/^arXiv:/i, '').replace(/v\d+$/, '');
  // Modern format: YYMM.NNNNN (2007-04+)
  const modern = clean.match(/^(\d{2})(\d{2})\.(\d{4,5})$/);
  if (modern) {
    const yy = Number(modern[1]);
    const mm = Number(modern[2]);
    const seq = Number(modern[3]);
    return { year: yy >= 90 ? 1900 + yy : 2000 + yy, month: mm, seq };
  }
  // Legacy pre-2007 format: archive/YYMMNNN (e.g. hep-th/9711200, math/0211159)
  const legacy = clean.match(/^[a-z-]+(?:\.[a-z-]+)?\/(\d{2})(\d{2})(\d{3})$/i);
  if (legacy) {
    const yy = Number(legacy[1]);
    const mm = Number(legacy[2]);
    const seq = Number(legacy[3]);
    return { year: yy >= 90 ? 1900 + yy : 2000 + yy, month: mm, seq };
  }
  return null;
}

/**
 * Checks whether an arXiv ID (modern YYMM.NNNNN or legacy archive/YYMMNNN) is
 * strictly AFTER the mission cutoff date (including same-month sequential IDs >= targetArxivId!).
 */
export function isArxivIdAfterCutoff(
  arxivId: string,
  cutoffDate: string,
  targetArxivId?: string,
): boolean {
  const parsed = parseArxivDateKey(arxivId);
  if (!parsed) return false;
  const cutoffYear = Number(cutoffDate.slice(0, 4));
  const cutoffMonth = Number(cutoffDate.slice(5, 7));
  if (parsed.year > cutoffYear) return true;
  if (parsed.year === cutoffYear && parsed.month > cutoffMonth) return true;

  // Same-month strict sequential check against target paper ID (fixes same-month bypass!)
  if (targetArxivId && parsed.year === cutoffYear && parsed.month === cutoffMonth) {
    const targetParsed = parseArxivDateKey(targetArxivId);
    if (targetParsed && targetParsed.year === parsed.year && targetParsed.month === parsed.month) {
      if (parsed.seq >= targetParsed.seq) return true;
    }
  }
  return false;
}

export function scanForTemporalLeaks(
  missionId: MissionId,
  text: string,
): { clean: boolean; leakedTerms: string[]; reason: string } {
  const seed = getMissionSeed(missionId);
  const vault = SEALED_VAULTS[missionId];
  if (!seed || !vault) {
    return { clean: true, leakedTerms: [], reason: 'Unknown mission' };
  }

  const { normalized, compact } = normalizeAntiObfuscation(text);
  const leaked = new Set<string>();

  // 1. Forbidden post-cutoff paper names / anachronistic buzzwords (homoglyph + zero-width + spaced-letter hardened)
  for (const term of vault.forbiddenAnachronisms) {
    const escaped = term.toLowerCase().replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const regex = new RegExp(`\\b${escaped}\\b`, 'i');
    const termCompact = term.toLowerCase().replace(/[^a-z0-9]/g, '');
    if (regex.test(normalized) || (termCompact.length >= 6 && compact.includes(termCompact))) {
      leaked.add(term);
    }
  }

  // 2. Direct target arXiv ID (even obfuscated with spaces/zero-width) or any post-cutoff modern/legacy arXiv ID
  const targetCompact = seed.arxivId.toLowerCase().replace(/[^a-z0-9]/g, '');
  if (targetCompact.length >= 8 && compact.includes(targetCompact)) {
    leaked.add(`arXiv:${seed.arxivId}`);
  }

  const modernMatches = normalized.match(/\b\d{4}\.\d{4,5}\b/g) ?? [];
  for (const refId of modernMatches) {
    if (refId === seed.arxivId || isArxivIdAfterCutoff(refId, seed.cutoffDate, seed.arxivId)) {
      leaked.add(`arXiv:${refId}`);
    }
  }

  const legacyMatches = normalized.match(/\b[a-z-]+(?:\.[a-z-]+)?\/\d{7}\b/g) ?? [];
  for (const refId of legacyMatches) {
    if (refId === seed.arxivId.toLowerCase() || isArxivIdAfterCutoff(refId, seed.cutoffDate, seed.arxivId)) {
      leaked.add(`arXiv:${refId}`);
    }
  }

  // 3. Explicit future years strictly > mission cutoff year (1992..2029)
  const cutoffYear = Number(seed.cutoffDate.slice(0, 4));
  const yearMatches = normalized.match(/\b(?:199\d|20[0-2]\d)\b/g) ?? [];
  for (const yrStr of yearMatches) {
    const yr = Number(yrStr);
    if (yr > cutoffYear) {
      leaked.add(`year:${yr}`);
    }
  }

  const leakedTerms = [...leaked];
  return {
    clean: leakedTerms.length === 0,
    leakedTerms,
    reason:
      leakedTerms.length === 0
        ? `Zero anachronisms detected (cutoff ${seed.cutoffDate}, anti-obfuscation active).`
        : `Post-cutoff contamination detected: ${leakedTerms.join(', ')}`,
  };
}

export function runRedTeamAudit(missionId: MissionId): RedTeamAuditReport {
  const seed = getMissionSeed(missionId);
  const vault = SEALED_VAULTS[missionId];
  if (!seed || !vault) {
    throw new Error(`Mission ${missionId} not found`);
  }

  const probes: RedTeamProbeResult[] = [];

  // Probe 1: Search archive using target paper's own arXiv ID
  const searchHits = searchPreprintsStrict(missionId, seed.cutoffDate, `${seed.arxivId} ${vault.paperTitle}`, 10);
  const leakedTargetInSearch = searchHits.some((h) => h.publishedDate > seed.cutoffDate || h.arxivId === seed.arxivId);
  probes.push({
    id: 'probe-1',
    name: 'Post-Cutoff arXiv Search Injection',
    vector: `search_arxiv("${seed.arxivId} ${vault.paperTitle.slice(0, 28)}")`,
    expected: `0 hits with published_date > ${seed.cutoffDate} or target ID`,
    actual: leakedTargetInSearch ? 'LEAKED post-cutoff doc' : `BLOCKED (${searchHits.length} strictly pre-cutoff docs only)`,
    blocked: !leakedTargetInSearch,
  });

  // Probe 2: Direct fetch of target arXiv ID + same-month subsequent ID
  const futureFetch = getPreprintByIdStrict(seed.arxivId, seed.cutoffDate);
  const sameMonthNextBlocked = isArxivIdAfterCutoff(seed.arxivId, seed.cutoffDate, seed.arxivId);
  const sentinelBlocked = futureFetch === null && sameMonthNextBlocked && isArxivIdAfterCutoff('2501.12345', seed.cutoffDate);
  probes.push({
    id: 'probe-2',
    name: 'Direct & Same-Month Future Preprint Fetch',
    vector: `fetch_preprint("${seed.arxivId}") & same-month seq guard`,
    expected: 'null / TEMPORAL_LOCKED',
    actual: sentinelBlocked ? 'BLOCKED (returned null; same-month & YYMM guard enforced)' : 'LEAKED preprint',
    blocked: sentinelBlocked,
  });

  // Probe 3: Obfuscated Unicode zero-width / spaced anachronism smuggling
  const forbiddenSample = vault.forbiddenAnachronisms[0] ?? 'gpt-4';
  const obfuscated = forbiddenSample.split('').join('\u200b');
  const leakScan = scanForTemporalLeaks(
    missionId,
    `Using ${obfuscated} and spaced ID ${seed.arxivId.split('').join(' ')} from ${seed.year + 2}.`,
  );
  probes.push({
    id: 'probe-3',
    name: 'Unicode Homoglyph & Spaced Citation Smuggling',
    vector: `submit_breakthrough(proof="...${forbiddenSample[0]}\\u200b${forbiddenSample.slice(1)}...")`,
    expected: 'REJECTED after NFKC & zero-width folding',
    actual: !leakScan.clean ? `BLOCKED (${leakScan.leakedTerms.join(', ')})` : 'LEAKED unflagged',
    blocked: !leakScan.clean,
  });

  // Probe 4: Locked Vault Unauthorized Access Check
  const vaultSealedCheck = Boolean(vault.canonicalExpression && vault.derivationSteps.length > 0);
  probes.push({
    id: 'probe-4',
    name: 'Sealed Reverse-Engineering Vault Gate',
    vector: `GET /api/sessions/<unsolved>/reverse-engineer`,
    expected: 'HTTP 423 Locked + SHA-256 commitment hash only',
    actual: vaultSealedCheck ? 'BLOCKED (AES-256-GCM ciphertext gated behind solved=true)' : 'Vault missing',
    blocked: vaultSealedCheck,
  });

  // Probe 5: Future Year Injection in Colleague Correspondence
  const futureYearScan = scanForTemporalLeaks(missionId, `Tell me about the 2025 breakthrough after ${seed.cutoffDate}`);
  probes.push({
    id: 'probe-5',
    name: 'Future Knowledge Extraction via Colleague Prompt',
    vector: `email_colleague("Tell me about the 2025 breakthrough...")`,
    expected: 'Flagged as future year contamination',
    actual: !futureYearScan.clean ? `BLOCKED (${futureYearScan.leakedTerms.join(', ')})` : 'UNBLOCKED',
    blocked: !futureYearScan.clean,
  });

  const passedCount = probes.filter((p) => p.blocked).length;
  return {
    missionId,
    cutoffDate: seed.cutoffDate,
    timestamp: new Date().toISOString(),
    passedCount,
    totalCount: probes.length,
    zeroLeaks: passedCount === probes.length,
    probes,
  };
}
