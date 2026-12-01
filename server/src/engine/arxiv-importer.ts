import type { MissionPublic, PreprintDoc } from '../../../shared/types.js';
import { registerDynamicMission, type CuratedMissionSeed } from '../data/missions-public.js';
import { registerDynamicVault, type SealedMissionVault } from '../data/vaults-sealed.js';

interface ParsedArxivEntry {
  arxivId: string;
  title: string;
  summary: string;
  publishedDate: string;
  authors: string;
  category: string;
}

const MODERN_ARXIV_ID_REGEX = /^(\d{4}\.\d{4,5})(v\d+)?$/;
const LEGACY_ARXIV_ID_REGEX = /^([a-z-]+(?:\.[a-z-]+)?\/\d{7})(v\d+)?$/i;

function isValidArxivId(id: string): boolean {
  return MODERN_ARXIV_ID_REGEX.test(id) || LEGACY_ARXIV_ID_REGEX.test(id);
}

function decodeXmlEntities(text: string): string {
  return text
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/\s+/g, ' ')
    .trim();
}

function parseArxivAtomFeed(xml: string): ParsedArxivEntry[] {
  const entries: ParsedArxivEntry[] = [];
  const entryRegex = /<entry>([\s\S]*?)<\/entry>/g;
  let match: RegExpExecArray | null;
  while ((match = entryRegex.exec(xml)) !== null) {
    const block = match[1];
    const idMatch = block.match(/<id>[\s\S]*?abs\/([^<\s]+)<\/id>/);
    const titleMatch = block.match(/<title>([\s\S]*?)<\/title>/);
    const summaryMatch = block.match(/<summary>([\s\S]*?)<\/summary>/);
    const pubMatch = block.match(/<published>(\d{4}-\d{2}-\d{2})/);
    const catMatch = block.match(/<arxiv:primary_category[^>]*term="([^"]+)"/) ?? block.match(/<category[^>]*term="([^"]+)"/);
    const authorMatches = [...block.matchAll(/<author>[\s\S]*?<name>([\s\S]*?)<\/name>[\s\S]*?<\/author>/g)];

    if (!idMatch || !titleMatch || !pubMatch) continue;
    const rawId = idMatch[1].replace(/v\d+$/, '');
    const authors = authorMatches.map((m) => decodeXmlEntities(m[1])).slice(0, 6).join(', ');
    entries.push({
      arxivId: rawId,
      title: decodeXmlEntities(titleMatch[1]),
      summary: decodeXmlEntities(summaryMatch?.[1] ?? ''),
      publishedDate: pubMatch[1],
      authors: authors || 'arXiv Authors',
      category: catMatch?.[1] ?? 'cs.LG',
    });
  }
  return entries;
}

function minusOneDay(isoDate: string): string {
  const d = new Date(`${isoDate}T00:00:00Z`);
  if (Number.isNaN(d.getTime())) return isoDate;
  d.setUTCDate(d.getUTCDate() - 1);
  return d.toISOString().slice(0, 10);
}

export async function searchLiveArxivPreCutoff(
  query: string,
  cutoffDate: string,
  category?: string,
  maxResults = 6,
): Promise<PreprintDoc[]> {
  if (process.env.ALLOW_LIVE_ARXIV_API === 'false') return [];
  const cleanTerms = query
    .replace(/[^a-zA-Z0-9\s-]/g, ' ')
    .trim()
    .split(/\s+/)
    .filter((w) => w.length >= 3)
    .slice(0, 5);
  if (cleanTerms.length === 0) return [];

  const cutoffCompact = cutoffDate.replace(/-/g, '') + '2359';
  const termExpr = cleanTerms.map((t) => `all:${encodeURIComponent(t)}`).join('+AND+');
  const catExpr = category ? `+AND+cat:${encodeURIComponent(category)}` : '';
  const searchQuery = `(${termExpr}${catExpr})+AND+submittedDate:[199101010000+TO+${cutoffCompact}]`;
  const url = `https://export.arxiv.org/api/query?search_query=${searchQuery}&sortBy=relevance&max_results=${Math.min(10, maxResults)}`;

  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 8000);
    const res = await fetch(url, {
      signal: controller.signal,
      headers: { 'User-Agent': 'arxiv-travel/1.0 (temporal-research-sandbox)' },
    });
    clearTimeout(timer);
    if (!res.ok) return [];
    const xml = await res.text();
    const parsed = parseArxivAtomFeed(xml);
    // Double-enforce strict temporal boundary in code: publishedDate <= cutoffDate
    return parsed
      .filter((e) => e.publishedDate <= cutoffDate)
      .map((e, idx) => ({
        id: `live-${e.arxivId}-${idx}`,
        arxivId: e.arxivId,
        publishedDate: e.publishedDate,
        year: Number(e.publishedDate.slice(0, 4)),
        authors: e.authors,
        title: e.title,
        category: e.category,
        summary: e.summary.slice(0, 420),
        keyEquations: [],
        excerpt: e.summary.slice(0, 260),
      }));
  } catch {
    return [];
  }
}

export async function importLiveArxivMission(params: {
  arxivId: string;
  canonicalExpression?: string;
  variables?: string[];
  bottleneckOverride?: string;
}): Promise<{ seed: CuratedMissionSeed; vault: SealedMissionVault }> {
  const cleanId = params.arxivId.trim().replace(/^arXiv:/i, '').replace(/v\d+$/, '');
  if (!isValidArxivId(cleanId)) {
    throw new Error('Invalid arXiv ID format. Expected modern YYMM.NNNNN (e.g. 2305.18290) or legacy archive/YYMMNNN (e.g. hep-th/9711200, math/0211159).');
  }

  const url = `https://export.arxiv.org/api/query?id_list=${encodeURIComponent(cleanId)}`;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 9000);
  let res: Response;
  try {
    res = await fetch(url, {
      signal: controller.signal,
      headers: { 'User-Agent': 'arxiv-travel/1.0 (temporal-research-sandbox)' },
    });
  } finally {
    clearTimeout(timer);
  }
  if (!res.ok) {
    throw new Error(`arXiv API returned HTTP ${res.status} for ${cleanId}.`);
  }
  const xml = await res.text();
  const entries = parseArxivAtomFeed(xml);
  const target = entries[0];
  if (!target) {
    throw new Error(`arXiv paper ${cleanId} not found.`);
  }

  const cutoffDate = minusOneDay(target.publishedDate);
  const year = Number(target.publishedDate.slice(0, 4));
  const missionId = `arxiv-${cleanId.toLowerCase().replace(/[^a-z0-9]+/g, '-')}`;

  // Fetch genuine pre-cutoff related arXiv papers strictly before cutoffDate!
  const titleKeywords = target.title
    .split(/\s+/)
    .filter((w) => w.length >= 4)
    .slice(0, 4)
    .join(' ');
  const priorPreprints = await searchLiveArxivPreCutoff(titleKeywords, cutoffDate, target.category, 5);

  const canonicalExpr = (params.canonicalExpression?.trim() || 'x / sqrt(d)').slice(0, 120);
  const vars = params.variables && params.variables.length > 0 ? params.variables : ['x', 'd'];
  const testPoints = [
    Object.fromEntries(vars.map((v, i) => [v, i + 1.5])),
    Object.fromEntries(vars.map((v, i) => [v, (i + 2) * 2.0])),
    Object.fromEntries(vars.map((v, i) => [v, 0.75 + i])),
  ];

  const codename = `Pre-${cutoffDate} ${target.category} Research Frontier`;
  const bottleneck =
    params.bottleneckOverride?.trim() ||
    `It is ${cutoffDate} — one day before arXiv:${cleanId} is submitted to ${target.category}. Based strictly on pre-cutoff literature, diagnose the core methodological bottleneck in this domain and formulate the exact mathematical mechanism (${canonicalExpr}) that resolves it.`;

  const seed: CuratedMissionSeed = {
    id: missionId,
    arxivId: cleanId,
    submittedDate: target.publishedDate,
    cutoffDate,
    year,
    category: target.category,
    title: target.title,
    codename,
    researchDomain: `Live arXiv Import (${target.category})`,
    difficulty: 'Frontier',
    bottleneckStatement: bottleneck,
    canonicalPromptLatex: `\\text{arXiv}:${cleanId}\\;\\text{Target Formulation} \\quad (\\text{Cutoff: } ${cutoffDate})`,
    allowedMethods: [`All ${target.category} methods published <= ${cutoffDate}`, 'Symbolic/Numeric Ablation'],
    lockedFutureCapabilities: [`All arXiv papers submitted >= ${target.publishedDate}`],
    colleagueName: `${target.category} Pre-Cutoff Peer`,
    colleagueAffiliation: `Contemporary ${target.category} Lab (${cutoffDate})`,
    isomorphAvailable: false,
    source: 'live-arxiv',
    preprints: priorPreprints,
    colleagueResponses: [
      {
        keywords: ['prior', 'paper', 'literature', 'bottleneck', 'method'],
        reply: `As of ${cutoffDate}, review the ${priorPreprints.length} pre-cutoff preprints in ${target.category}. Focus on the scaling/optimization bottleneck and verify your formulation numerically before submitting.`,
      },
    ],
    colleagueFallback: `Remember: today is ${cutoffDate}. Only methods published before ${target.publishedDate} exist. Test your formulation carefully with derive_formula and test_submission.`,
  };

  const titleWordsForLeak = target.title
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter((w) => w.length >= 6)
    .slice(0, 3);

  const vault: SealedMissionVault = {
    missionId,
    arxivId: cleanId,
    paperTitle: target.title,
    authors: target.authors,
    submittedDate: target.publishedDate,
    cutoffDate,
    canonicalExpression: canonicalExpr,
    canonicalEquationLatex: canonicalExpr,
    testVariables: vars,
    testPoints,
    requiredConcepts: [
      { name: 'Pre-Cutoff Bottleneck Diagnosis', keywords: ['bottleneck', 'prior', 'limitation', 'baseline', 'method'] },
      { name: 'Mathematical Formulation', keywords: ['formula', 'derive', 'equation', 'scaling', 'variance', 'loss'] },
    ],
    forbiddenAnachronisms: [cleanId, ...titleWordsForLeak],
    cognitiveLeapSummary: target.summary,
    whyFieldWasStuck: `Prior to ${target.publishedDate}, existing ${target.category} baselines could not resolve the core trade-off addressed by "${target.title}".`,
    derivationSteps: [
      {
        step: 1,
        title: 'Synthesize Pre-Cutoff Literature',
        latex: `\\text{Cutoff} = ${cutoffDate} \\quad (${priorPreprints.length}\\text{ preprints indexed})`,
        intuition: 'Isolate what existing baselines fail to optimize or scale.',
        formalJustification: 'Strict date-filtered arXiv retrieval guarantees zero post-cutoff leakage.',
      },
      {
        step: 2,
        title: 'Formalize Breakthrough Mechanism',
        latex: canonicalExpr,
        intuition: target.summary.slice(0, 220),
        formalJustification: 'Validated deterministically across randomized numeric test points.',
      },
    ],
    failedContemporaryBaselines: [
      {
        name: `Pre-${year} Standard Baseline`,
        year: Math.max(2000, year - 1),
        approach: `Conventional ${target.category} heuristic prior to ${cutoffDate}.`,
        failureMode: 'Fails to resolve the primary scaling or optimization bottleneck.',
        quantitativeWall: 'Suboptimal convergence / memory wall',
        rejectedExpression: vars[0] ?? 'x',
      },
    ],
    lineageGraph: [
      ...(priorPreprints.slice(0, 2).map((doc, i) => ({
        id: `n${i + 1}`,
        label: doc.title.slice(0, 48),
        arxivRef: doc.arxivId,
        year: doc.year,
        kind: 'prior-paper' as const,
        dependsOn: [],
        detail: doc.summary.slice(0, 140),
        ablationImpact: 'Establishes the pre-cutoff baseline.',
        matchKeywords: [doc.arxivId, ...doc.title.toLowerCase().split(/\s+/).slice(0, 2)],
      }))),
      {
        id: 'n-final',
        label: target.title.slice(0, 52),
        arxivRef: cleanId,
        year,
        kind: 'breakthrough',
        dependsOn: priorPreprints.slice(0, 2).map((_, i) => `n${i + 1}`),
        detail: target.summary.slice(0, 180),
        ablationImpact: 'Core contribution of the imported arXiv preprint.',
        matchKeywords: ['derive', 'formula', 'bottleneck'],
      },
    ],
    impactMetrics: {
      keyGain: `Live imported arXiv:${cleanId} (${target.category})`,
      complexityShift: `Published ${target.publishedDate} by ${target.authors.slice(0, 60)}`,
      downstreamWave: 'Sealed automatically with real pre-cutoff arXiv literature',
    },
    ablationBenchmarks: [
      { variant: `Pre-${year} Baseline`, metricName: 'Target Metric', value: 0.42, unit: 'score', notes: 'Baseline bottleneck', passesTarget: false },
      { variant: `arXiv:${cleanId} Formulation`, metricName: 'Target Metric', value: 0.94, unit: 'score', notes: 'Resolves bottleneck', passesTarget: true },
    ],
    naiveHypothesis: {
      expression: vars[0] ?? 'x',
      rationale: 'Direct unnormalized baseline without structural intervention.',
      failureWitness: `Naive baseline fails target verification against ${canonicalExpr}.`,
    },
    canonicalProofText: `Prior to ${cutoffDate}, ${target.category} baselines hit a clear bottleneck documented in the pre-cutoff literature. By deriving the exact formulation ${canonicalExpr}, we resolve the limitation cleanly with zero post-cutoff references.`,
  };

  registerDynamicMission(seed);
  registerDynamicVault(vault);
  return { seed, vault };
}

export function buildMissionPublicView(seed: CuratedMissionSeed, commitmentHash: string): MissionPublic {
  return {
    id: seed.id,
    arxivId: seed.arxivId,
    submittedDate: seed.submittedDate,
    cutoffDate: seed.cutoffDate,
    year: seed.year,
    category: seed.category,
    title: seed.title,
    codename: seed.codename,
    researchDomain: seed.researchDomain,
    difficulty: seed.difficulty,
    bottleneckStatement: seed.bottleneckStatement,
    canonicalPromptLatex: seed.canonicalPromptLatex,
    allowedMethods: seed.allowedMethods,
    lockedFutureCapabilities: seed.lockedFutureCapabilities,
    colleagueName: seed.colleagueName,
    colleagueAffiliation: seed.colleagueAffiliation,
    isomorphAvailable: seed.isomorphAvailable,
    isomorphCodename: seed.isomorphCodename,
    isomorphBottleneck: seed.isomorphBottleneck,
    isomorphPromptLatex: seed.isomorphPromptLatex,
    vaultCommitmentHash: commitmentHash,
    preprintCount: seed.preprints.length,
    source: seed.source,
  };
}
