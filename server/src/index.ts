import 'dotenv/config';
import Fastify from 'fastify';
import cors from '@fastify/cors';
import { z } from 'zod';
import type { AgentMode, LlmProviderKind, MissionId, ToolName } from '../../shared/types.js';
import { getAllMissionSeeds, getMissionSeed, registerDynamicMission, type CuratedMissionSeed } from './data/missions-public.js';
import { registerDynamicVault, type SealedMissionVault } from './data/vaults-sealed.js';
import {
  createSession,
  forkSessionAtStep,
  getDb,
  getSessionById,
  indexMissionPreprints,
  listCustomMissions,
  listSessions,
  saveCustomMission,
} from './db.js';
import { runResearchHarness } from './engine/agent-harness.js';
import { buildMissionPublicView, importLiveArxivMission } from './engine/arxiv-importer.js';
import { getCudaJob, inferCudaCheckpoint, listCudaJobs, probeCudaEnvironment, startCudaTrainingJob } from './engine/cuda-bridge.js';
import { synthesizeSimulationDataset } from './engine/dataset-synthesizer.js';
import { getRustEngineStatus, rustWorker } from './engine/rust-accel.js';
import { executeResearchTool } from './engine/research-tools.js';
import { runRedTeamAudit } from './engine/temporal-guard.js';
import { decryptReverseEngineeredPaper, getVaultCommitmentHash } from './engine/vault.js';

function isOriginAllowed(origin: string | undefined): boolean {
  if (!origin) return true;
  if (/^http:\/\/(127\.0\.0\.1|localhost):\d+$/.test(origin)) return true;
  return false;
}

export function buildServer() {
  getDb();
  // Hydrate persisted live-imported arXiv missions across server restarts
  for (const row of listCustomMissions()) {
    try {
      const seed = JSON.parse(row.seedJson) as CuratedMissionSeed;
      const vault = JSON.parse(row.vaultJson) as SealedMissionVault;
      registerDynamicMission(seed);
      registerDynamicVault(vault);
      indexMissionPreprints(seed.id, seed.preprints ?? []);
    } catch {
      // skip malformed persisted mission
    }
  }
  const app = Fastify({ logger: false });

  app.register(cors, {
    origin: (origin, cb) => cb(null, isOriginAllowed(origin)),
    methods: ['GET', 'POST', 'OPTIONS'],
  });

  app.setErrorHandler((err: unknown, _req, reply) => {
    const message = err instanceof Error ? err.message : 'Internal server error';
    const status = message.includes('not found') ? 404 : 400;
    reply.code(status).send({ error: message });
  });

  app.get('/api/health', async () => ({
    ok: true,
    service: 'arxiv-travel',
    version: '1.2.0',
    missions: getAllMissionSeeds().length,
    rustNativeReady: rustWorker.isAvailable(),
  }));

  app.get('/api/engine/rust-status', async (req) => {
    const bench = (req.query as { bench?: string }).bench === 'true';
    return getRustEngineStatus(bench);
  });

  app.get('/api/missions', async () => {
    const missions = getAllMissionSeeds().map((seed) =>
      buildMissionPublicView(seed, getVaultCommitmentHash(seed.id)),
    );
    return { missions };
  });

  app.get('/api/missions/:id/red-team', async (req, reply) => {
    const { id } = req.params as { id: string };
    if (!getMissionSeed(id as MissionId)) {
      return reply.code(404).send({ error: `Mission ${id} not found` });
    }
    return runRedTeamAudit(id as MissionId);
  });

  const importArxivSchema = z.object({
    arxivId: z.string().min(6).max(32),
    canonicalExpression: z.string().max(120).optional(),
    variables: z.array(z.string().min(1).max(16)).max(6).optional(),
    bottleneckOverride: z.string().max(1200).optional(),
  });

  app.post('/api/missions/import-arxiv', async (req, reply) => {
    const parsed = importArxivSchema.safeParse(req.body);
    if (!parsed.success) {
      return reply.code(400).send({ error: parsed.error.issues[0]?.message ?? 'Invalid arXiv import payload' });
    }
    const { seed, vault } = await importLiveArxivMission(parsed.data);
    indexMissionPreprints(seed.id, seed.preprints);
    saveCustomMission(seed.id, JSON.stringify(seed), JSON.stringify(vault));
    const commitmentHash = getVaultCommitmentHash(seed.id);
    return reply.code(201).send({ mission: buildMissionPublicView(seed, commitmentHash) });
  });

  app.get('/api/sessions', async () => ({
    sessions: listSessions(40),
  }));

  const createSessionSchema = z.object({
    missionId: z.string().min(2).max(64),
    mode: z.enum(['tree-search', 'chronos-lab', 'live-llm', 'webgpu-local']).optional(),
    isomorphMode: z.boolean().optional(),
  });

  app.post('/api/sessions', async (req, reply) => {
    const parsed = createSessionSchema.safeParse(req.body);
    if (!parsed.success) {
      return reply.code(400).send({ error: 'Invalid session payload' });
    }
    const seed = getMissionSeed(parsed.data.missionId as MissionId);
    if (!seed) return reply.code(404).send({ error: `Mission ${parsed.data.missionId} not found` });
    const session = createSession({
      missionId: seed.id,
      arxivId: seed.arxivId,
      mode: parsed.data.mode as AgentMode | undefined,
      isomorphMode: parsed.data.isomorphMode ?? false,
    });
    return reply.code(201).send({ session });
  });

  app.get('/api/sessions/:id', async (req, reply) => {
    const { id } = req.params as { id: string };
    const session = getSessionById(id);
    if (!session) return reply.code(404).send({ error: 'Session not found' });
    return { session };
  });

  const forkSchema = z.object({ step: z.number().int().min(0).max(200) });

  app.post('/api/sessions/:id/fork', async (req, reply) => {
    const { id } = req.params as { id: string };
    const parsed = forkSchema.safeParse(req.body);
    if (!parsed.success) return reply.code(400).send({ error: 'Invalid fork step' });
    const forked = forkSessionAtStep(id, parsed.data.step);
    return reply.code(201).send({ session: forked });
  });

  const toolCallSchema = z.object({
    tool: z.enum([
      'search_arxiv',
      'fetch_preprint',
      'run_ablation',
      'derive_formula',
      'check_scaling_law',
      'falsify_hypothesis',
      'lab_notebook',
      'email_colleague',
      'test_submission',
      'submit_breakthrough',
    ]),
    args: z.record(z.unknown()).default({}),
  });

  app.post('/api/sessions/:id/tool', async (req, reply) => {
    const { id } = req.params as { id: string };
    const session = getSessionById(id);
    if (!session) return reply.code(404).send({ error: 'Session not found' });
    const parsed = toolCallSchema.safeParse(req.body);
    if (!parsed.success) return reply.code(400).send({ error: 'Invalid tool call payload' });
    const trace = await executeResearchTool({
      session,
      tool: parsed.data.tool as ToolName,
      args: parsed.data.args,
    });
    return { trace, session: getSessionById(id) };
  });

  const runAgentSchema = z.object({
    mode: z.enum(['tree-search', 'chronos-lab', 'live-llm', 'webgpu-local']).default('tree-search'),
    provider: z.enum(['openai', 'anthropic', 'gemini', 'ollama']).optional(),
    baseUrl: z.string().max(240).optional(),
    apiKey: z.string().max(240).optional(),
    model: z.string().max(120).optional(),
    maxTurns: z.number().int().min(2).max(18).optional(),
  });

  app.post('/api/sessions/:id/run-agent', async (req, reply) => {
    const { id } = req.params as { id: string };
    const session = getSessionById(id);
    if (!session) return reply.code(404).send({ error: 'Session not found' });

    const parsed = runAgentSchema.safeParse(req.body ?? {});
    if (!parsed.success) return reply.code(400).send({ error: 'Invalid run-agent parameters' });

    reply.raw.writeHead(200, {
      'Content-Type': 'text/event-stream; charset=utf-8',
      'Cache-Control': 'no-cache, no-transform',
      Connection: 'keep-alive',
    });

    const abortController = new AbortController();
    reply.raw.on('close', () => {
      if (!reply.raw.writableEnded) {
        abortController.abort();
      }
    });

    const emit = (event: unknown) => {
      if (!reply.raw.writableEnded) {
        reply.raw.write(`data: ${JSON.stringify(event)}\n\n`);
      }
    };

    try {
      await runResearchHarness({
        session,
        mode: parsed.data.mode as AgentMode,
        provider: parsed.data.provider as LlmProviderKind | undefined,
        baseUrl: parsed.data.baseUrl,
        apiKey: parsed.data.apiKey,
        model: parsed.data.model,
        maxTurns: parsed.data.maxTurns,
        signal: abortController.signal,
        emit,
      });
    } catch (err) {
      emit({ type: 'error', message: err instanceof Error ? err.message : 'Agent run error' });
    } finally {
      if (!reply.raw.writableEnded) {
        reply.raw.end();
      }
    }
    return reply;
  });

  // Cryptographically sealed Reverse-Engineering Vault — strictly 423 Locked until solved!
  app.get('/api/sessions/:id/reverse-engineer', async (req, reply) => {
    const { id } = req.params as { id: string };
    const session = getSessionById(id);
    if (!session) return reply.code(404).send({ error: 'Session not found' });

    if (!session.unlocked) {
      return reply.code(423).send({
        locked: true,
        missionId: session.missionId,
        arxivId: session.arxivId,
        vaultCommitmentHash: getVaultCommitmentHash(session.missionId),
        message: 'HTTP 423 Locked — Reverse-Engineering Vault remains AES-256-GCM sealed until the research breakthrough is mathematically and temporally verified.',
      });
    }

    const dossier = decryptReverseEngineeredPaper(
      session.missionId,
      session.solvedAt ?? new Date().toISOString(),
    );
    return { locked: false, dossier };
  });

  // Frontier Simulation-to-Dataset Export (Agentic Multi-Turn SFT, Contrastive DPO, PRM, GRPO)
  app.get('/api/sessions/:id/dataset-export', async (req, reply) => {
    const { id } = req.params as { id: string };
    const format = String((req.query as { format?: string }).format ?? 'bundle');
    const session = getSessionById(id);
    if (!session) return reply.code(404).send({ error: 'Session not found' });
    if (!session.unlocked) {
      return reply.code(423).send({
        locked: true,
        error: 'Session must be solved & unlocked before exporting its synthesized simulation dataset.',
      });
    }
    const dataset = synthesizeSimulationDataset(session);
    if (format === 'agentic-sft') {
      reply.header('Content-Type', 'application/jsonl; charset=utf-8');
      return dataset.agenticSft.map((row) => JSON.stringify(row)).join('\n');
    }
    if (format === 'dpo') {
      reply.header('Content-Type', 'application/jsonl; charset=utf-8');
      return dataset.dpoPairs.map((row) => JSON.stringify(row)).join('\n');
    }
    if (format === 'prm') {
      reply.header('Content-Type', 'application/jsonl; charset=utf-8');
      return dataset.prmSteps.map((row) => JSON.stringify(row)).join('\n');
    }
    if (format === 'grpo') {
      reply.header('Content-Type', 'application/jsonl; charset=utf-8');
      return dataset.grpoTasks.map((row) => JSON.stringify(row)).join('\n');
    }
    return { dataset };
  });

  // Local NVIDIA CUDA PyTorch/PEFT/TRL Bridge
  app.get('/api/cuda/status', async (req) => {
    const refresh = (req.query as { refresh?: string }).refresh === 'true';
    return probeCudaEnvironment(refresh);
  });

  app.get('/api/cuda/jobs', async () => ({ jobs: listCudaJobs() }));

  app.get('/api/cuda/jobs/:jobId', async (req, reply) => {
    const { jobId } = req.params as { jobId: string };
    const job = getCudaJob(jobId);
    if (!job) return reply.code(404).send({ error: 'CUDA job not found' });
    return { job };
  });

  const cudaTrainSchema = z.object({
    sessionIds: z.array(z.string().min(4)).min(1).max(20),
    method: z.enum(['sft', 'dpo', 'grpo']).default('dpo'),
    baseModel: z.string().min(3).max(120).default('arxiv-local-cuda'),
    steps: z.number().int().min(5).max(200).default(20),
    loraRank: z.number().int().min(0).max(32).default(8),
    lr: z.number().min(1e-5).max(0.05).default(0.003),
  });

  app.post('/api/cuda/train', async (req, reply) => {
    const parsed = cudaTrainSchema.safeParse(req.body);
    if (!parsed.success) return reply.code(400).send({ error: 'Invalid CUDA training request' });

    const corpora = [];
    for (const sid of parsed.data.sessionIds) {
      const s = getSessionById(sid);
      if (s && s.unlocked) {
        const dossier = decryptReverseEngineeredPaper(s.missionId, s.solvedAt ?? new Date().toISOString());
        const simData = synthesizeSimulationDataset(s);
        // Enrich training corpus with real synthesized multi-turn agentic trajectories & simulation DPO pairs!
        const enriched = {
          ...dossier.trainingCorpus,
          sequences: [
            ...dossier.trainingCorpus.sequences,
            ...simData.agenticSft.map((traj, idx) => {
              const prompt = traj.messages.slice(0, 2).map((m) => m.content).join('\n');
              const completion = traj.messages.slice(2).map((m) => `[${m.role.toUpperCase()}] ${m.content}`).join('\n');
              return {
                id: `${s.missionId}-sim-agentic-${idx}`,
                missionId: s.missionId,
                prompt,
                completion,
                fullText: `${prompt}\n${completion}`,
                kind: 'ablation-reasoning' as const,
              };
            }),
          ],
        };
        corpora.push(enriched);
      }
    }
    if (corpora.length === 0) {
      return reply.code(423).send({ error: 'At least one unlocked arXiv session is required to train on CUDA.' });
    }
    const job = await startCudaTrainingJob({
      corpora,
      method: parsed.data.method,
      baseModel: parsed.data.baseModel,
      steps: parsed.data.steps,
      loraRank: parsed.data.loraRank,
      lr: parsed.data.lr,
    });
    return reply.code(202).send({ job });
  });

  const cudaInferSchema = z.object({
    jobId: z.string().regex(/^cuda-[a-f0-9]{8}$/),
    prompt: z.string().min(2).max(600),
    maxTokens: z.number().int().min(8).max(96).optional(),
  });

  app.post('/api/cuda/infer', async (req, reply) => {
    const parsed = cudaInferSchema.safeParse(req.body);
    if (!parsed.success) return reply.code(400).send({ error: 'Invalid CUDA inference payload' });
    const result = await inferCudaCheckpoint(parsed.data);
    return { result };
  });

  app.addHook('onClose', async () => {
    rustWorker.shutdown();
  });

  return app;
}

const isMain = process.argv[1]?.endsWith('index.ts') || process.argv[1]?.endsWith('index.js');
if (isMain) {
  const port = Number(process.env.PORT ?? 4200);
  const host = process.env.HOST ?? '127.0.0.1';
  const app = buildServer();

  const shutdown = async () => {
    await app.close();
    process.exit(0);
  };
  process.on('SIGINT', shutdown);
  process.on('SIGTERM', shutdown);

  app.listen({ port, host }).then(() => {
    console.log(`arXiv Travel server listening on http://${host}:${port}`);
  });
}
