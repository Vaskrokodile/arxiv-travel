import readline from 'node:readline';
import type { MissionId, ToolName } from '../../shared/types.js';
import { getAllMissionSeeds, getMissionSeed } from './data/missions-public.js';
import { createSession, getDb, getSessionById } from './db.js';
import { executeResearchTool } from './engine/research-tools.js';
import { buildMissionPublicView } from './engine/arxiv-importer.js';
import { getVaultCommitmentHash } from './engine/vault.js';

getDb();

const MCP_TOOLS = [
  {
    name: 'list_arxiv_missions',
    description: 'List all curated and imported arXiv time-travel missions with cutoff dates.',
    inputSchema: { type: 'object', properties: {} },
  },
  {
    name: 'start_arxiv_session',
    description: 'Create a temporally isolated research session for a given arXiv missionId.',
    inputSchema: {
      type: 'object',
      properties: { missionId: { type: 'string' }, isomorphMode: { type: 'boolean' } },
      required: ['missionId'],
    },
  },
  {
    name: 'invoke_research_tool',
    description: 'Invoke a pre-cutoff arXiv research tool (search_arxiv, fetch_preprint, run_ablation, derive_formula, check_scaling_law, falsify_hypothesis, lab_notebook, email_colleague, test_submission, submit_breakthrough).',
    inputSchema: {
      type: 'object',
      properties: {
        sessionId: { type: 'string' },
        tool: { type: 'string' },
        args: { type: 'object' },
      },
      required: ['sessionId', 'tool'],
    },
  },
];

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });

function send(msg: Record<string, unknown>) {
  process.stdout.write(`${JSON.stringify({ jsonrpc: '2.0', ...msg })}\n`);
}

rl.on('line', async (line) => {
  if (!line.trim()) return;
  let req: { id?: unknown; method?: string; params?: Record<string, unknown> };
  try {
    req = JSON.parse(line) as typeof req;
  } catch {
    return;
  }

  try {
    if (req.method === 'initialize') {
      send({
        id: req.id,
        result: {
          protocolVersion: '2024-11-05',
          capabilities: { tools: {} },
          serverInfo: { name: 'arxiv-travel-mcp', version: '1.0.0' },
        },
      });
      return;
    }
    if (req.method === 'tools/list') {
      send({ id: req.id, result: { tools: MCP_TOOLS } });
      return;
    }
    if (req.method === 'tools/call') {
      const name = String(req.params?.name ?? '');
      const args = (req.params?.arguments ?? {}) as Record<string, unknown>;
      if (name === 'list_arxiv_missions') {
        const list = getAllMissionSeeds().map((s) => buildMissionPublicView(s, getVaultCommitmentHash(s.id)));
        send({ id: req.id, result: { content: [{ type: 'text', text: JSON.stringify(list, null, 2) }] } });
        return;
      }
      if (name === 'start_arxiv_session') {
        const seed = getMissionSeed(String(args.missionId) as MissionId);
        if (!seed) throw new Error('Mission not found');
        const session = createSession({
          missionId: seed.id,
          arxivId: seed.arxivId,
          isomorphMode: Boolean(args.isomorphMode),
        });
        send({ id: req.id, result: { content: [{ type: 'text', text: JSON.stringify(session, null, 2) }] } });
        return;
      }
      if (name === 'invoke_research_tool') {
        const session = getSessionById(String(args.sessionId));
        if (!session) throw new Error('Session not found');
        const trace = await executeResearchTool({
          session,
          tool: String(args.tool) as ToolName,
          args: (args.args as Record<string, unknown>) ?? {},
        });
        send({ id: req.id, result: { content: [{ type: 'text', text: JSON.stringify(trace, null, 2) }] } });
        return;
      }
      throw new Error(`Unknown tool ${name}`);
    }
  } catch (err) {
    send({
      id: req.id,
      error: { code: -32000, message: err instanceof Error ? err.message : 'MCP error' },
    });
  }
});
