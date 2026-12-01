import { DatabaseSync } from 'node:sqlite';
import { randomUUID } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import type {
  AgentMode,
  MissionId,
  PreprintDoc,
  SessionRecord,
  ToolCallTrace,
  TreeBranchSummary,
  VerificationResult,
} from '../../shared/types.js';
import { getAllMissionSeeds } from './data/missions-public.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const DEFAULT_DB_PATH = path.resolve(__dirname, '..', '..', 'data', 'arxiv-travel.sqlite');

let db: DatabaseSync | null = null;

export function getDb(customPath?: string): DatabaseSync {
  if (db) return db;
  const dbPath = customPath ?? process.env.ARXIV_TRAVEL_DB_PATH ?? DEFAULT_DB_PATH;
  if (dbPath !== ':memory:') {
    fs.mkdirSync(path.dirname(dbPath), { recursive: true });
  }
  db = new DatabaseSync(dbPath);
  db.exec(`
    PRAGMA journal_mode = WAL;
    CREATE TABLE IF NOT EXISTS sessions (
      id TEXT PRIMARY KEY,
      mission_id TEXT NOT NULL,
      arxiv_id TEXT NOT NULL,
      mode TEXT NOT NULL,
      isomorph_mode INTEGER NOT NULL DEFAULT 0,
      status TEXT NOT NULL,
      unlocked INTEGER NOT NULL DEFAULT 0,
      parent_session_id TEXT,
      forked_at_step INTEGER,
      created_at TEXT NOT NULL,
      updated_at TEXT NOT NULL,
      solved_at TEXT,
      final_expression TEXT,
      final_proof TEXT,
      verification_json TEXT,
      traces_json TEXT NOT NULL DEFAULT '[]',
      branches_json TEXT NOT NULL DEFAULT '[]',
      lab_vars_json TEXT NOT NULL DEFAULT '{}',
      alignment_score INTEGER NOT NULL DEFAULT 0
    );

    CREATE TABLE IF NOT EXISTS harvested_rollouts (
      id TEXT PRIMARY KEY,
      session_id TEXT NOT NULL,
      mission_id TEXT NOT NULL,
      branch_label TEXT NOT NULL,
      prompt TEXT NOT NULL,
      rejected_text TEXT NOT NULL,
      failure_reason TEXT NOT NULL,
      created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS preprints (
      id TEXT PRIMARY KEY,
      mission_id TEXT NOT NULL,
      arxiv_id TEXT NOT NULL,
      published_date TEXT NOT NULL,
      year INTEGER NOT NULL,
      authors TEXT NOT NULL,
      title TEXT NOT NULL,
      category TEXT NOT NULL,
      summary TEXT NOT NULL,
      key_equations_json TEXT NOT NULL,
      excerpt TEXT NOT NULL,
      citations_pre_cutoff INTEGER DEFAULT 0
    );

    CREATE TABLE IF NOT EXISTS custom_missions (
      mission_id TEXT PRIMARY KEY,
      seed_json TEXT NOT NULL,
      vault_json TEXT NOT NULL,
      created_at TEXT NOT NULL
    );

    CREATE VIRTUAL TABLE IF NOT EXISTS preprints_fts USING fts5(
      id UNINDEXED,
      mission_id UNINDEXED,
      arxiv_id,
      title,
      authors,
      summary,
      excerpt
    );
  `);
  seedPreprintsIntoDb(db);
  return db;
}

export function resetDbForTests(): void {
  if (db) {
    db.close();
    db = null;
  }
}

export function indexMissionPreprints(missionId: MissionId, docs: PreprintDoc[]): void {
  const conn = getDb();
  const upsert = conn.prepare(`
    INSERT OR REPLACE INTO preprints
    (id, mission_id, arxiv_id, published_date, year, authors, title, category, summary, key_equations_json, excerpt, citations_pre_cutoff)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `);
  const delFts = conn.prepare(`DELETE FROM preprints_fts WHERE id = ?`);
  const insFts = conn.prepare(`
    INSERT INTO preprints_fts (id, mission_id, arxiv_id, title, authors, summary, excerpt)
    VALUES (?, ?, ?, ?, ?, ?, ?)
  `);
  for (const d of docs) {
    upsert.run(
      d.id,
      missionId,
      d.arxivId,
      d.publishedDate,
      d.year,
      d.authors,
      d.title,
      d.category,
      d.summary,
      JSON.stringify(d.keyEquations ?? []),
      d.excerpt,
      d.citationsCountPreCutoff ?? 0,
    );
    delFts.run(d.id);
    insFts.run(d.id, missionId, d.arxivId, d.title, d.authors, d.summary, d.excerpt);
  }
}

function seedPreprintsIntoDb(conn: DatabaseSync): void {
  const upsert = conn.prepare(`
    INSERT OR REPLACE INTO preprints
    (id, mission_id, arxiv_id, published_date, year, authors, title, category, summary, key_equations_json, excerpt, citations_pre_cutoff)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `);
  const delFts = conn.prepare(`DELETE FROM preprints_fts WHERE id = ?`);
  const insFts = conn.prepare(`
    INSERT INTO preprints_fts (id, mission_id, arxiv_id, title, authors, summary, excerpt)
    VALUES (?, ?, ?, ?, ?, ?, ?)
  `);
  for (const m of getAllMissionSeeds()) {
    for (const d of m.preprints) {
      upsert.run(
        d.id,
        m.id,
        d.arxivId,
        d.publishedDate,
        d.year,
        d.authors,
        d.title,
        d.category,
        d.summary,
        JSON.stringify(d.keyEquations ?? []),
        d.excerpt,
        d.citationsCountPreCutoff ?? 0,
      );
      delFts.run(d.id);
      insFts.run(d.id, m.id, d.arxivId, d.title, d.authors, d.summary, d.excerpt);
    }
  }
}

export function searchPreprintsStrict(
  missionId: MissionId,
  cutoffDate: string,
  query: string,
  limit = 6,
): PreprintDoc[] {
  const conn = getDb();
  const tokens = query
    .replace(/[^a-zA-Z0-9._\s-]/g, ' ')
    .trim()
    .split(/\s+/)
    .filter((t) => t.length >= 2)
    .slice(0, 6);

  let rows: Array<Record<string, unknown>> = [];
  if (tokens.length > 0) {
    const matchExpr = tokens.map((t) => `"${t.replace(/"/g, '')}"*`).join(' OR ');
    try {
      rows = conn
        .prepare(`
          SELECT p.*
          FROM preprints_fts f
          JOIN preprints p ON p.id = f.id
          WHERE preprints_fts MATCH ?
            AND p.published_date <= ?
          ORDER BY (CASE WHEN p.mission_id = ? THEN 0 ELSE 1 END), bm25(preprints_fts)
          LIMIT ?
        `)
        .all(matchExpr, cutoffDate, missionId, limit) as Array<Record<string, unknown>>;
    } catch {
      rows = [];
    }
  }

  if (rows.length === 0) {
    rows = conn
      .prepare(`
        SELECT * FROM preprints
        WHERE mission_id = ? AND published_date <= ?
        ORDER BY published_date DESC
        LIMIT ?
      `)
      .all(missionId, cutoffDate, limit) as Array<Record<string, unknown>>;
  }

  return rows.map(rowToPreprint);
}

export function getPreprintByIdStrict(idOrArxivId: string, cutoffDate: string): PreprintDoc | null {
  const conn = getDb();
  const row = conn
    .prepare(`
      SELECT * FROM preprints
      WHERE (id = ? OR arxiv_id = ?) AND published_date <= ?
      LIMIT 1
    `)
    .get(idOrArxivId, idOrArxivId, cutoffDate) as Record<string, unknown> | undefined;
  return row ? rowToPreprint(row) : null;
}

function rowToPreprint(row: Record<string, unknown>): PreprintDoc {
  return {
    id: String(row.id),
    arxivId: String(row.arxiv_id),
    publishedDate: String(row.published_date),
    year: Number(row.year),
    authors: String(row.authors),
    title: String(row.title),
    category: String(row.category),
    summary: String(row.summary),
    keyEquations: JSON.parse(String(row.key_equations_json ?? '[]')) as string[],
    excerpt: String(row.excerpt),
    citationsCountPreCutoff: Number(row.citations_pre_cutoff ?? 0),
  };
}

function rowToSession(row: Record<string, unknown>): SessionRecord {
  return {
    id: String(row.id),
    missionId: String(row.mission_id) as MissionId,
    arxivId: String(row.arxiv_id),
    mode: String(row.mode) as AgentMode,
    isomorphMode: Boolean(row.isomorph_mode),
    status: String(row.status) as SessionRecord['status'],
    unlocked: Boolean(row.unlocked),
    parentSessionId: row.parent_session_id ? String(row.parent_session_id) : null,
    forkedAtStep: row.forked_at_step !== null && row.forked_at_step !== undefined ? Number(row.forked_at_step) : null,
    createdAt: String(row.created_at),
    updatedAt: String(row.updated_at),
    solvedAt: row.solved_at ? String(row.solved_at) : null,
    finalExpression: row.final_expression ? String(row.final_expression) : null,
    finalProof: row.final_proof ? String(row.final_proof) : null,
    verification: row.verification_json ? (JSON.parse(String(row.verification_json)) as VerificationResult) : null,
    traces: JSON.parse(String(row.traces_json ?? '[]')) as ToolCallTrace[],
    branches: JSON.parse(String(row.branches_json ?? '[]')) as TreeBranchSummary[],
    labVariables: JSON.parse(String(row.lab_vars_json ?? '{}')) as Record<string, { value: number | string; note: string }>,
    alignmentScore: Number(row.alignment_score ?? 0),
  };
}

export function createSession(params: {
  missionId: MissionId;
  arxivId: string;
  mode?: AgentMode;
  isomorphMode?: boolean;
}): SessionRecord {
  const conn = getDb();
  const id = randomUUID();
  const now = new Date().toISOString();
  const mode = params.mode ?? 'tree-search';
  const iso = params.isomorphMode ? 1 : 0;
  conn
    .prepare(`
      INSERT INTO sessions (id, mission_id, arxiv_id, mode, isomorph_mode, status, unlocked, created_at, updated_at)
      VALUES (?, ?, ?, ?, ?, 'active', 0, ?, ?)
    `)
    .run(id, params.missionId, params.arxivId, mode, iso, now, now);
  return getSessionById(id)!;
}

export function getSessionById(id: string): SessionRecord | null {
  const conn = getDb();
  const row = conn.prepare(`SELECT * FROM sessions WHERE id = ?`).get(id) as Record<string, unknown> | undefined;
  return row ? rowToSession(row) : null;
}

export function listSessions(limit = 40): SessionRecord[] {
  const conn = getDb();
  const rows = conn
    .prepare(`SELECT * FROM sessions ORDER BY updated_at DESC LIMIT ?`)
    .all(limit) as Array<Record<string, unknown>>;
  return rows.map(rowToSession);
}

export function saveSession(session: SessionRecord): void {
  const conn = getDb();
  session.updatedAt = new Date().toISOString();
  conn
    .prepare(`
      UPDATE sessions SET
        mode = ?,
        status = ?,
        unlocked = ?,
        updated_at = ?,
        solved_at = ?,
        final_expression = ?,
        final_proof = ?,
        verification_json = ?,
        traces_json = ?,
        branches_json = ?,
        lab_vars_json = ?,
        alignment_score = ?
      WHERE id = ?
    `)
    .run(
      session.mode,
      session.status,
      session.unlocked ? 1 : 0,
      session.updatedAt,
      session.solvedAt,
      session.finalExpression,
      session.finalProof,
      session.verification ? JSON.stringify(session.verification) : null,
      JSON.stringify(session.traces),
      JSON.stringify(session.branches),
      JSON.stringify(session.labVariables),
      session.alignmentScore,
      session.id,
    );
}

export function forkSessionAtStep(parentId: string, stepIndex: number): SessionRecord {
  const parent = getSessionById(parentId);
  if (!parent) throw new Error('Parent session not found');
  const clampedStep = Math.max(0, Math.min(parent.traces.length, Math.floor(stepIndex)));
  const forkedTraces = parent.traces.slice(0, clampedStep);
  const conn = getDb();
  const id = randomUUID();
  const now = new Date().toISOString();
  conn
    .prepare(`
      INSERT INTO sessions
      (id, mission_id, arxiv_id, mode, isomorph_mode, status, unlocked, parent_session_id, forked_at_step, created_at, updated_at, traces_json, branches_json, lab_vars_json)
      VALUES (?, ?, ?, ?, ?, 'active', 0, ?, ?, ?, ?, ?, '[]', ?)
    `)
    .run(
      id,
      parent.missionId,
      parent.arxivId,
      parent.mode,
      parent.isomorphMode ? 1 : 0,
      parent.id,
      clampedStep,
      now,
      now,
      JSON.stringify(forkedTraces),
      JSON.stringify(parent.labVariables),
    );
  return getSessionById(id)!;
}

export function recordHarvestedRollout(entry: {
  sessionId: string;
  missionId: MissionId;
  branchLabel: string;
  prompt: string;
  rejectedText: string;
  failureReason: string;
}): void {
  const conn = getDb();
  conn
    .prepare(`
      INSERT INTO harvested_rollouts (id, session_id, mission_id, branch_label, prompt, rejected_text, failure_reason, created_at)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    `)
    .run(
      randomUUID(),
      entry.sessionId,
      entry.missionId,
      entry.branchLabel,
      entry.prompt,
      entry.rejectedText,
      entry.failureReason,
      new Date().toISOString(),
    );
}

export function listHarvestedRollouts(missionId: MissionId, limit = 8): Array<{
  id: string;
  branchLabel: string;
  prompt: string;
  rejectedText: string;
  failureReason: string;
}> {
  const conn = getDb();
  const rows = conn
    .prepare(`
      SELECT id, branch_label, prompt, rejected_text, failure_reason
      FROM harvested_rollouts
      WHERE mission_id = ?
      ORDER BY created_at DESC
      LIMIT ?
    `)
    .all(missionId, limit) as Array<Record<string, unknown>>;
  return rows.map((r) => ({
    id: String(r.id),
    branchLabel: String(r.branch_label),
    prompt: String(r.prompt),
    rejectedText: String(r.rejected_text),
    failureReason: String(r.failure_reason),
  }));
}

export function saveCustomMission(missionId: string, seedJson: string, vaultJson: string): void {
  const conn = getDb();
  conn
    .prepare(
      `INSERT OR REPLACE INTO custom_missions (mission_id, seed_json, vault_json, created_at) VALUES (?, ?, ?, ?)`,
    )
    .run(missionId, seedJson, vaultJson, new Date().toISOString());
}

export function listCustomMissions(): Array<{ missionId: string; seedJson: string; vaultJson: string }> {
  const conn = getDb();
  const rows = conn
    .prepare(`SELECT mission_id, seed_json, vault_json FROM custom_missions ORDER BY created_at ASC`)
    .all() as Array<Record<string, unknown>>;
  return rows.map((r) => ({
    missionId: String(r.mission_id),
    seedJson: String(r.seed_json),
    vaultJson: String(r.vault_json),
  }));
}
