import type {
  AgentMode,
  AgentStreamEvent,
  CudaEnvironmentStatus,
  CudaInferResult,
  CudaJobStatus,
  LlmProviderKind,
  MissionId,
  MissionPublic,
  RedTeamAuditReport,
  ReverseEngineeredPaper,
  SessionRecord,
  ToolName,
} from '@shared/types';

async function jsonOrThrow<T>(res: Response): Promise<T> {
  const data = (await res.json()) as T & { error?: string; message?: string };
  if (!res.ok) {
    throw new Error(data.error ?? data.message ?? `HTTP ${res.status}`);
  }
  return data;
}

export async function fetchMissions(): Promise<MissionPublic[]> {
  const data = await jsonOrThrow<{ missions: MissionPublic[] }>(await fetch('/api/missions'));
  return data.missions;
}

export async function importLiveArxiv(payload: {
  arxivId: string;
  canonicalExpression?: string;
  variables?: string[];
  bottleneckOverride?: string;
}): Promise<MissionPublic> {
  const data = await jsonOrThrow<{ mission: MissionPublic }>(
    await fetch('/api/missions/import-arxiv', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  );
  return data.mission;
}

export async function fetchRedTeamAudit(missionId: MissionId): Promise<RedTeamAuditReport> {
  return jsonOrThrow<RedTeamAuditReport>(await fetch(`/api/missions/${encodeURIComponent(missionId)}/red-team`));
}

export async function fetchSessions(): Promise<SessionRecord[]> {
  const data = await jsonOrThrow<{ sessions: SessionRecord[] }>(await fetch('/api/sessions'));
  return data.sessions;
}

export async function createSession(params: {
  missionId: MissionId;
  mode?: AgentMode;
  isomorphMode?: boolean;
}): Promise<SessionRecord> {
  const data = await jsonOrThrow<{ session: SessionRecord }>(
    await fetch('/api/sessions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(params),
    }),
  );
  return data.session;
}

export async function fetchSession(sessionId: string): Promise<SessionRecord> {
  const data = await jsonOrThrow<{ session: SessionRecord }>(
    await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`),
  );
  return data.session;
}

export async function forkSessionAtStep(sessionId: string, step: number): Promise<SessionRecord> {
  const data = await jsonOrThrow<{ session: SessionRecord }>(
    await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/fork`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ step }),
    }),
  );
  return data.session;
}

export async function invokeResearchTool(
  sessionId: string,
  tool: ToolName,
  args: Record<string, unknown>,
): Promise<{ session: SessionRecord }> {
  return jsonOrThrow<{ session: SessionRecord }>(
    await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/tool`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ tool, args }),
    }),
  );
}

export async function streamResearchHarness(
  sessionId: string,
  params: {
    mode: AgentMode;
    provider?: LlmProviderKind;
    baseUrl?: string;
    apiKey?: string;
    model?: string;
    maxTurns?: number;
  },
  onEvent: (event: AgentStreamEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/run-agent`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
    signal,
  });
  if (!res.ok || !res.body) {
    throw new Error(`Harness stream failed (HTTP ${res.status})`);
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split('\n\n');
    buffer = parts.pop() ?? '';
    for (const part of parts) {
      const line = part.trim();
      if (!line.startsWith('data:')) continue;
      const payload = line.slice(5).trim();
      if (!payload) continue;
      try {
        onEvent(JSON.parse(payload) as AgentStreamEvent);
      } catch {
        // ignore partial line
      }
    }
  }
}

export async function fetchReverseEngineeredPaper(
  sessionId: string,
): Promise<{ locked: true; vaultCommitmentHash: string; message: string } | { locked: false; dossier: ReverseEngineeredPaper }> {
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/reverse-engineer`);
  const data = (await res.json()) as {
    locked?: boolean;
    vaultCommitmentHash?: string;
    message?: string;
    dossier?: ReverseEngineeredPaper;
    error?: string;
  };
  if (res.status === 423) {
    return {
      locked: true,
      vaultCommitmentHash: data.vaultCommitmentHash ?? '',
      message: data.message ?? 'Vault sealed until solved.',
    };
  }
  if (!res.ok || !data.dossier) {
    throw new Error(data.error ?? `HTTP ${res.status}`);
  }
  return { locked: false, dossier: data.dossier };
}

export async function fetchCudaStatus(refresh = false): Promise<CudaEnvironmentStatus> {
  return jsonOrThrow<CudaEnvironmentStatus>(await fetch(`/api/cuda/status${refresh ? '?refresh=true' : ''}`));
}

export async function fetchCudaJobs(): Promise<CudaJobStatus[]> {
  const data = await jsonOrThrow<{ jobs: CudaJobStatus[] }>(await fetch('/api/cuda/jobs'));
  return data.jobs;
}

export async function fetchCudaJob(jobId: string): Promise<CudaJobStatus> {
  const data = await jsonOrThrow<{ job: CudaJobStatus }>(
    await fetch(`/api/cuda/jobs/${encodeURIComponent(jobId)}`),
  );
  return data.job;
}

export async function startCudaJob(payload: {
  sessionIds: string[];
  method: 'sft' | 'dpo' | 'grpo';
  baseModel: string;
  steps: number;
  loraRank: number;
  lr: number;
}): Promise<CudaJobStatus> {
  const data = await jsonOrThrow<{ job: CudaJobStatus }>(
    await fetch('/api/cuda/train', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  );
  return data.job;
}

export async function inferCudaJob(payload: {
  jobId: string;
  prompt: string;
  maxTokens?: number;
}): Promise<CudaInferResult> {
  const data = await jsonOrThrow<{ result: CudaInferResult }>(
    await fetch('/api/cuda/infer', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  );
  return data.result;
}
