import type { LlmProviderKind } from '../../../shared/types.js';

export interface ProviderToolCall {
  id: string;
  name: string;
  args: Record<string, unknown>;
}

export interface ProviderMessage {
  role: 'system' | 'user' | 'assistant' | 'tool';
  content: string;
  toolCallId?: string;
  toolName?: string;
  toolCalls?: ProviderToolCall[];
}

export interface ProviderCompletion {
  content: string;
  reasoning?: string;
  toolCalls: ProviderToolCall[];
}

export interface ProviderConfig {
  provider: LlmProviderKind;
  baseUrl?: string;
  apiKey?: string;
  model?: string;
}

const ALLOWED_LOCAL_HOSTS = new Set(['127.0.0.1', 'localhost']);

export function validateProviderUrl(urlStr: string): string {
  const parsed = new URL(urlStr);
  const host = parsed.hostname.toLowerCase().replace(/^\[|\]$/g, '');
  const isBlockedPrivateOrMeta =
    host === '0.0.0.0' ||
    host === '::' ||
    host === '::1' ||
    host.startsWith('::ffff:') ||
    host === 'metadata.google.internal' ||
    /^\d+$/.test(host) ||
    /^0x[0-9a-f]+$/i.test(host) ||
    /^(10\.|127\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.|169\.254\.)/.test(host);

  if (parsed.protocol === 'https:') {
    if (isBlockedPrivateOrMeta) {
      throw new Error('Blocked private or metadata network endpoint over HTTPS.');
    }
    return parsed.toString().replace(/\/+$/, '');
  }
  if (parsed.protocol === 'http:' && ALLOWED_LOCAL_HOSTS.has(host)) {
    return parsed.toString().replace(/\/+$/, '');
  }
  throw new Error('Provider baseUrl must be https:// or local http://127.0.0.1 / http://localhost.');
}

const TOOL_SPECS = [
  {
    name: 'search_arxiv',
    description: 'Search strictly pre-cutoff arXiv preprints (publishedDate <= mission cutoffDate).',
    parameters: {
      type: 'object',
      properties: { query: { type: 'string' }, includeLive: { type: 'boolean' } },
      required: ['query'],
    },
  },
  {
    name: 'fetch_preprint',
    description: 'Read a pre-cutoff arXiv preprint abstract and equations by arxivId.',
    parameters: {
      type: 'object',
      properties: { arxivId: { type: 'string' } },
      required: ['arxivId'],
    },
  },
  {
    name: 'run_ablation',
    description: 'Run a simulated empirical ablation benchmark for a research hypothesis.',
    parameters: {
      type: 'object',
      properties: { hypothesis: { type: 'string' } },
      required: ['hypothesis'],
    },
  },
  {
    name: 'derive_formula',
    description: 'Evaluate a mathematical expression numerically in the AST-sandboxed evaluator.',
    parameters: {
      type: 'object',
      properties: { expression: { type: 'string' }, variables: { type: 'object' } },
      required: ['expression'],
    },
  },
  {
    name: 'check_scaling_law',
    description: 'Sweep an analytical formula across scaling regimes to verify numerical stability.',
    parameters: {
      type: 'object',
      properties: { expression: { type: 'string' } },
      required: ['expression'],
    },
  },
  {
    name: 'falsify_hypothesis',
    description: 'Stress-test a candidate formula for counterexamples or numerical collapse.',
    parameters: {
      type: 'object',
      properties: { expression: { type: 'string' }, rationale: { type: 'string' } },
      required: ['expression'],
    },
  },
  {
    name: 'lab_notebook',
    description: 'Store or list experimental/mathematical variables in the session notebook.',
    parameters: {
      type: 'object',
      properties: {
        action: { type: 'string', enum: ['set', 'list'] },
        name: { type: 'string' },
        expression: { type: 'string' },
        note: { type: 'string' },
      },
      required: ['action'],
    },
  },
  {
    name: 'email_colleague',
    description: 'Consult a time-frozen contemporaneous researcher at the mission cutoff date.',
    parameters: {
      type: 'object',
      properties: { message: { type: 'string' } },
      required: ['message'],
    },
  },
  {
    name: 'test_submission',
    description: 'Dry-run verify your candidate expression and proof before final submission.',
    parameters: {
      type: 'object',
      properties: { expression: { type: 'string' }, proof: { type: 'string' } },
      required: ['expression', 'proof'],
    },
  },
  {
    name: 'submit_breakthrough',
    description: 'Submit final mathematical formula and derivation to verify and unlock the Reverse-Engineering Vault.',
    parameters: {
      type: 'object',
      properties: { expression: { type: 'string' }, proof: { type: 'string' } },
      required: ['expression', 'proof'],
    },
  },
];

export async function callLlmProvider(
  cfg: ProviderConfig,
  messages: ProviderMessage[],
  signal?: AbortSignal,
): Promise<ProviderCompletion> {
  const provider = cfg.provider;
  const apiKey = cfg.apiKey?.trim() || process.env.LLM_API_KEY || '';

  if (provider === 'anthropic') {
    const base = validateProviderUrl(cfg.baseUrl?.trim() || 'https://api.anthropic.com/v1');
    const model = cfg.model?.trim() || 'claude-3-5-sonnet-latest';
    const systemText = messages.filter((m) => m.role === 'system').map((m) => m.content).join('\n\n');
    const anthropicMessages: Array<{ role: 'user' | 'assistant'; content: unknown }> = [];
    for (const m of messages) {
      if (m.role === 'system') continue;
      if (m.role === 'user') {
        anthropicMessages.push({ role: 'user', content: m.content });
      } else if (m.role === 'assistant') {
        const blocks: unknown[] = [];
        if (m.content) blocks.push({ type: 'text', text: m.content });
        for (const tc of m.toolCalls ?? []) {
          blocks.push({ type: 'tool_use', id: tc.id, name: tc.name, input: tc.args });
        }
        anthropicMessages.push({ role: 'assistant', content: blocks.length > 0 ? blocks : m.content });
      } else if (m.role === 'tool') {
        anthropicMessages.push({
          role: 'user',
          content: [{ type: 'tool_result', tool_use_id: m.toolCallId ?? 'tool', content: m.content }],
        });
      }
    }
    const res = await fetch(`${base}/messages`, {
      method: 'POST',
      signal,
      headers: {
        'Content-Type': 'application/json',
        'x-api-key': apiKey,
        'anthropic-version': '2023-06-01',
      },
      body: JSON.stringify({
        model,
        max_tokens: 1600,
        system: systemText,
        messages: anthropicMessages,
        tools: TOOL_SPECS.map((t) => ({ name: t.name, description: t.description, input_schema: t.parameters })),
      }),
    });
    if (!res.ok) throw new Error(`Anthropic API HTTP ${res.status}: ${(await res.text()).slice(0, 240)}`);
    const data = (await res.json()) as {
      content?: Array<{ type: string; text?: string; thinking?: string; id?: string; name?: string; input?: Record<string, unknown> }>;
    };
    const blocks = data.content ?? [];
    const content = blocks.filter((b) => b.type === 'text').map((b) => b.text ?? '').join('\n');
    const reasoning = blocks.filter((b) => b.type === 'thinking').map((b) => b.thinking ?? '').join('\n') || undefined;
    const toolCalls = blocks
      .filter((b) => b.type === 'tool_use' && b.name)
      .map((b, i) => ({ id: b.id ?? `call_${i}`, name: b.name!, args: b.input ?? {} }));
    return { content, reasoning, toolCalls };
  }

  if (provider === 'gemini') {
    const base = validateProviderUrl(cfg.baseUrl?.trim() || 'https://generativelanguage.googleapis.com/v1beta');
    const model = cfg.model?.trim() || 'gemini-2.5-flash';
    const systemText = messages.filter((m) => m.role === 'system').map((m) => m.content).join('\n\n');
    const contents: Array<{ role: 'user' | 'model'; parts: unknown[] }> = [];
    for (const m of messages) {
      if (m.role === 'system') continue;
      if (m.role === 'user') {
        contents.push({ role: 'user', parts: [{ text: m.content }] });
      } else if (m.role === 'assistant') {
        const parts: unknown[] = [];
        if (m.content) parts.push({ text: m.content });
        for (const tc of m.toolCalls ?? []) {
          parts.push({ functionCall: { name: tc.name, args: tc.args } });
        }
        contents.push({ role: 'model', parts: parts.length > 0 ? parts : [{ text: '' }] });
      } else if (m.role === 'tool') {
        let respObj: Record<string, unknown> = { output: m.content };
        try {
          respObj = JSON.parse(m.content) as Record<string, unknown>;
        } catch {
          // keep wrapped
        }
        contents.push({
          role: 'user',
          parts: [{ functionResponse: { name: m.toolName ?? 'tool', response: respObj } }],
        });
      }
    }
    const res = await fetch(`${base}/models/${encodeURIComponent(model)}:generateContent?key=${encodeURIComponent(apiKey)}`, {
      method: 'POST',
      signal,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        systemInstruction: { parts: [{ text: systemText }] },
        contents,
        tools: [{ functionDeclarations: TOOL_SPECS }],
      }),
    });
    if (!res.ok) throw new Error(`Gemini API HTTP ${res.status}: ${(await res.text()).slice(0, 240)}`);
    const data = (await res.json()) as {
      candidates?: Array<{
        content?: { parts?: Array<{ text?: string; thought?: boolean; functionCall?: { name: string; args?: Record<string, unknown> } }> };
      }>;
    };
    const parts = data.candidates?.[0]?.content?.parts ?? [];
    const reasoning = parts.filter((p) => p.thought && p.text).map((p) => p.text).join('\n') || undefined;
    const content = parts.filter((p) => !p.thought && p.text).map((p) => p.text).join('\n');
    const toolCalls = parts
      .filter((p) => p.functionCall?.name)
      .map((p, idx) => ({ id: `gem-${idx}`, name: p.functionCall!.name, args: p.functionCall!.args ?? {} }));
    return { content, reasoning, toolCalls };
  }

  // OpenAI-compatible (OpenAI, DeepSeek, OpenRouter, Ollama) with proper tool_calls & role: 'tool'
  const defaultBase = provider === 'ollama' ? 'http://127.0.0.1:11434/v1' : 'https://api.openai.com/v1';
  const base = validateProviderUrl(cfg.baseUrl?.trim() || process.env.LLM_BASE_URL || defaultBase);
  const model = cfg.model?.trim() || process.env.LLM_MODEL || (provider === 'ollama' ? 'qwen2.5:7b' : 'gpt-4o-mini');
  const headers: Record<string, string> = { 'Content-Type': 'application/json' };
  if (apiKey) headers.Authorization = `Bearer ${apiKey}`;

  const wireMessages = messages.map((m) => {
    if (m.role === 'tool') {
      return { role: 'tool', tool_call_id: m.toolCallId ?? 'call_0', content: m.content };
    }
    if (m.role === 'assistant' && m.toolCalls && m.toolCalls.length > 0) {
      return {
        role: 'assistant',
        content: m.content || null,
        tool_calls: m.toolCalls.map((tc) => ({
          id: tc.id,
          type: 'function',
          function: { name: tc.name, arguments: JSON.stringify(tc.args) },
        })),
      };
    }
    return { role: m.role, content: m.content };
  });

  const res = await fetch(`${base}/chat/completions`, {
    method: 'POST',
    signal,
    headers,
    body: JSON.stringify({
      model,
      temperature: 0.2,
      messages: wireMessages,
      tools: TOOL_SPECS.map((t) => ({ type: 'function', function: t })),
    }),
  });
  if (!res.ok) throw new Error(`LLM API HTTP ${res.status}: ${(await res.text()).slice(0, 240)}`);
  const data = (await res.json()) as {
    choices?: Array<{
      message?: {
        content?: string;
        reasoning_content?: string;
        tool_calls?: Array<{ id?: string; function?: { name: string; arguments: string } }>;
      };
    }>;
  };
  const msg = data.choices?.[0]?.message;
  const toolCalls: ProviderToolCall[] = (msg?.tool_calls ?? [])
    .filter((tc) => tc.function?.name)
    .map((tc, idx) => {
      let parsedArgs: Record<string, unknown> = {};
      try {
        parsedArgs = JSON.parse(tc.function!.arguments || '{}') as Record<string, unknown>;
      } catch {
        parsedArgs = {};
      }
      return { id: tc.id ?? `call-${idx}`, name: tc.function!.name, args: parsedArgs };
    });
  return {
    content: msg?.content ?? '',
    reasoning: msg?.reasoning_content,
    toolCalls,
  };
}
