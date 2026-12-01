import { useState } from 'react';
import { CloudArrowDown, X } from '@phosphor-icons/react';
import type { MissionPublic } from '@shared/types';
import { importLiveArxiv } from '../lib/api';

interface ImportArxivModalProps {
  open: boolean;
  onClose: () => void;
  onImported: (mission: MissionPublic) => void;
}

export function ImportArxivModal({ open, onClose, onImported }: ImportArxivModalProps) {
  const [arxivId, setArxivId] = useState('2305.18290');
  const [expr, setExpr] = useState('x / sqrt(d)');
  const [varsStr, setVarsStr] = useState('x, d');
  const [bottleneck, setBottleneck] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!open) return null;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    try {
      const variables = varsStr
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean);
      const mission = await importLiveArxiv({
        arxivId: arxivId.trim(),
        canonicalExpression: expr.trim() || undefined,
        variables: variables.length > 0 ? variables : undefined,
        bottleneckOverride: bottleneck.trim() || undefined,
      });
      onImported(mission);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to import arXiv paper');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-ink/40 p-4 backdrop-blur-[2px]">
      <div className="w-full max-w-lg rounded-md border border-line bg-surface p-6 shadow-xl">
        <div className="flex items-center justify-between border-b border-line pb-3">
          <div className="flex items-center gap-2">
            <CloudArrowDown size={18} className="text-accent" />
            <h2 className="font-mono text-sm font-semibold uppercase tracking-wider text-ink">
              Import Any Live arXiv Paper
            </h2>
          </div>
          <button type="button" onClick={onClose} className="text-muted hover:text-ink">
            <X size={18} />
          </button>
        </div>

        <p className="mt-3 text-xs leading-relaxed text-ink-soft">
          Fetches official metadata from <span className="font-mono">export.arxiv.org</span>, automatically sets the temporal cutoff to <span className="font-mono text-ink">submittedDate - 1 day</span>, indexes real pre-cutoff prior literature, and seals the paper inside an AES-256-GCM vault.
        </p>

        <form onSubmit={handleSubmit} className="mt-4 space-y-3.5">
          <div>
            <label className="block font-mono text-[11px] uppercase text-muted">arXiv Paper ID</label>
            <input
              type="text"
              required
              value={arxivId}
              onChange={(e) => setArxivId(e.target.value)}
              placeholder="e.g. 2402.03300 or 1706.03762"
              className="mt-1 w-full rounded border border-line bg-bg px-3 py-2 font-mono text-xs text-ink focus:border-accent focus:outline-none"
            />
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block font-mono text-[11px] uppercase text-muted">Target Verifier Formula</label>
              <input
                type="text"
                value={expr}
                onChange={(e) => setExpr(e.target.value)}
                placeholder="e.g. x / sqrt(d)"
                className="mt-1 w-full rounded border border-line bg-bg px-3 py-2 font-mono text-xs text-ink focus:border-accent focus:outline-none"
              />
            </div>
            <div>
              <label className="block font-mono text-[11px] uppercase text-muted">Variables (comma-separated)</label>
              <input
                type="text"
                value={varsStr}
                onChange={(e) => setVarsStr(e.target.value)}
                placeholder="x, d"
                className="mt-1 w-full rounded border border-line bg-bg px-3 py-2 font-mono text-xs text-ink focus:border-accent focus:outline-none"
              />
            </div>
          </div>

          <div>
            <label className="block font-mono text-[11px] uppercase text-muted">
              Optional Custom Bottleneck Prompt (Pre-Cutoff View)
            </label>
            <textarea
              rows={3}
              value={bottleneck}
              onChange={(e) => setBottleneck(e.target.value)}
              placeholder="Leave blank to auto-generate a spoiler-free pre-cutoff research prompt..."
              className="mt-1 w-full rounded border border-line bg-bg px-3 py-2 text-xs text-ink focus:border-accent focus:outline-none"
            />
          </div>

          {error && (
            <div className="rounded border border-danger/40 bg-danger-soft px-3 py-2 font-mono text-xs text-danger">
              {error}
            </div>
          )}

          <div className="flex justify-end gap-2 pt-2">
            <button
              type="button"
              onClick={onClose}
              className="rounded border border-line bg-bg px-3.5 py-2 font-mono text-xs text-ink-soft hover:text-ink"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={loading}
              className="rounded bg-accent px-4 py-2 font-mono text-xs font-medium text-white hover:bg-ink disabled:opacity-50"
            >
              {loading ? 'Fetching & Sealing...' : 'Fetch & Seal Mission'}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
