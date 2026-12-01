import { useState } from 'react';
import type { ProofLineageNode, ToolCallTrace } from '@shared/types';
import { GitBranch, WarningCircle, CheckCircle } from '@phosphor-icons/react';

interface LineageDAGProps {
  nodes: ProofLineageNode[];
  traces: ToolCallTrace[];
  finalProof: string;
  alignmentScore: number;
}

export function LineageDAG({ nodes, traces, finalProof, alignmentScore }: LineageDAGProps) {
  const [ablatedIds, setAblatedIds] = useState<Set<string>>(new Set());

  const corpus = [
    finalProof,
    ...traces.map((t) => `${t.tool} ${JSON.stringify(t.args)} ${JSON.stringify(t.result)} ${t.reasoning ?? ''}`),
  ]
    .join(' ')
    .toLowerCase();

  const toggleAblate = (id: string) => {
    setAblatedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  // Compute downstream broken nodes if any prerequisite is ablated
  const brokenDownstream = new Set<string>();
  let changed = true;
  while (changed) {
    changed = false;
    for (const node of nodes) {
      if (brokenDownstream.has(node.id)) continue;
      if (node.dependsOn.some((dep) => ablatedIds.has(dep) || brokenDownstream.has(dep))) {
        brokenDownstream.add(node.id);
        changed = true;
      }
    }
  }

  return (
    <div className="rounded-md border border-line bg-surface p-5">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line pb-3">
        <div className="flex items-center gap-2">
          <GitBranch size={16} className="text-accent" />
          <h3 className="font-mono text-xs font-semibold uppercase tracking-[0.14em] text-ink">
            Causal Idea Lineage DAG & Counterfactual Ablation
          </h3>
        </div>
        <div className="flex items-center gap-3 font-mono text-xs">
          <span className="rounded border border-verified/40 bg-verified-soft px-2 py-0.5 font-medium text-verified">
            Agent Alignment: {alignmentScore}%
          </span>
          {ablatedIds.size > 0 && (
            <button
              type="button"
              onClick={() => setAblatedIds(new Set())}
              className="text-accent underline"
            >
              Reset Ablations
            </button>
          )}
        </div>
      </div>

      <p className="mt-2.5 text-xs text-muted">
        Click any prior arXiv paper or insight node to run a counterfactual ablation and observe which downstream breakthroughs break.
      </p>

      <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-3">
        {nodes.map((node) => {
          const matched = node.matchKeywords.some((kw) => corpus.includes(kw.toLowerCase()));
          const isAblated = ablatedIds.has(node.id);
          const isBroken = brokenDownstream.has(node.id);
          return (
            <button
              key={node.id}
              type="button"
              onClick={() => toggleAblate(node.id)}
              className={`rounded-md border p-3.5 text-left transition-colors ${
                isAblated
                  ? 'border-danger bg-danger-soft'
                  : isBroken
                    ? 'border-amber bg-amber-soft'
                    : node.kind === 'breakthrough'
                      ? 'border-accent/50 bg-accent-soft/50 hover:border-accent'
                      : 'border-line bg-bg hover:border-accent'
              }`}
            >
              <div className="flex items-center justify-between gap-2 font-mono text-[11px]">
                <span className="uppercase tracking-wider text-muted">
                  {node.arxivRef ? `arXiv:${node.arxivRef}` : node.kind} · {node.year}
                </span>
                {isAblated ? (
                  <span className="font-semibold text-danger">ABLATED</span>
                ) : isBroken ? (
                  <span className="font-semibold text-amber">BROKEN</span>
                ) : matched ? (
                  <span className="flex items-center gap-1 text-verified">
                    <CheckCircle size={12} weight="fill" /> MATCHED
                  </span>
                ) : (
                  <span className="text-muted">UNMATCHED</span>
                )}
              </div>
              <div className="mt-1.5 text-sm font-medium text-ink">{node.label}</div>
              <p className="mt-1 text-xs leading-relaxed text-ink-soft">{node.detail}</p>
              {(isAblated || isBroken) && (
                <div className="mt-2 flex items-start gap-1.5 rounded border border-danger/20 bg-surface px-2 py-1.5 text-[11px] text-danger">
                  <WarningCircle size={13} className="mt-0.5 shrink-0" />
                  <span>{node.ablationImpact}</span>
                </div>
              )}
            </button>
          );
        })}
      </div>
    </div>
  );
}
