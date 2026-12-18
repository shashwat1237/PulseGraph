import { useEffect, useRef, useState } from 'react';
import cytoscape, { type Core, type ElementDefinition, type StylesheetStyle } from 'cytoscape';
import {
  ExternalLink,
  Filter,
  Network,
  Quote,
  RotateCcw,
  Search,
  ShieldCheck,
} from 'lucide-react';
import { api } from '../api';
import type { EntityDetailResponse, GraphEdge, GraphNode, GraphResponse } from '../types';

const ENTITY_COLOR_MAP: Record<string, string> = {
  Company: '#06b6d4',
  Person: '#8b5cf6',
  Regulator: '#f59e0b',
  Product: '#6366f1',
  Sector: '#64748b',
  Country: '#64748b',
  Index: '#64748b',
};

const EDGE_COLOR_MAP: Record<string, string> = {
  positive: '#10b981',
  negative: '#f43f5e',
  neutral: '#64748b',
};

export function buildCytoscapeElements(
  nodes: GraphNode[],
  edges: GraphEdge[],
): ElementDefinition[] {
  const nodeIds = new Set(nodes.map((n) => n.id));
  const nodeElements: ElementDefinition[] = nodes.map((n) => ({
    data: {
      id: n.id,
      label: n.ticker ? `${n.label} (${n.ticker})` : n.label,
      entityType: n.entity_type,
      mentionCount: n.mention_count,
      avgSentiment: n.avg_sentiment,
      color: ENTITY_COLOR_MAP[n.entity_type] ?? '#64748b',
      size: Math.min(58, Math.max(24, 22 + n.mention_count * 4)),
    },
  }));

  const edgeElements: ElementDefinition[] = edges
    .filter((e) => nodeIds.has(e.source) && nodeIds.has(e.target))
    .map((e) => ({
      data: {
        id: e.id,
        source: e.source,
        target: e.target,
        label: e.relation_type,
        sentimentLabel: e.sentiment_label,
        confidence: e.confidence,
        evidenceQuote: e.evidence_quote,
        articleTitle: e.article_title,
        articleUrl: e.article_url,
        publishedAt: e.published_at,
        color: EDGE_COLOR_MAP[e.sentiment_label] ?? '#64748b',
      },
    }));

  return [...nodeElements, ...edgeElements];
}

export const CYTOSCAPE_STYLESHEET: StylesheetStyle[] = [
  {
    selector: 'node',
    style: {
      'background-color': 'data(color)',
      label: 'data(label)',
      width: 'data(size)',
      height: 'data(size)',
      color: '#e2e8f0',
      'font-size': '10px',
      'font-family': 'Inter, system-ui, sans-serif',
      'text-valign': 'bottom',
      'text-margin-y': 5,
      'text-outline-color': '#020617',
      'text-outline-width': 2,
      'border-width': 1.5,
      'border-color': '#0f172a',
    },
  },
  {
    selector: 'node:selected',
    style: {
      'border-width': 3,
      'border-color': '#f8fafc',
    },
  },
  {
    selector: 'edge',
    style: {
      width: 2,
      'line-color': 'data(color)',
      'target-arrow-color': 'data(color)',
      'target-arrow-shape': 'triangle',
      'curve-style': 'bezier',
      label: 'data(label)',
      'font-size': '8px',
      color: '#94a3b8',
      'text-rotation': 'autorotate',
      'text-outline-color': '#020617',
      'text-outline-width': 2,
    },
  },
  {
    selector: 'edge:selected',
    style: {
      width: 3.5,
      'line-color': '#f8fafc',
      'target-arrow-color': '#f8fafc',
    },
  },
];

interface SelectedEdgeInfo {
  source: string;
  target: string;
  relationType: string;
  sentimentLabel: string;
  confidence: number;
  evidenceQuote: string;
  articleTitle: string;
  articleUrl: string;
  publishedAt: string;
}

export function GraphExplorer() {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const cyRef = useRef<Core | null>(null);

  const [graphData, setGraphData] = useState<GraphResponse>({ nodes: [], edges: [] });
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [entityFilter, setEntityFilter] = useState('');
  const [minConfidence, setMinConfidence] = useState(0);

  const [selectedNode, setSelectedNode] = useState<EntityDetailResponse | null>(null);
  const [nodeLoading, setNodeLoading] = useState(false);
  const [selectedEdge, setSelectedEdge] = useState<SelectedEdgeInfo | null>(null);

  async function loadGraph(entityKey?: string, confidence = minConfidence) {
    setLoading(true);
    setError(null);
    try {
      const data = await api.getGraph({
        entityKey: entityKey?.trim() || undefined,
        limitEdges: 90,
        minConfidence: confidence,
      });
      setGraphData(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load Neo4j graph');
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void loadGraph();
  }, []);

  useEffect(() => {
    if (!containerRef.current) return;
    if (cyRef.current) {
      cyRef.current.destroy();
      cyRef.current = null;
    }

    const elements = buildCytoscapeElements(graphData.nodes, graphData.edges);
    const cy = cytoscape({
      container: containerRef.current,
      elements,
      style: CYTOSCAPE_STYLESHEET,
      layout: {
        name: 'cose',
        animate: false,
        nodeDimensionsIncludeLabels: true,
        idealEdgeLength: 110,
        nodeRepulsion: 6000,
      },
    });

    cy.on('tap', 'node', (evt) => {
      const nodeId = evt.target.id() as string;
      setSelectedEdge(null);
      setNodeLoading(true);
      void api
        .getEntityDetail(nodeId)
        .then((detail) => setSelectedNode(detail))
        .catch(() => setSelectedNode(null))
        .finally(() => setNodeLoading(false));
    });

    cy.on('tap', 'edge', (evt) => {
      const d = evt.target.data() as Record<string, unknown>;
      setSelectedNode(null);
      setSelectedEdge({
        source: String(d.source ?? ''),
        target: String(d.target ?? ''),
        relationType: String(d.label ?? ''),
        sentimentLabel: String(d.sentimentLabel ?? 'neutral'),
        confidence: Number(d.confidence ?? 0),
        evidenceQuote: String(d.evidenceQuote ?? ''),
        articleTitle: String(d.articleTitle ?? ''),
        articleUrl: String(d.articleUrl ?? ''),
        publishedAt: String(d.publishedAt ?? ''),
      });
    });

    cyRef.current = cy;
    return () => {
      cy.destroy();
      cyRef.current = null;
    };
  }, [graphData]);

  function handleResetLayout() {
    if (!cyRef.current) return;
    cyRef.current
      .layout({
        name: 'cose',
        animate: true,
        animationDuration: 450,
        nodeDimensionsIncludeLabels: true,
        idealEdgeLength: 110,
      })
      .run();
  }

  return (
    <div className="space-y-4">
      {/* Controls Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-800 bg-slate-900/70 p-3">
        <div className="flex flex-wrap items-center gap-3">
          <div className="relative">
            <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-500" />
            <input
              type="text"
              value={entityFilter}
              onChange={(e) => setEntityFilter(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  void loadGraph(entityFilter.toLowerCase(), minConfidence);
                }
              }}
              placeholder="Filter normalized key (e.g. nvidia)"
              className="w-60 rounded border border-slate-700 bg-slate-950 py-1.5 pl-8 pr-3 font-mono text-xs text-slate-100 placeholder:text-slate-600 focus:border-cyan-500 focus:outline-none"
            />
          </div>

          <div className="flex items-center gap-2 text-xs text-slate-300">
            <Filter className="h-3.5 w-3.5 text-slate-400" />
            <span>Min LLM Confidence:</span>
            <input
              type="range"
              min={0}
              max={0.95}
              step={0.05}
              value={minConfidence}
              onChange={(e) => {
                const val = Number(e.target.value);
                setMinConfidence(val);
              }}
              className="w-24 accent-cyan-400"
            />
            <span className="w-10 font-mono text-cyan-400">{minConfidence.toFixed(2)}</span>
          </div>

          <button
            type="button"
            onClick={() => void loadGraph(entityFilter.toLowerCase(), minConfidence)}
            className="rounded border border-cyan-500/40 bg-cyan-500/15 px-3 py-1.5 text-xs font-medium text-cyan-200 hover:bg-cyan-500/25"
          >
            Apply Filter
          </button>

          {entityFilter && (
            <button
              type="button"
              onClick={() => {
                setEntityFilter('');
                void loadGraph('', minConfidence);
              }}
              className="rounded border border-slate-700 px-2.5 py-1.5 text-xs text-slate-300 hover:bg-slate-800"
            >
              Clear
            </button>
          )}
        </div>

        <div className="flex items-center gap-3">
          <div className="hidden items-center gap-2 text-[11px] text-slate-400 xl:flex">
            <span className="flex items-center gap-1">
              <span className="h-2 w-2 rounded-full bg-cyan-500" /> Company
            </span>
            <span className="flex items-center gap-1">
              <span className="h-2 w-2 rounded-full bg-violet-500" /> Person
            </span>
            <span className="flex items-center gap-1">
              <span className="h-2 w-2 rounded-full bg-amber-500" /> Regulator
            </span>
            <span className="flex items-center gap-1">
              <span className="h-2 w-2 rounded-full bg-indigo-500" /> Product
            </span>
          </div>
          <button
            type="button"
            onClick={handleResetLayout}
            className="flex items-center gap-1.5 rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-300 hover:bg-slate-800"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            <span>Reset Layout</span>
          </button>
        </div>
      </div>

      {/* Main Canvas + Inspector */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <div className="relative h-[580px] overflow-hidden rounded-lg border border-slate-800 bg-slate-950 lg:col-span-8">
          {loading && (
            <div className="absolute inset-0 z-10 flex items-center justify-center bg-slate-950/75 text-xs font-mono text-slate-300">
              Loading Neo4j Knowledge Graph…
            </div>
          )}
          {error && (
            <div className="absolute inset-0 z-10 flex items-center justify-center p-6 text-center text-sm text-rose-300">
              {error}
            </div>
          )}
          {!loading && !error && graphData.nodes.length === 0 && (
            <div className="absolute inset-0 z-10 flex flex-col items-center justify-center p-6 text-center text-slate-400">
              <Network className="mb-2 h-8 w-8 text-slate-600" />
              <p className="text-sm font-medium text-slate-300">No verified graph relationships yet</p>
              <p className="mt-1 max-w-md text-xs text-slate-500">
                Verified Neo4j entity relationships appear here as live RSS articles pass the Verbatim Evidence Gate.
              </p>
            </div>
          )}
          <div ref={containerRef} className="h-full w-full" />
        </div>

        {/* Inspector Drawer */}
        <aside className="flex h-[580px] flex-col overflow-y-auto rounded-lg border border-slate-800 bg-slate-900/70 p-4 lg:col-span-4">
          <h2 className="mb-3 flex items-center gap-2 border-b border-slate-800 pb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
            <ShieldCheck className="h-4 w-4 text-cyan-400" />
            <span>Graph Evidence Inspector</span>
          </h2>

          {nodeLoading && (
            <div className="py-8 text-center font-mono text-xs text-slate-400">
              Querying Neo4j entity profile…
            </div>
          )}

          {!nodeLoading && !selectedNode && !selectedEdge && (
            <div className="flex flex-1 flex-col items-center justify-center text-center text-xs text-slate-500">
              <p>Click any node or directed edge on the canvas.</p>
              <p className="mt-1 text-slate-600">
                Nodes load Cypher sentiment aggregations & source articles. Edges show the verbatim article quote.
              </p>
            </div>
          )}

          {!nodeLoading && selectedEdge && (
            <div className="space-y-4 text-xs">
              <div className="rounded border border-slate-800 bg-slate-950 p-3">
                <div className="font-mono text-[11px] text-slate-400">VERIFIED RELATION TRIPLE</div>
                <div className="mt-1.5 flex flex-wrap items-center gap-1.5 text-sm font-semibold text-slate-100">
                  <span className="text-cyan-300">{selectedEdge.source}</span>
                  <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[11px] text-amber-300">
                    {selectedEdge.relationType}
                  </span>
                  <span className="text-cyan-300">{selectedEdge.target}</span>
                </div>
                <div className="mt-2 flex flex-wrap gap-2 font-mono text-[11px]">
                  <span className="rounded border border-slate-700 px-2 py-0.5 text-slate-300">
                    Sentiment: {selectedEdge.sentimentLabel}
                  </span>
                  <span className="rounded border border-slate-700 px-2 py-0.5 text-slate-300">
                    LLM Confidence: {selectedEdge.confidence.toFixed(2)}
                  </span>
                </div>
              </div>

              <div className="rounded border border-emerald-500/30 bg-emerald-500/5 p-3">
                <div className="mb-1 flex items-center gap-1.5 font-mono text-[11px] text-emerald-400">
                  <Quote className="h-3.5 w-3.5" />
                  <span>VERBATIM EVIDENCE QUOTE</span>
                </div>
                <p className="italic leading-relaxed text-slate-200">
                  “{selectedEdge.evidenceQuote}”
                </p>
              </div>

              <div className="rounded border border-slate-800 bg-slate-950 p-3">
                <div className="font-mono text-[11px] text-slate-500">SOURCE ARTICLE</div>
                <p className="mt-1 font-medium text-slate-200">{selectedEdge.articleTitle}</p>
                {selectedEdge.publishedAt && (
                  <p className="mt-1 font-mono text-[10px] text-slate-500">
                    {new Date(selectedEdge.publishedAt).toLocaleString()}
                  </p>
                )}
                {selectedEdge.articleUrl && (
                  <a
                    href={selectedEdge.articleUrl}
                    target="_blank"
                    rel="noreferrer"
                    className="mt-2 inline-flex items-center gap-1 text-cyan-400 hover:underline"
                  >
                    <span>Open live article</span>
                    <ExternalLink className="h-3 w-3" />
                  </a>
                )}
              </div>
            </div>
          )}

          {!nodeLoading && selectedNode && (
            <div className="space-y-4 text-xs">
              <div className="rounded border border-slate-800 bg-slate-950 p-3">
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <h3 className="text-base font-semibold text-slate-100">
                      {selectedNode.name}
                    </h3>
                    <div className="mt-0.5 font-mono text-[11px] text-slate-400">
                      {selectedNode.entity_type}
                      {selectedNode.ticker ? ` • ${selectedNode.ticker}` : ''}
                    </div>
                  </div>
                  <span
                    className={`rounded px-2 py-0.5 font-mono text-xs font-semibold ${
                      selectedNode.avg_sentiment_score > 0.15
                        ? 'bg-emerald-500/15 text-emerald-300'
                        : selectedNode.avg_sentiment_score < -0.15
                        ? 'bg-rose-500/15 text-rose-300'
                        : 'bg-slate-800 text-slate-300'
                    }`}
                  >
                    {selectedNode.avg_sentiment_score >= 0 ? '+' : ''}
                    {selectedNode.avg_sentiment_score.toFixed(2)}
                  </span>
                </div>

                <div className="mt-3 grid grid-cols-4 gap-2 text-center font-mono text-[11px]">
                  <div className="rounded bg-slate-900 p-1.5">
                    <div className="text-slate-500">Mentions</div>
                    <div className="text-slate-100">{selectedNode.mention_count}</div>
                  </div>
                  <div className="rounded bg-slate-900 p-1.5">
                    <div className="text-emerald-500">Pos</div>
                    <div className="text-emerald-300">{selectedNode.positive_count}</div>
                  </div>
                  <div className="rounded bg-slate-900 p-1.5">
                    <div className="text-slate-400">Neu</div>
                    <div className="text-slate-200">{selectedNode.neutral_count}</div>
                  </div>
                  <div className="rounded bg-slate-900 p-1.5">
                    <div className="text-rose-500">Neg</div>
                    <div className="text-rose-300">{selectedNode.negative_count}</div>
                  </div>
                </div>

                {selectedNode.aliases.length > 0 && (
                  <div className="mt-2 text-[11px] text-slate-400">
                    Aliases: <span className="text-slate-300">{selectedNode.aliases.join(', ')}</span>
                  </div>
                )}
              </div>

              <div>
                <div className="mb-2 font-mono text-[11px] uppercase text-slate-400">
                  Source Articles ({selectedNode.articles.length})
                </div>
                <div className="space-y-2">
                  {selectedNode.articles.map((art) => (
                    <div
                      key={art.article_id}
                      className="rounded border border-slate-800 bg-slate-950 p-2.5"
                    >
                      <a
                        href={art.url}
                        target="_blank"
                        rel="noreferrer"
                        className="flex items-start justify-between gap-2 font-medium text-cyan-300 hover:underline"
                      >
                        <span>{art.title}</span>
                        <ExternalLink className="mt-0.5 h-3 w-3 shrink-0" />
                      </a>
                      <div className="mt-1 flex items-center gap-2 font-mono text-[10px] text-slate-500">
                        <span>{art.source}</span>
                        <span>•</span>
                        <span>{art.sentiment_label} ({art.sentiment_score.toFixed(2)})</span>
                      </div>
                      <p className="mt-1 text-slate-300">{art.rationale}</p>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </aside>
      </div>
    </div>
  );
}
