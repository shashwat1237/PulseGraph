import { Fragment, useEffect, useRef, useState } from 'react';
import cytoscape, { type Core } from 'cytoscape';
import {
  AlertCircle,
  ArrowRight,
  Clock,
  Database,
  ExternalLink,
  GitBranch,
  Network,
  RefreshCw,
  Send,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import { api } from '../api';
import type { AskResponse, IngestStatusResponse, StatsResponse } from '../types';
import { buildCytoscapeElements, CYTOSCAPE_STYLESHEET } from './GraphExplorer';

interface AskConsoleProps {
  stats: StatsResponse | null;
  ingestStatus: IngestStatusResponse | null;
}

type EvidenceTab = 'vector' | 'graph' | 'subgraph';

export function AskConsole({ stats, ingestStatus }: AskConsoleProps) {
  const [question, setQuestion] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AskResponse | null>(null);
  const [activeTab, setActiveTab] = useState<EvidenceTab>('vector');
  const [highlightedCitation, setHighlightedCitation] = useState<string | null>(null);

  const miniGraphRef = useRef<HTMLDivElement | null>(null);
  const miniCyRef = useRef<Core | null>(null);

  async function submitQuestion(qText: string) {
    const trimmed = qText.trim();
    if (trimmed.length < 3) return;
    setQuestion(trimmed);
    setLoading(true);
    setError(null);
    setHighlightedCitation(null);
    try {
      const resp = await api.askHybridRag(trimmed, 6);
      setResult(resp);
      if (resp.vector_hits.length > 0) {
        setActiveTab('vector');
      } else if (resp.graph_triples.length > 0) {
        setActiveTab('graph');
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Query failed');
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    if (activeTab !== 'subgraph' || !miniGraphRef.current || !result) return;
    if (miniCyRef.current) {
      miniCyRef.current.destroy();
      miniCyRef.current = null;
    }
    if (result.subgraph.nodes.length === 0) return;

    const cy = cytoscape({
      container: miniGraphRef.current,
      elements: buildCytoscapeElements(result.subgraph.nodes, result.subgraph.edges),
      style: CYTOSCAPE_STYLESHEET,
      layout: {
        name: 'cose',
        animate: false,
        nodeDimensionsIncludeLabels: true,
        idealEdgeLength: 95,
      },
    });
    miniCyRef.current = cy;
    return () => {
      cy.destroy();
      miniCyRef.current = null;
    };
  }, [activeTab, result]);

  function handleCitationClick(citation: string) {
    setHighlightedCitation(citation);
    if (citation.startsWith('V')) {
      setActiveTab('vector');
    } else if (citation.startsWith('G')) {
      setActiveTab('graph');
    }
  }

  function renderInlineTokens(text: string, keyPrefix: string) {
    const boldSegments = text.split(/(\*\*[^*]+\*\*)/g);
    return boldSegments.map((seg, segIdx) => {
      const isBold = seg.startsWith('**') && seg.endsWith('**') && seg.length > 4;
      const innerText = isBold ? seg.slice(2, -2) : seg;
      const citeParts = innerText.split(/(\[[VGS]\d+\])/g);
      const renderedParts = citeParts.map((part, partIdx) => {
        if (/^\[[VGS]\d+\]$/.test(part)) {
          const cid = part.slice(1, -1);
          return (
            <button
              key={`${keyPrefix}-${segIdx}-${partIdx}`}
              type="button"
              onClick={() => handleCitationClick(cid)}
              className="mx-0.5 inline-flex items-center rounded border border-cyan-500/40 bg-cyan-500/15 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-cyan-300 hover:bg-cyan-500/30"
            >
              {part}
            </button>
          );
        }
        return <Fragment key={`${keyPrefix}-${segIdx}-${partIdx}`}>{part}</Fragment>;
      });

      if (isBold) {
        return (
          <strong key={`${keyPrefix}-b-${segIdx}`} className="font-semibold text-slate-100">
            {renderedParts}
          </strong>
        );
      }
      return <Fragment key={`${keyPrefix}-t-${segIdx}`}>{renderedParts}</Fragment>;
    });
  }

  function renderFormattedAnswer(text: string) {
    const lines = text.split('\n');
    return lines.map((line, lineIdx) => {
      const trimmed = line.trim();
      if (trimmed.startsWith('### ')) {
        return (
          <h4
            key={lineIdx}
            className="mt-4 first:mt-0 border-b border-slate-800 pb-1 text-xs font-semibold uppercase tracking-wider text-cyan-400"
          >
            {trimmed.replace(/^###\s+/, '').replace(/\*\*/g, '')}
          </h4>
        );
      }
      if (!trimmed) {
        return <div key={lineIdx} className="h-2" />;
      }
      if (trimmed.startsWith('- ') || trimmed.startsWith('* ')) {
        const bulletContent = trimmed.slice(2);
        return (
          <div
            key={lineIdx}
            className="flex items-start gap-2 pl-1 text-sm leading-relaxed text-slate-200"
          >
            <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-cyan-400" />
            <div>{renderInlineTokens(bulletContent, `l-${lineIdx}`)}</div>
          </div>
        );
      }

      return (
        <p key={lineIdx} className="text-sm leading-relaxed text-slate-200">
          {renderInlineTokens(line, `l-${lineIdx}`)}
        </p>
      );
    });
  }

  const topEntities = stats?.top_entities ?? [];
  const isInitialIngestRunning =
    ingestStatus?.status === 'running' && (stats?.articles_count ?? 0) === 0;

  return (
    <div className="space-y-5">
      {/* Query Bar */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 sm:p-5">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void submitQuestion(question);
          }}
          className="flex flex-col gap-3 sm:flex-row"
        >
          <input
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Ask across live RSS articles, entity sentiment, and multi-hop Neo4j supply/competitor links…"
            className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-4 py-2.5 text-sm text-slate-100 placeholder:text-slate-500 focus:border-cyan-500 focus:outline-none"
          />
          <button
            type="submit"
            disabled={loading || question.trim().length < 3}
            className="inline-flex items-center justify-center gap-2 rounded-lg bg-cyan-600 px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-cyan-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {loading ? (
              <RefreshCw className="h-4 w-4 animate-spin" />
            ) : (
              <Send className="h-4 w-4" />
            )}
            <span>{loading ? 'Querying GraphRAG…' : 'Ask Hybrid RAG'}</span>
          </button>
        </form>

        {/* Dynamic Live Entity Chips OR Honest Initial Ingestion Banner */}
        <div className="mt-3">
          {isInitialIngestRunning && ingestStatus ? (
            <div className="flex items-center gap-2.5 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
              <RefreshCw className="h-4 w-4 shrink-0 animate-spin text-amber-400" />
              <span>
                Initial live RSS ingestion is running ({ingestStatus.articles_processed}/
                {ingestStatus.articles_target} articles processed). Dynamic Neo4j entity prompts
                will appear automatically as soon as entities are indexed.
              </span>
            </div>
          ) : topEntities.length > 0 ? (
            <div className="flex flex-wrap items-center gap-2">
              <span className="flex items-center gap-1 font-mono text-[11px] text-slate-400">
                <Sparkles className="h-3 w-3 text-cyan-400" />
                Live Neo4j Entities:
              </span>
              {topEntities.slice(0, 6).map((ent) => {
                const prompt = `What are the latest market signals and graph connections for ${ent.name}?`;
                return (
                  <button
                    key={ent.normalized_key}
                    type="button"
                    onClick={() => void submitQuestion(prompt)}
                    className="rounded-full border border-slate-700 bg-slate-950 px-3 py-1 text-xs text-slate-300 transition hover:border-cyan-500/50 hover:text-cyan-200"
                  >
                    {ent.name}
                    {ent.ticker ? ` (${ent.ticker})` : ''}
                    <span className="ml-1.5 font-mono text-[10px] text-slate-500">
                      {ent.mention_count}
                    </span>
                  </button>
                );
              })}
            </div>
          ) : (
            <p className="font-mono text-[11px] text-slate-500">
              No entities indexed in Neo4j yet. Use “Ingest Live RSS” in the header to populate live articles.
            </p>
          )}
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-4 text-sm text-rose-200">
          {error}
        </div>
      )}

      {/* Result + Glass-Box Evidence Inspector */}
      {result && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          {/* Answer Card */}
          <div className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/70 p-5 lg:col-span-6">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
              {result.grounded ? (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/40 bg-emerald-500/15 px-3 py-1 font-mono text-[11px] font-semibold text-emerald-300">
                  <ShieldCheck className="h-3.5 w-3.5" />
                  GROUNDED IN LIVE EVIDENCE
                </span>
              ) : (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/40 bg-amber-500/15 px-3 py-1 font-mono text-[11px] font-semibold text-amber-300">
                  <AlertCircle className="h-3.5 w-3.5" />
                  INSUFFICIENT EVIDENCE — ABSTAINED
                </span>
              )}

              {result.matched_entities.length > 0 && (
                <div className="flex flex-wrap gap-1 font-mono text-[10px]">
                  {result.matched_entities.map((k) => (
                    <span
                      key={k}
                      className="rounded border border-slate-700 bg-slate-950 px-1.5 py-0.5 text-cyan-300"
                    >
                      {k}
                    </span>
                  ))}
                </div>
              )}
            </div>

            <div className="space-y-2">{renderFormattedAnswer(result.answer)}</div>

            {/* Real Latency Telemetry Strip */}
            <div className="mt-4 flex flex-wrap items-center gap-2 rounded-lg border border-slate-800 bg-slate-950 px-3 py-2 font-mono text-[11px] text-slate-400">
              <Clock className="h-3.5 w-3.5 text-cyan-400" />
              <span>Entity: {result.trace.entity_resolution_ms}ms</span>
              <span className="text-slate-700">|</span>
              <span>Vector: {result.trace.vector_search_ms}ms</span>
              <span className="text-slate-700">|</span>
              <span>Graph: {result.trace.graph_query_ms}ms</span>
              <span className="text-slate-700">|</span>
              <span>Groq: {result.trace.llm_synthesis_ms}ms</span>
              <span className="text-slate-700">|</span>
              <span className="text-slate-200">
                Model: {result.trace.model_used ?? 'none (abstained)'}
              </span>
            </div>
          </div>

          {/* Evidence Inspector */}
          <div className="flex flex-col rounded-xl border border-slate-800 bg-slate-900/70 p-4 lg:col-span-6">
            <div className="mb-3 flex flex-wrap gap-2 border-b border-slate-800 pb-3">
              <button
                type="button"
                onClick={() => setActiveTab('vector')}
                className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
                  activeTab === 'vector'
                    ? 'bg-cyan-500/20 text-cyan-200 border border-cyan-500/40'
                    : 'text-slate-400 hover:bg-slate-800 hover:text-slate-200'
                }`}
              >
                <Database className="h-3.5 w-3.5" />
                <span>ChromaDB Vector Hits ({result.vector_hits.length})</span>
              </button>
              <button
                type="button"
                onClick={() => setActiveTab('graph')}
                className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
                  activeTab === 'graph'
                    ? 'bg-cyan-500/20 text-cyan-200 border border-cyan-500/40'
                    : 'text-slate-400 hover:bg-slate-800 hover:text-slate-200'
                }`}
              >
                <GitBranch className="h-3.5 w-3.5" />
                <span>
                  Neo4j Triples ({result.graph_triples.length} / 2-Hop:{' '}
                  {result.two_hop_paths.length})
                </span>
              </button>
              <button
                type="button"
                onClick={() => setActiveTab('subgraph')}
                className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
                  activeTab === 'subgraph'
                    ? 'bg-cyan-500/20 text-cyan-200 border border-cyan-500/40'
                    : 'text-slate-400 hover:bg-slate-800 hover:text-slate-200'
                }`}
              >
                <Network className="h-3.5 w-3.5" />
                <span>Query Subgraph ({result.subgraph.nodes.length})</span>
              </button>
            </div>

            {activeTab === 'vector' && (
              <div className="max-h-[480px] space-y-3 overflow-y-auto pr-1">
                {result.vector_hits.length === 0 ? (
                  <p className="py-8 text-center text-xs text-slate-500">
                    No ChromaDB chunks exceeded cosine similarity 0.25.
                  </p>
                ) : (
                  result.vector_hits.map((hit) => {
                    const isHighlighted = highlightedCitation === hit.citation_id;
                    return (
                      <div
                        key={hit.chunk_id}
                        className={`rounded-lg border p-3 text-xs transition ${
                          isHighlighted
                            ? 'border-cyan-400 bg-cyan-500/10'
                            : 'border-slate-800 bg-slate-950'
                        }`}
                      >
                        <div className="flex items-start justify-between gap-2">
                          <div className="flex items-center gap-2">
                            <span className="rounded bg-cyan-500/20 px-1.5 py-0.5 font-mono text-[11px] font-bold text-cyan-300">
                              [{hit.citation_id}]
                            </span>
                            <a
                              href={hit.url}
                              target="_blank"
                              rel="noreferrer"
                              className="font-medium text-slate-100 hover:text-cyan-300 hover:underline"
                            >
                              {hit.title}
                            </a>
                          </div>
                          <ExternalLink className="h-3.5 w-3.5 shrink-0 text-slate-500" />
                        </div>

                        <div className="mt-2 flex items-center justify-between gap-3 font-mono text-[10px] text-slate-400">
                          <span>
                            {hit.source} • {new Date(hit.published_at).toLocaleDateString()}
                          </span>
                          <div className="flex items-center gap-2">
                            <span>cos={hit.cosine_similarity.toFixed(4)}</span>
                            <div className="h-1.5 w-20 overflow-hidden rounded-full bg-slate-800">
                              <div
                                className="h-full bg-emerald-400"
                                style={{ width: `${Math.round(hit.cosine_similarity * 100)}%` }}
                              />
                            </div>
                          </div>
                        </div>

                        <p className="mt-2 leading-relaxed text-slate-300">{hit.excerpt}</p>
                      </div>
                    );
                  })
                )}
              </div>
            )}

            {activeTab === 'graph' && (
              <div className="max-h-[480px] space-y-3 overflow-y-auto pr-1 text-xs">
                {result.graph_triples.length === 0 && result.two_hop_paths.length === 0 ? (
                  <p className="py-8 text-center text-slate-500">
                    No matching Neo4j graph relationships found for this query.
                  </p>
                ) : (
                  <>
                    {result.graph_triples.map((t) => {
                      const isHighlighted = highlightedCitation === t.citation_id;
                      return (
                        <div
                          key={`${t.citation_id}-${t.article_id}-${t.source_key}-${t.target_key}`}
                          className={`rounded-lg border p-3 transition ${
                            isHighlighted
                              ? 'border-cyan-400 bg-cyan-500/10'
                              : 'border-slate-800 bg-slate-950'
                          }`}
                        >
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <div className="flex flex-wrap items-center gap-1.5 font-medium text-slate-100">
                              <span className="rounded bg-cyan-500/20 px-1.5 py-0.5 font-mono text-[11px] font-bold text-cyan-300">
                                [{t.citation_id}]
                              </span>
                              <span>{t.source}</span>
                              <ArrowRight className="h-3 w-3 text-slate-500" />
                              <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-amber-300">
                                {t.relation_type}
                              </span>
                              <ArrowRight className="h-3 w-3 text-slate-500" />
                              <span>{t.target}</span>
                            </div>
                            <span
                              className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
                                t.sentiment_label === 'positive'
                                  ? 'bg-emerald-500/15 text-emerald-300'
                                  : t.sentiment_label === 'negative'
                                  ? 'bg-rose-500/15 text-rose-300'
                                  : 'bg-slate-800 text-slate-300'
                              }`}
                            >
                              {t.sentiment_label} • LLM conf {t.confidence.toFixed(2)}
                            </span>
                          </div>

                          <p className="mt-2 rounded border-l-2 border-emerald-500/50 bg-slate-900/80 pl-2.5 py-1 italic text-slate-300">
                            “{t.evidence_quote}”
                          </p>

                          <a
                            href={t.article_url}
                            target="_blank"
                            rel="noreferrer"
                            className="mt-2 inline-flex items-center gap-1 text-[11px] text-cyan-400 hover:underline"
                          >
                            <span>{t.article_title}</span>
                            <ExternalLink className="h-3 w-3" />
                          </a>
                        </div>
                      );
                    })}

                    {result.two_hop_paths.length > 0 && (
                      <div className="pt-2">
                        <div className="mb-2 font-mono text-[11px] uppercase text-amber-300">
                          2-Hop Ripple Paths ({result.two_hop_paths.length})
                        </div>
                        <div className="space-y-2">
                          {result.two_hop_paths.map((p, idx) => (
                            <div
                              key={idx}
                              className="rounded-lg border border-slate-800 bg-slate-950 p-2.5"
                            >
                              <div className="flex flex-wrap items-center gap-1.5 font-mono text-[11px] text-slate-200">
                                <span className="text-cyan-300">{p.start_name}</span>
                                <span className="text-amber-300">-[{p.rel_1}]-</span>
                                <span className="text-slate-100">{p.mid_name}</span>
                                <span className="text-amber-300">-[{p.rel_2}]-</span>
                                <span className="text-cyan-300">{p.end_name}</span>
                              </div>
                              <div className="mt-1.5 space-y-1 text-[11px] italic text-slate-400">
                                <p>Hop 1: “{p.quote_1}”</p>
                                <p>Hop 2: “{p.quote_2}”</p>
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </>
                )}
              </div>
            )}

            {activeTab === 'subgraph' && (
              <div className="h-[440px] w-full overflow-hidden rounded-lg border border-slate-800 bg-slate-950">
                {result.subgraph.nodes.length === 0 ? (
                  <div className="flex h-full items-center justify-center text-xs text-slate-500">
                    No graph subgraph returned for this query.
                  </div>
                ) : (
                  <div ref={miniGraphRef} className="h-full w-full" />
                )}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
