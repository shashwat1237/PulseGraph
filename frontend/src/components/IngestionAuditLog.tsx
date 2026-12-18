import { useEffect, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  ExternalLink,
  FileText,
  Search,
  ShieldAlert,
} from 'lucide-react';
import { api } from '../api';
import type { ArticleListItem, IngestStatusResponse } from '../types';

interface IngestionAuditLogProps {
  ingestStatus: IngestStatusResponse | null;
}

export function IngestionAuditLog({ ingestStatus }: IngestionAuditLogProps) {
  const [articles, setArticles] = useState<ArticleListItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [sentimentFilter, setSentimentFilter] = useState('');
  const [search, setSearch] = useState('');

  async function loadArticles(sentiment?: string) {
    setLoading(true);
    try {
      const data = await api.getArticles({
        limit: 60,
        sentiment: sentiment || undefined,
      });
      setArticles(data);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void loadArticles(sentimentFilter);
  }, [sentimentFilter, ingestStatus?.articles_processed]);

  const filtered = articles.filter((a) => {
    if (!search.trim()) return true;
    const q = search.toLowerCase();
    return (
      a.title.toLowerCase().includes(q) ||
      a.source.toLowerCase().includes(q) ||
      a.summary.toLowerCase().includes(q)
    );
  });

  const totalTriples =
    (ingestStatus?.triples_accepted ?? 0) + (ingestStatus?.dropped_unverified_triples ?? 0);

  return (
    <div className="space-y-5">
      {/* Algorithmic Honesty Audit Cards */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-4">
        <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-4">
          <div className="font-mono text-[11px] uppercase text-slate-400">
            RSS Feeds Status
          </div>
          <div className="mt-1.5 flex items-baseline gap-2 font-mono">
            <span className="text-2xl font-bold text-emerald-400">
              {ingestStatus?.feeds_succeeded ?? 0}
            </span>
            <span className="text-xs text-slate-400">
              / {ingestStatus?.feeds_attempted ?? 0} succeeded
            </span>
          </div>
          <div className="mt-1 font-mono text-[11px] text-slate-500">
            Status: {ingestStatus?.status ?? 'idle'}
            {ingestStatus?.duration_ms ? ` (${(ingestStatus.duration_ms / 1000).toFixed(1)}s)` : ''}
          </div>
        </div>

        <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-4">
          <div className="font-mono text-[11px] uppercase text-slate-400">
            Content Extraction Honesty
          </div>
          <div className="mt-1.5 flex items-baseline gap-2 font-mono">
            <span className="text-2xl font-bold text-cyan-400">
              {ingestStatus?.full_article_count ?? 0}
            </span>
            <span className="text-xs text-slate-400">full_article</span>
          </div>
          <div className="mt-1 font-mono text-[11px] text-amber-300">
            {ingestStatus?.rss_summary_only_count ?? 0} rss_summary_only fallback
          </div>
        </div>

        <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-4">
          <div className="font-mono text-[11px] uppercase text-slate-400">
            Verbatim Evidence Gate
          </div>
          <div className="mt-1.5 flex items-baseline gap-2 font-mono">
            <span className="text-2xl font-bold text-emerald-400">
              {ingestStatus?.triples_accepted ?? 0}
            </span>
            <span className="text-xs text-slate-400">/ {totalTriples} extracted accepted</span>
          </div>
          <div className="mt-1 flex items-center gap-1 font-mono text-[11px] text-rose-400">
            <ShieldAlert className="h-3 w-3" />
            <span>{ingestStatus?.dropped_unverified_triples ?? 0} unverified triples dropped</span>
          </div>
        </div>

        <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-4">
          <div className="font-mono text-[11px] uppercase text-slate-400">
            Deduplication & Errors
          </div>
          <div className="mt-1.5 flex items-baseline gap-2 font-mono">
            <span className="text-2xl font-bold text-slate-100">
              {ingestStatus?.articles_skipped_existing ?? 0}
            </span>
            <span className="text-xs text-slate-400">existing skipped</span>
          </div>
          <div className="mt-1 font-mono text-[11px] text-slate-400">
            LLM errors: {ingestStatus?.llm_errors ?? 0}
          </div>
        </div>
      </div>

      {/* Real Feed Errors List (only shown if any feed failed) */}
      {ingestStatus && ingestStatus.feed_errors.length > 0 && (
        <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 text-xs">
          <div className="mb-1 flex items-center gap-1.5 font-mono font-semibold text-amber-300">
            <AlertTriangle className="h-4 w-4" />
            <span>RSS Feed Fetch Errors ({ingestStatus.feed_errors.length})</span>
          </div>
          <ul className="list-disc space-y-1 pl-5 font-mono text-[11px] text-amber-200/90">
            {ingestStatus.feed_errors.map((err, i) => (
              <li key={i}>{err}</li>
            ))}
          </ul>
        </div>
      )}

      {/* Searchable Live Articles Table */}
      <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <FileText className="h-4 w-4 text-cyan-400" />
            <h2 className="text-sm font-semibold text-slate-100">
              Ingested Live Articles ({filtered.length})
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-500" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Filter title or source…"
                className="w-56 rounded border border-slate-700 bg-slate-950 py-1.5 pl-8 pr-3 text-xs text-slate-100 placeholder:text-slate-600 focus:border-cyan-500 focus:outline-none"
              />
            </div>

            <select
              value={sentimentFilter}
              onChange={(e) => setSentimentFilter(e.target.value)}
              className="rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200 focus:border-cyan-500 focus:outline-none"
            >
              <option value="">All Sentiments</option>
              <option value="positive">Positive</option>
              <option value="neutral">Neutral</option>
              <option value="negative">Negative</option>
            </select>
          </div>
        </div>

        <div className="space-y-3">
          {loading ? (
            <p className="py-8 text-center font-mono text-xs text-slate-400">
              Loading live articles from Neo4j…
            </p>
          ) : filtered.length === 0 ? (
            <p className="py-8 text-center text-xs text-slate-500">
              No ingested articles found.
            </p>
          ) : (
            filtered.map((art) => (
              <article
                key={art.article_id}
                className="rounded-lg border border-slate-800 bg-slate-950 p-3.5 text-xs"
              >
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <a
                    href={art.url}
                    target="_blank"
                    rel="noreferrer"
                    className="flex items-center gap-1.5 text-sm font-medium text-cyan-300 hover:underline"
                  >
                    <span>{art.title}</span>
                    <ExternalLink className="h-3.5 w-3.5 shrink-0" />
                  </a>
                  <div className="flex flex-wrap items-center gap-1.5 font-mono text-[10px]">
                    <span
                      className={`rounded px-2 py-0.5 ${
                        art.overall_sentiment === 'positive'
                          ? 'bg-emerald-500/15 text-emerald-300'
                          : art.overall_sentiment === 'negative'
                          ? 'bg-rose-500/15 text-rose-300'
                          : 'bg-slate-800 text-slate-300'
                      }`}
                    >
                      {art.overall_sentiment}
                    </span>
                    <span
                      className={`inline-flex items-center gap-1 rounded px-2 py-0.5 ${
                        art.content_mode === 'full_article'
                          ? 'bg-cyan-500/15 text-cyan-300'
                          : 'bg-amber-500/15 text-amber-300'
                      }`}
                    >
                      <CheckCircle2 className="h-2.5 w-2.5" />
                      {art.content_mode}
                    </span>
                  </div>
                </div>

                <div className="mt-1 font-mono text-[11px] text-slate-500">
                  {art.source} • {new Date(art.published_at).toLocaleString()} • Model:{' '}
                  <span className="text-slate-400">{art.extracted_by_model}</span>
                </div>

                <p className="mt-2 leading-relaxed text-slate-300">{art.summary}</p>

                {art.entities.length > 0 && (
                  <div className="mt-2.5 flex flex-wrap gap-1.5">
                    {art.entities.map((ent) => (
                      <span
                        key={ent.normalized_key}
                        className="rounded border border-slate-800 bg-slate-900 px-2 py-0.5 font-mono text-[10px] text-slate-300"
                      >
                        {ent.name}{' '}
                        <span
                          className={
                            ent.sentiment_score > 0.15
                              ? 'text-emerald-400'
                              : ent.sentiment_score < -0.15
                              ? 'text-rose-400'
                              : 'text-slate-400'
                          }
                        >
                          {ent.sentiment_score >= 0 ? '+' : ''}
                          {ent.sentiment_score.toFixed(2)}
                        </span>
                      </span>
                    ))}
                  </div>
                )}
              </article>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
