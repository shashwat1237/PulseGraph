import { useEffect, useMemo, useState } from 'react';
import { ArrowUpDown, ExternalLink, Search, X } from 'lucide-react';
import { api } from '../api';
import type { EntityDetailResponse, EntityListItem } from '../types';

type SortField = 'mention_count' | 'avg_sentiment_score' | 'relation_count' | 'name';

export function SentimentLedger() {
  const [entities, setEntities] = useState<EntityListItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [search, setSearch] = useState('');
  const [entityType, setEntityType] = useState('');
  const [sortField, setSortField] = useState<SortField>('mention_count');
  const [sortAsc, setSortAsc] = useState(false);

  const [selectedDetail, setSelectedDetail] = useState<EntityDetailResponse | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);

  async function fetchEntities() {
    setLoading(true);
    setError(null);
    try {
      const data = await api.getEntities({
        entityType: entityType || undefined,
        search: search || undefined,
        limit: 100,
      });
      setEntities(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load entity ledger');
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void fetchEntities();
  }, [entityType]);

  const sorted = useMemo(() => {
    const copy = [...entities];
    copy.sort((a, b) => {
      const dir = sortAsc ? 1 : -1;
      if (sortField === 'name') {
        return a.name.localeCompare(b.name) * dir;
      }
      return (a[sortField] - b[sortField]) * dir;
    });
    return copy;
  }, [entities, sortField, sortAsc]);

  function toggleSort(field: SortField) {
    if (sortField === field) {
      setSortAsc((prev) => !prev);
    } else {
      setSortField(field);
      setSortAsc(field === 'name');
    }
  }

  function openEntityDrawer(key: string) {
    setDetailLoading(true);
    void api
      .getEntityDetail(key)
      .then((d) => setSelectedDetail(d))
      .catch(() => setSelectedDetail(null))
      .finally(() => setDetailLoading(false));
  }

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
      <div className={selectedDetail || detailLoading ? 'lg:col-span-8' : 'lg:col-span-12'}>
        {/* Filter Toolbar */}
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-800 bg-slate-900/70 p-3">
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-500" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') void fetchEntities();
                }}
                placeholder="Search entity or ticker…"
                className="w-56 rounded border border-slate-700 bg-slate-950 py-1.5 pl-8 pr-3 text-xs text-slate-100 placeholder:text-slate-600 focus:border-cyan-500 focus:outline-none"
              />
            </div>

            <select
              value={entityType}
              onChange={(e) => setEntityType(e.target.value)}
              className="rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200 focus:border-cyan-500 focus:outline-none"
            >
              <option value="">All Entity Types</option>
              <option value="Company">Company</option>
              <option value="Person">Person</option>
              <option value="Regulator">Regulator</option>
              <option value="Product">Product</option>
              <option value="Sector">Sector</option>
              <option value="Country">Country</option>
              <option value="Index">Index</option>
            </select>

            <button
              type="button"
              onClick={() => void fetchEntities()}
              className="rounded border border-cyan-500/40 bg-cyan-500/15 px-3 py-1.5 text-xs font-medium text-cyan-200 hover:bg-cyan-500/25"
            >
              Search
            </button>
          </div>

          <span className="font-mono text-xs text-slate-400">
            {sorted.length} Cypher-aggregated entities
          </span>
        </div>

        {error && (
          <div className="mb-3 rounded border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200">
            {error}
          </div>
        )}

        <div className="overflow-x-auto rounded-lg border border-slate-800 bg-slate-900/70">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 bg-slate-950 font-mono text-[11px] uppercase text-slate-400">
              <tr>
                <th className="px-4 py-3">
                  <button
                    type="button"
                    onClick={() => toggleSort('name')}
                    className="inline-flex items-center gap-1 hover:text-slate-200"
                  >
                    Entity <ArrowUpDown className="h-3 w-3" />
                  </button>
                </th>
                <th className="px-3 py-3">Type</th>
                <th className="px-3 py-3">Ticker</th>
                <th className="px-3 py-3 text-right">
                  <button
                    type="button"
                    onClick={() => toggleSort('mention_count')}
                    className="inline-flex items-center gap-1 hover:text-slate-200"
                  >
                    Mentions <ArrowUpDown className="h-3 w-3" />
                  </button>
                </th>
                <th className="px-4 py-3">
                  <button
                    type="button"
                    onClick={() => toggleSort('avg_sentiment_score')}
                    className="inline-flex items-center gap-1 hover:text-slate-200"
                  >
                    Mean Sentiment <ArrowUpDown className="h-3 w-3" />
                  </button>
                </th>
                <th className="px-3 py-3">Pos / Neu / Neg</th>
                <th className="px-3 py-3 text-right">
                  <button
                    type="button"
                    onClick={() => toggleSort('relation_count')}
                    className="inline-flex items-center gap-1 hover:text-slate-200"
                  >
                    Graph Links <ArrowUpDown className="h-3 w-3" />
                  </button>
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80">
              {loading ? (
                <tr>
                  <td colSpan={7} className="py-10 text-center font-mono text-slate-400">
                    Querying Neo4j sentiment rollups…
                  </td>
                </tr>
              ) : sorted.length === 0 ? (
                <tr>
                  <td colSpan={7} className="py-10 text-center text-slate-500">
                    No matching entities in Neo4j yet.
                  </td>
                </tr>
              ) : (
                sorted.map((ent) => {
                  const pct = Math.min(100, Math.abs(ent.avg_sentiment_score) * 100);
                  const isPos = ent.avg_sentiment_score > 0.15;
                  const isNeg = ent.avg_sentiment_score < -0.15;
                  return (
                    <tr
                      key={ent.normalized_key}
                      onClick={() => openEntityDrawer(ent.normalized_key)}
                      className="cursor-pointer transition hover:bg-slate-800/60"
                    >
                      <td className="px-4 py-2.5 font-medium text-slate-100">{ent.name}</td>
                      <td className="px-3 py-2.5 font-mono text-[11px] text-slate-400">
                        {ent.entity_type}
                      </td>
                      <td className="px-3 py-2.5 font-mono text-[11px] text-cyan-300">
                        {ent.ticker ?? '—'}
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono text-slate-200">
                        {ent.mention_count}
                      </td>
                      <td className="px-4 py-2.5">
                        <div className="flex items-center gap-2">
                          <span
                            className={`w-12 font-mono text-[11px] font-semibold ${
                              isPos
                                ? 'text-emerald-300'
                                : isNeg
                                ? 'text-rose-300'
                                : 'text-slate-300'
                            }`}
                          >
                            {ent.avg_sentiment_score >= 0 ? '+' : ''}
                            {ent.avg_sentiment_score.toFixed(2)}
                          </span>
                          {/* Diverging bar around center */}
                          <div className="relative h-2 w-24 overflow-hidden rounded bg-slate-800">
                            <div className="absolute left-1/2 top-0 h-full w-px bg-slate-600" />
                            {ent.avg_sentiment_score >= 0 ? (
                              <div
                                className="absolute left-1/2 top-0 h-full bg-emerald-500"
                                style={{ width: `${pct / 2}%` }}
                              />
                            ) : (
                              <div
                                className="absolute right-1/2 top-0 h-full bg-rose-500"
                                style={{ width: `${pct / 2}%` }}
                              />
                            )}
                          </div>
                        </div>
                      </td>
                      <td className="px-3 py-2.5 font-mono text-[11px]">
                        <span className="text-emerald-400">{ent.positive_count}</span>
                        <span className="text-slate-600"> / </span>
                        <span className="text-slate-300">{ent.neutral_count}</span>
                        <span className="text-slate-600"> / </span>
                        <span className="text-rose-400">{ent.negative_count}</span>
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono text-cyan-300">
                        {ent.relation_count}
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>

      {(selectedDetail || detailLoading) && (
        <aside className="max-h-[640px] overflow-y-auto rounded-lg border border-slate-800 bg-slate-900/80 p-4 lg:col-span-4">
          <div className="mb-3 flex items-center justify-between border-b border-slate-800 pb-2">
            <h3 className="text-sm font-semibold text-slate-100">
              {selectedDetail ? selectedDetail.name : 'Loading entity…'}
            </h3>
            <button
              type="button"
              onClick={() => setSelectedDetail(null)}
              className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
            >
              <X className="h-4 w-4" />
            </button>
          </div>

          {detailLoading ? (
            <p className="py-6 text-center font-mono text-xs text-slate-400">Loading…</p>
          ) : (
            selectedDetail && (
              <div className="space-y-3 text-xs">
                <div className="font-mono text-[11px] text-slate-400">
                  {selectedDetail.entity_type}
                  {selectedDetail.ticker ? ` • ${selectedDetail.ticker}` : ''} •{' '}
                  {selectedDetail.mention_count} mentions
                </div>

                <div className="space-y-2">
                  {selectedDetail.articles.map((art) => (
                    <div
                      key={art.article_id}
                      className="rounded border border-slate-800 bg-slate-950 p-3"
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
                        <span>{art.content_mode}</span>
                        <span>•</span>
                        <span>
                          {art.sentiment_label} ({art.sentiment_score.toFixed(2)})
                        </span>
                      </div>
                      <p className="mt-1.5 text-slate-300">{art.rationale}</p>
                    </div>
                  ))}
                </div>
              </div>
            )
          )}
        </aside>
      )}
    </div>
  );
}
