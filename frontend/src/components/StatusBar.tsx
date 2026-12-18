import { useState } from 'react';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Database,
  KeyRound,
  RefreshCw,
  X,
} from 'lucide-react';
import { api } from '../api';
import type { HealthResponse, IngestStatusResponse, StatsResponse } from '../types';

interface StatusBarProps {
  health: HealthResponse | null;
  stats: StatsResponse | null;
  ingestStatus: IngestStatusResponse | null;
  onIngestStarted: () => void;
}

export function StatusBar({
  health,
  stats,
  ingestStatus,
  onIngestStarted,
}: StatusBarProps) {
  const [popoverOpen, setPopoverOpen] = useState(false);
  const [maxArticles, setMaxArticles] = useState(15);
  const [adminKey, setAdminKey] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const isRunning = ingestStatus?.status === 'running';
  const progressPct =
    isRunning && ingestStatus && ingestStatus.articles_target > 0
      ? Math.min(
          100,
          Math.round((ingestStatus.articles_processed / ingestStatus.articles_target) * 100),
        )
      : 0;

  async function handleStartIngest() {
    setSubmitting(true);
    setErrorMsg(null);
    try {
      await api.triggerIngest(maxArticles, adminKey);
      setPopoverOpen(false);
      onIngestStarted();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to trigger ingestion');
    } finally {
      setSubmitting(false);
    }
  }

  const embeddingLabel =
    health?.embedding_mode === 'cloudflare_ai'
      ? 'CF AI'
      : health?.embedding_mode === 'hf_api'
      ? 'HF API'
      : 'ONNX';

  return (
    <header className="sticky top-0 z-30 border-b border-slate-800 bg-slate-950/95 backdrop-blur">
      <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-cyan-500/30 bg-cyan-500/10 text-cyan-400">
            <Activity className="h-5 w-5" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-base font-semibold tracking-tight text-slate-100">
                PulseGraph
              </h1>
              <span className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 font-mono text-[10px] uppercase tracking-wider text-cyan-400">
                Live GraphRAG
              </span>
            </div>
            <p className="text-xs text-slate-400">
              Hybrid GraphRAG • Groq + Neo4j + ChromaDB
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          {/* Neo4j Pill */}
          <div
            className={`flex items-center gap-1.5 rounded-md border px-2.5 py-1 font-mono ${
              health?.neo4j_connected
                ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
                : 'border-rose-500/30 bg-rose-500/10 text-rose-300'
            }`}
            title={
              health?.neo4j_connected
                ? 'Neo4j AuraDB Connected'
                : health?.errors.join('; ') || 'Neo4j Disconnected'
            }
          >
            {health?.neo4j_connected ? (
              <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
            ) : (
              <AlertTriangle className="h-3.5 w-3.5 text-rose-400" />
            )}
            <span>Neo4j:</span>
            <span className="text-slate-100">
              {stats ? `${stats.articles_count}A / ${stats.entities_count}E / ${stats.relations_count}R` : '…'}
            </span>
          </div>

          {/* Vector Store Pill */}
          <div
            className={`flex items-center gap-1.5 rounded-md border px-2.5 py-1 font-mono ${
              health?.chroma_connected
                ? 'border-cyan-500/30 bg-cyan-500/10 text-cyan-300'
                : 'border-rose-500/30 bg-rose-500/10 text-rose-300'
            }`}
            title={`Active vector backend: ${health?.vector_backend ?? 'chromadb'}`}
          >
            <Database className="h-3.5 w-3.5" />
            <span>
              {health?.vector_backend === 'sqlite_numpy_cosine' ? 'SQLite Cosine:' : 'Chroma:'}
            </span>
            <span className="text-slate-100">
              {stats ? `${stats.chroma_chunks_count} chunks` : '…'}
            </span>
          </div>

          {/* Groq Model + Embedding Mode */}
          <div className="hidden items-center gap-1.5 rounded-md border border-slate-800 bg-slate-900 px-2.5 py-1 font-mono text-slate-300 md:flex">
            <Cpu className="h-3.5 w-3.5 text-amber-400" />
            <span>{health?.groq_model ?? 'groq'}</span>
            <span className="text-slate-600">|</span>
            <span className="text-cyan-400">{embeddingLabel}</span>
          </div>

          {/* Ingest Live RSS Button & Popover */}
          <div className="relative">
            <button
              type="button"
              onClick={() => setPopoverOpen((prev) => !prev)}
              className={`flex items-center gap-1.5 rounded-md border px-3 py-1.5 font-medium transition ${
                isRunning
                  ? 'border-amber-500/40 bg-amber-500/15 text-amber-300'
                  : 'border-cyan-500/40 bg-cyan-500/15 text-cyan-200 hover:bg-cyan-500/25'
              }`}
            >
              <RefreshCw className={`h-3.5 w-3.5 ${isRunning ? 'animate-spin' : ''}`} />
              <span>
                {isRunning && ingestStatus
                  ? `Ingesting ${ingestStatus.articles_processed}/${ingestStatus.articles_target}`
                  : 'Ingest Live RSS'}
              </span>
            </button>

            {popoverOpen && (
              <div className="absolute right-0 top-11 z-40 w-80 rounded-lg border border-slate-700 bg-slate-900 p-4 shadow-2xl">
                <div className="mb-3 flex items-center justify-between">
                  <span className="text-sm font-semibold text-slate-100">
                    Trigger Live RSS Ingestion
                  </span>
                  <button
                    type="button"
                    onClick={() => setPopoverOpen(false)}
                    className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
                  >
                    <X className="h-4 w-4" />
                  </button>
                </div>

                <div className="space-y-3">
                  <div>
                    <div className="mb-1 flex items-center justify-between text-xs text-slate-300">
                      <span>Max articles to process</span>
                      <span className="font-mono text-cyan-400">{maxArticles}</span>
                    </div>
                    <input
                      type="range"
                      min={10}
                      max={40}
                      step={5}
                      value={maxArticles}
                      onChange={(e) => setMaxArticles(Number(e.target.value))}
                      className="w-full accent-cyan-400"
                    />
                    <div className="mt-1 flex justify-between font-mono text-[10px] text-slate-500">
                      <span>10</span>
                      <span>20</span>
                      <span>30</span>
                      <span>40</span>
                    </div>
                  </div>

                  <div>
                    <label className="mb-1 flex items-center gap-1 text-xs text-slate-300">
                      <KeyRound className="h-3 w-3 text-slate-400" />
                      <span>Admin Key (if configured)</span>
                    </label>
                    <input
                      type="password"
                      value={adminKey}
                      onChange={(e) => setAdminKey(e.target.value)}
                      placeholder="X-Admin-Key"
                      className="w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-slate-100 placeholder:text-slate-600 focus:border-cyan-500 focus:outline-none"
                    />
                  </div>

                  {errorMsg && (
                    <div className="rounded border border-rose-500/40 bg-rose-500/10 p-2 text-xs text-rose-300">
                      {errorMsg}
                    </div>
                  )}

                  <button
                    type="button"
                    disabled={submitting || isRunning}
                    onClick={handleStartIngest}
                    className="w-full rounded-md bg-cyan-600 px-3 py-2 text-xs font-semibold text-white transition hover:bg-cyan-500 disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    {isRunning
                      ? 'Ingestion Running…'
                      : submitting
                      ? 'Starting…'
                      : 'Fetch & Extract Live Feeds'}
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Real-time background ingestion progress strip */}
      {isRunning && ingestStatus && (
        <div className="border-t border-slate-800/80 bg-slate-900/90 px-4 py-1.5 sm:px-6">
          <div className="mx-auto flex max-w-[1440px] items-center justify-between gap-4 text-xs">
            <div className="flex min-w-0 items-center gap-2 text-amber-300">
              <RefreshCw className="h-3 w-3 shrink-0 animate-spin" />
              <span className="truncate font-mono">
                {ingestStatus.current_article_title
                  ? `Extracting: ${ingestStatus.current_article_title}`
                  : 'Fetching live RSS feeds & checking Neo4j duplicates…'}
              </span>
            </div>
            <div className="flex shrink-0 items-center gap-3 font-mono text-[11px] text-slate-300">
              <span>
                {ingestStatus.articles_processed}/{ingestStatus.articles_target} articles
              </span>
              <span>+{ingestStatus.triples_accepted} triples</span>
              <span className="text-amber-400">
                {ingestStatus.dropped_unverified_triples} dropped
              </span>
              <div className="h-1.5 w-24 overflow-hidden rounded-full bg-slate-800">
                <div
                  className="h-full bg-cyan-400 transition-all duration-300"
                  style={{ width: `${progressPct}%` }}
                />
              </div>
            </div>
          </div>
        </div>
      )}
    </header>
  );
}
