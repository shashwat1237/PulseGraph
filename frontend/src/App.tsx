import { useCallback, useEffect, useState } from 'react';
import { BarChart3, MessageSquareCode, Network, ShieldCheck } from 'lucide-react';
import { api } from './api';
import { AskConsole } from './components/AskConsole';
import { GraphExplorer } from './components/GraphExplorer';
import { IngestionAuditLog } from './components/IngestionAuditLog';
import { SentimentLedger } from './components/SentimentLedger';
import { StatusBar } from './components/StatusBar';
import type { HealthResponse, IngestStatusResponse, StatsResponse } from './types';

type ViewTab = 'ask' | 'graph' | 'sentiment' | 'audit';

export function App() {
  const [activeTab, setActiveTab] = useState<ViewTab>('ask');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [stats, setStats] = useState<StatsResponse | null>(null);
  const [ingestStatus, setIngestStatus] = useState<IngestStatusResponse | null>(null);

  const refreshTelemetry = useCallback(async () => {
    try {
      const [h, s, i] = await Promise.all([
        api.getHealth(),
        api.getStats(),
        api.getIngestStatus(),
      ]);
      setHealth(h);
      setStats(s);
      setIngestStatus(i);
    } catch {
      // Transient startup errors handled gracefully on next poll
    }
  }, []);

  useEffect(() => {
    void refreshTelemetry();
  }, [refreshTelemetry]);

  // Poll /api/ingest/status every 2 seconds while background ingestion is running
  useEffect(() => {
    if (ingestStatus?.status !== 'running') return;
    const timer = window.setInterval(() => {
      void refreshTelemetry();
    }, 2000);
    return () => window.clearInterval(timer);
  }, [ingestStatus?.status, refreshTelemetry]);

  const tabs: { id: ViewTab; label: string; icon: typeof MessageSquareCode }[] = [
    { id: 'ask', label: 'Hybrid Ask', icon: MessageSquareCode },
    { id: 'graph', label: 'Knowledge Graph', icon: Network },
    { id: 'sentiment', label: 'Entity Sentiment Ledger', icon: BarChart3 },
    { id: 'audit', label: 'Live Feed & Honesty Audit', icon: ShieldCheck },
  ];

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <StatusBar
        health={health}
        stats={stats}
        ingestStatus={ingestStatus}
        onIngestStarted={() => {
          void refreshTelemetry();
        }}
      />

      <main className="mx-auto max-w-[1440px] px-4 py-5 sm:px-6">
        {/* View Switcher */}
        <nav className="mb-5 flex flex-wrap gap-2 border-b border-slate-800 pb-3">
          {tabs.map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`flex items-center gap-2 rounded-lg border px-3.5 py-2 text-xs font-medium transition ${
                  active
                    ? 'border-cyan-500/50 bg-cyan-500/15 text-cyan-200'
                    : 'border-slate-800 bg-slate-900/60 text-slate-400 hover:border-slate-700 hover:text-slate-200'
                }`}
              >
                <Icon className="h-4 w-4" />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </nav>

        {activeTab === 'ask' && <AskConsole stats={stats} ingestStatus={ingestStatus} />}
        {activeTab === 'graph' && <GraphExplorer />}
        {activeTab === 'sentiment' && <SentimentLedger />}
        {activeTab === 'audit' && <IngestionAuditLog ingestStatus={ingestStatus} />}
      </main>
    </div>
  );
}

export default App;
