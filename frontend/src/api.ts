import type {
  ArticleListItem,
  AskResponse,
  EntityDetailResponse,
  EntityListItem,
  GraphResponse,
  HealthResponse,
  IngestAcceptedResponse,
  IngestStatusResponse,
  StatsResponse,
} from './types';

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, init);
  if (!resp.ok) {
    let message = `HTTP ${resp.status}`;
    try {
      const data = (await resp.json()) as { detail?: string };
      if (data?.detail) {
        message = data.detail;
      }
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(message);
  }
  return (await resp.json()) as T;
}

export const api = {
  getHealth: () => requestJson<HealthResponse>('/api/health'),

  getStats: () => requestJson<StatsResponse>('/api/stats'),

  getIngestStatus: () => requestJson<IngestStatusResponse>('/api/ingest/status'),

  triggerIngest: (maxArticles: number, adminKey?: string) => {
    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
    };
    if (adminKey && adminKey.trim()) {
      headers['X-Admin-Key'] = adminKey.trim();
    }
    return requestJson<IngestAcceptedResponse>('/api/ingest', {
      method: 'POST',
      headers,
      body: JSON.stringify({ max_articles: maxArticles }),
    });
  },

  askHybridRag: (question: string, topK = 6) =>
    requestJson<AskResponse>('/api/ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, top_k: topK }),
    }),

  getGraph: (params?: { entityKey?: string; limitEdges?: number; minConfidence?: number }) => {
    const qs = new URLSearchParams();
    if (params?.entityKey) qs.set('entity_key', params.entityKey);
    if (params?.limitEdges !== undefined) qs.set('limit_edges', String(params.limitEdges));
    if (params?.minConfidence !== undefined) qs.set('min_confidence', String(params.minConfidence));
    const suffix = qs.toString() ? `?${qs.toString()}` : '';
    return requestJson<GraphResponse>(`/api/graph${suffix}`);
  },

  getEntities: (params?: { entityType?: string; search?: string; limit?: number }) => {
    const qs = new URLSearchParams();
    if (params?.entityType) qs.set('entity_type', params.entityType);
    if (params?.search) qs.set('search', params.search);
    if (params?.limit !== undefined) qs.set('limit', String(params.limit));
    const suffix = qs.toString() ? `?${qs.toString()}` : '';
    return requestJson<EntityListItem[]>(`/api/entities${suffix}`);
  },

  getEntityDetail: (normalizedKey: string) =>
    requestJson<EntityDetailResponse>(`/api/entities/${encodeURIComponent(normalizedKey)}`),

  getArticles: (params?: { limit?: number; sentiment?: string }) => {
    const qs = new URLSearchParams();
    if (params?.limit !== undefined) qs.set('limit', String(params.limit));
    if (params?.sentiment) qs.set('sentiment', params.sentiment);
    const suffix = qs.toString() ? `?${qs.toString()}` : '';
    return requestJson<ArticleListItem[]>(`/api/articles${suffix}`);
  },
} as const;
