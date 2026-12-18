export type SentimentLabel = 'positive' | 'negative' | 'neutral';
export type ContentMode = 'full_article' | 'rss_summary_only';

export interface TopEntityStat {
  normalized_key: string;
  name: string;
  entity_type: string;
  ticker: string | null;
  mention_count: number;
  avg_sentiment_score: number;
}

export interface IngestStatusResponse {
  status: 'idle' | 'running' | 'completed' | 'failed';
  job_id: string | null;
  started_at: string | null;
  finished_at: string | null;
  feeds_attempted: number;
  feeds_succeeded: number;
  feed_errors: string[];
  articles_discovered: number;
  articles_skipped_existing: number;
  articles_processed: number;
  articles_target: number;
  full_article_count: number;
  rss_summary_only_count: number;
  entities_upserted: number;
  triples_accepted: number;
  dropped_unverified_triples: number;
  llm_errors: number;
  current_article_title: string | null;
  last_error: string | null;
  duration_ms: number | null;
}

export interface HealthResponse {
  status: 'ok' | 'degraded';
  neo4j_connected: boolean;
  chroma_connected: boolean;
  vector_backend: string;
  groq_configured: boolean;
  embedding_mode: string;
  embedding_model: string;
  groq_model: string;
  groq_fallback_model: string;
  neo4j_articles: number;
  chroma_chunks: number;
  hydrated_from_neo4j_count: number;
  last_heartbeat: string | null;
  errors: string[];
}

export interface StatsResponse {
  articles_count: number;
  entities_count: number;
  relations_count: number;
  chroma_chunks_count: number;
  top_entities: TopEntityStat[];
  last_ingest_summary: IngestStatusResponse | null;
}

export interface IngestAcceptedResponse {
  status: string;
  job_id: string;
  max_articles: number;
  message: string;
}

export interface VectorHit {
  citation_id: string;
  chunk_id: string;
  article_id: string;
  title: string;
  url: string;
  source: string;
  published_at: string;
  overall_sentiment: string;
  cosine_similarity: number;
  excerpt: string;
}

export interface GraphTriple {
  citation_id: string;
  source: string;
  source_key: string;
  source_type: string;
  relation_type: string;
  target: string;
  target_key: string;
  target_type: string;
  sentiment_label: string;
  confidence: number;
  evidence_quote: string;
  article_id: string;
  article_title: string;
  article_url: string;
  published_at: string;
}

export interface TwoHopPath {
  start_name: string;
  start_key: string;
  rel_1: string;
  mid_name: string;
  mid_key: string;
  rel_2: string;
  end_name: string;
  end_key: string;
  quote_1: string;
  quote_2: string;
}

export interface EntitySentimentRollup {
  citation_id: string;
  normalized_key: string;
  name: string;
  entity_type: string;
  ticker: string | null;
  mention_count: number;
  avg_sentiment_score: number;
  positive_count: number;
  neutral_count: number;
  negative_count: number;
}

export interface GraphNode {
  id: string;
  label: string;
  entity_type: string;
  ticker: string | null;
  mention_count: number;
  avg_sentiment: number;
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
  relation_type: string;
  sentiment_label: string;
  confidence: number;
  evidence_quote: string;
  article_id: string;
  article_title: string;
  article_url: string;
  published_at: string;
}

export interface SubgraphData {
  nodes: GraphNode[];
  edges: GraphEdge[];
}

export interface QueryTrace {
  entity_resolution_ms: number;
  vector_search_ms: number;
  graph_query_ms: number;
  llm_synthesis_ms: number;
  total_ms: number;
  model_used: string | null;
  embedding_mode: string;
}

export interface AskResponse {
  question: string;
  answer: string;
  grounded: boolean;
  abstention_reason: string | null;
  matched_entities: string[];
  vector_hits: VectorHit[];
  graph_triples: GraphTriple[];
  two_hop_paths: TwoHopPath[];
  sentiment_rollups: EntitySentimentRollup[];
  subgraph: SubgraphData;
  trace: QueryTrace;
}

export interface GraphResponse {
  nodes: GraphNode[];
  edges: GraphEdge[];
}

export interface EntityListItem {
  normalized_key: string;
  name: string;
  entity_type: string;
  ticker: string | null;
  mention_count: number;
  avg_sentiment_score: number;
  positive_count: number;
  neutral_count: number;
  negative_count: number;
  relation_count: number;
}

export interface EntityMentionArticle {
  article_id: string;
  title: string;
  url: string;
  source: string;
  published_at: string;
  content_mode: string;
  sentiment_label: string;
  sentiment_score: number;
  rationale: string;
}

export interface EntityDetailResponse {
  normalized_key: string;
  name: string;
  entity_type: string;
  ticker: string | null;
  aliases: string[];
  mention_count: number;
  avg_sentiment_score: number;
  positive_count: number;
  neutral_count: number;
  negative_count: number;
  relations: GraphEdge[];
  articles: EntityMentionArticle[];
}

export interface ArticleEntityTag {
  normalized_key: string;
  name: string;
  entity_type: string;
  sentiment_label: string;
  sentiment_score: number;
}

export interface ArticleListItem {
  article_id: string;
  title: string;
  url: string;
  source: string;
  published_at: string;
  content_mode: string;
  summary: string;
  overall_sentiment: string;
  extracted_by_model: string;
  ingested_at: string;
  entities: ArticleEntityTag[];
}
