"""Strict Pydantic v2 schemas for extraction, API contracts, and telemetry."""

from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator, model_validator

EntityType = Literal[
    "Company",
    "Person",
    "Product",
    "Regulator",
    "Sector",
    "Country",
    "Index",
]

RelationType = Literal[
    "SUPPLIES",
    "PARTNERS_WITH",
    "COMPETES_WITH",
    "ACQUIRES",
    "INVESTS_IN",
    "INVESTIGATES",
    "SUES",
    "REGULATES",
    "LEADS",
    "LAUNCHES",
    "IMPACTS",
    "SUBSIDIARY_OF",
    "DEPENDS_ON",
    "REPORTS_ON",
]

SentimentLabel = Literal["positive", "negative", "neutral"]
ContentMode = Literal["full_article", "rss_summary_only"]

ALLOWED_ENTITY_TYPES: tuple[str, ...] = (
    "Company",
    "Person",
    "Product",
    "Regulator",
    "Sector",
    "Country",
    "Index",
)

ALLOWED_RELATIONS: frozenset[str] = frozenset(
    {
        "SUPPLIES",
        "PARTNERS_WITH",
        "COMPETES_WITH",
        "ACQUIRES",
        "INVESTS_IN",
        "INVESTIGATES",
        "SUES",
        "REGULATES",
        "LEADS",
        "LAUNCHES",
        "IMPACTS",
        "SUBSIDIARY_OF",
        "DEPENDS_ON",
        "REPORTS_ON",
    }
)


class ExtractedEntity(BaseModel):
    """Structured entity extracted from a single news article."""

    canonical_name: str = Field(..., min_length=1, max_length=120)
    entity_type: EntityType
    ticker: Optional[str] = Field(default=None, max_length=16)
    sentiment_label: SentimentLabel
    sentiment_score: float = Field(..., ge=-1.0, le=1.0)
    sentiment_rationale: str = Field(..., min_length=3, max_length=400)

    @field_validator("canonical_name", "sentiment_rationale", mode="before")
    @classmethod
    def _clean_text(cls, value: str) -> str:
        return value.strip() if isinstance(value, str) else value

    @field_validator("ticker", mode="before")
    @classmethod
    def _clean_ticker(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = str(value).strip().upper()
        if not cleaned or cleaned in {"NONE", "NULL", "N/A", "NA"}:
            return None
        return cleaned

    @model_validator(mode="after")
    def _align_sentiment_label(self) -> "ExtractedEntity":
        # Keep label mathematically consistent with score thresholds while rejecting out-of-range scores.
        if self.sentiment_score > 0.15:
            self.sentiment_label = "positive"
        elif self.sentiment_score < -0.15:
            self.sentiment_label = "negative"
        else:
            self.sentiment_label = "neutral"
        return self


class ExtractedRelation(BaseModel):
    """Directed relationship triple grounded by a verbatim quote."""

    source_entity: str = Field(..., min_length=1, max_length=120)
    relation_type: RelationType
    target_entity: str = Field(..., min_length=1, max_length=120)
    sentiment_label: SentimentLabel
    confidence: float = Field(..., ge=0.0, le=1.0)
    evidence_quote: str = Field(..., min_length=1, max_length=600)

    @field_validator("source_entity", "target_entity", "evidence_quote", mode="before")
    @classmethod
    def _clean_fields(cls, value: str) -> str:
        return value.strip() if isinstance(value, str) else value

    @model_validator(mode="after")
    def _reject_self_loop(self) -> "ExtractedRelation":
        if self.source_entity.lower() == self.target_entity.lower():
            raise ValueError("source_entity and target_entity must be distinct")
        return self


class ArticleExtraction(BaseModel):
    """Complete structured extraction returned by Groq for one live article."""

    article_summary: str = Field(..., min_length=10, max_length=1000)
    overall_sentiment: SentimentLabel
    entities: list[ExtractedEntity] = Field(default_factory=list, max_length=10)
    relations: list[ExtractedRelation] = Field(default_factory=list, max_length=12)


class QueryEntityExtraction(BaseModel):
    """Entity candidates extracted from a user question."""

    entities: list[str] = Field(default_factory=list, max_length=8)


class TopEntityStat(BaseModel):
    normalized_key: str
    name: str
    entity_type: str
    ticker: Optional[str] = None
    mention_count: int
    avg_sentiment_score: float


class IngestStatusResponse(BaseModel):
    status: Literal["idle", "running", "completed", "failed"]
    job_id: Optional[str] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    feeds_attempted: int = 0
    feeds_succeeded: int = 0
    feed_errors: list[str] = Field(default_factory=list)
    articles_discovered: int = 0
    articles_skipped_existing: int = 0
    articles_processed: int = 0
    articles_target: int = 0
    full_article_count: int = 0
    rss_summary_only_count: int = 0
    entities_upserted: int = 0
    triples_accepted: int = 0
    dropped_unverified_triples: int = 0
    llm_errors: int = 0
    current_article_title: Optional[str] = None
    last_error: Optional[str] = None
    duration_ms: Optional[float] = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    neo4j_connected: bool
    chroma_connected: bool
    vector_backend: str = "chromadb"
    groq_configured: bool
    embedding_mode: str
    embedding_model: str
    groq_model: str
    groq_fallback_model: str
    neo4j_articles: int = 0
    chroma_chunks: int = 0
    hydrated_from_neo4j_count: int = 0
    last_heartbeat: Optional[str] = None
    errors: list[str] = Field(default_factory=list)


class StatsResponse(BaseModel):
    articles_count: int
    entities_count: int
    relations_count: int
    chroma_chunks_count: int
    top_entities: list[TopEntityStat] = Field(default_factory=list)
    last_ingest_summary: Optional[IngestStatusResponse] = None


class IngestRequest(BaseModel):
    max_articles: int = Field(default=20, ge=5, le=50)


class IngestAcceptedResponse(BaseModel):
    status: str
    job_id: str
    max_articles: int
    message: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    top_k: int = Field(default=6, ge=1, le=12)

    @field_validator("question", mode="before")
    @classmethod
    def _strip_question(cls, value: str) -> str:
        return value.strip() if isinstance(value, str) else value


class VectorHit(BaseModel):
    citation_id: str
    chunk_id: str
    article_id: str
    title: str
    url: str
    source: str
    published_at: str
    overall_sentiment: str
    cosine_similarity: float
    excerpt: str


class GraphTriple(BaseModel):
    citation_id: str
    source: str
    source_key: str
    source_type: str
    relation_type: str
    target: str
    target_key: str
    target_type: str
    sentiment_label: str
    confidence: float
    evidence_quote: str
    article_id: str
    article_title: str
    article_url: str
    published_at: str


class TwoHopPath(BaseModel):
    start_name: str
    start_key: str
    rel_1: str
    mid_name: str
    mid_key: str
    rel_2: str
    end_name: str
    end_key: str
    quote_1: str
    quote_2: str


class EntitySentimentRollup(BaseModel):
    citation_id: str
    normalized_key: str
    name: str
    entity_type: str
    ticker: Optional[str] = None
    mention_count: int
    avg_sentiment_score: float
    positive_count: int
    neutral_count: int
    negative_count: int


class GraphNode(BaseModel):
    id: str
    label: str
    entity_type: str
    ticker: Optional[str] = None
    mention_count: int = 0
    avg_sentiment: float = 0.0


class GraphEdge(BaseModel):
    id: str
    source: str
    target: str
    relation_type: str
    sentiment_label: str
    confidence: float
    evidence_quote: str
    article_id: str
    article_title: str
    article_url: str
    published_at: str


class SubgraphData(BaseModel):
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)


class QueryTrace(BaseModel):
    entity_resolution_ms: float = 0.0
    vector_search_ms: float = 0.0
    graph_query_ms: float = 0.0
    llm_synthesis_ms: float = 0.0
    total_ms: float = 0.0
    model_used: Optional[str] = None
    embedding_mode: str


class AskResponse(BaseModel):
    question: str
    answer: str
    grounded: bool
    abstention_reason: Optional[str] = None
    matched_entities: list[str] = Field(default_factory=list)
    vector_hits: list[VectorHit] = Field(default_factory=list)
    graph_triples: list[GraphTriple] = Field(default_factory=list)
    two_hop_paths: list[TwoHopPath] = Field(default_factory=list)
    sentiment_rollups: list[EntitySentimentRollup] = Field(default_factory=list)
    subgraph: SubgraphData = Field(default_factory=SubgraphData)
    trace: QueryTrace


class GraphResponse(BaseModel):
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)


class EntityListItem(BaseModel):
    normalized_key: str
    name: str
    entity_type: str
    ticker: Optional[str] = None
    mention_count: int
    avg_sentiment_score: float
    positive_count: int
    neutral_count: int
    negative_count: int
    relation_count: int


class EntityMentionArticle(BaseModel):
    article_id: str
    title: str
    url: str
    source: str
    published_at: str
    content_mode: str
    sentiment_label: str
    sentiment_score: float
    rationale: str


class EntityDetailResponse(BaseModel):
    normalized_key: str
    name: str
    entity_type: str
    ticker: Optional[str] = None
    aliases: list[str] = Field(default_factory=list)
    mention_count: int
    avg_sentiment_score: float
    positive_count: int
    neutral_count: int
    negative_count: int
    relations: list[GraphEdge] = Field(default_factory=list)
    articles: list[EntityMentionArticle] = Field(default_factory=list)


class ArticleEntityTag(BaseModel):
    normalized_key: str
    name: str
    entity_type: str
    sentiment_label: str
    sentiment_score: float


class ArticleListItem(BaseModel):
    article_id: str
    title: str
    url: str
    source: str
    published_at: str
    content_mode: str
    summary: str
    overall_sentiment: str
    extracted_by_model: str
    ingested_at: str
    entities: list[ArticleEntityTag] = Field(default_factory=list)


class KeepaliveResponse(BaseModel):
    status: str
    last_ping: str
    ping_count: int
