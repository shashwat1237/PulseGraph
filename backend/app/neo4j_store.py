"""Neo4j AuraDB 5.x async store: schema constraints, parameterized MERGE writes, multi-hop Cypher."""

from datetime import datetime, timezone
import logging
import os
from typing import Any, Optional

import certifi
from neo4j import AsyncDriver, AsyncGraphDatabase

from app.schemas import (
    ALLOWED_RELATIONS,
    ArticleEntityTag,
    ArticleExtraction,
    ArticleListItem,
    EntityDetailResponse,
    EntityListItem,
    EntityMentionArticle,
    EntitySentimentRollup,
    GraphEdge,
    GraphNode,
    GraphResponse,
    GraphTriple,
    TopEntityStat,
    TwoHopPath,
)
from app.utils import normalize_entity_key, normalize_title

logger = logging.getLogger(__name__)


class Neo4jStore:
    """Async Neo4j AuraDB 5.x repository for Articles, Entities, and Grounded Relations."""

    def __init__(self, uri: str, username: str, password: str) -> None:
        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
        self._driver: AsyncDriver = AsyncGraphDatabase.driver(uri, auth=(username, password))

    async def close(self) -> None:
        await self._driver.close()

    async def ensure_schema(self) -> None:
        """Create idempotent Neo4j 5.x constraints and indexes."""
        statements = (
            "CREATE CONSTRAINT article_id_unique IF NOT EXISTS FOR (a:Article) REQUIRE a.article_id IS UNIQUE",
            "CREATE CONSTRAINT entity_key_unique IF NOT EXISTS FOR (e:Entity) REQUIRE e.normalized_key IS UNIQUE",
            "CREATE INDEX entity_name_idx IF NOT EXISTS FOR (e:Entity) ON (e.name)",
            "CREATE INDEX article_published_idx IF NOT EXISTS FOR (a:Article) ON (a.published_at)",
        )
        async with self._driver.session() as session:
            for stmt in statements:
                await session.run(stmt)

    async def check_connectivity(self) -> bool:
        async with self._driver.session() as session:
            result = await session.run("RETURN 1 AS ok")
            record = await result.single()
            return bool(record and record["ok"] == 1)

    async def write_keepalive(self) -> dict[str, Any]:
        """Write heartbeat node to keep Neo4j AuraDB Free active."""
        query = """
        MERGE (hb:SystemHeartbeat {id: 'keepalive'})
        SET hb.last_ping = datetime(),
            hb.ping_count = coalesce(hb.ping_count, 0) + 1
        RETURN toString(hb.last_ping) AS last_ping, hb.ping_count AS ping_count
        """
        async with self._driver.session() as session:
            result = await session.run(query)
            record = await result.single()
            return {
                "last_ping": record["last_ping"] if record else datetime.now(timezone.utc).isoformat(),
                "ping_count": int(record["ping_count"]) if record else 1,
            }

    async def get_last_heartbeat(self) -> Optional[str]:
        query = "MATCH (hb:SystemHeartbeat {id: 'keepalive'}) RETURN toString(hb.last_ping) AS last_ping"
        async with self._driver.session() as session:
            result = await session.run(query)
            record = await result.single()
            return record["last_ping"] if record else None

    async def get_existing_article_ids(self, article_ids: list[str]) -> set[str]:
        if not article_ids:
            return set()
        query = "MATCH (a:Article) WHERE a.article_id IN $article_ids RETURN a.article_id AS article_id"
        async with self._driver.session() as session:
            result = await session.run(query, article_ids=article_ids)
            return {record["article_id"] async for record in result}

    async def get_existing_normalized_titles(self) -> set[str]:
        """Return normalized headlines of all stored articles for cross-source deduplication."""
        query = "MATCH (a:Article) RETURN coalesce(a.normalized_title, '') AS norm_title, a.title AS title"
        titles: set[str] = set()
        async with self._driver.session() as session:
            result = await session.run(query)
            async for rec in result:
                norm = rec["norm_title"] or normalize_title(rec["title"] or "")
                if norm:
                    titles.add(norm)
        return titles

    async def get_article_count(self) -> int:
        query = "MATCH (a:Article) RETURN count(a) AS cnt"
        async with self._driver.session() as session:
            result = await session.run(query)
            record = await result.single()
            return int(record["cnt"]) if record else 0

    async def upsert_article_graph(
        self,
        *,
        article_id: str,
        title: str,
        url: str,
        source: str,
        published_at: str,
        content_mode: str,
        raw_text: str,
        extraction: ArticleExtraction,
        verified_relations: list[dict[str, Any]],
        extracted_by_model: str,
        ingested_at: str,
    ) -> int:
        """Persist Article, Entities, MENTIONS edges, and whitelisted Entity-to-Entity relations."""
        article_query = """
        MERGE (a:Article {article_id: $article_id})
        SET a.title = $title,
            a.normalized_title = $normalized_title,
            a.url = $url,
            a.source = $source,
            a.published_at = $published_at,
            a.content_mode = $content_mode,
            a.raw_text = $raw_text,
            a.summary = $summary,
            a.overall_sentiment = $overall_sentiment,
            a.extracted_by_model = $extracted_by_model,
            a.ingested_at = $ingested_at
        """

        entity_query = """
        MATCH (a:Article {article_id: $article_id})
        UNWIND $entities AS ent
        MERGE (e:Entity {normalized_key: ent.normalized_key})
        ON CREATE SET
            e.name = ent.canonical_name,
            e.entity_type = ent.entity_type,
            e.ticker = ent.ticker,
            e.aliases = [ent.canonical_name],
            e.updated_at = $ingested_at
        ON MATCH SET
            e.name = coalesce(e.name, ent.canonical_name),
            e.entity_type = coalesce(e.entity_type, ent.entity_type),
            e.ticker = coalesce(e.ticker, ent.ticker),
            e.aliases = reduce(
                acc = [],
                x IN coalesce(e.aliases, []) + [ent.canonical_name] |
                CASE WHEN x IS NULL OR x = '' OR x IN acc THEN acc ELSE acc + x END
            ),
            e.updated_at = $ingested_at
        MERGE (a)-[m:MENTIONS]->(e)
        SET m.sentiment_label = ent.sentiment_label,
            m.sentiment_score = ent.sentiment_score,
            m.rationale = ent.sentiment_rationale,
            m.published_at = $published_at
        RETURN count(e) AS entities_count
        """

        entity_rows = []
        seen_keys: set[str] = set()
        for ent in extraction.entities:
            norm_key = normalize_entity_key(ent.canonical_name)
            if not norm_key or norm_key in seen_keys:
                continue
            seen_keys.add(norm_key)
            entity_rows.append(
                {
                    "normalized_key": norm_key,
                    "canonical_name": ent.canonical_name,
                    "entity_type": ent.entity_type,
                    "ticker": ent.ticker,
                    "sentiment_label": ent.sentiment_label,
                    "sentiment_score": float(ent.sentiment_score),
                    "sentiment_rationale": ent.sentiment_rationale,
                }
            )

        async with self._driver.session() as session:
            await session.run(
                article_query,
                article_id=article_id,
                title=title,
                normalized_title=normalize_title(title),
                url=url,
                source=source,
                published_at=published_at,
                content_mode=content_mode,
                raw_text=raw_text,
                summary=extraction.article_summary,
                overall_sentiment=extraction.overall_sentiment,
                extracted_by_model=extracted_by_model,
                ingested_at=ingested_at,
            )

            entities_upserted = 0
            if entity_rows:
                res = await session.run(
                    entity_query,
                    article_id=article_id,
                    entities=entity_rows,
                    published_at=published_at,
                    ingested_at=ingested_at,
                )
                rec = await res.single()
                entities_upserted = int(rec["entities_count"]) if rec else 0

            for rel in verified_relations:
                rel_type = rel["relation_type"]
                if rel_type not in ALLOWED_RELATIONS:
                    raise ValueError(f"Disallowed relation_type rejected before Cypher: {rel_type}")

                rel_query = f"""
                MATCH (s:Entity {{normalized_key: $source_key}})
                MATCH (t:Entity {{normalized_key: $target_key}})
                MERGE (s)-[r:{rel_type} {{article_id: $article_id}}]->(t)
                SET r.relation_type = $relation_type,
                    r.sentiment_label = $sentiment_label,
                    r.confidence = $confidence,
                    r.evidence_quote = $evidence_quote,
                    r.article_id = $article_id,
                    r.article_title = $article_title,
                    r.article_url = $article_url,
                    r.source = $source,
                    r.published_at = $published_at,
                    r.created_at = $created_at
                """
                await session.run(
                    rel_query,
                    source_key=rel["source_key"],
                    target_key=rel["target_key"],
                    relation_type=rel_type,
                    sentiment_label=rel["sentiment_label"],
                    confidence=float(rel["confidence"]),
                    evidence_quote=rel["evidence_quote"],
                    article_id=article_id,
                    article_title=title,
                    article_url=url,
                    source=source,
                    published_at=published_at,
                    created_at=ingested_at,
                )

        return entities_upserted

    async def get_known_entities_index(self) -> list[dict[str, Any]]:
        query = """
        MATCH (e:Entity)
        RETURN e.normalized_key AS normalized_key,
               e.name AS name,
               e.ticker AS ticker,
               coalesce(e.aliases, []) AS aliases
        """
        async with self._driver.session() as session:
            result = await session.run(query)
            return [dict(record) async for record in result]

    async def get_all_articles_for_hydration(self) -> list[dict[str, Any]]:
        query = """
        MATCH (a:Article)
        OPTIONAL MATCH (a)-[:MENTIONS]->(e:Entity)
        RETURN a.article_id AS article_id,
               a.title AS title,
               a.url AS url,
               a.source AS source,
               a.published_at AS published_at,
               a.overall_sentiment AS overall_sentiment,
               a.raw_text AS raw_text,
               collect(DISTINCT e.normalized_key) AS entity_keys
        """
        async with self._driver.session() as session:
            result = await session.run(query)
            return [dict(record) async for record in result]

    async def query_1hop_triples(self, seed_keys: list[str], limit: int = 25) -> list[GraphTriple]:
        if not seed_keys:
            return []
        query = """
        MATCH (s:Entity)-[r]->(t:Entity)
        WHERE type(r) <> 'MENTIONS'
          AND (s.normalized_key IN $seed_keys OR t.normalized_key IN $seed_keys)
        RETURN elementId(r) AS rel_id,
               s.name AS source,
               s.normalized_key AS source_key,
               s.entity_type AS source_type,
               type(r) AS relation_type,
               t.name AS target,
               t.normalized_key AS target_key,
               t.entity_type AS target_type,
               coalesce(r.sentiment_label, 'neutral') AS sentiment_label,
               coalesce(r.confidence, 0.5) AS confidence,
               coalesce(r.evidence_quote, '') AS evidence_quote,
               coalesce(r.article_id, '') AS article_id,
               coalesce(r.article_title, '') AS article_title,
               coalesce(r.article_url, '') AS article_url,
               coalesce(r.published_at, '') AS published_at
        ORDER BY r.published_at DESC, r.confidence DESC
        LIMIT $limit
        """
        triples: list[GraphTriple] = []
        async with self._driver.session() as session:
            result = await session.run(query, seed_keys=seed_keys, limit=limit)
            idx = 1
            async for rec in result:
                triples.append(
                    GraphTriple(
                        citation_id=f"G{idx}",
                        source=rec["source"],
                        source_key=rec["source_key"],
                        source_type=rec["source_type"],
                        relation_type=rec["relation_type"],
                        target=rec["target"],
                        target_key=rec["target_key"],
                        target_type=rec["target_type"],
                        sentiment_label=rec["sentiment_label"],
                        confidence=round(float(rec["confidence"]), 4),
                        evidence_quote=rec["evidence_quote"],
                        article_id=rec["article_id"],
                        article_title=rec["article_title"],
                        article_url=rec["article_url"],
                        published_at=rec["published_at"],
                    )
                )
                idx += 1
        return triples

    async def query_2hop_paths(self, seed_keys: list[str], limit: int = 15) -> list[TwoHopPath]:
        if not seed_keys:
            return []
        query = """
        MATCH (a:Entity)-[r1]-(mid:Entity)-[r2]-(b:Entity)
        WHERE a.normalized_key IN $seed_keys
          AND a.normalized_key <> b.normalized_key
          AND type(r1) <> 'MENTIONS'
          AND type(r2) <> 'MENTIONS'
          AND elementId(r1) <> elementId(r2)
        RETURN DISTINCT
               a.name AS start_name,
               a.normalized_key AS start_key,
               type(r1) AS rel_1,
               mid.name AS mid_name,
               mid.normalized_key AS mid_key,
               type(r2) AS rel_2,
               b.name AS end_name,
               b.normalized_key AS end_key,
               coalesce(r1.evidence_quote, '') AS quote_1,
               coalesce(r2.evidence_quote, '') AS quote_2
        LIMIT $limit
        """
        async with self._driver.session() as session:
            result = await session.run(query, seed_keys=seed_keys, limit=limit)
            return [TwoHopPath(**dict(rec)) async for rec in result]

    async def query_entity_sentiment_rollups(self, seed_keys: list[str]) -> list[EntitySentimentRollup]:
        if not seed_keys:
            return []
        query = """
        MATCH (e:Entity)
        WHERE e.normalized_key IN $seed_keys
        OPTIONAL MATCH (a:Article)-[m:MENTIONS]->(e)
        WITH e,
             count(m) AS mention_count,
             coalesce(avg(m.sentiment_score), 0.0) AS avg_score,
             sum(CASE WHEN m.sentiment_label = 'positive' THEN 1 ELSE 0 END) AS pos_cnt,
             sum(CASE WHEN m.sentiment_label = 'neutral' THEN 1 ELSE 0 END) AS neu_cnt,
             sum(CASE WHEN m.sentiment_label = 'negative' THEN 1 ELSE 0 END) AS neg_cnt
        RETURN e.normalized_key AS normalized_key,
               e.name AS name,
               e.entity_type AS entity_type,
               e.ticker AS ticker,
               mention_count,
               avg_score,
               pos_cnt,
               neu_cnt,
               neg_cnt
        ORDER BY mention_count DESC
        """
        rollups: list[EntitySentimentRollup] = []
        async with self._driver.session() as session:
            result = await session.run(query, seed_keys=seed_keys)
            idx = 1
            async for rec in result:
                rollups.append(
                    EntitySentimentRollup(
                        citation_id=f"S{idx}",
                        normalized_key=rec["normalized_key"],
                        name=rec["name"],
                        entity_type=rec["entity_type"],
                        ticker=rec["ticker"],
                        mention_count=int(rec["mention_count"]),
                        avg_sentiment_score=round(float(rec["avg_score"]), 2),
                        positive_count=int(rec["pos_cnt"]),
                        neutral_count=int(rec["neu_cnt"]),
                        negative_count=int(rec["neg_cnt"]),
                    )
                )
                idx += 1
        return rollups

    async def get_stats_counts(self) -> dict[str, Any]:
        counts_query = """
        CALL { MATCH (a:Article) RETURN count(a) AS articles_count }
        CALL { MATCH (e:Entity) RETURN count(e) AS entities_count }
        CALL { MATCH (:Entity)-[r]->(:Entity) WHERE type(r) <> 'MENTIONS' RETURN count(r) AS relations_count }
        RETURN articles_count, entities_count, relations_count
        """
        top_query = """
        MATCH (a:Article)-[m:MENTIONS]->(e:Entity)
        WITH e, count(m) AS mention_count, coalesce(avg(m.sentiment_score), 0.0) AS avg_score
        RETURN e.normalized_key AS normalized_key,
               e.name AS name,
               e.entity_type AS entity_type,
               e.ticker AS ticker,
               mention_count,
               avg_score
        ORDER BY mention_count DESC, e.name ASC
        LIMIT 8
        """
        async with self._driver.session() as session:
            res = await session.run(counts_query)
            counts_rec = await res.single()
            top_res = await session.run(top_query)
            top_entities = [
                TopEntityStat(
                    normalized_key=r["normalized_key"],
                    name=r["name"],
                    entity_type=r["entity_type"],
                    ticker=r["ticker"],
                    mention_count=int(r["mention_count"]),
                    avg_sentiment_score=round(float(r["avg_score"]), 2),
                )
                async for r in top_res
            ]
        return {
            "articles_count": int(counts_rec["articles_count"]) if counts_rec else 0,
            "entities_count": int(counts_rec["entities_count"]) if counts_rec else 0,
            "relations_count": int(counts_rec["relations_count"]) if counts_rec else 0,
            "top_entities": top_entities,
        }

    async def get_graph(
        self,
        entity_key: Optional[str] = None,
        limit_edges: int = 80,
        min_confidence: float = 0.0,
    ) -> GraphResponse:
        if entity_key:
            edge_query = """
            MATCH (s:Entity)-[r]->(t:Entity)
            WHERE type(r) <> 'MENTIONS'
              AND coalesce(r.confidence, 0.0) >= $min_confidence
              AND (s.normalized_key = $entity_key OR t.normalized_key = $entity_key)
            RETURN elementId(r) AS edge_id,
                   s.normalized_key AS source,
                   t.normalized_key AS target,
                   type(r) AS relation_type,
                   coalesce(r.sentiment_label, 'neutral') AS sentiment_label,
                   coalesce(r.confidence, 0.5) AS confidence,
                   coalesce(r.evidence_quote, '') AS evidence_quote,
                   coalesce(r.article_id, '') AS article_id,
                   coalesce(r.article_title, '') AS article_title,
                   coalesce(r.article_url, '') AS article_url,
                   coalesce(r.published_at, '') AS published_at
            ORDER BY r.published_at DESC, r.confidence DESC
            LIMIT $limit_edges
            """
        else:
            edge_query = """
            MATCH (s:Entity)-[r]->(t:Entity)
            WHERE type(r) <> 'MENTIONS'
              AND coalesce(r.confidence, 0.0) >= $min_confidence
            RETURN elementId(r) AS edge_id,
                   s.normalized_key AS source,
                   t.normalized_key AS target,
                   type(r) AS relation_type,
                   coalesce(r.sentiment_label, 'neutral') AS sentiment_label,
                   coalesce(r.confidence, 0.5) AS confidence,
                   coalesce(r.evidence_quote, '') AS evidence_quote,
                   coalesce(r.article_id, '') AS article_id,
                   coalesce(r.article_title, '') AS article_title,
                   coalesce(r.article_url, '') AS article_url,
                   coalesce(r.published_at, '') AS published_at
            ORDER BY r.published_at DESC, r.confidence DESC
            LIMIT $limit_edges
            """

        edges: list[GraphEdge] = []
        node_keys: set[str] = set()
        if entity_key:
            node_keys.add(entity_key)

        async with self._driver.session() as session:
            edge_res = await session.run(
                edge_query,
                entity_key=entity_key,
                limit_edges=limit_edges,
                min_confidence=min_confidence,
            )
            async for r in edge_res:
                edges.append(
                    GraphEdge(
                        id=r["edge_id"],
                        source=r["source"],
                        target=r["target"],
                        relation_type=r["relation_type"],
                        sentiment_label=r["sentiment_label"],
                        confidence=round(float(r["confidence"]), 4),
                        evidence_quote=r["evidence_quote"],
                        article_id=r["article_id"],
                        article_title=r["article_title"],
                        article_url=r["article_url"],
                        published_at=r["published_at"],
                    )
                )
                node_keys.add(r["source"])
                node_keys.add(r["target"])

            nodes: list[GraphNode] = []
            if node_keys:
                node_query = """
                MATCH (e:Entity)
                WHERE e.normalized_key IN $node_keys
                OPTIONAL MATCH (:Article)-[m:MENTIONS]->(e)
                RETURN e.normalized_key AS id,
                       e.name AS label,
                       e.entity_type AS entity_type,
                       e.ticker AS ticker,
                       count(m) AS mention_count,
                       coalesce(avg(m.sentiment_score), 0.0) AS avg_sentiment
                """
                node_res = await session.run(node_query, node_keys=list(node_keys))
                async for n in node_res:
                    nodes.append(
                        GraphNode(
                            id=n["id"],
                            label=n["label"],
                            entity_type=n["entity_type"],
                            ticker=n["ticker"],
                            mention_count=int(n["mention_count"]),
                            avg_sentiment=round(float(n["avg_sentiment"]), 2),
                        )
                    )

        return GraphResponse(nodes=nodes, edges=edges)

    async def get_nodes_by_keys(self, node_keys: list[str]) -> list[GraphNode]:
        if not node_keys:
            return []
        query = """
        MATCH (e:Entity)
        WHERE e.normalized_key IN $node_keys
        OPTIONAL MATCH (:Article)-[m:MENTIONS]->(e)
        RETURN e.normalized_key AS id,
               e.name AS label,
               e.entity_type AS entity_type,
               e.ticker AS ticker,
               count(m) AS mention_count,
               coalesce(avg(m.sentiment_score), 0.0) AS avg_sentiment
        """
        async with self._driver.session() as session:
            res = await session.run(query, node_keys=node_keys)
            return [
                GraphNode(
                    id=n["id"],
                    label=n["label"],
                    entity_type=n["entity_type"],
                    ticker=n["ticker"],
                    mention_count=int(n["mention_count"]),
                    avg_sentiment=round(float(n["avg_sentiment"]), 2),
                )
                async for n in res
            ]

    async def get_entities(
        self,
        entity_type: Optional[str] = None,
        search: Optional[str] = None,
        limit: int = 50,
    ) -> list[EntityListItem]:
        query = """
        MATCH (e:Entity)
        WHERE ($entity_type IS NULL OR e.entity_type = $entity_type)
          AND ($search IS NULL
               OR toLower(e.name) CONTAINS toLower($search)
               OR toLower(coalesce(e.ticker, '')) CONTAINS toLower($search)
               OR toLower(e.normalized_key) CONTAINS toLower($search))
        OPTIONAL MATCH (:Article)-[m:MENTIONS]->(e)
        WITH e,
             count(m) AS mention_count,
             coalesce(avg(m.sentiment_score), 0.0) AS avg_score,
             sum(CASE WHEN m.sentiment_label = 'positive' THEN 1 ELSE 0 END) AS pos_cnt,
             sum(CASE WHEN m.sentiment_label = 'neutral' THEN 1 ELSE 0 END) AS neu_cnt,
             sum(CASE WHEN m.sentiment_label = 'negative' THEN 1 ELSE 0 END) AS neg_cnt
        CALL {
            WITH e
            OPTIONAL MATCH (e)-[r]-(:Entity)
            WHERE type(r) <> 'MENTIONS'
            RETURN count(r) AS relation_count
        }
        RETURN e.normalized_key AS normalized_key,
               e.name AS name,
               e.entity_type AS entity_type,
               e.ticker AS ticker,
               mention_count,
               avg_score,
               pos_cnt,
               neu_cnt,
               neg_cnt,
               relation_count
        ORDER BY mention_count DESC, relation_count DESC, e.name ASC
        LIMIT $limit
        """
        async with self._driver.session() as session:
            res = await session.run(
                query,
                entity_type=entity_type or None,
                search=search.strip() if search and search.strip() else None,
                limit=limit,
            )
            return [
                EntityListItem(
                    normalized_key=r["normalized_key"],
                    name=r["name"],
                    entity_type=r["entity_type"],
                    ticker=r["ticker"],
                    mention_count=int(r["mention_count"]),
                    avg_sentiment_score=round(float(r["avg_score"]), 2),
                    positive_count=int(r["pos_cnt"]),
                    neutral_count=int(r["neu_cnt"]),
                    negative_count=int(r["neg_cnt"]),
                    relation_count=int(r["relation_count"]),
                )
                async for r in res
            ]

    async def get_entity_detail(self, normalized_key: str) -> Optional[EntityDetailResponse]:
        entity_query = """
        MATCH (e:Entity {normalized_key: $normalized_key})
        OPTIONAL MATCH (a:Article)-[m:MENTIONS]->(e)
        WITH e,
             count(m) AS mention_count,
             coalesce(avg(m.sentiment_score), 0.0) AS avg_score,
             sum(CASE WHEN m.sentiment_label = 'positive' THEN 1 ELSE 0 END) AS pos_cnt,
             sum(CASE WHEN m.sentiment_label = 'neutral' THEN 1 ELSE 0 END) AS neu_cnt,
             sum(CASE WHEN m.sentiment_label = 'negative' THEN 1 ELSE 0 END) AS neg_cnt
        RETURN e.normalized_key AS normalized_key,
               e.name AS name,
               e.entity_type AS entity_type,
               e.ticker AS ticker,
               coalesce(e.aliases, []) AS aliases,
               mention_count,
               avg_score,
               pos_cnt,
               neu_cnt,
               neg_cnt
        """
        rel_query = """
        MATCH (s:Entity)-[r]->(t:Entity)
        WHERE type(r) <> 'MENTIONS'
          AND (s.normalized_key = $normalized_key OR t.normalized_key = $normalized_key)
        RETURN elementId(r) AS id,
               s.normalized_key AS source,
               t.normalized_key AS target,
               type(r) AS relation_type,
               coalesce(r.sentiment_label, 'neutral') AS sentiment_label,
               coalesce(r.confidence, 0.5) AS confidence,
               coalesce(r.evidence_quote, '') AS evidence_quote,
               coalesce(r.article_id, '') AS article_id,
               coalesce(r.article_title, '') AS article_title,
               coalesce(r.article_url, '') AS article_url,
               coalesce(r.published_at, '') AS published_at
        ORDER BY r.published_at DESC
        LIMIT 50
        """
        articles_query = """
        MATCH (a:Article)-[m:MENTIONS]->(e:Entity {normalized_key: $normalized_key})
        RETURN a.article_id AS article_id,
               a.title AS title,
               a.url AS url,
               a.source AS source,
               a.published_at AS published_at,
               a.content_mode AS content_mode,
               m.sentiment_label AS sentiment_label,
               m.sentiment_score AS sentiment_score,
               m.rationale AS rationale
        ORDER BY a.published_at DESC
        LIMIT 40
        """
        async with self._driver.session() as session:
            rec = await (await session.run(entity_query, normalized_key=normalized_key)).single()
            if not rec:
                return None

            rel_res = await session.run(rel_query, normalized_key=normalized_key)
            relations = [
                GraphEdge(
                    id=r["id"],
                    source=r["source"],
                    target=r["target"],
                    relation_type=r["relation_type"],
                    sentiment_label=r["sentiment_label"],
                    confidence=round(float(r["confidence"]), 4),
                    evidence_quote=r["evidence_quote"],
                    article_id=r["article_id"],
                    article_title=r["article_title"],
                    article_url=r["article_url"],
                    published_at=r["published_at"],
                )
                async for r in rel_res
            ]

            art_res = await session.run(articles_query, normalized_key=normalized_key)
            articles = [
                EntityMentionArticle(
                    article_id=a["article_id"],
                    title=a["title"],
                    url=a["url"],
                    source=a["source"],
                    published_at=a["published_at"],
                    content_mode=a["content_mode"],
                    sentiment_label=a["sentiment_label"],
                    sentiment_score=round(float(a["sentiment_score"]), 4),
                    rationale=a["rationale"],
                )
                async for a in art_res
            ]

        return EntityDetailResponse(
            normalized_key=rec["normalized_key"],
            name=rec["name"],
            entity_type=rec["entity_type"],
            ticker=rec["ticker"],
            aliases=list(rec["aliases"]),
            mention_count=int(rec["mention_count"]),
            avg_sentiment_score=round(float(rec["avg_score"]), 2),
            positive_count=int(rec["pos_cnt"]),
            neutral_count=int(rec["neu_cnt"]),
            negative_count=int(rec["neg_cnt"]),
            relations=relations,
            articles=articles,
        )

    async def get_articles(self, limit: int = 40, sentiment: Optional[str] = None) -> list[ArticleListItem]:
        query = """
        MATCH (a:Article)
        WHERE ($sentiment IS NULL OR a.overall_sentiment = $sentiment)
        OPTIONAL MATCH (a)-[m:MENTIONS]->(e:Entity)
        WITH a, collect(
            CASE WHEN e IS NULL THEN NULL ELSE {
                normalized_key: e.normalized_key,
                name: e.name,
                entity_type: e.entity_type,
                sentiment_label: m.sentiment_label,
                sentiment_score: m.sentiment_score
            } END
        ) AS raw_entities
        RETURN a.article_id AS article_id,
               a.title AS title,
               a.url AS url,
               a.source AS source,
               a.published_at AS published_at,
               a.content_mode AS content_mode,
               a.summary AS summary,
               a.overall_sentiment AS overall_sentiment,
               a.extracted_by_model AS extracted_by_model,
               a.ingested_at AS ingested_at,
               [x IN raw_entities WHERE x IS NOT NULL] AS entities
        ORDER BY a.published_at DESC
        LIMIT $limit
        """
        async with self._driver.session() as session:
            res = await session.run(
                query,
                limit=limit,
                sentiment=sentiment.strip() if sentiment and sentiment.strip() else None,
            )
            items: list[ArticleListItem] = []
            async for rec in res:
                tags = [
                    ArticleEntityTag(
                        normalized_key=t["normalized_key"],
                        name=t["name"],
                        entity_type=t["entity_type"],
                        sentiment_label=t["sentiment_label"],
                        sentiment_score=round(float(t["sentiment_score"]), 4),
                    )
                    for t in rec["entities"]
                ]
                items.append(
                    ArticleListItem(
                        article_id=rec["article_id"],
                        title=rec["title"],
                        url=rec["url"],
                        source=rec["source"],
                        published_at=rec["published_at"],
                        content_mode=rec["content_mode"],
                        summary=rec["summary"],
                        overall_sentiment=rec["overall_sentiment"],
                        extracted_by_model=rec["extracted_by_model"],
                        ingested_at=rec["ingested_at"],
                        entities=tags,
                    )
                )
            return items
