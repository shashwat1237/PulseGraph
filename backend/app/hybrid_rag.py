"""5-stage Hybrid GraphRAG + VectorRAG query engine with strict grounding and honest abstention."""

import asyncio
import re
import time
from typing import Any

from app.chroma_store import ChromaVectorStore
from app.config import Settings
from app.llm import extract_query_entities, synthesize_grounded_answer
from app.neo4j_store import Neo4jStore
from app.schemas import (
    AskResponse,
    EntitySentimentRollup,
    GraphEdge,
    GraphTriple,
    QueryTrace,
    SubgraphData,
    TwoHopPath,
    VectorHit,
)
from app.utils import entity_present_in_text, normalize_entity_key


def _match_query_against_known_entities(
    question: str,
    candidate_names: list[str],
    known_entities: list[dict[str, Any]],
) -> list[str]:
    """Deterministically match user question and LLM-extracted names against Neo4j entities."""
    q_lower = question.lower()
    matched_keys: list[str] = []

    def _add(key: str) -> None:
        if key and key not in matched_keys:
            matched_keys.append(key)

    for ent in known_entities:
        nkey = str(ent.get("normalized_key") or "")
        name = str(ent.get("name") or "")
        ticker = str(ent.get("ticker") or "")
        aliases = [str(a) for a in (ent.get("aliases") or []) if a]

        if nkey and re.search(rf"\b{re.escape(nkey)}\b", q_lower):
            _add(nkey)
            continue
        if name and re.search(rf"\b{re.escape(name.lower())}\b", q_lower):
            _add(nkey)
            continue
        if ticker and len(ticker) >= 2 and re.search(rf"\b{re.escape(ticker.lower())}\b", q_lower):
            _add(nkey)
            continue
        for alias in aliases:
            if re.search(rf"\b{re.escape(alias.lower())}\b", q_lower):
                _add(nkey)
                break

    known_by_key = {str(e["normalized_key"]): str(e["normalized_key"]) for e in known_entities if e.get("normalized_key")}
    known_by_ticker = {
        str(e["ticker"]).upper(): str(e["normalized_key"])
        for e in known_entities
        if e.get("ticker") and e.get("normalized_key")
    }

    for cand in candidate_names:
        norm = normalize_entity_key(cand)
        if norm in known_by_key:
            _add(known_by_key[norm])
        elif cand.upper() in known_by_ticker:
            _add(known_by_ticker[cand.upper()])

    return matched_keys


def _candidates_present_in_vector_hits(
    candidate_names: list[str],
    vector_hits: list[VectorHit],
) -> bool:
    """Return True if at least one extracted query entity appears in the retrieved vector chunks."""
    if not candidate_names or not vector_hits:
        return False
    corpus = "\n".join(f"{hit.title} {hit.excerpt}" for hit in vector_hits)
    return any(entity_present_in_text(cand, corpus) for cand in candidate_names)


def _build_evidence_context(
    vector_hits: list[VectorHit],
    graph_triples: list[GraphTriple],
    two_hop_paths: list[TwoHopPath],
    rollups: list[EntitySentimentRollup],
) -> str:
    sections: list[str] = []

    if vector_hits:
        v_lines = ["=== CHROMADB VECTOR EXCERPTS ==="]
        for hit in vector_hits:
            v_lines.append(
                f"[{hit.citation_id}] Title: {hit.title} | Source: {hit.source} | "
                f"Published: {hit.published_at} | Cosine Similarity: {hit.cosine_similarity}\n"
                f"Excerpt: {hit.excerpt}"
            )
        sections.append("\n\n".join(v_lines))

    if graph_triples:
        g_lines = ["=== NEO4J 1-HOP KNOWLEDGE GRAPH TRIPLES ==="]
        for t in graph_triples:
            g_lines.append(
                f"[{t.citation_id}] ({t.source}) --[{t.relation_type}]--> ({t.target}) | "
                f"Sentiment: {t.sentiment_label} | LLM Confidence: {t.confidence} | "
                f"Article: {t.article_title}\n"
                f'Verbatim Quote: "{t.evidence_quote}"'
            )
        sections.append("\n\n".join(g_lines))

    if two_hop_paths:
        p_lines = ["=== NEO4J 2-HOP RIPPLE PATHS ==="]
        for p in two_hop_paths:
            p_lines.append(
                f"({p.start_name}) --[{p.rel_1}]--> ({p.mid_name}) --[{p.rel_2}]--> ({p.end_name})\n"
                f'  Hop 1 Quote: "{p.quote_1}"\n'
                f'  Hop 2 Quote: "{p.quote_2}"'
            )
        sections.append("\n".join(p_lines))

    if rollups:
        s_lines = ["=== CYPHER ENTITY SENTIMENT ROLLUPS ==="]
        for r in rollups:
            s_lines.append(
                f"[{r.citation_id}] {r.name} ({r.entity_type}"
                + (f", {r.ticker}" if r.ticker else "")
                + f"): {r.mention_count} mentions | Mean Score: {r.avg_sentiment_score:.2f} | "
                f"Pos={r.positive_count}, Neu={r.neutral_count}, Neg={r.negative_count}"
            )
        sections.append("\n".join(s_lines))

    if sections:
        sections.append(
            "=== ATTRIBUTION CHECK ===\n"
            "Verify the exact company subject of every dollar figure, percentage, or guidance number "
            "in each chunk before citing it; NEVER attribute one company's revenue or guidance to a different company."
        )

    return "\n\n".join(sections)


async def run_hybrid_ask(
    *,
    question: str,
    top_k: int,
    settings: Settings,
    neo4j_store: Neo4jStore,
    chroma_store: ChromaVectorStore,
) -> AskResponse:
    """Execute the 5-stage Hybrid GraphRAG + VectorRAG query pipeline."""
    t_total_start = time.perf_counter()

    # Stage 1: Query Entity Extraction & Neo4j Matching
    t1 = time.perf_counter()
    known_entities, candidate_names = await asyncio.gather(
        neo4j_store.get_known_entities_index(),
        extract_query_entities(question, settings),
    )
    matched_keys = _match_query_against_known_entities(question, candidate_names, known_entities)
    entity_resolution_ms = round((time.perf_counter() - t1) * 1000.0, 2)

    # Stage 2: Semantic Vector Retrieval from ChromaDB (cosine space)
    t2 = time.perf_counter()
    vector_hits, vector_entity_keys = await asyncio.to_thread(
        chroma_store.similarity_search,
        question,
        top_k=top_k,
        fetch_k=8,
        min_similarity=settings.MIN_VECTOR_SIMILARITY,
    )
    vector_search_ms = round((time.perf_counter() - t2) * 1000.0, 2)

    named_entity_unmatched = (
        bool(candidate_names)
        and len(matched_keys) == 0
        and not _candidates_present_in_vector_hits(candidate_names, vector_hits)
    )

    # Graph-Augmented Expansion from top vector hits (only if query isn't for an absent named entity)
    seed_entity_keys: list[str] = list(matched_keys)
    if not named_entity_unmatched:
        for key in vector_entity_keys:
            if key not in seed_entity_keys:
                seed_entity_keys.append(key)
            if len(seed_entity_keys) >= 6:
                break
        seed_entity_keys = seed_entity_keys[:6]

    # Stage 3: Multi-Hop Knowledge Graph Retrieval from Neo4j
    t3 = time.perf_counter()
    graph_triples: list[GraphTriple] = []
    two_hop_paths: list[TwoHopPath] = []
    sentiment_rollups: list[EntitySentimentRollup] = []
    subgraph = SubgraphData()

    if seed_entity_keys:
        graph_triples, two_hop_paths, sentiment_rollups = await asyncio.gather(
            neo4j_store.query_1hop_triples(seed_entity_keys, limit=25),
            neo4j_store.query_2hop_paths(seed_entity_keys, limit=15),
            neo4j_store.query_entity_sentiment_rollups(seed_entity_keys),
        )

        subgraph_node_keys: set[str] = set(seed_entity_keys)
        subgraph_edges: list[GraphEdge] = []
        for idx, t in enumerate(graph_triples):
            subgraph_node_keys.add(t.source_key)
            subgraph_node_keys.add(t.target_key)
            subgraph_edges.append(
                GraphEdge(
                    id=f"ask_edge_{idx}_{t.source_key}_{t.target_key}",
                    source=t.source_key,
                    target=t.target_key,
                    relation_type=t.relation_type,
                    sentiment_label=t.sentiment_label,
                    confidence=t.confidence,
                    evidence_quote=t.evidence_quote,
                    article_id=t.article_id,
                    article_title=t.article_title,
                    article_url=t.article_url,
                    published_at=t.published_at,
                )
            )
        for p in two_hop_paths:
            subgraph_node_keys.add(p.start_key)
            subgraph_node_keys.add(p.mid_key)
            subgraph_node_keys.add(p.end_key)

        subgraph_nodes = await neo4j_store.get_nodes_by_keys(list(subgraph_node_keys))
        subgraph = SubgraphData(nodes=subgraph_nodes, edges=subgraph_edges)

    graph_query_ms = round((time.perf_counter() - t3) * 1000.0, 2)

    # Stage 4: Honest Abstention Check (never hallucinate from parametric memory)
    if named_entity_unmatched or (len(vector_hits) == 0 and len(graph_triples) == 0):
        available_names = [str(e["name"]) for e in known_entities[:12] if e.get("name")]
        if available_names:
            available_msg = (
                "Currently indexed live entities include: "
                + ", ".join(available_names)
                + ("..." if len(known_entities) > 12 else ".")
            )
        else:
            available_msg = (
                "The live knowledge base currently has 0 indexed entities. "
                "Please trigger or wait for live RSS ingestion to complete."
            )

        if named_entity_unmatched:
            reason = (
                f"No live articles or Neo4j graph relationships matched the requested entities "
                f"({', '.join(candidate_names)})."
            )
        else:
            reason = (
                f"No live articles above cosine similarity {settings.MIN_VECTOR_SIMILARITY} "
                "and no matching Neo4j graph relationships were found for this query."
            )
        answer = (
            "### Insufficient Live Evidence — Abstained\n\n"
            f"{reason}\n\n"
            f"PulseGraph refuses to answer from pre-trained parametric memory when live "
            f"evidence is absent.\n\n{available_msg}"
        )
        total_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)
        return AskResponse(
            question=question,
            answer=answer,
            grounded=False,
            abstention_reason=reason,
            matched_entities=seed_entity_keys,
            vector_hits=[] if named_entity_unmatched else vector_hits,
            graph_triples=[],
            two_hop_paths=[],
            sentiment_rollups=sentiment_rollups,
            subgraph=subgraph,
            trace=QueryTrace(
                entity_resolution_ms=entity_resolution_ms,
                vector_search_ms=vector_search_ms,
                graph_query_ms=graph_query_ms,
                llm_synthesis_ms=0.0,
                total_ms=total_ms,
                model_used=None,
                embedding_mode=settings.EMBEDDING_MODE,
            ),
        )

    # Stage 5: Strictly Grounded Groq Synthesis
    t5 = time.perf_counter()
    evidence_context = _build_evidence_context(
        vector_hits=vector_hits,
        graph_triples=graph_triples,
        two_hop_paths=two_hop_paths,
        rollups=sentiment_rollups,
    )
    answer_text, model_used = await synthesize_grounded_answer(
        question=question,
        evidence_context=evidence_context,
        settings=settings,
    )
    llm_synthesis_ms = round((time.perf_counter() - t5) * 1000.0, 2)
    total_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)

    return AskResponse(
        question=question,
        answer=answer_text,
        grounded=True,
        abstention_reason=None,
        matched_entities=seed_entity_keys,
        vector_hits=vector_hits,
        graph_triples=graph_triples,
        two_hop_paths=two_hop_paths,
        sentiment_rollups=sentiment_rollups,
        subgraph=subgraph,
        trace=QueryTrace(
            entity_resolution_ms=entity_resolution_ms,
            vector_search_ms=vector_search_ms,
            graph_query_ms=graph_query_ms,
            llm_synthesis_ms=llm_synthesis_ms,
            total_ms=total_ms,
            model_used=model_used,
            embedding_mode=settings.EMBEDDING_MODE,
        ),
    )
