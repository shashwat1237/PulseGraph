"""Live RSS fetcher, trafilatura full-text extractor, Groq extraction, and Verbatim Evidence Gate."""

import asyncio
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import logging
import time
from typing import Any
from uuid import uuid4

from bs4 import BeautifulSoup
import feedparser
import httpx
import trafilatura

from app.chroma_store import ChromaVectorStore
from app.config import RSS_FEED_CATALOG, Settings
from app.llm import extract_article_knowledge
from app.neo4j_store import Neo4jStore
from app.schemas import ALLOWED_RELATIONS, IngestStatusResponse
from app.utils import (
    canonicalize_url,
    compute_article_id,
    entity_present_in_text,
    normalize_entity_key,
    normalize_title,
    verify_evidence_quote,
)

logger = logging.getLogger(__name__)


def _parse_published_iso(entry: Any) -> str:
    for key in ("published", "updated", "pubDate"):
        raw = entry.get(key)
        if raw:
            try:
                dt = parsedate_to_datetime(str(raw))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt.astimezone(timezone.utc).isoformat()
            except Exception:
                pass
    struct_time = entry.get("published_parsed") or entry.get("updated_parsed")
    if struct_time:
        try:
            dt = datetime(*struct_time[:6], tzinfo=timezone.utc)
            return dt.isoformat()
        except Exception:
            pass
    return datetime.now(timezone.utc).isoformat()


def _clean_html_summary(raw_html: str) -> str:
    if not raw_html:
        return ""
    soup = BeautifulSoup(raw_html, "lxml")
    return " ".join(soup.get_text(" ", strip=True).split())


async def _fetch_single_feed(
    client: httpx.AsyncClient,
    feed: dict[str, str],
) -> tuple[str, list[dict[str, Any]], str | None]:
    name = feed["name"]
    url = feed["url"]
    try:
        resp = await client.get(url)
        resp.raise_for_status()
        parsed = await asyncio.to_thread(feedparser.parse, resp.text)
        items: list[dict[str, Any]] = []
        for entry in parsed.entries:
            link = entry.get("link") or ""
            title = (entry.get("title") or "").strip()
            if not link or not title:
                continue
            canon_url = canonicalize_url(link)
            article_id = compute_article_id(canon_url)
            summary_raw = entry.get("summary") or entry.get("description") or ""
            items.append(
                {
                    "article_id": article_id,
                    "url": canon_url,
                    "title": title,
                    "source": name,
                    "published_at": _parse_published_iso(entry),
                    "rss_summary": _clean_html_summary(summary_raw),
                }
            )
        return name, items, None
    except Exception as exc:
        err_msg = f"{name}: {type(exc).__name__}: {exc}"
        logger.warning("RSS feed fetch failed: %s", err_msg)
        return name, [], err_msg


async def _fetch_full_article_text(client: httpx.AsyncClient, url: str) -> str | None:
    try:
        resp = await client.get(url, timeout=5.0)
        resp.raise_for_status()
        extracted = await asyncio.to_thread(
            trafilatura.extract,
            resp.text,
            include_comments=False,
            include_tables=False,
        )
        return extracted.strip() if extracted else None
    except Exception:
        return None


def _interleave_unseen_articles(
    per_feed_items: list[list[dict[str, Any]]],
    existing_ids: set[str],
    existing_titles: set[str] | None = None,
) -> tuple[list[dict[str, Any]], int, int]:
    """Deduplicate discovered articles by ID and normalized headline, then interleave round-robin."""
    seen_in_batch: set[str] = set()
    seen_titles_in_batch: set[str] = set()
    known_titles = existing_titles or set()
    filtered_buckets: list[list[dict[str, Any]]] = []
    discovered_total = 0
    skipped_existing = 0

    for feed_items in per_feed_items:
        bucket: list[dict[str, Any]] = []
        for item in feed_items:
            aid = item["article_id"]
            norm_title = normalize_title(item.get("title", ""))
            if aid in seen_in_batch or (norm_title and norm_title in seen_titles_in_batch):
                continue
            seen_in_batch.add(aid)
            if norm_title:
                seen_titles_in_batch.add(norm_title)
            discovered_total += 1
            if aid in existing_ids or (norm_title and norm_title in known_titles):
                skipped_existing += 1
                continue
            bucket.append(item)
        if bucket:
            filtered_buckets.append(bucket)

    interleaved: list[dict[str, Any]] = []
    idx = 0
    while True:
        added_this_round = False
        for bucket in filtered_buckets:
            if idx < len(bucket):
                interleaved.append(bucket[idx])
                added_this_round = True
        if not added_this_round:
            break
        idx += 1

    return interleaved, discovered_total, skipped_existing


async def run_live_ingestion(
    *,
    max_articles: int,
    settings: Settings,
    neo4j_store: Neo4jStore,
    chroma_store: ChromaVectorStore,
    status: IngestStatusResponse,
) -> IngestStatusResponse:
    """Fetch live RSS feeds, extract structured knowledge via Groq, verify quotes, and persist."""
    t_start = time.perf_counter()
    job_id = str(uuid4())[:12]

    status.status = "running"
    status.job_id = job_id
    status.started_at = datetime.now(timezone.utc).isoformat()
    status.finished_at = None
    status.feeds_attempted = len(RSS_FEED_CATALOG)
    status.feeds_succeeded = 0
    status.feed_errors = []
    status.articles_discovered = 0
    status.articles_skipped_existing = 0
    status.articles_processed = 0
    status.articles_target = max_articles
    status.full_article_count = 0
    status.rss_summary_only_count = 0
    status.entities_upserted = 0
    status.triples_accepted = 0
    status.dropped_unverified_triples = 0
    status.llm_errors = 0
    status.current_article_title = None
    status.last_error = None
    status.duration_ms = None

    try:
        async with httpx.AsyncClient(
            timeout=12.0,
            follow_redirects=True,
            headers={"User-Agent": "PulseGraph-Bot/1.0"},
        ) as client:
            feed_results = await asyncio.gather(
                *[_fetch_single_feed(client, feed) for feed in RSS_FEED_CATALOG]
            )

            per_feed_items: list[list[dict[str, Any]]] = []
            all_ids: list[str] = []
            for _name, items, err in feed_results:
                if err:
                    status.feed_errors.append(err)
                else:
                    status.feeds_succeeded += 1
                    per_feed_items.append(items)
                    all_ids.extend(item["article_id"] for item in items)

            existing_ids, existing_titles = await asyncio.gather(
                neo4j_store.get_existing_article_ids(list(set(all_ids))),
                neo4j_store.get_existing_normalized_titles(),
            )
            candidates, discovered_total, skipped_existing = _interleave_unseen_articles(
                per_feed_items, existing_ids, existing_titles
            )
            status.articles_discovered = discovered_total
            status.articles_skipped_existing = skipped_existing

            processed_calls = 0
            for candidate in candidates:
                if status.articles_processed >= max_articles:
                    break

                status.current_article_title = candidate["title"]
                full_text = await _fetch_full_article_text(client, candidate["url"])
                if full_text and len(full_text) >= 300:
                    content_mode = "full_article"
                    combined_text = f"{candidate['title']}\n\n{full_text}"
                else:
                    content_mode = "rss_summary_only"
                    combined_text = f"{candidate['title']}\n\n{candidate['rss_summary']}"

                if len(combined_text.strip()) < 80:
                    continue

                if processed_calls > 0 and settings.INGEST_DELAY_SECONDS > 0:
                    await asyncio.sleep(settings.INGEST_DELAY_SECONDS)

                processed_calls += 1
                truncated_text = combined_text[:3500]

                try:
                    extraction, model_used = await extract_article_knowledge(
                        title=candidate["title"],
                        source=candidate["source"],
                        article_text=truncated_text,
                        settings=settings,
                    )
                except Exception as exc:
                    status.llm_errors += 1
                    logger.error(
                        "Groq extraction failed for %s (%s): %s",
                        candidate["article_id"],
                        candidate["title"],
                        exc,
                    )
                    continue

                # Build extracted entity lookup for Verbatim Evidence Gate
                entity_by_key: dict[str, dict[str, Any]] = {}
                for ent in extraction.entities:
                    norm_key = normalize_entity_key(ent.canonical_name)
                    if norm_key and norm_key not in entity_by_key:
                        entity_by_key[norm_key] = {
                            "canonical_name": ent.canonical_name,
                            "ticker": ent.ticker,
                        }

                verified_relations: list[dict[str, Any]] = []
                for rel in extraction.relations:
                    if rel.relation_type not in ALLOWED_RELATIONS:
                        status.dropped_unverified_triples += 1
                        continue

                    src_key = normalize_entity_key(rel.source_entity)
                    tgt_key = normalize_entity_key(rel.target_entity)
                    if (
                        not src_key
                        or not tgt_key
                        or src_key == tgt_key
                        or src_key not in entity_by_key
                        or tgt_key not in entity_by_key
                    ):
                        status.dropped_unverified_triples += 1
                        continue

                    quote_ok = verify_evidence_quote(rel.evidence_quote, truncated_text)
                    src_ok = entity_present_in_text(
                        rel.source_entity,
                        truncated_text,
                        entity_by_key[src_key].get("ticker"),
                    )
                    tgt_ok = entity_present_in_text(
                        rel.target_entity,
                        truncated_text,
                        entity_by_key[tgt_key].get("ticker"),
                    )
                    if not (quote_ok and src_ok and tgt_ok):
                        status.dropped_unverified_triples += 1
                        logger.info(
                            "Dropped unverified triple (%s)-[%s]->(%s) quote_ok=%s src_ok=%s tgt_ok=%s",
                            rel.source_entity,
                            rel.relation_type,
                            rel.target_entity,
                            quote_ok,
                            src_ok,
                            tgt_ok,
                        )
                        continue

                    verified_relations.append(
                        {
                            "source_key": src_key,
                            "target_key": tgt_key,
                            "relation_type": rel.relation_type,
                            "sentiment_label": rel.sentiment_label,
                            "confidence": float(rel.confidence),
                            "evidence_quote": rel.evidence_quote,
                        }
                    )

                ingested_at = datetime.now(timezone.utc).isoformat()
                upserted_count = await neo4j_store.upsert_article_graph(
                    article_id=candidate["article_id"],
                    title=candidate["title"],
                    url=candidate["url"],
                    source=candidate["source"],
                    published_at=candidate["published_at"],
                    content_mode=content_mode,
                    raw_text=combined_text,
                    extraction=extraction,
                    verified_relations=verified_relations,
                    extracted_by_model=model_used,
                    ingested_at=ingested_at,
                )

                await asyncio.to_thread(
                    chroma_store.upsert_article_chunks,
                    article_id=candidate["article_id"],
                    title=candidate["title"],
                    url=candidate["url"],
                    source=candidate["source"],
                    published_at=candidate["published_at"],
                    overall_sentiment=extraction.overall_sentiment,
                    raw_text=combined_text,
                    entity_keys=list(entity_by_key.keys()),
                )

                if content_mode == "full_article":
                    status.full_article_count += 1
                else:
                    status.rss_summary_only_count += 1

                status.articles_processed += 1
                status.entities_upserted += upserted_count
                status.triples_accepted += len(verified_relations)

        status.status = "completed"
    except Exception as exc:
        status.status = "failed"
        status.last_error = f"{type(exc).__name__}: {exc}"
        logger.exception("Live ingestion failed")
    finally:
        status.current_article_title = None
        status.finished_at = datetime.now(timezone.utc).isoformat()
        status.duration_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

    return status
