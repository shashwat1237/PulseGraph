"""Groq LLM client with rate-limit backoff, automatic fallback model, and JSON repair."""

import asyncio
import json
import logging
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from pydantic import ValidationError

from app.config import Settings
from app.schemas import ArticleExtraction, QueryEntityExtraction

logger = logging.getLogger(__name__)

_EXTRACTION_SYSTEM_PROMPT = """You are a strict financial and market intelligence extraction engine.
Read the news article and return ONLY a valid JSON object matching this exact schema:
{
  "article_summary": "2-sentence factual summary strictly grounded in the text.",
  "overall_sentiment": "positive" | "negative" | "neutral",
  "entities": [
    {
      "canonical_name": "Concise official entity name (e.g., Nvidia, Tesla, SEC, Federal Reserve)",
      "entity_type": "Company" | "Person" | "Product" | "Regulator" | "Sector" | "Country" | "Index",
      "ticker": "UPPERCASE_TICKER or null",
      "sentiment_label": "positive" | "negative" | "neutral",
      "sentiment_score": <float between -1.0 and 1.0>,
      "sentiment_rationale": "1 concise sentence grounded in the text."
    }
  ],
  "relations": [
    {
      "source_entity": "Must exactly match one entities[].canonical_name",
      "relation_type": "SUPPLIES" | "PARTNERS_WITH" | "COMPETES_WITH" | "ACQUIRES" | "INVESTS_IN" | "INVESTIGATES" | "SUES" | "REGULATES" | "LEADS" | "LAUNCHES" | "IMPACTS" | "SUBSIDIARY_OF" | "DEPENDS_ON" | "REPORTS_ON",
      "target_entity": "Must exactly match another entities[].canonical_name and != source_entity",
      "sentiment_label": "positive" | "negative" | "neutral",
      "confidence": <float between 0.0 and 1.0>,
      "evidence_quote": "EXACT verbatim sentence or clause copied word-for-word from the article text"
    }
  ]
}

Strict rules:
- Max 10 entities, max 12 relations.
- Sentiment rules: positive > 0.15, negative < -0.15, neutral between -0.15 and 0.15.
- Every relation MUST include an evidence_quote copied verbatim from the article text.
- If no explicit relationship is stated between two extracted entities, return "relations": [].
- Never invent facts, tickers, or quotes outside the provided article text."""

_QUERY_ENTITY_SYSTEM_PROMPT = """Extract up to 8 company, person, product, regulator, sector, country, or index names explicitly mentioned or clearly asked about in the user question.
Return ONLY valid JSON: {"entities": ["Name1", "Name2"]}."""

_SYNTHESIS_SYSTEM_PROMPT = """You are PulseGraph, an institutional financial & market news intelligence analyst.
Answer the user's question ONLY using the provided evidence blocks:
- [V#] = ChromaDB vector excerpts from live RSS articles
- [G#] = Neo4j Knowledge Graph triples with verbatim evidence quotes
- [S#] = Cypher-aggregated entity sentiment rollups

Mandatory grounding rules:
1. NEVER invent facts, stock prices, historical events, or numbers outside [V#], [G#], and [S#].
2. Verify the exact company subject of every dollar figure, percentage, or guidance number in each chunk before citing it; NEVER attribute one company's revenue or guidance to a different company.
3. Every factual claim MUST carry inline citations like [V1] or [G2] or [S1].
4. Structure the response cleanly in markdown with these three sections:
   ### Direct Insight
   ### Connected Graph Signals
   ### Evidence Gaps
5. In Connected Graph Signals, explicitly explain 1-hop and 2-hop Neo4j relationships if present in the context; otherwise state that only article excerpts were matched.
6. In Evidence Gaps, clearly note anything the question asks about that is not covered by the retrieved live articles."""


def strip_json_fences(raw_text: str) -> str:
    """Strip markdown code fences if present around JSON text."""
    text = raw_text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return text[start : end + 1]
    return text


def _build_chat_groq(
    settings: Settings,
    model_name: str,
    *,
    temperature: float = 0.0,
    max_tokens: int = 2500,
    json_mode: bool = False,
) -> Any:
    llm = ChatGroq(
        api_key=settings.GROQ_API_KEY,
        model=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    bind_kwargs: dict[str, Any] = {}
    if model_name.startswith("openai/gpt-oss"):
        bind_kwargs["extra_body"] = {"reasoning_effort": "low"}
    if json_mode:
        bind_kwargs["response_format"] = {"type": "json_object"}
    if bind_kwargs:
        return llm.bind(**bind_kwargs)
    return llm


def _extract_retry_after(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    if response is not None and hasattr(response, "headers"):
        header_val = response.headers.get("retry-after") or response.headers.get("Retry-After")
        if header_val:
            try:
                return max(1.0, float(header_val))
            except ValueError:
                pass
    match = re.search(r"try again in\s+([0-9]+(?:\.[0-9]+)?)s", str(exc), re.IGNORECASE)
    if match:
        return max(1.0, float(match.group(1)))
    return None


def _is_daily_quota_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "tokens per day",
            "requests per day",
            "tpd",
            "rpd",
            "daily limit",
            "rate_limit_exceeded",
        )
    )


def _is_retryable_error(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    if status_code in {429, 500, 502, 503, 504}:
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in ("429", "rate limit", "too many requests", "500", "502", "503", "504", "timeout")
    )


async def _invoke_with_resilience(
    settings: Settings,
    messages: list[Any],
    *,
    temperature: float = 0.0,
    max_tokens: int = 2500,
    json_mode: bool = False,
) -> tuple[str, str]:
    """Invoke primary Groq model with exponential backoff and automatic fallback model."""
    models_to_try = [settings.GROQ_MODEL]
    if settings.GROQ_FALLBACK_MODEL and settings.GROQ_FALLBACK_MODEL != settings.GROQ_MODEL:
        models_to_try.append(settings.GROQ_FALLBACK_MODEL)

    last_exc: Exception | None = None
    backoff_schedule = (4.0, 8.0, 16.0)

    for model_idx, model_name in enumerate(models_to_try):
        client = _build_chat_groq(
            settings,
            model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )
        for attempt in range(len(backoff_schedule) + 1):
            try:
                response = await client.ainvoke(messages)
                content = response.content if isinstance(response.content, str) else json.dumps(response.content)
                return content, model_name
            except Exception as exc:
                last_exc = exc
                if model_idx == 0 and len(models_to_try) > 1 and _is_daily_quota_error(exc):
                    logger.warning(
                        "Primary model %s hit daily/rate quota; falling back to %s: %s",
                        model_name,
                        models_to_try[1],
                        exc,
                    )
                    break
                if _is_retryable_error(exc) and attempt < len(backoff_schedule):
                    delay = _extract_retry_after(exc) or backoff_schedule[attempt]
                    logger.warning(
                        "Groq transient error on %s (attempt %d): %s. Sleeping %.1fs",
                        model_name,
                        attempt + 1,
                        exc,
                        delay,
                    )
                    await asyncio.sleep(delay)
                    continue
                if model_idx == 0 and len(models_to_try) > 1:
                    logger.warning("Model %s failed (%s); trying fallback %s", model_name, exc, models_to_try[1])
                    break
                raise

    if last_exc:
        raise last_exc
    raise RuntimeError("Groq invocation failed unexpectedly")


async def extract_article_knowledge(
    title: str,
    source: str,
    article_text: str,
    settings: Settings,
) -> tuple[ArticleExtraction, str]:
    """Extract entities, sentiment, and verbatim-quoted relations from an article."""
    user_prompt = f"Source: {source}\nTitle: {title}\n\nArticle Text:\n{article_text[:3500]}"
    messages: list[Any] = [
        SystemMessage(content=_EXTRACTION_SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ]

    raw_json, model_used = await _invoke_with_resilience(
        settings,
        messages,
        temperature=0.0,
        max_tokens=2500,
        json_mode=True,
    )

    for parse_attempt in range(2):
        cleaned = strip_json_fences(raw_json)
        try:
            parsed = ArticleExtraction.model_validate_json(cleaned)
            return parsed, model_used
        except (ValidationError, ValueError) as exc:
            if parse_attempt == 0:
                logger.warning("JSON validation failed on %s (%s); performing single repair retry", model_used, exc)
                repair_messages = [
                    SystemMessage(content=_EXTRACTION_SYSTEM_PROMPT),
                    HumanMessage(
                        content=(
                            f"{user_prompt}\n\nPrevious JSON output failed schema validation with error:\n"
                            f"{exc}\nReturn ONLY corrected valid JSON."
                        )
                    ),
                ]
                raw_json, model_used = await _invoke_with_resilience(
                    settings,
                    repair_messages,
                    temperature=0.0,
                    max_tokens=2500,
                    json_mode=True,
                )
            else:
                raise

    raise RuntimeError("Unreachable extraction state")


async def extract_query_entities(question: str, settings: Settings) -> list[str]:
    """Use fast Groq JSON extraction to extract candidate entity names from a user question."""
    messages = [
        SystemMessage(content=_QUERY_ENTITY_SYSTEM_PROMPT),
        HumanMessage(content=question),
    ]
    try:
        raw_json, _ = await _invoke_with_resilience(
            settings,
            messages,
            temperature=0.0,
            max_tokens=200,
            json_mode=True,
        )
        parsed = QueryEntityExtraction.model_validate_json(strip_json_fences(raw_json))
        return [item.strip() for item in parsed.entities if item.strip()]
    except Exception as exc:
        logger.warning("Query entity extraction fallback (skipping LLM entities): %s", exc)
        return []


async def synthesize_grounded_answer(
    question: str,
    evidence_context: str,
    settings: Settings,
) -> tuple[str, str]:
    """Synthesize a strictly cited plain-English intelligence report from verified evidence."""
    messages = [
        SystemMessage(content=_SYNTHESIS_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Question: {question}\n\n"
                f"Retrieved Live Evidence:\n{evidence_context}"
            )
        ),
    ]
    content, model_used = await _invoke_with_resilience(
        settings,
        messages,
        temperature=0.1,
        max_tokens=2500,
        json_mode=False,
    )
    # Normalize full-width brackets (e.g. 【G1】) to ASCII [G1] for clickable UI citations
    normalized = re.sub(r"【([VGS]\d+)】", r"[\1]", content)
    return normalized, model_used
