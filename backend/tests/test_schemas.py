"""Tests for strict Pydantic extraction schemas and closed ontology validation."""

import pytest
from pydantic import ValidationError

from app.schemas import ArticleExtraction, ExtractedEntity, ExtractedRelation


def test_article_extraction_accepts_valid_ontology() -> None:
    payload = {
        "article_summary": "Nvidia expanded GPU deliveries to Microsoft Azure data centers in Q4.",
        "overall_sentiment": "positive",
        "entities": [
            {
                "canonical_name": "Nvidia",
                "entity_type": "Company",
                "ticker": "nvda",
                "sentiment_label": "positive",
                "sentiment_score": 0.72,
                "sentiment_rationale": "Strong data center GPU demand lifted revenue outlook.",
            },
            {
                "canonical_name": "Microsoft",
                "entity_type": "Company",
                "ticker": "MSFT",
                "sentiment_label": "positive",
                "sentiment_score": 0.45,
                "sentiment_rationale": "Cloud infrastructure capacity expanded.",
            },
        ],
        "relations": [
            {
                "source_entity": "Nvidia",
                "relation_type": "SUPPLIES",
                "target_entity": "Microsoft",
                "sentiment_label": "positive",
                "confidence": 0.91,
                "evidence_quote": "Nvidia expanded GPU deliveries to Microsoft Azure data centers.",
            }
        ],
    }
    parsed = ArticleExtraction.model_validate(payload)
    assert parsed.entities[0].ticker == "NVDA"
    assert parsed.relations[0].relation_type == "SUPPLIES"


def test_rejects_invalid_relation_predicate() -> None:
    with pytest.raises(ValidationError):
        ExtractedRelation(
            source_entity="Nvidia",
            relation_type="SECRETLY_CONTROLS",  # type: ignore[arg-type]
            target_entity="Microsoft",
            sentiment_label="neutral",
            confidence=0.8,
            evidence_quote="Nvidia works closely with Microsoft on cloud AI.",
        )


def test_rejects_out_of_range_sentiment_scores() -> None:
    with pytest.raises(ValidationError):
        ExtractedEntity(
            canonical_name="Nvidia",
            entity_type="Company",
            ticker="NVDA",
            sentiment_label="positive",
            sentiment_score=1.45,
            sentiment_rationale="Out of bounds score.",
        )

    with pytest.raises(ValidationError):
        ExtractedEntity(
            canonical_name="Nvidia",
            entity_type="Company",
            ticker="NVDA",
            sentiment_label="negative",
            sentiment_score=-1.25,
            sentiment_rationale="Out of bounds negative score.",
        )


def test_rejects_self_loop_relation() -> None:
    with pytest.raises(ValidationError):
        ExtractedRelation(
            source_entity="Nvidia",
            relation_type="COMPETES_WITH",
            target_entity="nvidia",
            sentiment_label="neutral",
            confidence=0.5,
            evidence_quote="Nvidia competes in the GPU market.",
        )
