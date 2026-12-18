"""Tests for entity normalization, URL hashing, and the verbatim quote verification gate."""

from app.utils import (
    canonicalize_url,
    compute_article_id,
    entity_present_in_text,
    normalize_entity_key,
    normalize_title,
    verify_evidence_quote,
)


def test_normalize_entity_key_merges_corporate_suffixes() -> None:
    assert normalize_entity_key("NVIDIA Corporation") == "nvidia"
    assert normalize_entity_key("Nvidia Inc.") == "nvidia"
    assert normalize_entity_key("nvidia") == "nvidia"
    assert normalize_entity_key("Alphabet Inc.") == "google"
    assert normalize_entity_key("Taiwan Semiconductor Manufacturing Co.") == "tsmc"
    assert normalize_entity_key("Amazon.com, Inc.") == "amazon"


def test_canonicalize_url_and_deterministic_id() -> None:
    url1 = "https://www.cnbc.com/2026/01/15/nvidia-ai-chips/?utm_source=twitter&guccounter=1&oc=5"
    url2 = "https://cnbc.com/2026/01/15/nvidia-ai-chips"
    canon1 = canonicalize_url(url1)
    canon2 = canonicalize_url(url2)
    assert canon1 == canon2
    assert "utm_source" not in canon1
    assert "guccounter" not in canon1
    aid1 = compute_article_id(canon1)
    aid2 = compute_article_id(canon2)
    assert aid1 == aid2
    assert len(aid1) == 24


def test_verify_evidence_quote_accepts_verbatim_and_high_overlap() -> None:
    article = (
        "Nvidia announced today that it supplies next-generation Blackwell GPUs "
        "to Microsoft for Azure AI supercomputing clusters across North America."
    )
    exact = "it supplies next-generation Blackwell GPUs to Microsoft for Azure AI supercomputing clusters"
    near_verbatim = "Nvidia supplies next-generation Blackwell GPUs to Microsoft for Azure AI clusters"
    assert verify_evidence_quote(exact, article) is True
    assert verify_evidence_quote(near_verbatim, article) is True


def test_verify_evidence_quote_rejects_fabricated_or_short_quotes() -> None:
    article = (
        "Apple reported quarterly revenue growth driven by iPhone upgrades in Europe "
        "and expanding services margins."
    )
    fabricated = "Apple acquired Tesla for fifty billion dollars in cash on Tuesday."
    too_short = "Apple grew"
    assert verify_evidence_quote(fabricated, article) is False
    assert verify_evidence_quote(too_short, article) is False
    assert verify_evidence_quote("", article) is False


def test_entity_present_in_text_checks_name_and_ticker() -> None:
    article = "Shares of Microsoft (MSFT) rose after strong cloud demand."
    assert entity_present_in_text("Microsoft", article, "MSFT") is True
    assert entity_present_in_text("Alphabet", article, "GOOGL") is False


def test_normalize_title_strips_publisher_suffixes_and_punct() -> None:
    t1 = "Micron offers year-end reassurance on AI buildout. But skepticism remains - CNBC"
    t2 = "Micron offers year-end reassurance on AI buildout. But skepticism remains - Yahoo Finance"
    t3 = "Micron offers year-end reassurance on AI buildout. But skepticism remains"
    assert normalize_title(t1) == normalize_title(t2) == normalize_title(t3)
    assert normalize_title("Stock market today: Dow, S&P 500 mixed - MarketWatch") == (
        normalize_title("Stock market today: Dow, S&P 500 mixed")
    )
