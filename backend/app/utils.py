"""Pure utility functions: URL canonicalization, ID hashing, entity normalization, and verbatim quote gate."""

import hashlib
import re
from typing import Optional
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

_TRACKING_PARAM_PREFIXES = ("utm_",)
_TRACKING_PARAMS = frozenset(
    {
        "guccounter",
        "guce_referrer",
        "guce_referrer_sig",
        "oc",
        "fbclid",
        "gclid",
        "mc_cid",
        "mc_eid",
        "cmpid",
        "ncid",
        "mod",
        "ref",
        "source",
    }
)

_CORPORATE_SUFFIXES = frozenset(
    {
        "inc",
        "incorporated",
        "corp",
        "corporation",
        "ltd",
        "limited",
        "llc",
        "plc",
        "co",
        "company",
        "holdings",
        "group",
        "ag",
        "sa",
        "nv",
        "se",
    }
)

# Small deterministic alias map (<= 8 canonical aliases) for unambiguous corporate/brand names.
_CANONICAL_ALIASES: dict[str, str] = {
    "alphabet": "google",
    "google": "google",
    "meta platforms": "meta",
    "amazon com": "amazon",
    "taiwan semiconductor": "tsmc",
    "taiwan semiconductor manufacturing": "tsmc",
    "nvidia": "nvidia",
}

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "with",
        "this",
        "from",
        "are",
        "was",
        "were",
        "will",
        "have",
        "has",
        "had",
        "not",
        "but",
        "its",
        "into",
        "over",
        "after",
        "amid",
        "more",
        "than",
        "been",
        "being",
        "their",
        "they",
        "which",
        "while",
        "also",
        "about",
        "could",
        "would",
        "should",
        "said",
        "says",
    }
)


def canonicalize_url(url: str) -> str:
    """Normalize a news URL and strip tracking query parameters."""
    raw = url.strip()
    parsed = urlparse(raw)
    scheme = (parsed.scheme or "https").lower()
    netloc = parsed.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]

    filtered_query = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if not k.lower().startswith(_TRACKING_PARAM_PREFIXES)
        and k.lower() not in _TRACKING_PARAMS
    ]
    filtered_query.sort(key=lambda pair: pair[0])

    path = parsed.path or "/"
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")

    return urlunparse((scheme, netloc, path, "", urlencode(filtered_query), ""))


def compute_article_id(canonical_url: str) -> str:
    """Compute a deterministic 24-char SHA-256 ID from a canonicalized URL."""
    return hashlib.sha256(canonical_url.encode("utf-8")).hexdigest()[:24]


def _normalize_whitespace_and_punct(text: str) -> str:
    cleaned = text.lower().strip()
    cleaned = cleaned.replace("’", "'").replace("“", '"').replace("”", '"')
    cleaned = re.sub(r"[^\w\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_title(title: str) -> str:
    """
    Normalize a news headline for cross-feed deduplication:
    lowercase, strip trailing publisher suffixes (e.g. ' - CNBC', ' - Yahoo Finance'),
    and strip punctuation/extra whitespace.
    """
    if not title:
        return ""
    cleaned = title.strip().lower()
    stripped = re.sub(r"\s+[-–—|]\s+[a-z0-9.&' ]{2,40}$", "", cleaned)
    if len(stripped) >= 20:
        cleaned = stripped
    return _normalize_whitespace_and_punct(cleaned)


def normalize_entity_key(name: str) -> str:
    """Canonicalize an entity name to a stable normalized key."""
    if not name:
        return ""
    cleaned = _normalize_whitespace_and_punct(name)
    tokens = cleaned.split()
    while len(tokens) > 1 and tokens[-1] in _CORPORATE_SUFFIXES:
        tokens.pop()
    key = " ".join(tokens)
    return _CANONICAL_ALIASES.get(key, key)


def _content_tokens(text: str) -> set[str]:
    norm = _normalize_whitespace_and_punct(text)
    return {
        tok
        for tok in norm.split()
        if len(tok) >= 3 and tok not in _STOPWORDS
    }


def verify_evidence_quote(quote: str, article_text: str) -> bool:
    """
    Verbatim Evidence Gate:
    Verify an extracted quote is grounded in the source article text via
    direct normalized substring match or >= 75% content-word overlap.
    """
    if not quote or not article_text:
        return False

    stripped_quote = quote.strip().strip('"\'“”‘’').strip()
    if len(stripped_quote) < 12:
        return False

    norm_quote = _normalize_whitespace_and_punct(stripped_quote)
    norm_article = _normalize_whitespace_and_punct(article_text)

    if not norm_quote or not norm_article:
        return False

    if norm_quote in norm_article:
        return True

    quote_tokens = _content_tokens(stripped_quote)
    if not quote_tokens:
        return False
    article_tokens = _content_tokens(article_text)
    overlap = len(quote_tokens & article_tokens) / len(quote_tokens)
    return overlap >= 0.75


def entity_present_in_text(
    entity_name: str,
    article_text: str,
    ticker: Optional[str] = None,
) -> bool:
    """Verify an entity name, normalized key, or ticker actually appears in the article text."""
    if not article_text:
        return False
    norm_article = _normalize_whitespace_and_punct(article_text)
    padded_article = f" {norm_article} "

    candidates = []
    if entity_name:
        candidates.append(_normalize_whitespace_and_punct(entity_name))
        norm_key = normalize_entity_key(entity_name)
        if norm_key:
            candidates.append(norm_key)
            for alias_k, alias_v in _CANONICAL_ALIASES.items():
                if alias_v == norm_key:
                    candidates.append(alias_k)

    for cand in candidates:
        if cand and f" {cand} " in padded_article:
            return True

    if ticker:
        ticker_clean = ticker.strip().lower()
        if ticker_clean and re.search(rf"\b{re.escape(ticker_clean)}\b", article_text, re.IGNORECASE):
            return True

    return False
