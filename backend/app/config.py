"""Application configuration, environment validation, and curated RSS feed catalog."""

from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


RSS_FEED_CATALOG: tuple[dict[str, str], ...] = (
    {
        "name": "CNBC Top News",
        "url": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100003114",
    },
    {
        "name": "CNBC Technology",
        "url": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=19854910",
    },
    {
        "name": "WSJ Markets",
        "url": "https://feeds.content.dowjones.io/public/rss/RSSMarketsMain",
    },
    {
        "name": "TechCrunch",
        "url": "https://techcrunch.com/feed/",
    },
    {
        "name": "Google News Business",
        "url": "https://news.google.com/rss/headlines/section/topic/BUSINESS?hl=en-US&gl=US&ceid=US:en",
    },
    {
        "name": "MarketWatch MarketPulse",
        "url": "https://feeds.content.dowjones.io/public/rss/mw_marketpulse",
    },
    {
        "name": "Economic Times Markets",
        "url": "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
    },
)

_ROOT_ENV = Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    """Runtime settings validated from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=str(_ROOT_ENV) if _ROOT_ENV.exists() else ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    GROQ_API_KEY: str = Field(..., min_length=1)
    GROQ_MODEL: str = "openai/gpt-oss-120b"
    GROQ_FALLBACK_MODEL: str = "openai/gpt-oss-20b"

    NEO4J_URI: str = Field(..., min_length=1)
    NEO4J_USERNAME: str = "neo4j"
    NEO4J_PASSWORD: str = Field(..., min_length=1)

    EMBEDDING_MODE: Literal["local_onnx", "hf_api", "cloudflare_ai"] = "local_onnx"
    HF_EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    HF_TOKEN: Optional[str] = None
    CF_ACCOUNT_ID: Optional[str] = None
    CF_API_TOKEN: Optional[str] = None
    CF_EMBEDDING_MODEL: str = "@cf/baai/bge-small-en-v1.5"

    CHROMA_PERSIST_DIR: str = "/tmp/chroma_db"
    ADMIN_INGEST_KEY: str = ""

    INGEST_MAX_ARTICLES: int = Field(default=20, ge=1, le=50)
    INGEST_DELAY_SECONDS: float = Field(default=6.5, ge=0.0, le=60.0)
    AUTO_INGEST_ON_EMPTY: bool = True
    INITIAL_INGEST_LIMIT: int = Field(default=15, ge=1, le=50)
    MIN_VECTOR_SIMILARITY: float = Field(default=0.25, ge=0.0, le=1.0)
    PORT: int = Field(default=7860, ge=1, le=65535)

    @field_validator("ADMIN_INGEST_KEY", "HF_TOKEN", "CF_ACCOUNT_ID", "CF_API_TOKEN", mode="before")
    @classmethod
    def _strip_optional_strings(cls, value: Optional[str]) -> Optional[str]:
        if isinstance(value, str):
            return value.strip()
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached validated Settings instance."""
    return Settings()
