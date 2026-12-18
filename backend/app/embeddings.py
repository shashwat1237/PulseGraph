"""Multi-mode embeddings: local ONNX (fastembed), Hugging Face Inference API, or Cloudflare Workers AI."""

from functools import lru_cache
import logging
import os

import httpx
from langchain_core.embeddings import Embeddings

from app.config import Settings

logger = logging.getLogger(__name__)


class FastEmbedOnnxEmbeddings(Embeddings):
    """Lightweight CPU ONNX embeddings via fastembed (zero PyTorch)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from fastembed import TextEmbedding

        cache_dir = os.environ.get("FASTEMBED_CACHE_PATH", "/tmp/fastembed_cache")
        os.makedirs(cache_dir, exist_ok=True)
        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [vec.tolist() for vec in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        vectors = list(self._model.embed([text]))
        return vectors[0].tolist()


class CloudflareWorkersAIEmbeddings(Embeddings):
    """Ultra-low-RAM remote embeddings via Cloudflare Workers AI REST API."""

    def __init__(
        self,
        account_id: str,
        api_token: str,
        model_name: str = "@cf/baai/bge-small-en-v1.5",
    ) -> None:
        self.account_id = account_id
        self.api_token = api_token
        self.model_name = model_name
        self._endpoint = (
            f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model_name}"
        )

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                self._endpoint,
                headers={"Authorization": f"Bearer {self.api_token}"},
                json={"text": texts},
            )
            resp.raise_for_status()
            payload = resp.json()
        if not payload.get("success", False):
            raise RuntimeError(f"Cloudflare Workers AI embedding error: {payload.get('errors')}")
        data = (payload.get("result") or {}).get("data")
        if not isinstance(data, list) or len(data) != len(texts):
            raise RuntimeError("Unexpected Cloudflare Workers AI embedding payload shape")
        return [[float(x) for x in vec] for vec in data]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        batch_size = 32
        for i in range(0, len(texts), batch_size):
            vectors.extend(self._embed_batch(texts[i : i + batch_size]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch([text])[0]


def _build_embeddings(
    mode: str,
    hf_model_name: str,
    hf_token: str | None,
    cf_account_id: str | None = None,
    cf_api_token: str | None = None,
    cf_model_name: str = "@cf/baai/bge-small-en-v1.5",
) -> Embeddings:
    """Instantiate the configured embedding provider."""
    if mode == "cloudflare_ai":
        if not cf_account_id or not cf_api_token:
            raise ValueError("CF_ACCOUNT_ID and CF_API_TOKEN are required when EMBEDDING_MODE='cloudflare_ai'")
        logger.info("Initializing CloudflareWorkersAIEmbeddings (%s)", cf_model_name)
        return CloudflareWorkersAIEmbeddings(
            account_id=cf_account_id,
            api_token=cf_api_token,
            model_name=cf_model_name,
        )

    if mode == "hf_api":
        if not hf_token:
            raise ValueError("HF_TOKEN is required when EMBEDDING_MODE='hf_api'")
        from langchain_huggingface import HuggingFaceEndpointEmbeddings

        logger.info("Initializing HuggingFaceEndpointEmbeddings (%s)", hf_model_name)
        return HuggingFaceEndpointEmbeddings(
            model=hf_model_name,
            huggingfacehub_api_token=hf_token,
        )

    logger.info("Initializing FastEmbedOnnxEmbeddings (%s)", hf_model_name)
    return FastEmbedOnnxEmbeddings(model_name=hf_model_name)


def create_embeddings(settings: Settings) -> Embeddings:
    """Instantiate the configured embedding provider from Settings."""
    return _build_embeddings(
        settings.EMBEDDING_MODE,
        settings.HF_EMBEDDING_MODEL,
        settings.HF_TOKEN,
        settings.CF_ACCOUNT_ID,
        settings.CF_API_TOKEN,
        settings.CF_EMBEDDING_MODEL,
    )


@lru_cache(maxsize=1)
def get_cached_embeddings(
    mode: str,
    hf_model_name: str,
    hf_token: str | None,
    cf_account_id: str | None = None,
    cf_api_token: str | None = None,
    cf_model_name: str = "@cf/baai/bge-small-en-v1.5",
) -> Embeddings:
    """Return a singleton Embeddings instance keyed by config values."""
    return _build_embeddings(
        mode,
        hf_model_name,
        hf_token,
        cf_account_id,
        cf_api_token,
        cf_model_name,
    )
