"""Tests for zero-evidence honest abstention and ChromaDB cosine similarity math."""

from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings
import pytest

from app.chroma_store import ChromaVectorStore
from app.config import Settings
from app import hybrid_rag


class _OrthogonalTestEmbeddings(Embeddings):
    """Deterministic unit vectors for exact cosine distance verification."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        lower = text.lower()
        if "semiconductor" in lower or "chip" in lower:
            return [1.0, 0.0, 0.0, 0.0]
        if "agriculture" in lower or "wheat" in lower:
            return [0.0, 1.0, 0.0, 0.0]
        return [0.0, 0.0, 1.0, 0.0]


class _EmptyNeo4jStub:
    async def get_known_entities_index(self) -> list[dict[str, Any]]:
        return []

    async def query_1hop_triples(self, seed_keys: list[str], limit: int = 25) -> list[Any]:
        return []

    async def query_2hop_paths(self, seed_keys: list[str], limit: int = 15) -> list[Any]:
        return []

    async def query_entity_sentiment_rollups(self, seed_keys: list[str]) -> list[Any]:
        return []

    async def get_nodes_by_keys(self, node_keys: list[str]) -> list[Any]:
        return []


def test_chroma_cosine_similarity_math(tmp_path: Path) -> None:
    store = ChromaVectorStore(
        persist_dir=str(tmp_path / "chroma"),
        embeddings=_OrthogonalTestEmbeddings(),
    )
    assert store._collection.metadata == {"hnsw:space": "cosine"}

    store.upsert_article_chunks(
        article_id="art_1",
        title="Semiconductor demand rises",
        url="https://example.com/chip",
        source="TestWire",
        published_at="2026-01-01T00:00:00+00:00",
        overall_sentiment="positive",
        raw_text="Global semiconductor chip fabrication capacity expanded this quarter.",
        entity_keys=["tsmc"],
    )

    # Identical direction -> cosine distance 0.0 -> cosine_similarity 1.0
    hits, keys = store.similarity_search("semiconductor chip demand", min_similarity=0.25)
    assert len(hits) == 1
    assert hits[0].cosine_similarity == pytest.approx(1.0, abs=1e-3)
    assert "tsmc" in keys

    # Orthogonal direction -> cosine distance 1.0 -> cosine_similarity 0.0 -> filtered out by 0.25 threshold
    ortho_hits, _ = store.similarity_search("agriculture wheat harvest", min_similarity=0.25)
    assert ortho_hits == []


@pytest.mark.asyncio
async def test_hybrid_ask_abstains_without_calling_groq(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ChromaVectorStore(
        persist_dir=str(tmp_path / "empty_chroma"),
        embeddings=_OrthogonalTestEmbeddings(),
    )
    neo4j_stub = _EmptyNeo4jStub()
    settings = Settings(
        GROQ_API_KEY="test-key-not-used",
        NEO4J_URI="neo4j+s://localhost",
        NEO4J_PASSWORD="test-password",
        CHROMA_PERSIST_DIR=str(tmp_path / "empty_chroma"),
        MIN_VECTOR_SIMILARITY=0.25,
    )

    async def _no_entities(question: str, _settings: Settings) -> list[str]:
        return []

    async def _must_not_call_groq(*_args: Any, **_kwargs: Any) -> tuple[str, str]:
        raise AssertionError("Groq synthesis MUST NOT be called when evidence is empty")

    monkeypatch.setattr(hybrid_rag, "extract_query_entities", _no_entities)
    monkeypatch.setattr(hybrid_rag, "synthesize_grounded_answer", _must_not_call_groq)

    resp = await hybrid_rag.run_hybrid_ask(
        question="What happened with QuantumWidgets Corp earnings?",
        top_k=6,
        settings=settings,
        neo4j_store=neo4j_stub,  # type: ignore[arg-type]
        chroma_store=store,
    )

    assert resp.grounded is False
    assert resp.abstention_reason is not None
    assert "0.25" in resp.abstention_reason
    assert "PulseGraph refuses to answer" in resp.answer
    assert resp.vector_hits == []
    assert resp.graph_triples == []
    assert resp.trace.llm_synthesis_ms == 0.0
    assert resp.trace.model_used is None


@pytest.mark.asyncio
async def test_hybrid_ask_abstains_when_named_entity_absent_from_hits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ChromaVectorStore(
        persist_dir=str(tmp_path / "nonempty_chroma"),
        embeddings=_OrthogonalTestEmbeddings(),
    )
    store.upsert_article_chunks(
        article_id="art_chip",
        title="Semiconductor chip output rises",
        url="https://example.com/chip",
        source="TestWire",
        published_at="2026-01-01T00:00:00+00:00",
        overall_sentiment="positive",
        raw_text="Semiconductor chip manufacturers reported higher wafer volume.",
        entity_keys=["tsmc"],
    )
    neo4j_stub = _EmptyNeo4jStub()
    settings = Settings(
        GROQ_API_KEY="test-key-not-used",
        NEO4J_URI="neo4j+s://localhost",
        NEO4J_PASSWORD="test-password",
        CHROMA_PERSIST_DIR=str(tmp_path / "nonempty_chroma"),
        MIN_VECTOR_SIMILARITY=0.25,
    )

    async def _zorgcorp_entities(question: str, _settings: Settings) -> list[str]:
        return ["ZorgCorp Quantum Industries"]

    async def _must_not_call_groq(*_args: Any, **_kwargs: Any) -> tuple[str, str]:
        raise AssertionError("Groq synthesis MUST NOT be called for absent named entity")

    monkeypatch.setattr(hybrid_rag, "extract_query_entities", _zorgcorp_entities)
    monkeypatch.setattr(hybrid_rag, "synthesize_grounded_answer", _must_not_call_groq)

    resp = await hybrid_rag.run_hybrid_ask(
        question="What is the latest semiconductor merger news for ZorgCorp Quantum Industries?",
        top_k=6,
        settings=settings,
        neo4j_store=neo4j_stub,  # type: ignore[arg-type]
        chroma_store=store,
    )

    assert resp.grounded is False
    assert resp.abstention_reason is not None
    assert "ZorgCorp Quantum Industries" in resp.abstention_reason
    assert resp.trace.llm_synthesis_ms == 0.0
    assert resp.trace.model_used is None


def test_non_windows_does_not_fallback_on_chromadb_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from app import chroma_store

    monkeypatch.setattr(sys, "platform", "linux")

    def _boom(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("chromadb unavailable in linux")

    import chromadb
    monkeypatch.setattr(chromadb, "PersistentClient", _boom)

    with pytest.raises(RuntimeError, match="chromadb unavailable in linux"):
        chroma_store.ChromaVectorStore(
            persist_dir=str(tmp_path / "linux_chroma"),
            embeddings=_OrthogonalTestEmbeddings(),
        )


def test_cloudflare_ai_embeddings_validation_and_batching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.embeddings import create_embeddings

    bad_settings = Settings(
        GROQ_API_KEY="test-key",
        NEO4J_URI="neo4j+s://localhost",
        NEO4J_PASSWORD="test-password",
        EMBEDDING_MODE="cloudflare_ai",
    )
    with pytest.raises(ValueError, match="CF_ACCOUNT_ID and CF_API_TOKEN"):
        create_embeddings(bad_settings)

    ok_settings = Settings(
        GROQ_API_KEY="test-key",
        NEO4J_URI="neo4j+s://localhost",
        NEO4J_PASSWORD="test-password",
        EMBEDDING_MODE="cloudflare_ai",
        CF_ACCOUNT_ID="acct123",
        CF_API_TOKEN="tok456",
    )
    emb = create_embeddings(ok_settings)

    class _FakeResp:
        def __init__(self, n: int) -> None:
            self._n = n

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {"success": True, "result": {"data": [[0.1] * 384 for _ in range(self._n)]}}

    class _FakeClient:
        def __init__(self, **_kw: Any) -> None:
            pass

        def __enter__(self) -> "_FakeClient":
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def post(self, url: str, headers: dict[str, str], json: dict[str, Any]) -> _FakeResp:
            assert "acct123" in url
            assert headers["Authorization"] == "Bearer tok456"
            return _FakeResp(len(json["text"]))

    import httpx
    monkeypatch.setattr(httpx, "Client", _FakeClient)

    vecs = emb.embed_documents(["doc one", "doc two"])
    assert len(vecs) == 2
    assert len(vecs[0]) == 384
    qvec = emb.embed_query("query text")
    assert len(qvec) == 384
