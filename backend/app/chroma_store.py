"""ChromaDB cosine vector store with deterministic chunk IDs, Neo4j auto-hydration, and SQLite+NumPy cosine fallback."""

import json
import logging
import os
import sqlite3
import sys
import types
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
import numpy as np

from app.neo4j_store import Neo4jStore
from app.schemas import VectorHit

logger = logging.getLogger(__name__)
# Silence harmless PostHog telemetry errors in chromadb 0.5.x
logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)


def _try_import_chromadb() -> Any | None:
    """
    Import chromadb normally. Only on Windows (sys.platform == 'win32'), if an OS policy
    blocks unused grpc telemetry extensions (e.g. cygrpc under WDAC), stub only the
    unused OTLP gRPC exporter and retry. On Linux/Docker, raise loudly on any error.
    """
    try:
        import chromadb

        return chromadb
    except (ImportError, OSError) as exc:
        if sys.platform != "win32":
            raise
        if "cygrpc" not in str(exc) and "grpc" not in str(exc):
            logger.warning("ChromaDB unavailable (%s); falling back to sqlite_numpy_cosine", exc)
            return None

        logger.warning(
            "gRPC telemetry extension blocked (%s); stubbing unused OTLP gRPC exporter for ChromaDB",
            exc,
        )
        grpc_pkg = types.ModuleType("opentelemetry.exporter.otlp.proto.grpc")
        trace_mod = types.ModuleType("opentelemetry.exporter.otlp.proto.grpc.trace_exporter")

        class _NoopSpanExporter:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            def export(self, *args: Any, **kwargs: Any) -> None:
                return None

            def shutdown(self, *args: Any, **kwargs: Any) -> None:
                return None

        trace_mod.OTLPSpanExporter = _NoopSpanExporter  # type: ignore[attr-defined]
        sys.modules["opentelemetry.exporter.otlp.proto.grpc"] = grpc_pkg
        sys.modules["opentelemetry.exporter.otlp.proto.grpc.trace_exporter"] = trace_mod

        try:
            import chromadb

            return chromadb
        except (ImportError, OSError) as retry_exc:
            logger.warning(
                "ChromaDB still unavailable after OTLP telemetry stub (%s); using sqlite_numpy_cosine",
                retry_exc,
            )
            return None


class _SqliteNumpyCosineBackend:
    """Real SQLite + NumPy exact cosine similarity store (fallback when Chroma binaries are blocked)."""

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self.metadata = {"hnsw:space": "cosine"}
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vector_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    article_id TEXT NOT NULL,
                    document TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    embedding_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_vc_article ON vector_chunks(article_id)"
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._db_path, check_same_thread=False)

    def count(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM vector_chunks").fetchone()
            return int(row[0]) if row else 0

    def upsert(
        self,
        *,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> None:
        rows = [
            (
                cid,
                str(meta.get("article_id", "")),
                doc,
                json.dumps(meta),
                json.dumps(vec),
            )
            for cid, doc, meta, vec in zip(ids, documents, metadatas, embeddings)
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO vector_chunks (chunk_id, article_id, document, metadata_json, embedding_json)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(chunk_id) DO UPDATE SET
                    article_id = excluded.article_id,
                    document = excluded.document,
                    metadata_json = excluded.metadata_json,
                    embedding_json = excluded.embedding_json
                """,
                rows,
            )

    def get(self, include: list[str] | None = None) -> dict[str, Any]:
        _ = include
        with self._connect() as conn:
            rows = conn.execute("SELECT chunk_id, metadata_json FROM vector_chunks").fetchall()
        return {
            "ids": [r[0] for r in rows],
            "metadatas": [json.loads(r[1]) for r in rows],
        }

    def query(
        self,
        *,
        query_embeddings: list[list[float]],
        n_results: int,
        include: list[str] | None = None,
    ) -> dict[str, Any]:
        _ = include
        q = np.asarray(query_embeddings[0], dtype=np.float64)
        q_norm = float(np.linalg.norm(q))
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT chunk_id, document, metadata_json, embedding_json FROM vector_chunks"
            ).fetchall()

        scored: list[tuple[float, str, str, dict[str, Any]]] = []
        for chunk_id, doc, meta_json, emb_json in rows:
            vec = np.asarray(json.loads(emb_json), dtype=np.float64)
            v_norm = float(np.linalg.norm(vec))
            if q_norm == 0.0 or v_norm == 0.0:
                cos_sim = 0.0
            else:
                cos_sim = float(np.dot(q, vec) / (q_norm * v_norm))
            distance = max(0.0, 1.0 - cos_sim)
            scored.append((distance, chunk_id, doc, json.loads(meta_json)))

        scored.sort(key=lambda item: item[0])
        top = scored[:n_results]
        return {
            "ids": [[item[1] for item in top]],
            "documents": [[item[2] for item in top]],
            "metadatas": [[item[3] for item in top]],
            "distances": [[item[0] for item in top]],
        }


class ChromaVectorStore:
    """Persistent cosine-space vector store with ChromaDB primary and SQLite+NumPy cosine fallback."""

    def __init__(self, persist_dir: str, embeddings: Embeddings) -> None:
        os.makedirs(persist_dir, exist_ok=True)
        self._embeddings = embeddings
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=900,
            chunk_overlap=150,
        )

        if sys.platform == "win32":
            chromadb_mod = _try_import_chromadb()
            if chromadb_mod is not None:
                try:
                    from chromadb.config import Settings as ChromaSettings

                    self._client = chromadb_mod.PersistentClient(
                        path=persist_dir,
                        settings=ChromaSettings(anonymized_telemetry=False),
                    )
                    self._collection = self._client.get_or_create_collection(
                        name="news_articles",
                        metadata={"hnsw:space": "cosine"},
                    )
                    self.vector_backend = "chromadb"
                    logger.info("Vector store initialized with backend=chromadb at %s", persist_dir)
                    return
                except Exception as exc:
                    logger.warning("ChromaDB PersistentClient init failed (%s); falling back to sqlite_numpy_cosine", exc)

            sqlite_path = os.path.join(persist_dir, "vectors.sqlite")
            self._client = None
            self._collection = _SqliteNumpyCosineBackend(sqlite_path)
            self.vector_backend = "sqlite_numpy_cosine"
            logger.info("Vector store initialized with backend=sqlite_numpy_cosine at %s", sqlite_path)
        else:
            import chromadb
            from chromadb.config import Settings as ChromaSettings

            self._client = chromadb.PersistentClient(
                path=persist_dir,
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            self._collection = self._client.get_or_create_collection(
                name="news_articles",
                metadata={"hnsw:space": "cosine"},
            )
            self.vector_backend = "chromadb"
            logger.info("Vector store initialized with backend=chromadb at %s", persist_dir)

    def count(self) -> int:
        return int(self._collection.count())

    def check_connectivity(self) -> bool:
        _ = self._collection.count()
        return True

    def _build_chunks_for_article(
        self,
        *,
        article_id: str,
        title: str,
        url: str,
        source: str,
        published_at: str,
        overall_sentiment: str,
        raw_text: str,
        entity_keys: list[str],
    ) -> tuple[list[str], list[str], list[dict[str, Any]]]:
        chunks = self._splitter.split_text(raw_text or title)
        if not chunks:
            chunks = [title]

        entity_keys_csv = ",".join(sorted({k for k in entity_keys if k}))
        ids: list[str] = []
        docs: list[str] = []
        metas: list[dict[str, Any]] = []
        for idx, chunk in enumerate(chunks):
            ids.append(f"{article_id}_chunk_{idx}")
            docs.append(chunk)
            metas.append(
                {
                    "article_id": article_id,
                    "title": title,
                    "url": url,
                    "source": source,
                    "published_at": published_at,
                    "overall_sentiment": overall_sentiment,
                    "entity_keys": entity_keys_csv,
                    "chunk_index": idx,
                }
            )
        return ids, docs, metas

    def upsert_article_chunks(
        self,
        *,
        article_id: str,
        title: str,
        url: str,
        source: str,
        published_at: str,
        overall_sentiment: str,
        raw_text: str,
        entity_keys: list[str],
    ) -> int:
        ids, docs, metas = self._build_chunks_for_article(
            article_id=article_id,
            title=title,
            url=url,
            source=source,
            published_at=published_at,
            overall_sentiment=overall_sentiment,
            raw_text=raw_text,
            entity_keys=entity_keys,
        )
        embeddings = self._embeddings.embed_documents(docs)
        self._collection.upsert(
            ids=ids,
            documents=docs,
            metadatas=metas,
            embeddings=embeddings,
        )
        return len(ids)

    async def sync_chroma_from_neo4j(self, neo4j_store: Neo4jStore) -> int:
        """
        Startup Auto-Hydration:
        Restore missing article vectors directly from Neo4j without calling Groq.
        """
        articles = await neo4j_store.get_all_articles_for_hydration()
        if not articles:
            return 0

        existing = self._collection.get(include=["metadatas"])
        existing_article_ids: set[str] = set()
        for meta in existing.get("metadatas") or []:
            if meta and meta.get("article_id"):
                existing_article_ids.add(str(meta["article_id"]))

        missing = [a for a in articles if a["article_id"] not in existing_article_ids]
        if not missing:
            return 0

        logger.info("Hydrating %d missing articles from Neo4j into vector store (%s)", len(missing), self.vector_backend)
        batch_size = 16
        for i in range(0, len(missing), batch_size):
            batch = missing[i : i + batch_size]
            all_ids: list[str] = []
            all_docs: list[str] = []
            all_metas: list[dict[str, Any]] = []
            for art in batch:
                ids, docs, metas = self._build_chunks_for_article(
                    article_id=art["article_id"],
                    title=art["title"],
                    url=art["url"],
                    source=art["source"],
                    published_at=art["published_at"],
                    overall_sentiment=art["overall_sentiment"],
                    raw_text=art["raw_text"],
                    entity_keys=[k for k in (art.get("entity_keys") or []) if k],
                )
                all_ids.extend(ids)
                all_docs.extend(docs)
                all_metas.extend(metas)

            if all_ids:
                vectors = self._embeddings.embed_documents(all_docs)
                self._collection.upsert(
                    ids=all_ids,
                    documents=all_docs,
                    metadatas=all_metas,
                    embeddings=vectors,
                )
        return len(missing)

    def similarity_search(
        self,
        query_text: str,
        *,
        top_k: int = 6,
        fetch_k: int = 8,
        min_similarity: float = 0.25,
    ) -> tuple[list[VectorHit], list[str]]:
        """
        Query vector store in cosine space.
        Returns filtered VectorHits and entity_keys attached to top 3 hits for graph expansion.
        """
        total = self._collection.count()
        if total == 0:
            return [], []

        n_results = min(max(fetch_k, top_k), total)
        query_vector = self._embeddings.embed_query(query_text)
        raw = self._collection.query(
            query_embeddings=[query_vector],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        ids_list = (raw.get("ids") or [[]])[0]
        docs_list = (raw.get("documents") or [[]])[0]
        metas_list = (raw.get("metadatas") or [[]])[0]
        dists_list = (raw.get("distances") or [[]])[0]

        hits: list[VectorHit] = []
        expansion_keys: list[str] = []
        seen_chunk_ids: set[str] = set()

        for chunk_id, doc, meta, dist in zip(ids_list, docs_list, metas_list, dists_list):
            if chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk_id)

            similarity = round(max(0.0, 1.0 - float(dist)), 4)
            if similarity < min_similarity:
                continue

            hit_idx = len(hits) + 1
            hits.append(
                VectorHit(
                    citation_id=f"V{hit_idx}",
                    chunk_id=chunk_id,
                    article_id=str(meta.get("article_id", "")),
                    title=str(meta.get("title", "")),
                    url=str(meta.get("url", "")),
                    source=str(meta.get("source", "")),
                    published_at=str(meta.get("published_at", "")),
                    overall_sentiment=str(meta.get("overall_sentiment", "neutral")),
                    cosine_similarity=similarity,
                    excerpt=doc,
                )
            )
            if len(hits) <= 3:
                csv_keys = str(meta.get("entity_keys", ""))
                for key in csv_keys.split(","):
                    cleaned = key.strip()
                    if cleaned and cleaned not in expansion_keys:
                        expansion_keys.append(cleaned)

            if len(hits) >= top_k:
                break

        return hits, expansion_keys
