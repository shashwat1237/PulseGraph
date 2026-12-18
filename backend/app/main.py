"""FastAPI application entrypoint: lifespan hydration, background RSS ingest, REST API, and SPA mount."""

import asyncio
from contextlib import asynccontextmanager
import logging
from pathlib import Path
import time
from typing import Optional

from fastapi import FastAPI, Header, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.chroma_store import ChromaVectorStore
from app.config import Settings, get_settings
from app.embeddings import get_cached_embeddings
from app.hybrid_rag import run_hybrid_ask
from app.neo4j_store import Neo4jStore
from app.rss_ingestor import run_live_ingestion
from app.schemas import (
    ArticleListItem,
    AskRequest,
    AskResponse,
    EntityDetailResponse,
    EntityListItem,
    GraphResponse,
    HealthResponse,
    IngestAcceptedResponse,
    IngestRequest,
    IngestStatusResponse,
    KeepaliveResponse,
    StatsResponse,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

_COOLDOWN_SECONDS = 300.0


def _resolve_frontend_dist() -> Path:
    docker_dist = Path("/app/frontend/dist")
    if docker_dist.exists():
        return docker_dist
    return Path(__file__).resolve().parents[2] / "frontend" / "dist"


async def _run_guarded_ingestion(app: FastAPI, max_articles: int) -> None:
    async with app.state.ingest_lock:
        try:
            await run_live_ingestion(
                max_articles=max_articles,
                settings=app.state.settings,
                neo4j_store=app.state.neo4j_store,
                chroma_store=app.state.chroma_store,
                status=app.state.ingest_status,
            )
        finally:
            app.state.last_ingest_finished_monotonic = time.monotonic()


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings: Settings = get_settings()
    app.state.settings = settings
    app.state.ingest_lock = asyncio.Lock()
    app.state.ingest_status = IngestStatusResponse(status="idle")
    app.state.last_ingest_finished_monotonic = 0.0
    app.state.hydrated_from_neo4j_count = 0
    app.state.bg_tasks = set()

    neo4j_store = Neo4jStore(
        uri=settings.NEO4J_URI,
        username=settings.NEO4J_USERNAME,
        password=settings.NEO4J_PASSWORD,
    )
    app.state.neo4j_store = neo4j_store

    embeddings = await asyncio.to_thread(
        get_cached_embeddings,
        settings.EMBEDDING_MODE,
        settings.HF_EMBEDDING_MODEL,
        settings.HF_TOKEN,
        settings.CF_ACCOUNT_ID,
        settings.CF_API_TOKEN,
        settings.CF_EMBEDDING_MODEL,
    )
    chroma_store = ChromaVectorStore(
        persist_dir=settings.CHROMA_PERSIST_DIR,
        embeddings=embeddings,
    )
    app.state.chroma_store = chroma_store

    try:
        await neo4j_store.ensure_schema()
        app.state.hydrated_from_neo4j_count = await chroma_store.sync_chroma_from_neo4j(neo4j_store)
        article_count = await neo4j_store.get_article_count()
        if article_count == 0 and settings.AUTO_INGEST_ON_EMPTY:
            logger.info(
                "Neo4j has 0 articles; scheduling background initial ingest (%d articles)",
                settings.INITIAL_INGEST_LIMIT,
            )
            task = asyncio.create_task(_run_guarded_ingestion(app, settings.INITIAL_INGEST_LIMIT))
            app.state.bg_tasks.add(task)
            task.add_done_callback(app.state.bg_tasks.discard)
    except Exception as exc:
        logger.error("Startup Neo4j/hydration check encountered an error: %s", exc)

    yield

    for task in list(app.state.bg_tasks):
        task.cancel()
    await neo4j_store.close()


app = FastAPI(
    title="PulseGraph",
    description="Hybrid GraphRAG + VectorRAG Business & Market News Intelligence Platform",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _authorize_admin_or_cooldown(
    settings: Settings,
    x_admin_key: Optional[str],
    *,
    enforce_cooldown: bool = False,
    last_finished_monotonic: float = 0.0,
) -> None:
    if settings.ADMIN_INGEST_KEY:
        if not x_admin_key or x_admin_key != settings.ADMIN_INGEST_KEY:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing X-Admin-Key header.",
            )
    elif enforce_cooldown and last_finished_monotonic > 0.0:
        elapsed = time.monotonic() - last_finished_monotonic
        if elapsed < _COOLDOWN_SECONDS:
            retry_after = int(_COOLDOWN_SECONDS - elapsed) + 1
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Ingestion cooldown active. Retry in {retry_after} seconds.",
                headers={"Retry-After": str(retry_after)},
            )


@app.get("/api/health", response_model=HealthResponse)
async def get_health() -> HealthResponse:
    settings: Settings = app.state.settings
    neo4j_store: Neo4jStore = app.state.neo4j_store
    chroma_store: ChromaVectorStore = app.state.chroma_store

    errors: list[str] = []
    neo4j_ok = False
    neo4j_articles = 0
    last_heartbeat: Optional[str] = None
    try:
        neo4j_ok = await neo4j_store.check_connectivity()
        neo4j_articles = await neo4j_store.get_article_count()
        last_heartbeat = await neo4j_store.get_last_heartbeat()
    except Exception as exc:
        errors.append(f"Neo4j: {exc}")

    chroma_ok = False
    chroma_chunks = 0
    try:
        chroma_ok = await asyncio.to_thread(chroma_store.check_connectivity)
        chroma_chunks = await asyncio.to_thread(chroma_store.count)
    except Exception as exc:
        errors.append(f"ChromaDB: {exc}")

    groq_ok = bool(settings.GROQ_API_KEY)
    if not groq_ok:
        errors.append("GROQ_API_KEY is missing")

    overall = "ok" if (neo4j_ok and chroma_ok and groq_ok) else "degraded"
    return HealthResponse(
        status=overall,
        neo4j_connected=neo4j_ok,
        chroma_connected=chroma_ok,
        vector_backend=chroma_store.vector_backend,
        groq_configured=groq_ok,
        embedding_mode=settings.EMBEDDING_MODE,
        embedding_model=settings.HF_EMBEDDING_MODEL,
        groq_model=settings.GROQ_MODEL,
        groq_fallback_model=settings.GROQ_FALLBACK_MODEL,
        neo4j_articles=neo4j_articles,
        chroma_chunks=chroma_chunks,
        hydrated_from_neo4j_count=app.state.hydrated_from_neo4j_count,
        last_heartbeat=last_heartbeat,
        errors=errors,
    )


@app.get("/api/stats", response_model=StatsResponse)
async def get_stats() -> StatsResponse:
    neo4j_store: Neo4jStore = app.state.neo4j_store
    chroma_store: ChromaVectorStore = app.state.chroma_store

    counts, chroma_chunks = await asyncio.gather(
        neo4j_store.get_stats_counts(),
        asyncio.to_thread(chroma_store.count),
    )
    ingest_state: IngestStatusResponse = app.state.ingest_status
    return StatsResponse(
        articles_count=counts["articles_count"],
        entities_count=counts["entities_count"],
        relations_count=counts["relations_count"],
        chroma_chunks_count=chroma_chunks,
        top_entities=counts["top_entities"],
        last_ingest_summary=ingest_state if ingest_state.job_id else None,
    )


@app.post(
    "/api/ingest",
    response_model=IngestAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def trigger_ingest(
    payload: IngestRequest,
    x_admin_key: Optional[str] = Header(default=None, alias="X-Admin-Key"),
) -> IngestAcceptedResponse:
    settings: Settings = app.state.settings
    _authorize_admin_or_cooldown(
        settings,
        x_admin_key,
        enforce_cooldown=True,
        last_finished_monotonic=app.state.last_ingest_finished_monotonic,
    )

    if app.state.ingest_lock.locked() or app.state.ingest_status.status == "running":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An ingestion job is already running.",
        )

    capped_limit = min(payload.max_articles, settings.INGEST_MAX_ARTICLES, 50)
    app.state.ingest_status.status = "running"
    task = asyncio.create_task(_run_guarded_ingestion(app, capped_limit))
    app.state.bg_tasks.add(task)
    task.add_done_callback(app.state.bg_tasks.discard)

    # Yield once so job_id is populated if available immediately
    await asyncio.sleep(0)
    job_id = app.state.ingest_status.job_id or "pending"
    return IngestAcceptedResponse(
        status="accepted",
        job_id=job_id,
        max_articles=capped_limit,
        message=f"Live RSS ingestion started in background (up to {capped_limit} articles).",
    )


@app.get("/api/ingest/status", response_model=IngestStatusResponse)
async def get_ingest_status() -> IngestStatusResponse:
    return app.state.ingest_status


@app.post("/api/ask", response_model=AskResponse)
async def ask_hybrid_rag(payload: AskRequest) -> AskResponse:
    return await run_hybrid_ask(
        question=payload.question,
        top_k=payload.top_k,
        settings=app.state.settings,
        neo4j_store=app.state.neo4j_store,
        chroma_store=app.state.chroma_store,
    )


@app.get("/api/graph", response_model=GraphResponse)
async def get_graph(
    entity_key: Optional[str] = Query(default=None),
    limit_edges: int = Query(default=80, ge=1, le=250),
    min_confidence: float = Query(default=0.0, ge=0.0, le=1.0),
) -> GraphResponse:
    return await app.state.neo4j_store.get_graph(
        entity_key=entity_key,
        limit_edges=limit_edges,
        min_confidence=min_confidence,
    )


@app.get("/api/entities", response_model=list[EntityListItem])
async def list_entities(
    entity_type: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
) -> list[EntityListItem]:
    return await app.state.neo4j_store.get_entities(
        entity_type=entity_type,
        search=search,
        limit=limit,
    )


@app.get("/api/entities/{normalized_key}", response_model=EntityDetailResponse)
async def get_entity_detail(normalized_key: str) -> EntityDetailResponse:
    detail = await app.state.neo4j_store.get_entity_detail(normalized_key)
    if not detail:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Entity not found")
    return detail


@app.get("/api/articles", response_model=list[ArticleListItem])
async def list_articles(
    limit: int = Query(default=40, ge=1, le=100),
    sentiment: Optional[str] = Query(default=None),
) -> list[ArticleListItem]:
    return await app.state.neo4j_store.get_articles(limit=limit, sentiment=sentiment)


@app.post("/api/keepalive", response_model=KeepaliveResponse)
async def keepalive(
    x_admin_key: Optional[str] = Header(default=None, alias="X-Admin-Key"),
) -> KeepaliveResponse:
    _authorize_admin_or_cooldown(app.state.settings, x_admin_key)
    res = await app.state.neo4j_store.write_keepalive()
    return KeepaliveResponse(
        status="alive",
        last_ping=str(res["last_ping"]),
        ping_count=int(res["ping_count"]),
    )


# Mount compiled frontend SPA after all /api/* routes
_FRONTEND_DIST = _resolve_frontend_dist()
if _FRONTEND_DIST.exists():
    assets_dir = _FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="spa-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="API route not found")
        candidate = _FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(_FRONTEND_DIST / "index.html"))
