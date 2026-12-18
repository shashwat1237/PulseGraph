---
title: PulseGraph
emoji: 📰
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# PulseGraph

**PulseGraph** is a Hybrid **GraphRAG + VectorRAG** Business & Market News Intelligence platform combining **Groq**, **Neo4j AuraDB**, **ChromaDB** (cosine space), and **Hugging Face `all-MiniLM-L6-v2`** embeddings.

## Architecture

```mermaid
flowchart LR
    RSS["7 Live RSS Feeds"] --> Ingest["feedparser + httpx + trafilatura"]
    Ingest --> GroqExt["Groq Structured Extraction"]
    GroqExt --> Gate["Verbatim Evidence Gate (>=75% overlap + entity check)"]
    Gate -->|Verified Triples & Sentiment| Neo4j[("Neo4j AuraDB 5.x")]
    Ingest -->|900-char Chunks + 384d Embeddings| Chroma[("ChromaDB (cosine)")]
    Neo4j -.->|Startup Auto-Hydration (0 Groq calls)| Chroma

    User["User Question"] --> Ask["POST /api/ask (5-Stage Hybrid RAG)"]
    Ask --> Neo4j
    Ask --> Chroma
    Ask -->|Grounded Evidence [V#]/[G#]/[S#]| Synth["Groq Grounded Synthesis"]
    Ask -->|Zero Evidence| Abstain["Honest Abstention"]
```

## Non-Negotiable Algorithmic Guarantees

1. **Zero Mock Data**: All articles, entities, relationships, vectors, and sentiment metrics come strictly from live RSS feeds.
2. **Verbatim Evidence Gate**: Every extracted relation triple must carry a verbatim `evidence_quote` verified against the source text (exact substring or >= 75% content-word overlap + entity presence) before entering Neo4j; unverified triples are dropped and counted.
3. **Exact Cosine Similarity**: ChromaDB runs with `hnsw:space: cosine` (`similarity = 1.0 - distance`, filtered at `>= 0.25`).
4. **Honest Abstention**: When neither ChromaDB nor Neo4j returns evidence, `/api/ask` short-circuits deterministically without calling Groq.
5. **Cold-Start Auto-Hydration**: On container restart, ChromaDB automatically re-hydrates missing article chunks directly from Neo4j with zero Groq API calls.

---

## Local Development

### 1. Environment Variables
```bash
cp .env.example .env
# Populate GROQ_API_KEY, NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD, ADMIN_INGEST_KEY
```

### 2. Run Backend (FastAPI)
```bash
cd backend
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 7860 --workers 1 --reload
```

### 3. Run Frontend (Vite Dev Server)
```bash
cd frontend
npm install
npm run dev
```

### 4. Run Tests
```bash
cd backend
pytest -v
```

### 5. Run Full Container Locally
```bash
docker compose up --build
# Open http://localhost:7860
```

---

## Deployment Guides

### Option A: ModelScope Studio (Recommended — $0 Local ONNX)
1. Create a new **Docker SDK** Space in ModelScope Studio.
2. Push this repository (`Dockerfile` exposes port `7860` and defaults `PORT=7860`).
3. Configure Space Secrets / Environment Variables:
   - `GROQ_API_KEY`
   - `GROQ_MODEL=openai/gpt-oss-120b`
   - `GROQ_FALLBACK_MODEL=openai/gpt-oss-20b`
   - `NEO4J_URI`
   - `NEO4J_USERNAME`
   - `NEO4J_PASSWORD`
   - `EMBEDDING_MODE=local_onnx`
   - `ADMIN_INGEST_KEY`
   - `INGEST_DELAY_SECONDS=6.5`
   - `INITIAL_INGEST_LIMIT=15`
   - `AUTO_INGEST_ON_EMPTY=true`

### Option B: Render Free Tier (`cloudflare_ai` 512 MB RAM Mode)
1. Create a new **Web Service** on Render using **Docker**.
2. Set Environment Variables (Render automatically injects `PORT`):
   - `EMBEDDING_MODE=cloudflare_ai`
   - `CF_ACCOUNT_ID=<your_cloudflare_account_id>`
   - `CF_API_TOKEN=<your_cloudflare_workers_ai_token>`
   - `CF_EMBEDDING_MODEL=@cf/baai/bge-small-en-v1.5`
   - Plus `GROQ_API_KEY`, `GROQ_MODEL`, `GROQ_FALLBACK_MODEL`, `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`, `ADMIN_INGEST_KEY`.

---

## GitHub Actions Keep-Alive (Neo4j AuraDB Free)
Neo4j AuraDB Free pauses after 3 days of inactivity. `.github/workflows/keepalive.yml` pings `POST /api/keepalive` daily at `06:00 UTC` (`0 6 * * *`).

Add these two repository secrets in **GitHub Settings → Secrets and variables → Actions**:
- `APP_URL`: Your deployed base URL without trailing slash (e.g., `https://your-space.ms.show`)
- `ADMIN_INGEST_KEY`: Must match your server's `ADMIN_INGEST_KEY`
