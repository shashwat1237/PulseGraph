# Stage 1: Build React + Vite + TypeScript SPA
FROM node:20-alpine AS frontend-builder
WORKDIR /build

COPY frontend/package.json ./
RUN npm install --no-audit --no-fund

COPY frontend/ ./
RUN npm run build

# Stage 2: Python 3.11 FastAPI + ONNX Runtime + Static SPA
FROM python:3.11-slim AS runtime
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libxml2 \
    libxslt1.1 \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/app ./app
COPY --from=frontend-builder /build/dist ./frontend/dist

RUN mkdir -p /tmp/chroma_db /tmp/fastembed_cache && \
    chmod -R 777 /tmp/chroma_db /tmp/fastembed_cache

ENV PYTHONUNBUFFERED=1 \
    CHROMA_PERSIST_DIR=/tmp/chroma_db \
    FASTEMBED_CACHE_PATH=/tmp/fastembed_cache \
    PORT=7860

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1"]
