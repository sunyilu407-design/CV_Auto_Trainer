# ── Stage 1: 构建前端静态资源 ──────────────────────────────────────────────
FROM node:22-slim AS frontend-builder
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# ── Stage 2: 后端 API + 托管前端 + Worker 共享工具 ─────────────────────────
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONUTF8=1
WORKDIR /app/backend

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ ./
COPY worker/ /app/worker/
COPY --from=frontend-builder /build/frontend/dist /app/frontend/dist

ENV CV_AUTO_TRAINER_FRONTEND_DIST=/app/frontend/dist
EXPOSE 8000

# 启动前自动执行 PostgreSQL/SQLite Alembic 迁移
CMD ["sh", "-c", "alembic upgrade head && uvicorn main:app --host 0.0.0.0 --port 8000"]
