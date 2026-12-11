import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn, asyncio, httpx

from routers import tasks, vlm, settings, training, files, auth, algorithm, models as models_router, reasoning, negotiate, chunked_upload
from models.database import SessionLocal
from routers.auth import seed_admin_user


@asynccontextmanager
async def lifespan(app: FastAPI):
    db = SessionLocal()
    try:
        seed_admin_user(db)
    finally:
        db.close()
    yield


app = FastAPI(title="CV Auto Trainer Backend", version="1.0.0", lifespan=lifespan)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORS_ORIGINS = [
    item.strip()
    for item in os.getenv(
        "CV_AUTO_TRAINER_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if item.strip()
]


def resolve_frontend_dist(
    frontend_dist_env: str | None = None,
    project_root: Path | None = None,
    cwd: Path | None = None,
) -> Path:
    env_value = (frontend_dist_env if frontend_dist_env is not None else os.getenv("CV_AUTO_TRAINER_FRONTEND_DIST", "")).strip()
    root = project_root or PROJECT_ROOT
    current_dir = cwd or Path.cwd()
    candidates: list[Path] = []

    if env_value:
        env_path = Path(env_value).expanduser()
        if env_path.is_absolute():
            candidates.append(env_path)
            if env_path.name != "dist":
                candidates.append(env_path / "dist")
        else:
            cwd_candidate = current_dir / env_path
            root_candidate = root / env_path
            candidates.extend([cwd_candidate, root_candidate])
            if env_path.name != "dist":
                candidates.extend([cwd_candidate / "dist", root_candidate / "dist"])

    candidates.append(root / "frontend" / "dist")

    seen: set[Path] = set()
    normalized_candidates: list[Path] = []
    for candidate in candidates:
        normalized = candidate.resolve(strict=False)
        if normalized in seen:
            continue
        seen.add(normalized)
        normalized_candidates.append(normalized)

    for candidate in normalized_candidates:
        if (candidate / "index.html").exists():
            return candidate

    return normalized_candidates[0]


FRONTEND_DIST = resolve_frontend_dist()

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(tasks.router)
app.include_router(vlm.router)
app.include_router(algorithm.router)
app.include_router(settings.router)
app.include_router(training.router)
app.include_router(files.router)
app.include_router(chunked_upload.router)
app.include_router(auth.router)
app.include_router(models_router.router)
app.include_router(reasoning.router)
app.include_router(negotiate.router)

# ── Worker HTTP & WebSocket 单端口反代 ─────────────────────────────────────────
# 魔搭 PORTS / Docker / frpc 场景只暴露 8000 端口时，前端所有请求全部走同源 8000：
#   - /worker-api/<path> → http://127.0.0.1:7860/<path>
#   - /ws                → ws://127.0.0.1:7860/ws
WORKER_HTTP_URL = os.getenv("CV_AUTO_TRAINER_WORKER_URL", "http://127.0.0.1:7860").rstrip("/")
WORKER_WS_URL = os.getenv(
    "CV_AUTO_TRAINER_WORKER_WS_URL",
    WORKER_HTTP_URL.replace("https://", "wss://", 1).replace("http://", "ws://", 1) + "/ws",
)


@app.api_route("/worker-api/{subpath:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
async def proxy_http_to_worker(subpath: str, request: Request):
    """将前端对 /worker-api/* 的 HTTP 请求转发到本机/容器 Worker（避免跨端口与混合内容问题）。"""
    target_url = f"{WORKER_HTTP_URL}/{subpath}"
    if request.url.query:
        target_url = f"{target_url}?{request.url.query}"
    body = await request.body()
    forward_headers = {
        k: v for k, v in request.headers.items()
        if k.lower() not in ("host", "content-length", "connection")
    }
    try:
        async with httpx.AsyncClient(timeout=300.0, trust_env=False) as client:
            resp = await client.request(
                method=request.method,
                url=target_url,
                content=body,
                headers=forward_headers,
            )
        resp_headers = {
            k: v for k, v in resp.headers.items()
            if k.lower() not in ("content-encoding", "transfer-encoding", "content-length", "connection")
        }
        return Response(content=resp.content, status_code=resp.status_code, headers=resp_headers)
    except httpx.HTTPError as exc:
        return Response(
            content=f'{{"detail":"Worker unavailable ({WORKER_HTTP_URL}): {exc}"}}',
            status_code=502,
            media_type="application/json",
        )


@app.websocket("/ws")
async def proxy_websocket_to_worker(ws: WebSocket):
    """全双工透明代理：前端 ←→ 后端(:8000/ws) ←→ Worker(:7860/ws)。"""
    import websockets

    await ws.accept()
    try:
        async with websockets.connect(WORKER_WS_URL, max_size=None, ping_interval=None) as upstream:
            async def frontend_to_worker():
                while True:
                    msg = await ws.receive_text()
                    await upstream.send(msg)

            async def worker_to_frontend():
                async for msg in upstream:
                    if isinstance(msg, bytes):
                        await ws.send_bytes(msg)
                    else:
                        await ws.send_text(msg)

            t1 = asyncio.create_task(frontend_to_worker())
            t2 = asyncio.create_task(worker_to_frontend())
            done, pending = await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
            for p in pending:
                p.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
    except WebSocketDisconnect:
        pass
    except Exception:
        try:
            await ws.close(code=1011, reason="Worker unavailable")
        except Exception:
            pass


@app.get("/api/health")
def health():
    return {"status": "ok"}


dist_path = FRONTEND_DIST
assets_path = dist_path / "assets"
if assets_path.exists():
    app.mount("/assets", StaticFiles(directory=str(assets_path)), name="frontend-assets")


@app.get("/", include_in_schema=False)
@app.get("/{full_path:path}", include_in_schema=False)
def serve_frontend(full_path: str = ""):
    if full_path.startswith(("api/", "worker-api/", "docs", "openapi.json", "redoc", "assets/")):
        return {"detail": "Not Found"}

    index_path = dist_path / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {"detail": "Frontend dist not found"}


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
