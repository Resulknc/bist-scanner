"""
api/main.py — FastAPI application for the BIST Scanner dashboard.

Mount order matters:
  1. API routers   (prefix /api)
  2. WebSocket     (/ws/signals)
  3. StaticFiles   (/) — must be last
"""
from __future__ import annotations

import asyncio
import logging
import os

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from api.routes import signals, scanner, stats
from config.settings import settings

logger = logging.getLogger(__name__)

app = FastAPI(
    title="BIST Scanner API",
    version="1.0.0",
    docs_url=None,
    redoc_url=None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def api_key_middleware(request: Request, call_next):
    # Dashboard sayfası ve statik dosyalar için bypass
    if request.url.path == "/" or request.url.path.startswith("/static"):
        return await call_next(request)

    # API ve WebSocket endpoint'leri için key kontrolü
    if request.url.path.startswith("/api") or request.url.path.startswith("/ws"):
        api_key = (
            request.headers.get("X-API-Key")
            or request.query_params.get("api_key")
            or request.cookies.get("api_key")
        )
        if api_key != settings.dashboard_api_key:
            return JSONResponse(
                status_code=401,
                content={"detail": "Geçersiz API key"},
            )

    return await call_next(request)

app.include_router(signals.router, prefix="/api")
app.include_router(scanner.router, prefix="/api")
app.include_router(stats.router,   prefix="/api")


# ---------------------------------------------------------------------------
# WebSocket — live signal push (polls DB every 5 s for new rows)
# ---------------------------------------------------------------------------

@app.websocket("/ws/signals")
async def websocket_signals(websocket: WebSocket) -> None:
    await websocket.accept()
    db = getattr(websocket.app.state, "db_svc", None)

    # Baseline: don't replay old signals on connect
    last_id: int = 0
    if db:
        try:
            recent = db.get_signals(limit=1) or []
            if recent:
                last_id = recent[0].get("id", 0) or 0
        except Exception:
            pass

    try:
        while True:
            await asyncio.sleep(5)
            if db is None:
                continue
            try:
                new_rows = db.get_signals_after(last_id) or []
                for row in new_rows:
                    from api.schemas import SignalResponse
                    sig = SignalResponse.from_db_row(row)
                    await websocket.send_json(sig.model_dump())
                    last_id = max(last_id, row.get("id", 0))
            except WebSocketDisconnect:
                raise
            except Exception as exc:
                logger.debug("WS push error: %s", exc)
    except WebSocketDisconnect:
        pass


# ---------------------------------------------------------------------------
# Static files — serve dashboard/index.html at /
# ---------------------------------------------------------------------------

_DASHBOARD_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "dashboard",
)

if os.path.isdir(_DASHBOARD_DIR):
    app.mount("/", StaticFiles(directory=_DASHBOARD_DIR, html=True), name="dashboard")
else:
    logger.warning("dashboard/ dizini bulunamadı — statik dosyalar devre dışı.")
