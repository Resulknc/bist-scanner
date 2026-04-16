"""
api/routes/scanner.py — Scanner control and status endpoints.
"""
from __future__ import annotations

import time

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request

from api.deps import get_db, get_data_svc, get_engine
from api.schemas import ScanStatusResponse, WatchlistItemResponse
from services.data_service import DataService
from services.database import DatabaseService

router = APIRouter(tags=["scanner"])


@router.get("/health")
def get_health(request: Request, db: DatabaseService = Depends(get_db)):
    """System health — bot alive, Redis status, uptime, today's signals."""
    scheduler      = getattr(request.app.state, "scheduler", None)
    cache          = getattr(request.app.state, "cache",     None)

    bot_alive      = scheduler.bot_alive     if scheduler else None
    bot_restarts   = scheduler.bot_restarts  if scheduler else 0
    uptime_seconds = scheduler.uptime_seconds if scheduler else 0.0
    redis_available = bool(cache and getattr(cache, "available", False))

    stats      = db.get_system_stats() or {}
    last_scan  = stats.get("last_scan_time")

    return {
        "status":          "ok",
        "bot_alive":       bot_alive,
        "bot_restarts":    bot_restarts,
        "uptime_seconds":  round(uptime_seconds),
        "redis_available": redis_available,
        "last_scan_time":  str(last_scan) if last_scan else None,
        "signals_today":   int(stats.get("today_signals") or 0),
    }


@router.get("/scanner/status", response_model=ScanStatusResponse)
def get_scanner_status(db: DatabaseService = Depends(get_db)):
    stats = db.get_system_stats() or {}
    last_time = stats.get("last_scan_time")
    return ScanStatusResponse(
        last_scan_time=str(last_time) if last_time else None,
        last_scan_duration=float(stats.get("last_scan_duration") or 0),
        stocks_scanned=0,                           # scan_runs doesn't store this directly
        signals_today=int(stats.get("today_signals") or 0),
        open_positions=int(stats.get("open_positions") or 0),
    )


@router.post("/scanner/run")
def trigger_scan(background_tasks: BackgroundTasks, request: Request):
    """Trigger a manual scan in the background."""
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized.")
    background_tasks.add_task(engine.run_scan)
    return {"status": "scan_started", "message": "Tarama arka planda başlatıldı."}


@router.get("/scanner/watchlist", response_model=list[WatchlistItemResponse])
def get_watchlist(db: DatabaseService = Depends(get_db)):
    rows = db.get_watchlist() or []
    return [
        WatchlistItemResponse(
            id=int(r["id"]),
            ticker=r["ticker"],
            last_score=float(r.get("last_score") or 0),
            last_signal_type=r.get("last_signal_type") or "",
            source=r.get("source") or "AUTO",
            last_checked=str(r["last_checked"]) if r.get("last_checked") else None,
            status=r.get("status") or "ACTIVE",
        )
        for r in rows
    ]


@router.post("/scanner/analyze/{ticker}")
def analyze_ticker(
    ticker: str,
    request: Request,
    db: DatabaseService = Depends(get_db),
    data_svc: DataService = Depends(get_data_svc),
):
    """Run a single-ticker analysis — same logic as /analiz Telegram command."""
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized.")

    signal, _ = engine._scan_ticker(ticker.upper())
    if signal is None:
        raise HTTPException(status_code=404, detail=f"No signal generated for {ticker}.")

    return {
        "ticker":            signal.ticker,
        "score":             signal.score,
        "final_score":       signal.final_score,
        "signal_type":       signal.signal_type,
        "rsi":               signal.rsi,
        "close":             signal.close,
        "stop_loss":         signal.stop_loss,
        "target_1":          signal.target_1,
        "target_2":          signal.target_2,
        "risk_reward":       signal.risk_reward,
        "volume_ratio":      signal.volume_ratio,
        "mtf_confirmation":  signal.mtf_confirmation,
        "mtf_bonus":         signal.mtf_bonus,
        "h4_score":          signal.h4_score,
        "patterns": [
            {"pattern": p.pattern, "signal": p.signal, "confidence": p.confidence}
            for p in signal.patterns
        ],
    }
