"""
api/routes/signals.py — Signal-related API endpoints.
"""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException

from api.deps import get_db
from api.schemas import SignalResponse
from services.database import DatabaseService

router = APIRouter(tags=["signals"])


@router.get("/signals", response_model=list[SignalResponse])
def get_signals(
    limit: int = 50,
    status: Optional[str] = None,
    ticker: Optional[str] = None,
    days: int = 30,
    db: DatabaseService = Depends(get_db),
):
    rows = db.get_signals(limit=limit, status=status, ticker=ticker, days=days) or []
    return [SignalResponse.from_db_row(r) for r in rows]


@router.get("/signals/{signal_id}", response_model=SignalResponse)
def get_signal(signal_id: int, db: DatabaseService = Depends(get_db)):
    row = db.get_signal_by_id(signal_id)
    if not row:
        raise HTTPException(status_code=404, detail=f"Signal {signal_id} not found.")
    return SignalResponse.from_db_row(row)


@router.get("/signals/{ticker}/history", response_model=list[SignalResponse])
def get_ticker_history(ticker: str, db: DatabaseService = Depends(get_db)):
    rows = db.get_ticker_history(ticker) or []
    return [SignalResponse.from_db_row(r) for r in rows]
