"""
api/schemas.py — Pydantic response models for the BIST Scanner API.
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel


class SignalResponse(BaseModel):
    id: int
    ticker: str
    signal_date: str
    signal_type: str
    score: float
    close_price: float
    stop_loss: float
    target_1: float
    target_2: float
    risk_reward: float
    rsi: float
    volume_ratio: float
    pattern: Optional[str] = None
    pattern_confidence: Optional[float] = None
    mtf_confirmation: Optional[str] = None
    ai_reasoning: Optional[str] = None
    status: str  # OPEN | WIN | LOSS | NEUTRAL

    @classmethod
    def from_db_row(cls, row: dict) -> "SignalResponse":
        outcome = (row.get("outcome") or "open").upper()
        return cls(
            id=int(row["id"]),
            ticker=row["ticker"],
            signal_date=str(row.get("signal_date") or ""),
            signal_type=row.get("signal_type") or "",
            score=float(row.get("score") or 0),
            close_price=float(row.get("close") or 0),
            stop_loss=float(row.get("stop_loss") or 0),
            target_1=float(row.get("hedef_1") or 0),
            target_2=float(row.get("hedef_2") or 0),
            risk_reward=float(row.get("risk_odul") or 0),
            rsi=float(row.get("rsi") or 0),
            volume_ratio=float(row.get("volume_ratio") or 0),
            pattern=row.get("pattern"),
            pattern_confidence=row.get("pattern_confidence"),
            mtf_confirmation=row.get("mtf_confirmation"),
            ai_reasoning=row.get("ai_reasoning"),
            status=outcome,
        )


class ScanStatusResponse(BaseModel):
    last_scan_time: Optional[str] = None
    last_scan_duration: float = 0.0
    stocks_scanned: int = 0
    signals_today: int = 0
    open_positions: int = 0


class PerformanceResponse(BaseModel):
    total_signals: int
    win_rate: float
    avg_return: float
    best_signal: Optional[str] = None
    worst_signal: Optional[str] = None
    monthly_breakdown: list[dict]


class WatchlistItemResponse(BaseModel):
    id: int
    ticker: str
    last_score: float
    last_signal_type: str
    source: str
    last_checked: Optional[str] = None
    status: str
