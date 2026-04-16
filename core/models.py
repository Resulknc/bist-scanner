"""
core/models.py — Immutable data models for the BIST Scanner pipeline.

No project imports — only stdlib dataclasses and datetime.
These types flow through every layer: core → services → scanner.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class PatternResult:
    """A single detected chart pattern."""
    pattern: str                 # e.g. "DOUBLE_BOTTOM"
    signal: str                  # "bullish" | "bearish" | "neutral"
    confidence: float            # 0.0 – 1.0
    breakout_level: float | None
    stop_loss: float | None
    metadata: dict = field(default_factory=dict)


@dataclass
class SignalResult:
    """Full analysis result for one ticker scan."""
    ticker: str
    score: float
    signal_type: str             # BREAKOUT | SQUEEZE | TREND_CONTINUATION | WEAK | NONE | BLACKLISTED
    rsi: float
    macd: float
    close: float
    volume_ratio: float
    atr: float
    stop_loss: float
    target_1: float
    target_2: float
    risk_reward: float
    ema20: float
    ema50: float
    patterns: list[PatternResult] = field(default_factory=list)
    golden_cross: bool = False
    death_cross: bool = False
    cross_age: int = 0            # bars since last EMA50/EMA200 cross (-1 = none)
    cross_type: str = "none"      # "fresh" <3, "recent" <20, "old" 20+, "none"
    triggered_conditions: list[str] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.now)
    signal_date: str = ""

    # ── Multi-Timeframe fields (populated by MTFAnalyzer) ─────────────────────
    mtf_confirmation: str   = "SINGLE"   # CONFIRMED | CONFLICT | PARTIAL | SINGLE
    mtf_bonus:        float = 0.0        # score delta from MTF analysis
    h4_score:         float = 0.0        # 4H SignalResult.score (0 = not available)
    h4_signal_type:   str   = ""         # 4H signal type

    # Convenience: best pattern (highest confidence), or None
    @property
    def best_pattern(self) -> PatternResult | None:
        return max(self.patterns, key=lambda p: p.confidence) if self.patterns else None

    @property
    def final_score(self) -> float:
        """Daily score + MTF bonus, capped at 10."""
        return round(min(10.0, self.score + self.mtf_bonus), 2)


@dataclass
class MTFSignalResult:
    """Combined result of 1D + 4H multi-timeframe analysis."""
    ticker:           str
    daily:            SignalResult
    h4:               SignalResult
    mtf_score:        float   # daily.score + h4.score (informational)
    mtf_confirmation: str     # CONFIRMED | CONFLICT | PARTIAL | SINGLE
    mtf_bonus:        float   # bonus/penalty applied to daily.score
    final_score:      float   # daily.score + mtf_bonus, capped at 10
    dominant_signal:  str     # "1D" | "4H" | "1D+4H"


@dataclass
class AIAnalysis:
    """Structured output from the AI analysis service."""
    signal_type: str
    confidence_score: int        # 1 – 10
    entry_zone: str
    stop_loss: str
    target_1: str
    target_2: str
    risk_reward: str
    reasoning: str
    risk_warnings: str
    summary: str
    is_mock: bool = True

    @classmethod
    def fallback(cls, reason: str = "") -> "AIAnalysis":
        """Return a safe fallback when AI call fails."""
        return cls(
            signal_type="N/A", confidence_score=0,
            entry_zone="N/A", stop_loss="N/A",
            target_1="N/A", target_2="N/A",
            risk_reward="N/A", reasoning=reason,
            risk_warnings="N/A", summary="N/A",
            is_mock=True,
        )


@dataclass
class ScanRun:
    """Metadata for a completed scan cycle."""
    run_time: datetime
    stocks_scanned: int
    signals_found: int
    strong_signals: int
    duration_seconds: float
    sent_count: int = 0


@dataclass
class MarketContext:
    """XU100 ve sektör endeksi durumu — skor ayarlaması için."""
    xu100_status: str           # BULLISH / NEUTRAL / BEARISH
    xu100_daily_change: float
    xu100_week_change: float
    xu100_close: float
    sector_status: str          # BULLISH / NEUTRAL / BEARISH / UNKNOWN
    sector_name: str            # "XBANK", "XUSIN" vb.
    sector_daily_change: float
    score_adjustment: float     # toplam ceza/bonus
    warnings: list[str] = field(default_factory=list)


@dataclass
class OHLCVData:
    """Raw market data returned by DataService."""
    ticker: str
    df: object           # pd.DataFrame — typed as object to avoid pandas import
    interval: str
    period: str
    fetched_at: datetime = field(default_factory=datetime.now)

    @property
    def is_empty(self) -> bool:
        return self.df is None or (hasattr(self.df, "empty") and self.df.empty)
