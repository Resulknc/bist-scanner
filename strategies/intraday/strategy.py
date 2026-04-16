"""
strategies/intraday/strategy.py — Intraday trading strategy (1H + 15m).

Scans every hour during BIST market hours (10:00–17:30, Mon–Fri).
Uses VWAP, EMA9/21, and Stochastic in addition to the core indicators.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Optional
from zoneinfo import ZoneInfo

from core.models import OHLCVData, SignalResult
from core.patterns import PatternDetector
from strategies.base import TradingStrategy
from strategies.intraday.config import IntradayConfig
from strategies.intraday.indicators import calculate_intraday_all
from strategies.intraday.scoring import calculate_intraday_score, session_quality_multiplier

logger = logging.getLogger(__name__)

_ISTANBUL = ZoneInfo("Europe/Istanbul")


class IntradayStrategy(TradingStrategy):
    """
    Intraday strategy: 1H primary + 15m confirmation.
    Only runs during BIST market hours (Mon–Fri 10:00–17:30 Istanbul).
    """

    name                  = "intraday"
    label                 = "⚡ [GÜN İÇİ]"
    timeframes            = ["1h", "15m"]
    scan_interval_minutes = 60
    provider_type         = "yfinance"

    def __init__(self, config: IntradayConfig | None = None) -> None:
        self._config           = config or IntradayConfig()
        self._pattern_detector = PatternDetector(disabled_patterns=["INSIDE_BAR", "DOJI"])
        self._last_df: Any     = None
        self.market_context    = None   # injected by ScannerEngine

    # ── TradingStrategy properties ────────────────────────────────────────────

    @property
    def signal_threshold(self) -> float:
        return self._config.signal_threshold

    @property
    def watch_threshold(self) -> float:
        return self._config.watch_threshold

    @property
    def config(self) -> IntradayConfig:
        return self._config

    # ── Public API ─────────────────────────────────────────────────────────────

    def analyze(
        self,
        ticker:   str,
        data:     dict[str, OHLCVData],
        raw_mode: bool = False,
    ) -> Optional[SignalResult]:
        """
        Run intraday analysis.

        1. Check market hours — return None outside 10:00–17:30 Mon-Fri.
        2. Compute indicators on 1H data.
        3. Score and detect signals.
        4. Optionally confirm with 15m data (+0.5 bonus).
        5. Return SignalResult if score >= watch_threshold, else None.
        """
        self._last_df = None

        if not self._is_market_hours():
            return None

        # Session quality gate — block opening 15 min; reduce score at lunch/close
        _now        = datetime.now(_ISTANBUL)
        _sq         = session_quality_multiplier(_now.hour, _now.minute)
        _sq_penalty = 0.5 if 0.0 < _sq < 1.0 else 0.0
        if _sq == 0.0:
            logger.info("IntradayStrategy: blocked by session quality gate (%02d:%02d)", _now.hour, _now.minute)
            return None

        ohlcv_1h  = data.get("1h")
        ohlcv_15m = data.get("15m")

        if ohlcv_1h is None or ohlcv_1h.is_empty:
            logger.warning("IntradayStrategy: no 1H data for %s", ticker)
            return None

        try:
            df_1h = calculate_intraday_all(ohlcv_1h.df)
            self._last_df = df_1h

            signal = calculate_intraday_score(df_1h, ticker, self._config)

            if signal.signal_type == "BLACKLISTED":
                return signal
            if signal.signal_type == "RSI_OVERBOUGHT":
                return None

            # ── Session quality penalty ───────────────────────────────────────
            if _sq_penalty > 0:
                signal.score = round(max(0.0, signal.score - _sq_penalty), 2)
                signal.triggered_conditions.append(
                    f"⚠️ Seans kalitesi düşük (skor -{_sq_penalty:.1f}, "
                    f"{_now.hour:02d}:{_now.minute:02d})"
                )

            # ── 15m confirmation ─────────────────────────────────────────────
            if ohlcv_15m and not ohlcv_15m.is_empty and len(ohlcv_15m.df) >= 20:
                try:
                    df_15m    = calculate_intraday_all(ohlcv_15m.df)
                    signal_15m = calculate_intraday_score(df_15m, ticker, self._config)
                    if signal_15m.score >= 5.0:
                        signal.score = round(min(10.0, signal.score + 0.5), 2)
                        signal.triggered_conditions.append("15m confirmed (+0.5)")
                except Exception as exc:
                    logger.warning("15m confirmation failed for %s: %s", ticker, exc)

            # ── Market context (XU100 + sektör) ─────────────────────────
            if self.market_context:
                ctx = self.market_context.get_context(ticker)
                signal.score += ctx.score_adjustment
                signal.triggered_conditions.extend(ctx.warnings)
                if (ctx.xu100_status == "BEARISH"
                        and ctx.xu100_daily_change < -2.0
                        and signal.score < 8.0):
                    logger.info("%s XU100 baskısı nedeniyle reddedildi", ticker)
                    return None

            return signal if signal.score >= self._config.watch_threshold else None

        except Exception as exc:
            logger.error("IntradayStrategy.analyze error for %s: %s", ticker, exc)
            return None

    def get_last_df(self) -> Any:
        """Return the last 1H indicator DataFrame (for AI service)."""
        return self._last_df

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _is_market_hours(self, now: datetime | None = None) -> bool:
        """
        Return True if current Istanbul time is within BIST market hours.
        Mon–Fri, 10:00–17:30.

        Accepts an optional `now` for testing.
        """
        if now is None:
            now = datetime.now(_ISTANBUL)
        elif now.tzinfo is None:
            now = now.replace(tzinfo=_ISTANBUL)

        if now.weekday() >= 5:   # Saturday=5, Sunday=6
            return False

        open_h, open_m   = map(int, self._config.market_open.split(":"))
        close_h, close_m = map(int, self._config.market_close.split(":"))

        open_dt  = now.replace(hour=open_h,  minute=open_m,  second=0, microsecond=0)
        close_dt = now.replace(hour=close_h, minute=close_m, second=0, microsecond=0)

        return open_dt <= now <= close_dt
