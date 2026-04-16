"""
strategies/swing/strategy.py — Swing trading strategy.

Migrates _scan_ticker logic from scanner/engine.py into a self-contained
TradingStrategy implementation.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from core.indicators import calculate_all
from core.models import OHLCVData, SignalResult
from core.mtf_analyzer import MTFAnalyzer
from core.patterns import PatternDetector
from core.scoring import calculate_score
from strategies.base import TradingStrategy
from strategies.swing.config import SwingConfig

logger = logging.getLogger(__name__)


class SwingStrategy(TradingStrategy):
    """
    Swing trading strategy: daily + 4H timeframes.
    Scans every 3 hours on weekdays.
    """

    name                  = "swing"
    label                 = "📈 [SWING]"
    timeframes            = ["1d", "4h"]
    scan_interval_minutes = 180
    provider_type         = "yfinance"

    def __init__(self, config: SwingConfig | None = None) -> None:
        self._config           = config or SwingConfig()
        self._pattern_detector = PatternDetector(
            disabled_patterns=self._config.disabled_patterns,
            high_confidence_patterns=self._config.high_confidence_patterns,
        )
        self._mtf_analyzer  = MTFAnalyzer()
        self._last_df: Any  = None   # cached after analyze(), used by engine for AI
        self.market_context = None   # injected by ScannerEngine
        self.xu100_20d_return: float | None = None  # set by engine once per scan cycle

    # ── TradingStrategy properties ────────────────────────────────────────

    @property
    def signal_threshold(self) -> float:
        return self._config.signal_threshold

    @property
    def watch_threshold(self) -> float:
        return self._config.watch_threshold

    @property
    def config(self) -> SwingConfig:
        return self._config

    # ── Public API ────────────────────────────────────────────────────────

    def analyze(
        self,
        ticker:   str,
        data:     dict[str, OHLCVData],
        raw_mode: bool = False,
    ) -> Optional[SignalResult]:
        """
        Full swing analysis: indicators → patterns → scoring → MTF.
        Returns SignalResult if score >= watch_threshold, else None.
        Stores the computed 1D DataFrame in self._last_df for AI service.

        raw_mode=True: MTF CONFLICT filtresi bypass edilir — skor düşürülüp
        sinyal döndürülür. /analiz komutu için kullanılır.
        """
        self._last_df = None

        ohlcv_1d = data.get("1d")
        ohlcv_4h = data.get("4h")

        if ohlcv_1d is None or ohlcv_1d.is_empty:
            logger.warning("SwingStrategy: no 1D data for %s", ticker)
            return None

        try:
            df_1d = calculate_all(ohlcv_1d.df)
            self._last_df = df_1d

            # ── Pre-signal (no patterns, fast path) ───────────────────────
            pre_signal = calculate_score(
                df_1d, ticker,
                patterns=[],
                blacklist=self._config.blacklist,
                whitelist=self._config.whitelist,
                disabled_signal_types=self._config.disabled_signal_types,
                high_confidence_patterns=self._config.high_confidence_patterns,
                atr_stop_multiplier=self._config.atr_stop_multiplier,
                atr_target1_multiplier=self._config.atr_target1_multiplier,
                atr_target2_multiplier=self._config.atr_target2_multiplier,
                rsi_overbought_filter=self._config.rsi_overbought_filter,
                small_cap_atr_adjustment=self._config.small_cap_atr_adjustment,
                small_cap_range_threshold=self._config.small_cap_range_threshold,
            )

            if pre_signal.signal_type == "BLACKLISTED":
                return pre_signal   # engine uses this for watchlist management
            if pre_signal.signal_type == "RSI_OVERBOUGHT":
                return None

            # ── Pattern detection (only if pre-score is promising) ────────
            patterns_1d = []
            if pre_signal.score >= self._config.pre_signal_min_score:
                ema20 = float(df_1d["EMA20"].iloc[-1]) if "EMA20" in df_1d.columns else 0.0
                ema50 = float(df_1d["EMA50"].iloc[-1]) if "EMA50" in df_1d.columns else 0.0
                patterns_1d = self._pattern_detector.detect_all(df_1d, ema20, ema50)

            # ── Final 1D signal ───────────────────────────────────────────
            signal_1d = calculate_score(
                df_1d, ticker,
                patterns=patterns_1d,
                blacklist=self._config.blacklist,
                whitelist=self._config.whitelist,
                disabled_signal_types=self._config.disabled_signal_types,
                high_confidence_patterns=self._config.high_confidence_patterns,
                atr_stop_multiplier=self._config.atr_stop_multiplier,
                atr_target1_multiplier=self._config.atr_target1_multiplier,
                atr_target2_multiplier=self._config.atr_target2_multiplier,
                rsi_overbought_filter=self._config.rsi_overbought_filter,
                xu100_20d_return=self.xu100_20d_return,
                small_cap_atr_adjustment=self._config.small_cap_atr_adjustment,
                small_cap_range_threshold=self._config.small_cap_range_threshold,
            )

            # ── 4H analysis (best-effort) ─────────────────────────────────
            signal_4h = self._analyze_4h(ticker, ohlcv_4h)

            # ── MTF combination ───────────────────────────────────────────
            mtf = self._mtf_analyzer.analyze(signal_1d, signal_4h)
            signal_1d.mtf_confirmation = mtf.mtf_confirmation
            signal_1d.mtf_bonus        = mtf.mtf_bonus
            signal_1d.h4_score         = signal_4h.score
            signal_1d.h4_signal_type   = signal_4h.signal_type

            # ── MTF CONFLICT filtresi ──────────────────────────────────────
            if self._config.filter_mtf_conflict and mtf.mtf_confirmation == "CONFLICT":
                if raw_mode:
                    signal_1d.score = round(signal_1d.score - 1.0, 2)
                    signal_1d.triggered_conditions.append(
                        "⚠️ MTF CONFLICT — güvenilmez sinyal"
                    )
                else:
                    logger.info("%s MTF CONFLICT — sinyal reddedildi", ticker)
                    return None

            # ── Market context (XU100 + sektör) ───────────────────────────
            if self.market_context:
                ctx = self.market_context.get_context(ticker)
                signal_1d.score += ctx.score_adjustment
                signal_1d.triggered_conditions.extend(ctx.warnings)
                if (ctx.xu100_status == "BEARISH"
                        and ctx.xu100_daily_change < -2.0
                        and signal_1d.score < 8.0):
                    logger.info("%s XU100 baskısı nedeniyle reddedildi", ticker)
                    return None

            return signal_1d

        except Exception as exc:
            logger.error("SwingStrategy.analyze error for %s: %s", ticker, exc)
            return None

    def get_last_df(self) -> Any:
        """Return the last 1D indicator DataFrame (for AI service)."""
        return self._last_df

    # ── Internal helpers ──────────────────────────────────────────────────

    def _analyze_4h(self, ticker: str, ohlcv_4h: OHLCVData | None) -> SignalResult:
        """Compute 4H SignalResult; return a zero-score placeholder on failure."""
        _empty = SignalResult(
            ticker=ticker, score=0.0, signal_type="NONE",
            rsi=0.0, macd=0.0, close=0.0, volume_ratio=0.0, atr=0.0,
            stop_loss=0.0, target_1=0.0, target_2=0.0, risk_reward=0.0,
            ema20=0.0, ema50=0.0,
        )
        try:
            if ohlcv_4h is None or ohlcv_4h.is_empty or len(ohlcv_4h.df) < 30:
                return _empty
            df_4h    = calculate_all(ohlcv_4h.df)
            ema20    = float(df_4h["EMA20"].iloc[-1]) if "EMA20" in df_4h.columns else 0.0
            ema50    = float(df_4h["EMA50"].iloc[-1]) if "EMA50" in df_4h.columns else 0.0
            pre_4h   = calculate_score(
                df_4h, ticker, patterns=[],
                blacklist=self._config.blacklist,
                whitelist=self._config.whitelist,
                disabled_signal_types=self._config.disabled_signal_types,
                high_confidence_patterns=self._config.high_confidence_patterns,
                atr_stop_multiplier=self._config.atr_stop_multiplier,
                atr_target1_multiplier=self._config.atr_target1_multiplier,
                atr_target2_multiplier=self._config.atr_target2_multiplier,
                rsi_overbought_filter=self._config.rsi_overbought_filter,
                small_cap_atr_adjustment=self._config.small_cap_atr_adjustment,
                small_cap_range_threshold=self._config.small_cap_range_threshold,
            )
            patterns_4h = []
            if pre_4h.score >= self._config.pre_signal_min_score:
                patterns_4h = self._pattern_detector.detect_all(df_4h, ema20, ema50)
            return calculate_score(
                df_4h, ticker,
                patterns=patterns_4h,
                blacklist=self._config.blacklist,
                whitelist=self._config.whitelist,
                disabled_signal_types=self._config.disabled_signal_types,
                high_confidence_patterns=self._config.high_confidence_patterns,
                atr_stop_multiplier=self._config.atr_stop_multiplier,
                atr_target1_multiplier=self._config.atr_target1_multiplier,
                atr_target2_multiplier=self._config.atr_target2_multiplier,
                rsi_overbought_filter=self._config.rsi_overbought_filter,
                small_cap_atr_adjustment=self._config.small_cap_atr_adjustment,
                small_cap_range_threshold=self._config.small_cap_range_threshold,
            )
        except Exception as exc:
            logger.warning("4H analysis failed for %s: %s", ticker, exc)
            return _empty
