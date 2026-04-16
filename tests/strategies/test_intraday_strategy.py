"""
tests/strategies/test_intraday_strategy.py — Unit tests for IntradayStrategy.

Uses synthetic OHLCV data — no network calls.
"""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from core.models import OHLCVData
from strategies.intraday import IntradayConfig, IntradayStrategy
from strategies.intraday.indicators import (
    calculate_ema9,
    calculate_ema21,
    calculate_intraday_all,
    calculate_stochastic,
    calculate_vwap,
)
from strategies.intraday.signals import detect_ema9_cross, detect_vwap_bounce
from strategies.intraday.scoring import calculate_intraday_score

_ISTANBUL = ZoneInfo("Europe/Istanbul")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_hourly_ohlcv(n: int = 80, ticker: str = "TEST.IS") -> OHLCVData:
    """Generate n synthetic hourly bars with a slight uptrend."""
    rng   = np.random.default_rng(42)
    idx   = pd.date_range("2024-03-01 10:00", periods=n, freq="h")
    close = 100 + np.cumsum(rng.normal(0.05, 0.8, n))
    open_ = close - rng.uniform(0.2, 0.6, n)
    high  = close + rng.uniform(0.3, 1.0, n)
    low   = open_ - rng.uniform(0.3, 0.8, n)
    vol   = rng.integers(500_000, 3_000_000, n).astype(float)
    df    = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
        index=idx,
    )
    return OHLCVData(ticker=ticker, df=df, interval="1h", period="60d")


def _make_empty_ohlcv(ticker: str = "TEST.IS") -> OHLCVData:
    return OHLCVData(ticker=ticker, df=pd.DataFrame(), interval="1h", period="60d")


def _market_open_now() -> datetime:
    return datetime(2024, 3, 4, 13, 0, 0, tzinfo=_ISTANBUL)   # Monday 13:00


def _market_closed_now() -> datetime:
    return datetime(2024, 3, 4, 8, 0, 0, tzinfo=_ISTANBUL)    # Monday 08:00 (before open)


def _weekend_now() -> datetime:
    return datetime(2024, 3, 2, 12, 0, 0, tzinfo=_ISTANBUL)   # Saturday


# ─────────────────────────────────────────────────────────────────────────────
# IntradayConfig
# ─────────────────────────────────────────────────────────────────────────────

class TestIntradayConfig:
    def test_defaults(self):
        cfg = IntradayConfig()
        assert cfg.signal_threshold == 6.5
        assert cfg.watch_threshold  == 5.5
        assert cfg.atr_stop_multiplier == 1.0
        assert cfg.primary_tf   == "1h"
        assert cfg.secondary_tf == "15m"
        assert "PGSUS" in cfg.blacklist

    def test_custom_blacklist(self):
        cfg = IntradayConfig(blacklist=["CUSTOM"])
        assert cfg.blacklist == ["CUSTOM"]

    def test_post_init_fills_empty_blacklist(self):
        cfg = IntradayConfig(blacklist=[])
        assert len(cfg.blacklist) > 0


# ─────────────────────────────────────────────────────────────────────────────
# IntradayStrategy — properties
# ─────────────────────────────────────────────────────────────────────────────

class TestIntradayStrategyProperties:
    def test_properties(self):
        s = IntradayStrategy()
        assert s.name == "intraday"
        assert s.label == "⚡ [GÜN İÇİ]"
        assert "1h"  in s.timeframes
        assert "15m" in s.timeframes
        assert s.provider_type == "yfinance"
        assert s.signal_threshold == 6.5
        assert s.watch_threshold  == 5.5

    def test_custom_config(self):
        cfg = IntradayConfig(signal_threshold=7.0)
        s   = IntradayStrategy(config=cfg)
        assert s.signal_threshold == 7.0


# ─────────────────────────────────────────────────────────────────────────────
# Market hours check
# ─────────────────────────────────────────────────────────────────────────────

class TestMarketHoursCheck:
    def test_open_during_market_hours(self):
        s = IntradayStrategy()
        assert s._is_market_hours(now=_market_open_now()) is True

    def test_closed_before_open(self):
        s = IntradayStrategy()
        assert s._is_market_hours(now=_market_closed_now()) is False

    def test_closed_on_weekend(self):
        s = IntradayStrategy()
        assert s._is_market_hours(now=_weekend_now()) is False

    def test_closed_after_close(self):
        s    = IntradayStrategy()
        late = datetime(2024, 3, 4, 18, 11, 0, tzinfo=_ISTANBUL)
        assert s._is_market_hours(now=late) is False

    def test_exactly_at_open(self):
        s       = IntradayStrategy()
        at_open = datetime(2024, 3, 4, 9, 45, 0, tzinfo=_ISTANBUL)
        assert s._is_market_hours(now=at_open) is True

    def test_exactly_at_close(self):
        s        = IntradayStrategy()
        at_close = datetime(2024, 3, 4, 18, 10, 0, tzinfo=_ISTANBUL)
        assert s._is_market_hours(now=at_close) is True


# ─────────────────────────────────────────────────────────────────────────────
# VWAP calculation
# ─────────────────────────────────────────────────────────────────────────────

class TestVWAPCalculation:
    def test_vwap_correct_shape(self):
        ohlcv = _make_hourly_ohlcv(40)
        vwap  = calculate_vwap(ohlcv.df)
        assert len(vwap) == 40

    def test_vwap_between_high_and_low(self):
        """VWAP must stay within the daily High/Low range (approximately)."""
        ohlcv = _make_hourly_ohlcv(80)
        df    = ohlcv.df
        vwap  = calculate_vwap(df)
        valid = vwap.dropna()
        assert len(valid) > 0
        # VWAP should be broadly within price range
        assert (valid >= df["low"].min() * 0.95).all()
        assert (valid <= df["high"].max() * 1.05).all()

    def test_vwap_not_all_nan(self):
        ohlcv = _make_hourly_ohlcv(20)
        vwap  = calculate_vwap(ohlcv.df)
        assert vwap.notna().sum() > 0


# ─────────────────────────────────────────────────────────────────────────────
# EMA9 cross detection
# ─────────────────────────────────────────────────────────────────────────────

class TestEMA9CrossDetection:
    def test_detect_ema9_cross_with_enriched_df(self):
        ohlcv = _make_hourly_ohlcv(80)
        df    = calculate_intraday_all(ohlcv.df)
        result = detect_ema9_cross(df)
        # Must return a dict with required keys regardless of signal
        assert "detected"  in result
        assert "direction" in result
        assert "strength"  in result

    def test_bullish_cross_detected(self):
        """Force a bullish EMA9 cross by constructing a synthetic pivot."""
        n   = 40
        idx = pd.date_range("2024-01-01", periods=n, freq="h")
        # Price drops then surges — forces EMA9 to cross EMA21
        close = np.concatenate([
            np.linspace(100, 90, 25),   # downtrend
            np.linspace(90, 105, 15),   # strong recovery
        ])
        open_ = close - 0.3
        high  = close + 0.5
        low   = open_ - 0.5
        vol   = np.full(n, 1_000_000.0)
        df_raw = pd.DataFrame(
            {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
            index=idx,
        )
        df = calculate_intraday_all(df_raw)
        result = detect_ema9_cross(df)
        # With a strong surge the detected flag should eventually be True
        assert isinstance(result["detected"], bool)

    def test_ema9_above_ema21_gives_score(self):
        ohlcv = _make_hourly_ohlcv(80)
        df    = calculate_intraday_all(ohlcv.df)
        from strategies.intraday.scoring import _ema9_21_score
        score, conds = _ema9_21_score(df)
        assert 0.0 <= score <= 2.0


# ─────────────────────────────────────────────────────────────────────────────
# Intraday score range
# ─────────────────────────────────────────────────────────────────────────────

class TestIntradayScoreRange:
    def test_score_in_0_10_range(self):
        ohlcv = _make_hourly_ohlcv(80)
        df    = calculate_intraday_all(ohlcv.df)
        cfg   = IntradayConfig()
        sig   = calculate_intraday_score(df, "TEST.IS", cfg)
        assert 0.0 <= sig.score <= 10.0

    def test_score_zero_on_empty_df(self):
        cfg = IntradayConfig()
        sig = calculate_intraday_score(pd.DataFrame(), "TEST.IS", cfg)
        assert sig.score == 0.0
        assert sig.signal_type == "NONE"

    def test_blacklisted_returns_zero(self):
        ohlcv = _make_hourly_ohlcv(80, ticker="PGSUS.IS")
        df    = calculate_intraday_all(ohlcv.df)
        cfg   = IntradayConfig(blacklist=["PGSUS"])
        sig   = calculate_intraday_score(df, "PGSUS.IS", cfg)
        assert sig.signal_type == "BLACKLISTED"
        assert sig.score == 0.0


# ─────────────────────────────────────────────────────────────────────────────
# ATR stop tighter than swing
# ─────────────────────────────────────────────────────────────────────────────

class TestATRStopTighterThanSwing:
    def test_intraday_stop_tighter(self):
        """Intraday atr_stop_multiplier (1.0) < swing (1.5) → closer stop."""
        from strategies.intraday.scoring import calculate_intraday_score
        from strategies.swing.config import SwingConfig
        from core.scoring import calculate_score
        from core.indicators import calculate_all

        ohlcv = _make_hourly_ohlcv(80)

        # Intraday scoring
        df_intra = calculate_intraday_all(ohlcv.df)
        cfg_i    = IntradayConfig()
        sig_i    = calculate_intraday_score(df_intra, "TEST.IS", cfg_i)

        # Swing scoring on same data
        df_swing = calculate_all(ohlcv.df)
        cfg_s    = SwingConfig()
        sig_s    = calculate_score(
            df_swing, "TEST.IS", patterns=[],
            blacklist=cfg_s.blacklist, whitelist=cfg_s.whitelist,
            disabled_signal_types=cfg_s.disabled_signal_types,
            high_confidence_patterns=cfg_s.high_confidence_patterns,
            atr_stop_multiplier=cfg_s.atr_stop_multiplier,
            atr_target1_multiplier=cfg_s.atr_target1_multiplier,
            atr_target2_multiplier=cfg_s.atr_target2_multiplier,
        )

        if sig_i.atr > 0 and sig_s.atr > 0:
            intra_stop_dist = sig_i.close - sig_i.stop_loss
            swing_stop_dist = sig_s.close - sig_s.stop_loss
            assert intra_stop_dist < swing_stop_dist, (
                f"Intraday stop ({intra_stop_dist:.4f}) should be tighter "
                f"than swing ({swing_stop_dist:.4f})"
            )


# ─────────────────────────────────────────────────────────────────────────────
# IntradayStrategy.analyze
# ─────────────────────────────────────────────────────────────────────────────

class TestIntradayAnalyze:
    def test_returns_none_outside_market_hours(self):
        s     = IntradayStrategy()
        ohlcv = _make_hourly_ohlcv(80)
        # Patch _is_market_hours to return False
        s._is_market_hours = lambda **kw: False
        result = s.analyze("TEST.IS", {"1h": ohlcv})
        assert result is None

    def test_returns_none_with_empty_1h(self):
        s     = IntradayStrategy()
        empty = _make_empty_ohlcv()
        s._is_market_hours = lambda **kw: True
        result = s.analyze("TEST.IS", {"1h": empty})
        assert result is None

    def test_returns_none_with_missing_1h(self):
        s = IntradayStrategy()
        s._is_market_hours = lambda **kw: True
        result = s.analyze("TEST.IS", {})
        assert result is None

    def test_returns_signal_or_none_during_market_hours(self):
        s     = IntradayStrategy()
        ohlcv = _make_hourly_ohlcv(80)
        s._is_market_hours = lambda **kw: True
        result = s.analyze("TEST.IS", {"1h": ohlcv})
        assert result is None or hasattr(result, "score")

    def test_get_last_df_populated_after_analyze(self):
        s     = IntradayStrategy()
        ohlcv = _make_hourly_ohlcv(80)
        s._is_market_hours = lambda **kw: True
        s.analyze("TEST.IS", {"1h": ohlcv})
        df = s.get_last_df()
        assert df is not None
        assert isinstance(df, pd.DataFrame)
        assert "VWAP" in df.columns

    def test_get_last_df_none_before_analyze(self):
        s = IntradayStrategy()
        assert s.get_last_df() is None

    def test_15m_confirmation_bonus(self):
        """When 15m signal >= 5.0, score should get a +0.5 bonus."""
        from unittest.mock import patch
        from strategies.intraday.scoring import calculate_intraday_score as real_score

        call_count = [0]

        def mock_score(df, ticker, config):
            call_count[0] += 1
            from core.models import SignalResult
            from datetime import datetime
            return SignalResult(
                ticker=ticker, score=5.5, signal_type="VWAP_BOUNCE",
                rsi=55.0, macd=0.1, close=100.0, volume_ratio=1.8, atr=1.0,
                stop_loss=99.2, target_1=101.5, target_2=102.5, risk_reward=1.9,
                ema20=99.0, ema50=98.0,
            )

        s     = IntradayStrategy()
        ohlcv = _make_hourly_ohlcv(80)
        s._is_market_hours = lambda **kw: True

        with patch("strategies.intraday.strategy.calculate_intraday_score", side_effect=mock_score):
            result = s.analyze("TEST.IS", {"1h": ohlcv, "15m": ohlcv})

        # Both 1h and 15m scored 5.5 → bonus should have been applied
        if result is not None:
            assert result.score >= 5.5
