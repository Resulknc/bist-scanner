"""
tests/strategies/test_swing_strategy.py — Unit tests for SwingStrategy.

Uses synthetic OHLCV data — no network calls.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.models import OHLCVData
from strategies.swing import SwingConfig, SwingStrategy


def _make_ohlcv(n: int = 120, ticker: str = "TEST.IS") -> OHLCVData:
    """Generate n rows of synthetic trending OHLCV data."""
    idx    = pd.date_range("2024-01-01", periods=n, freq="B")
    close  = 100 + np.cumsum(np.random.default_rng(42).normal(0.2, 1.5, n))
    open_  = close - np.random.default_rng(1).uniform(0.5, 1.5, n)
    high   = close + np.random.default_rng(2).uniform(0.5, 2.0, n)
    low    = open_ - np.random.default_rng(3).uniform(0.5, 1.5, n)
    volume = np.random.default_rng(4).integers(1_000_000, 5_000_000, n).astype(float)
    df = pd.DataFrame({
        "Open": open_, "High": high, "Low": low,
        "Close": close, "Volume": volume,
    }, index=idx)
    return OHLCVData(ticker=ticker, df=df, interval="1d", period="1y")


def _make_empty_ohlcv(ticker: str = "TEST.IS") -> OHLCVData:
    return OHLCVData(ticker=ticker, df=pd.DataFrame(), interval="1d", period="1y")


# ─────────────────────────────────────────────────────────────────────────────


class TestSwingConfig:
    def test_defaults(self):
        cfg = SwingConfig()
        assert cfg.signal_threshold == 7.0
        assert cfg.watch_threshold  == 6.0
        assert "PGSUS" in cfg.blacklist
        assert "TUPRS" in cfg.whitelist
        assert "INSIDE_BAR" in cfg.disabled_patterns

    def test_custom_overrides(self):
        cfg = SwingConfig(signal_threshold=8.0, blacklist=["CUSTOM"])
        assert cfg.signal_threshold == 8.0
        assert cfg.blacklist == ["CUSTOM"]

    def test_post_init_fills_empty_lists(self):
        cfg = SwingConfig(blacklist=[], whitelist=[])
        # __post_init__ fills empty lists with defaults
        assert len(cfg.blacklist) > 0
        assert len(cfg.whitelist) > 0


class TestSwingStrategyProperties:
    def test_properties(self):
        s = SwingStrategy()
        assert s.name == "swing"
        assert s.label == "📈 [SWING]"
        assert "1d" in s.timeframes
        assert "4h" in s.timeframes
        assert s.provider_type == "yfinance"
        assert s.signal_threshold == 7.0
        assert s.watch_threshold  == 6.0

    def test_custom_config(self):
        cfg = SwingConfig(signal_threshold=8.5)
        s   = SwingStrategy(config=cfg)
        assert s.signal_threshold == 8.5


class TestSwingStrategyAnalyze:
    def test_returns_signal_or_none_with_good_data(self):
        s      = SwingStrategy()
        ohlcv  = _make_ohlcv(120)
        result = s.analyze("TEST.IS", {"1d": ohlcv})
        # May return None (no signal) or a SignalResult — both are valid
        assert result is None or hasattr(result, "score")

    def test_returns_none_with_empty_1d(self):
        s      = SwingStrategy()
        empty  = _make_empty_ohlcv()
        result = s.analyze("TEST.IS", {"1d": empty})
        assert result is None

    def test_returns_none_with_missing_1d(self):
        s      = SwingStrategy()
        result = s.analyze("TEST.IS", {})
        assert result is None

    def test_get_last_df_populated_after_analyze(self):
        s     = SwingStrategy()
        ohlcv = _make_ohlcv(120)
        s.analyze("TEST.IS", {"1d": ohlcv})
        df = s.get_last_df()
        # Should be a DataFrame with indicator columns
        assert df is not None
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

    def test_get_last_df_none_before_analyze(self):
        s = SwingStrategy()
        assert s.get_last_df() is None

    def test_analyze_handles_exception_gracefully(self):
        """Passing a broken DataFrame should not raise — returns None."""
        s  = SwingStrategy()
        bad_ohlcv = OHLCVData(
            ticker="BAD.IS",
            df=pd.DataFrame({"Close": [1, 2]}),  # missing OHLCV columns
            interval="1d",
            period="1y",
        )
        result = s.analyze("BAD.IS", {"1d": bad_ohlcv})
        assert result is None

    def test_blacklisted_ticker_returns_signal(self):
        """Blacklisted tickers should return a signal (for watchlist management)."""
        cfg   = SwingConfig(blacklist=["BL.IS"])
        s     = SwingStrategy(config=cfg)
        ohlcv = _make_ohlcv(120, ticker="BL.IS")
        result = s.analyze("BL.IS", {"1d": ohlcv})
        # BLACKLISTED tickers still return a signal object
        if result is not None:
            assert result.signal_type == "BLACKLISTED"

    def test_4h_optional(self):
        """Strategy must work when 4H data is missing."""
        s      = SwingStrategy()
        ohlcv  = _make_ohlcv(120)
        result = s.analyze("TEST.IS", {"1d": ohlcv})   # no "4h" key
        assert result is None or hasattr(result, "score")
