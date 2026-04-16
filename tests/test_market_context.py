"""Unit tests for core/market_context.py"""
from __future__ import annotations

from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from core.market_context import SECTOR_MAP, MarketContextAnalyzer


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_ohlcv(n: int = 60, trend: str = "up") -> MagicMock:
    """Return a mock OHLCVData with a trending close series."""
    rng = pd.date_range("2024-01-01", periods=n, freq="B")
    if trend == "up":
        close = np.linspace(90, 110, n)   # clear uptrend
    elif trend == "down":
        close = np.linspace(110, 88, n)   # clear downtrend
    else:
        close = np.full(n, 100.0)

    df = pd.DataFrame({
        "open":   close * 0.99,
        "high":   close * 1.01,
        "low":    close * 0.98,
        "close":  close,
        "volume": np.full(n, 1_000_000.0),
    }, index=rng)

    mock = MagicMock()
    mock.is_empty = False
    mock.df = df
    return mock


def _make_provider(trend_map: dict[str, str] | None = None) -> MagicMock:
    """
    Return a mock DataProvider.
    trend_map: {"XU100.IS": "up", "XBANK.IS": "down", ...}
    """
    trend_map = trend_map or {}

    def get_ohlcv(ticker, interval, period):
        trend = trend_map.get(ticker, "flat")
        return _make_ohlcv(trend=trend)

    provider = MagicMock()
    provider.get_ohlcv.side_effect = get_ohlcv
    return provider


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_bullish_xu100_gives_bonus():
    provider = _make_provider({"XU100.IS": "up"})
    analyzer = MarketContextAnalyzer(provider)

    ctx = analyzer.get_context("GARAN.IS")

    assert ctx.xu100_status == "BULLISH"
    assert ctx.score_adjustment > 0
    assert any("yükselişte" in w for w in ctx.warnings)


def test_bearish_xu100_gives_penalty():
    provider = _make_provider({"XU100.IS": "down"})
    analyzer = MarketContextAnalyzer(provider)

    ctx = analyzer.get_context("THYAO.IS")

    assert ctx.xu100_status == "BEARISH"
    assert ctx.score_adjustment < 0
    assert any("düşüşte" in w for w in ctx.warnings)


def test_sector_map_covers_major_stocks():
    major = [
        "AKBNK", "GARAN", "YKBNK",         # Bankacılık
        "EREGL", "TUPRS", "FROTO",          # Sanayi
        "KCHOL", "SAHOL",                   # Holding
        "BIMAS", "MGROS",                   # Gıda
        "THYAO", "PGSUS",                   # Ulaşım
        "TCELL", "TTKOM",                   # Telekom
        "EKGYO",                            # GYO
        "AKSEN",                            # Enerji
    ]
    missing = [t for t in major if t not in SECTOR_MAP]
    assert not missing, f"SECTOR_MAP'te eksik hisseler: {missing}"


def test_unknown_sector_no_adjustment():
    """SECTOR_MAP'te olmayan hisse için sektör etkisi sıfır olmalı."""
    provider = _make_provider({"XU100.IS": "flat"})
    analyzer = MarketContextAnalyzer(provider)

    ctx = analyzer.get_context("UNKNWN.IS")

    assert ctx.sector_name == "UNKNOWN"
    # XU100 NEUTRAL → sadece XU100 etkisi var, sektör etkisi yok
    assert ctx.score_adjustment == 0.0


def test_cache_refreshes_after_30_minutes():
    provider = _make_provider({"XU100.IS": "up"})
    analyzer = MarketContextAnalyzer(provider)

    # İlk çağrı — cache dolu
    analyzer.get_context("GARAN.IS")
    call_count_after_first = provider.get_ohlcv.call_count

    # Cache hâlâ taze — ikinci çağrı veri çekmemeli
    analyzer.get_context("AKBNK.IS")
    assert provider.get_ohlcv.call_count == call_count_after_first

    # Cache'i bayat hale getir
    analyzer._cache_time = datetime.now() - timedelta(minutes=31)

    analyzer.get_context("YKBNK.IS")
    assert provider.get_ohlcv.call_count > call_count_after_first


def test_extreme_bearish_rejects_signal():
    """
    XU100 BEARISH + günlük < -2% + sinyal skoru < 8 → None döner.
    """
    from strategies.swing.strategy import SwingStrategy

    strategy = SwingStrategy()

    mock_ctx = MagicMock()
    mock_ctx.get_context.return_value = MagicMock(
        xu100_status="BEARISH",
        xu100_daily_change=-2.5,
        score_adjustment=-1.5,
        warnings=["⚠️ XU100 düşüşte (-2.5%)"],
        sector_status="NEUTRAL",
    )
    strategy.market_context = mock_ctx

    # Strateji analyze() için gerçek veri gerekmez — sadece market context
    # filtresini test ediyoruz; analyze()'nin içinden çağırdığımız helper'ı mock'layalım
    with patch.object(strategy, "_mtf_analyzer") as mtf_mock, \
         patch("strategies.swing.strategy.calculate_all") as calc_mock, \
         patch("strategies.swing.strategy.calculate_score") as score_mock:

        from core.models import SignalResult
        fake_signal = SignalResult(
            ticker="GARAN.IS", score=5.0, signal_type="BREAKOUT",
            rsi=45.0, macd=0.1, close=100.0, volume_ratio=1.2, atr=2.0,
            stop_loss=97.0, target_1=104.0, target_2=108.0, risk_reward=2.0,
            ema20=99.0, ema50=97.0,
        )
        score_mock.return_value = fake_signal
        calc_mock.return_value = MagicMock(
            empty=False,
            columns=["close", "EMA20", "EMA50"],
            __getitem__=lambda s, k: MagicMock(iloc=MagicMock(__getitem__=lambda s2, i: 0.0)),
        )
        mtf_mock.analyze.return_value = MagicMock(
            mtf_confirmation="SINGLE", mtf_bonus=0.0
        )

        from core.models import OHLCVData
        import pandas as pd, numpy as np
        n = 60
        rng = pd.date_range("2024-01-01", periods=n, freq="B")
        close = 100 + np.cumsum(np.random.randn(n))
        raw_df = pd.DataFrame({
            "open": close * 0.99, "high": close * 1.01,
            "low":  close * 0.98, "close": close,
            "volume": np.full(n, 1e6),
        }, index=rng)
        ohlcv_1d = OHLCVData(ticker="GARAN.IS", df=raw_df, interval="1d", period="1y")

        result = strategy.analyze("GARAN.IS", {"1d": ohlcv_1d})

    assert result is None, "XU100 baskısı altında düşük skorlu sinyal reddedilmeli"


def test_no_provider_returns_neutral_context():
    """Provider yoksa cache boş kalır, context NEUTRAL döner, adjustment sıfır."""
    analyzer = MarketContextAnalyzer(provider=None)
    ctx = analyzer.get_context("GARAN.IS")

    assert ctx.xu100_status == "NEUTRAL"
    assert ctx.score_adjustment == 0.0
    assert ctx.warnings == []
