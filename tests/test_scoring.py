"""Unit tests for core/scoring.py"""
import numpy as np
import pandas as pd
import pytest

from core.indicators import calculate_all
from core.models import SignalResult
from core.scoring import calculate_score


def _make_enriched_df(n: int = 80) -> pd.DataFrame:
    rng   = pd.date_range("2024-01-01", periods=n, freq="B")
    np.random.seed(42)   # fixed seed — prevents flaky RSI_OVERBOUGHT hits
    close = 100 + np.cumsum(np.random.randn(n) * 0.5)
    df = pd.DataFrame({
        "Open":   close * 0.99,
        "High":   close * 1.01,
        "Low":    close * 0.985,
        "Close":  close,
        "Volume": np.full(n, 1_000_000.0),
    }, index=rng)
    return calculate_all(df)


def _score(df, ticker="TEST.IS", **kwargs):
    defaults = dict(
        patterns=[],
        blacklist=[],
        whitelist=[],
        disabled_signal_types=[],
        high_confidence_patterns=[],
    )
    defaults.update(kwargs)
    return calculate_score(df, ticker, **defaults)


def test_returns_signal_result():
    df = _make_enriched_df()
    assert isinstance(_score(df), SignalResult)


def test_blacklisted_ticker():
    df     = _make_enriched_df()
    result = _score(df, ticker="PGSUS.IS", blacklist=["PGSUS.IS"])
    assert result.signal_type == "BLACKLISTED"
    assert result.score == 0


def test_score_non_negative():
    df = _make_enriched_df()
    assert _score(df).score >= 0


def test_score_capped_at_ten():
    df = _make_enriched_df()
    assert _score(df).score <= 10


def test_whitelist_boost():
    df = _make_enriched_df()
    normal  = _score(df, ticker="TEST.IS")
    boosted = _score(df, ticker="TEST.IS", whitelist=["TEST.IS"])
    assert boosted.score >= normal.score


def test_stop_loss_below_close():
    df     = _make_enriched_df()
    result = _score(df)
    assert result.stop_loss < result.close


def test_target_1_above_close():
    df     = _make_enriched_df()
    result = _score(df)
    assert result.target_1 > result.close


def test_target_2_above_target_1():
    df     = _make_enriched_df()
    result = _score(df)
    assert result.target_2 > result.target_1


def test_signal_date_non_empty():
    df     = _make_enriched_df()
    result = _score(df)
    assert result.signal_date != ""


def test_disabled_signal_type_not_returned():
    df     = _make_enriched_df()
    result = _score(df, disabled_signal_types=["OVERSOLD_BOUNCE"])
    assert result.signal_type != "OVERSOLD_BOUNCE"


def test_rsi_overbought_returns_rsi_overbought():
    """RSI > 70 olan DataFrame RSI_OVERBOUGHT sinyali döndürmeli, skor 0 olmalı."""
    df = _make_cross_df(direction="none")
    df["RSI"] = 75.0   # aşırı alım bölgesi
    result = _score(df, rsi_overbought_filter=70.0)
    assert result.signal_type == "RSI_OVERBOUGHT"
    assert result.score == 0.0


def test_rsi_below_filter_passes():
    """RSI < 70 ise filtre devreye girmemeli."""
    df = _make_cross_df(direction="none")
    df["RSI"] = 55.0
    result = _score(df, rsi_overbought_filter=70.0)
    assert result.signal_type != "RSI_OVERBOUGHT"


def test_rsi_filter_disabled_at_zero():
    """rsi_overbought_filter=0 ile filtre devre dışı kalmalı."""
    df = _make_cross_df(direction="none")
    df["RSI"] = 85.0
    result = _score(df, rsi_overbought_filter=0.0)
    assert result.signal_type != "RSI_OVERBOUGHT"


# ---------------------------------------------------------------------------
# Golden Cross / Death Cross tests
# ---------------------------------------------------------------------------

def _make_cross_df(direction: str = "golden", cross_age: int = 1) -> pd.DataFrame:
    """
    Build a minimal enriched DataFrame with a synthetic EMA50/EMA200 cross.
    direction: "golden" → EMA50 crosses above EMA200 (age bars ago)
               "death"  → EMA50 crosses below EMA200 (age bars ago)
               "none"   → EMA50 stays well below EMA200 throughout
    """
    n   = 250
    rng = pd.date_range("2022-01-01", periods=n, freq="B")
    close = np.full(n, 100.0)
    df = pd.DataFrame({
        "open": close * 0.99, "high": close * 1.01,
        "low": close * 0.985, "close": close,
        "volume": np.full(n, 1_000_000.0),
    }, index=rng)

    # Add all indicator columns with neutral values
    df["RSI"]          = 45.0
    df["MACD"]         = 0.1
    df["MACD_Signal"]  = 0.0
    df["MACD_Hist"]    = 0.1
    df["EMA20"]        = 100.0
    df["EMA50"]        = 98.0
    df["EMA200"]       = 97.0
    df["BB_Upper"]     = 105.0
    df["BB_Lower"]     = 95.0
    df["BB_Width"]     = 0.10
    df["Volume_MA20"]  = 1_000_000.0
    df["Volume_Ratio"] = 1.0
    df["Volume_ZScore"]= 0.0
    df["ATR"]          = 2.0

    cross_idx = -(cross_age + 1)  # bar where cross happens

    if direction == "golden":
        # Before cross: EMA50 < EMA200; at cross: EMA50 > EMA200
        df["EMA50"]  = 96.0
        df["EMA200"] = 97.0
        df.iloc[cross_idx:, df.columns.get_loc("EMA50")]  = 98.0   # crosses above
    elif direction == "death":
        # Before cross: EMA50 > EMA200; at cross: EMA50 < EMA200
        df["EMA50"]  = 98.0
        df["EMA200"] = 97.0
        df.iloc[cross_idx:, df.columns.get_loc("EMA50")]  = 96.0   # crosses below
    else:  # none — EMA50 stays well below EMA200 without crossing
        df["EMA50"]  = 90.0
        df["EMA200"] = 97.0

    return df


def test_golden_cross_adds_score():
    """A fresh golden cross should add +2.0 and set signal_type to GOLDEN_CROSS."""
    df_no_cross = _make_cross_df(direction="none")
    df_golden   = _make_cross_df(direction="golden", cross_age=1)

    base   = _score(df_no_cross)
    boosted = _score(df_golden)

    assert boosted.score > base.score
    assert boosted.golden_cross is True
    assert boosted.signal_type == "GOLDEN_CROSS"
    assert boosted.cross_type == "fresh"


def test_death_cross_reduces_score():
    """A fresh death cross should subtract -2.0 from score."""
    df_no_cross = _make_cross_df(direction="none")
    df_death    = _make_cross_df(direction="death", cross_age=1)

    base    = _score(df_no_cross)
    penalised = _score(df_death)

    assert penalised.score < base.score
    assert penalised.death_cross is True
    assert penalised.cross_type == "fresh"
    any_death_cond = any("Death Cross" in c for c in penalised.triggered_conditions)
    assert any_death_cond


def test_no_cross_no_effect():
    """When no cross occurred the cross fields should be at default values."""
    df     = _make_cross_df(direction="none")
    result = _score(df)

    assert result.golden_cross is False
    assert result.death_cross  is False
    assert result.cross_age    == -1
    assert result.cross_type   == "none"
