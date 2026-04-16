"""Unit tests for core/indicators.py"""
import numpy as np
import pandas as pd
import pytest

from core.indicators import (
    calculate_all,
    calculate_atr,
    calculate_bollinger,
    calculate_ema,
    calculate_macd,
    calculate_rsi,
    calculate_volume_metrics,
)


def _make_df(n: int = 60) -> pd.DataFrame:
    rng   = pd.date_range("2024-01-01", periods=n, freq="B")
    close = 100 + np.cumsum(np.random.randn(n))
    return pd.DataFrame({
        "open":   close * 0.99,
        "high":   close * 1.01,
        "low":    close * 0.98,
        "close":  close,
        "volume": (1_000_000 + np.random.randint(0, 500_000, n)).astype(float),
    }, index=rng)


def test_calculate_rsi_adds_column():
    df = _make_df()
    out = calculate_rsi(df)
    assert "RSI" in out.columns


def test_calculate_macd_adds_columns():
    df = _make_df()
    out = calculate_macd(df)
    for col in ("MACD", "MACD_Signal", "MACD_Hist"):
        assert col in out.columns


def test_calculate_ema_default_periods():
    df = _make_df()
    out = calculate_ema(df)
    for p in (20, 50, 200):
        assert f"EMA{p}" in out.columns


def test_calculate_bollinger_adds_columns():
    df = _make_df()
    out = calculate_bollinger(df)
    for col in ("BB_Upper", "BB_Lower", "BB_Width"):
        assert col in out.columns


def test_calculate_volume_metrics():
    df = _make_df()
    out = calculate_volume_metrics(df)
    for col in ("Volume_MA20", "Volume_Ratio", "Volume_ZScore"):
        assert col in out.columns


def test_calculate_atr():
    df = _make_df()
    out = calculate_atr(df)
    assert "ATR" in out.columns


def test_calculate_all_shape():
    df  = _make_df()
    out = calculate_all(df)
    # 5 original + at least 14 indicator columns
    assert out.shape[1] >= 19


def test_calculate_all_empty_returns_empty():
    out = calculate_all(pd.DataFrame())
    assert out.empty


def test_calculate_all_no_multiindex():
    df  = _make_df()
    out = calculate_all(df)
    assert not isinstance(out.columns, pd.MultiIndex)
